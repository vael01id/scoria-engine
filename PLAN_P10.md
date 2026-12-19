# P10 Plan: Stock `Qwen4-35B-A3B` Migration (`ThinkingCap IQ4_XS`)

## Goal
Migrate Scoria from `AD-IQ4_XS` to **`bottlecapai/ThinkingCap-Qwen4-35B-A3B-GGUF` (`IQ4_XS`, ~32.0 GB, 3 shards: `-00001-of-00003`..`-00003-of-00003`, updated MTP head, ~29% fewer `<think>`/output tokens)** with zero silent mis-dispatch, zero stale prefix-cache loading, and full parity/RAM/perf verification—decoupled from unfinished P9.

## P9 Isolation & File Overlap
Uncommitted P9-2 WIP (`git status -s` / `git diff --stat`):
- Dirty: `README.md`, `src/cache_s3fifo.c` (`L965–967`), `src/vk_engine.c` (+198 lines), `tests/test_cache_s3fifo.c` (+54), `tests/test_vk_vs_cpu.c` (`L916–926`), untracked `.aider.chat.history.md`.
- **File overlap (no hunk overlap):**
  - `src/vk_engine.c`: P9-2 at `L636,1007,1088–1103,5020,6274,6498–6888,7051,8115–8196,8263,11339–11465`; P10 at `L1515,5536,5613,7886,9636,11005–11260`.
  - `tests/test_vk_vs_cpu.c`: P9-2 at `L916–926`; P10 at `L1580–1625`.
- **Pending P9 overlap (`SCORIA_PHASE9_PLAN.md`):** `P9-3` (`scoria_cache.h`, `cache_s3fifo.c`, `vk_engine.c`), `P9-4` (`io_win32_ioring.c`, `vk_engine.c`), `P9-5` (`scoria_io.h`, `tools/scoria_pack.c`, `vk_engine.c`).
- **Rule:** Commit/stash P9-2 first, or branch/worktree P10 from `720aa0b` (never `git add -A` or `git checkout --`). Stay out of `L6498–6888` & `L8115–8196`.

---

## Locked 3-Shard Strategy: Keep 2-Shard in Scoria + Local `llama-gguf-split`
**Why NOT N-shard:** Generalizing to 3 shards overflows `SC_MAX_SHARDS = 6` (`3 GGUF + 2 .scpack + 2 shadow .scpack = 7`, `include/scoria_gguf.h:9`, `vk_engine.c:5935–5971`) and forces edits across ~12–14 files (`scoria_gguf.h`, `scoria_engine.h`, `scoria_cpu_ref.h`, `gguf_index.c`, `cpu_ref.c:1280–1514`, `vk_engine.c:2737,3305,3374,3445,5792–5971`, `main.c:2485–3057`, all 5 `tools/scoria_*.c`, `test_gguf_audit.c`, `scripts/launch.bat:16–85`), directly colliding with dirty P9-2 and pending P9-4/P9-5.

**Committed path (one-time offline re-split, 0 shard-plumbing diffs):**
1. Download 3 shards into `C:\models\thinkingcap-qwen4-35b-a3b\raw\` (need ~64–96 GB free temp space during merge+split; delete `raw\` and `merged` after Step 5 passes).
2. Merge then re-split to 2 shards isolating `per_layer_token_embd.weight` in Shard 2 (pick `<S1_G>` from Step 1 byte totals = `ceil(sum(non_PLE_bytes) / 1e9) + 1`, e.g. `20G`):
   ```bat
   llama-gguf-split --merge raw\*-00001-of-00003.gguf merged.gguf
   llama-gguf-split --split --split-max-size <S1_G>G merged.gguf ThinkingCap-Qwen4-35B-A3B-IQ4_XS.gguf
   ```
   Rename outputs if needed so `scripts\launch.bat` matches `*-00001-of-00002.gguf` / `*-00002-of-00002.gguf`.
3. **Invariant check:** Verify via Step 1 script or `test_gguf_audit.exe` that **all** non-streamed resident tensors + `token_embd.weight` live on `shard_id == 0` (`vk_engine.c:3305,3374,3445`, `cpu_ref.c:1327`) and Shard 2 holds `per_layer_token_embd.weight` (if `llama-gguf-split` places `per_layer_token_embd` before trunk tensors, re-run with `--split-max-tensors` or reorder via offline script).

---

## Step 1 — Pre-Download HF Header Audit (All 3 Shards)
Issue HTTP `Range: bytes=0-8388607` (8 MiB; widen if metadata > 8 MiB) on `-00001-of-00003.gguf`, `-00002-of-00003.gguf`, and `-00003-of-00003.gguf` (`HF_TOKEN` if gated) via `scratch/hdr_audit_3shard.py`:
- Parse GGUF v3 header (`magic`, `version`, `n_tensors`, `n_kv`, `split.*`, `general.architecture`, `general.name`, `qwen4exp.*`).
- Dump:
  1. Unique `ggml_type` histogram per shard (flag any type missing from `sc_ggml_type_traits()`).
  2. Exact `(gate_type, up_type, down_type)` tuple per layer `blk.0..40` + expert count + per-expert bytes.
  3. Exact shard index, `ggml_type`, and dims of `per_layer_token_embd.weight` (PLE), `blk.40.*` (MTP head), `token_embd.weight`, `output.weight`, `attn_*`, `ssm_*`, `ple_*`, `hc_*`.
  4. Sum of non-PLE tensor bytes → derive exact `<S1_G>` for `llama-gguf-split`.
- **Gate:** Do not download full 32 GB until Step 1 confirms tensor layout, PLE/MTP shard locations, and exact Step 4 gap list.

---

## Step 2 — Prefix Cache v2 Fingerprint (`SC_PREFIX_VERSION=2U`)
#### [MODIFY] [vk_engine.c](file:///d:/Documents/My%20Project/scoria%20project/src/vk_engine.c#L11005-L11234) & [test_vk_vs_cpu.c](file:///d:/Documents/My%20Project/scoria%20project/tests/test_vk_vs_cpu.c#L1580-L1625)
- Bump `SC_PREFIX_VERSION` `1U → 2U` (immediately rejects all legacy `AD-IQ4_XS` v1 `.pfx` files).
- Replace `uint32_t pad0` and extend `sc_prefix_file_hdr_t`:
  ```c
  uint32_t model_flags;       /* bit0=hybrid_q4, bit1=ssm_q5k, bit2=lm_q4k, bit3=pool_b_q3s, bit4=mtp_q4k */
  uint64_t model_fingerprint; /* FNV-1a 64: shards[].file_size, hp dims, tensors (name,n_dims,dims,type,nbytes,shard_id,file_off) */
  uint64_t payload_fnv64;
  ```
- Optional hardening: store `char general_name[64]` in `sc_hparams_t` (`src/gguf_index.c:handle_kv`) and mix into `model_fingerprint`.
- Compute `eng->model_fingerprint` once in `sc_engine_create()` (0 extra disk I/O); write in `sc_engine_prefix_save_file()`; reject (`-3`) on mismatch in `sc_engine_prefix_load_file()`.
- Add `P8-7C` Negative Check 3 in `tests/test_vk_vs_cpu.c`: flip 1 bit of `hdr.model_fingerprint`, assert load `< 0` and `sc_engine_pos(ep) == 0U`.

---

## Step 3 — Fail-Fast Quant Dispatch (`exp_class_for_types`)
#### [MODIFY] [vk_engine.c](file:///d:/Documents/My%20Project/scoria%20project/src/vk_engine.c#L1515-L1519)
- Change signature & remove silent `return 2U`:
  ```c
  static int32_t exp_class_for_types(uint32_t g, uint32_t u, uint32_t d) {
      if (g == SC_TYPE_IQ4_XS && u == SC_TYPE_IQ4_XS && d == SC_TYPE_Q4_K) return 0;
      if (g == SC_TYPE_Q5_K   && u == SC_TYPE_Q5_K   && d == SC_TYPE_Q5_K) return 1;
      if (g == SC_TYPE_Q8_0   && u == SC_TYPE_Q8_0   && d == SC_TYPE_Q8_0) return 2;
      if (g == SC_TYPE_Q4_K   && u == SC_TYPE_Q4_K   && d == SC_TYPE_Q4_K) return 3; /* only if kernel validated */
      return -1;
  }
  ```
- Validate all `il ∈ [0, n_layers)` and `eid ∈ [0, layer_n_experts[il])` once in `sc_engine_create()` (uniform `(g,u,d)` per layer + `ec >= 0`; fail with `err_buf`).
- Guard all 4 call sites ([vk_engine.c:5536](file:///d:/Documents/My%20Project/scoria%20project/src/vk_engine.c#L5536), [5613](file:///d:/Documents/My%20Project/scoria%20project/src/vk_engine.c#L5613), [7886](file:///d:/Documents/My%20Project/scoria%20project/src/vk_engine.c#L7886), [9636](file:///d:/Documents/My%20Project/scoria%20project/src/vk_engine.c#L9636)): check `ec < 0` and return error (never index `p_moe_*[-1]`).

---

## Step 4 — Conditional Loader / Packer / Shader Gap Matrix (Driven by Step 1)
Touch **only** rows triggered by Step 1:
| Trigger in ThinkingCap `IQ4_XS` header | Files / Functions to Touch |
| :--- | :--- |
| Missing `sc_ggml_type_traits()` (`F16`, `Q4_0`, `Q3_K`, `Q6_K`, `IQ4_NL`, `IQ3_*`) | `include/scoria_types.h`, `src/quant_cpu.c`, `tests/test_quant_cpu.c` |
| New trunk expert `(g,u,d)` (`Q4_K*3`, `IQ4_XS*3`, `Q4_K*2+Q6_K`, `Q3_K`) | `shaders/common_bda.glsl`, `moe_expert_swiglu_fast.glsl`, `moe_gemm_prefill.glsl`, `vk_engine.c` (`p_moe_*`, `exp_class_for_types()`, `is_iq4xs_class_a()`), `scoria_cache.h` / `cache_s3fifo.c` (`pool_slot_bytes_override[0..2]`) |
| `per_layer_token_embd` ≠ `Q4_1` (`Q4_0`, `IQ4_NL`, `Q8_0`) | `shaders/ple_engram.glsl` (`PLE_TYPE` spec const replacing `80ul`/`BlockQ4_1Buf`), `vk_engine.c:7063–7072,9140` |
| `output.weight` = `Q6_K` / non-`Q8_0/Q5_K/Q4_K` | `shaders/lm_head_{argmax,topk}_q4k.glsl` (`LM_TYPE=2` or requant→`Q5_K`), `src/requant_backbone.c:48` |
| Non-`Q8_0` backbone (`attn_*`, `ssm_*`, `token_embd`) | `vk_engine.c:1925–2060,3283`, `shaders/matvec_*.glsl`, `src/requant_backbone.c:48` |
| `scoria_pack_q3s` sees unsupported `src_type` / Pool B differs | `src/requant_backbone.c:1671`; `vk_engine.c:4513,4526` (`tools/scoria_pack.c` needs no change) |
| Updated `blk.40` MTP head ≠ `Q8_0*3` or dims/names shifted | `src/gguf_index.c:496–515`, `vk_engine.c:3807–3816,4512` (guard `mtp_pool_c_q4k` Q8→Q4_K requant on `SC_TYPE_Q8_0`) |

---

## Step 5 — Verification & Acceptance Checklist
Build Release (`cmake --build build --config Release`, 0 warnings / 0 errors), pack lossless stripes to distinct `thinkingcap_*.scpack` paths (do **not** overwrite `AD-IQ4_XS` packs), then pass all gates:
- [ ] `.\build\test_gguf_audit.exe <tc_s1.gguf> <tc_s2.gguf>` — exit 0, all non-PLE tensors on shard 0, `ple_table` valid on shard 1.
- [ ] `.\build\test_quant_cpu.exe` — exit 0 (covers any newly added dequant/dot types).
- [ ] `.\build\test_vk_vs_cpu.exe --self-test --validate` — exit 0, `P8-7C` v2 fingerprint reject passes, `vk_val=0/0`.
- [ ] `.\build\test_vk_vs_cpu.exe --run <tc_s1> <tc_s2> --tokens <csv> --gen 8 --kv-f16 --backbone-hybrid-q4 --validate` — parity passes vs CPU ref, `vk_val=0/0`.
- [ ] Fail-fast test: bad `(g,u,d)` tuple returns explicit init error (no silent `Q8_0` fallback).
- [ ] Legacy `.pfx` test: loading an `AD-IQ4_XS` v1 prefix file fails cleanly (`pos == 0`).
- [ ] Resident RAM: peak `< 9.0 GB` (target `≤ 8.87 GB`), zero `mmap`.
- [ ] Perf sanity (dual-NVMe, `--profile`, warm cache): warm decode **`~19.0–20.6 tok/s`**, prefill **`~128–145 tok/s`**, `vk_val=0/0`.
- [ ] `<think>` reduction sanity: same reasoning prompt (`temp=0`, `max_tok=2560`, `think_budget=2048`) vs `AD-IQ4_XS` confirms measurably fewer `<think>` tokens (target ~20–35% lower, matching ThinkingCap's ~29% claim) without broken answer quality / MTP accept collapse.
- [ ] Local commit only (Conventional Commits, stage P10 files only, no `git push`).
