# P10 Plan: Stock `Qwen4-35B-A3B` Migration (`Unsloth UD-IQ4_XS`)

## Goal
Migrate Scoria from `AD-IQ4_XS` to **`unsloth/Qwen4-35B-A3B-GGUF` (`UD-IQ4_XS`, ~32.0 GB)** with zero silent mis-dispatch, zero stale prefix-cache loading, and full parity/RAM/perf verification—decoupled from unfinished P9.

## P9 Isolation & File Overlap
Uncommitted P9-2 WIP (`git status -s` / `git diff --stat`):
- Dirty files: `README.md`, `src/cache_s3fifo.c` (`L965–967`), `src/vk_engine.c` (198 lines changed), `tests/test_cache_s3fifo.c` (+54), `tests/test_vk_vs_cpu.c` (`L916–926`), untracked `.aider.chat.history.md`.
- **Direct file overlap (no hunk overlap):**
  - `src/vk_engine.c`: P9-2 touches `L636,1007,1088–1103,5020,6274,6498–6888,7051,8115–8196,8263,11339–11465`. P10 touches `L1515,5536,5613,7886,9636,11005–11260`.
  - `tests/test_vk_vs_cpu.c`: P9-2 touches `L916–926`. P10 touches `L1580–1625`.
- **Pending P9 plan overlap (`SCORIA_PHASE9_PLAN.md`):** `P9-3` (`scoria_cache.h`, `cache_s3fifo.c`, `vk_engine.c`), `P9-4` (`io_win32_ioring.c`, `vk_engine.c`), `P9-5` (`scoria_io.h`, `tools/scoria_pack.c`, `vk_engine.c`).
- **Rule:** Commit/stash P9-2 first, or isolate P10 in a clean `git worktree` / branch from `720aa0b` (never `git add -A` or `git checkout --`). Keep P10 strictly out of `L6498–6888` & `L8115–8196`.

---

## Step 1 — Pre-Download HF Header Audit (Before 32 GB Download)
Use HTTP `Range: bytes=0-8388607` (8 MiB; increase only if Shard 1 metadata exceeds 8 MiB) on both `*-UD-IQ4_XS-00001-of-00002.gguf` and `00002-of-00002.gguf` (via Python `urllib.request`, `HF_TOKEN` if gated) into `scratch/hdr_audit.py`:
- Parse GGUF v3 header (`magic`, `version`, `n_tensors`, `n_kv`, `split.*`, `general.architecture`, `general.name`, `qwen4exp.*`).
- Dump:
  1. Unique `ggml_type` histogram per shard (check against `sc_ggml_type_traits()`).
  2. Exact `(gate_type, up_type, down_type)` tuple per layer `blk.0..40` + expert count + per-expert byte size.
  3. Exact `ggml_type` & dims of `per_layer_token_embd.weight`, `token_embd.weight`, `output.weight`, `attn_*`, `ssm_*`, `ple_*`, `hc_*`, `blk.40.*`.
  4. Verify `split.count == 2` (hard stop if 3+ shards — `sc_gguf_load()` only accepts 2 paths).
- **Gate:** Do not download full 32 GB until Step 1 confirms `split.count == 2` and maps every unhandled `ggml_type` to Step 4.

---

## Step 2 — Prefix Cache v2 Fingerprint (`SC_PREFIX_VERSION=2U`)
#### [MODIFY] [vk_engine.c](file:///d:/Documents/My%20Project/scoria%20project/src/vk_engine.c#L11005-L11234) & [test_vk_vs_cpu.c](file:///d:/Documents/My%20Project/scoria%20project/tests/test_vk_vs_cpu.c#L1580-L1625)
- Bump `SC_PREFIX_VERSION` `1U → 2U` (immediately rejects all legacy `AD-IQ4_XS` v1 `.pfx` files).
- Extend `sc_prefix_file_hdr_t` (replace `uint32_t pad0` + append 64-bit fingerprint):
  ```c
  uint32_t model_flags;       /* bit0=hybrid_q4, bit1=ssm_q5k, bit2=lm_q4k, bit3=pool_b_q3s, bit4=mtp_q4k */
  uint64_t model_fingerprint; /* FNV-1a 64 over shards[].file_size, hp dims, all tensors (name,n_dims,dims,type,nbytes,shard_id,file_off) */
  uint64_t payload_fnv64;
  ```
- Optional hardening: store `char general_name[64]` in `sc_hparams_t` (`src/gguf_index.c:handle_kv`) and mix into `model_fingerprint` (guards against identical-layout fine-tunes).
- Compute `eng->model_fingerprint` once in `sc_engine_create()` via new `static uint64_t compute_model_fingerprint(const sc_engine_t *eng)` (0 extra disk I/O).
- Write both fields in `sc_engine_prefix_save_file()`; reject (`goto done` → `-3`) on mismatch in `sc_engine_prefix_load_file()`.
- In `tests/test_vk_vs_cpu.c` `P8-7C`, add Negative Check 3: flip 1 bit of `hdr.model_fingerprint` and confirm load returns `< 0` with `sc_engine_pos(ep) == 0U`.

---

## Step 3 — Fail-Fast Quant Dispatch (`exp_class_for_types`)
#### [MODIFY] [vk_engine.c](file:///d:/Documents/My%20Project/scoria%20project/src/vk_engine.c#L1515-L1519)
- Change signature & remove silent `return 2U`:
  ```c
  static int32_t exp_class_for_types(uint32_t g, uint32_t u, uint32_t d) {
      if (g == SC_TYPE_IQ4_XS && u == SC_TYPE_IQ4_XS && d == SC_TYPE_Q4_K) return 0;
      if (g == SC_TYPE_Q5_K   && u == SC_TYPE_Q5_K   && d == SC_TYPE_Q5_K) return 1;
      if (g == SC_TYPE_Q8_0   && u == SC_TYPE_Q8_0   && d == SC_TYPE_Q8_0) return 2;
      if (g == SC_TYPE_Q4_K   && u == SC_TYPE_Q4_K   && d == SC_TYPE_Q4_K) return 3; /* only if kernel path validated */
      return -1;
  }
  ```
- Validate **all** `il ∈ [0, n_layers)` and `eid ∈ [0, layer_n_experts[il])` once in `sc_engine_create()` (verify uniform `(g,u,d)` per layer + `ec >= 0`; fail init with `err_buf`: `"unsupported expert tuple layer=%u eid=%u (%s,%s,%s)"`).
- Update all 4 call sites ([vk_engine.c:5536](file:///d:/Documents/My%20Project/scoria%20project/src/vk_engine.c#L5536), [5613](file:///d:/Documents/My%20Project/scoria%20project/src/vk_engine.c#L5613), [7886](file:///d:/Documents/My%20Project/scoria%20project/src/vk_engine.c#L7886), [9636](file:///d:/Documents/My%20Project/scoria%20project/src/vk_engine.c#L9636)) to check `ec < 0` and return error (never cast `-1` into `p_moe_swiglu[]` / `p_moe_gemm_pf[]`).

---

## Step 4 — Conditional Loader / Packer / Shader Gap Matrix (Driven by Step 1)
Touch **only** rows triggered by Step 1 audit:
| Trigger in `UD-IQ4_XS` header | Files / Functions to Touch |
| :--- | :--- |
| Any missing `sc_ggml_type_traits()` (`F16`, `Q4_0`, `Q3_K`, `Q6_K`, `IQ4_NL`, `IQ3_*`) | `include/scoria_types.h` (enum + block struct + traits), `src/quant_cpu.c` (`sc_dequant_row_*`, `sc_vec_dot_*`), `tests/test_quant_cpu.c` |
| New trunk expert `(g,u,d)` (e.g. `Q4_K*3`, `IQ4_XS*3`, `Q4_K*2+Q6_K`, `Q3_K`) | `shaders/common_bda.glsl`, `shaders/moe_expert_swiglu_fast.glsl`, `shaders/moe_gemm_prefill.glsl`, `vk_engine.c` (`p_moe_*` class count, `exp_class_for_types()`, `is_iq4xs_class_a()`), `scoria_cache.h` / `cache_s3fifo.c` (dynamic `pool_slot_bytes_override[0..2]` + layer→pool map if sizes deviate from `A/B/C`) |
| `per_layer_token_embd` ≠ `Q4_1` (e.g. `Q4_0`, `IQ4_NL`, `Q8_0`) | `shaders/ple_engram.glsl` (`PLE_TYPE` spec const replacing hardcoded `80ul` / `BlockQ4_1Buf`), `vk_engine.c` (`L7063–7072`, `L9140`) |
| `output.weight` = `Q6_K` (or non-`Q8_0/Q5_K/Q4_K`) | `shaders/lm_head_argmax_q4k.glsl` & `lm_head_topk_q4k.glsl` (`LM_TYPE=2` or requant→`Q5_K`), `src/requant_backbone.c:48` |
| Non-`Q8_0` backbone (`attn_*`, `ssm_*`, `token_embd`) | `vk_engine.c:1925–2060` (`cmd_matvec` / prefill GEMM), `shaders/matvec_*.glsl`, `vk_engine.c:3283` (`embd_cache` note), `src/requant_backbone.c:48` |
| `scoria_pack_q3s` sees unsupported `src_type` (e.g. `Q6_K`) | `src/requant_backbone.c:1671` (expand allowlist once `sc_dequant_row_*` exists); `tools/scoria_pack.c` needs **no** change |
| `pool_b_q3s` layer list/size differs | `vk_engine.c:4513,4526` (verify Pool B maps only Q3_S-packed layers) |

*(Verify `blk.40` MTP stays compatible with `mtp_pool_c_q4k` at `vk_engine.c:4512` — guard on `Q8_0` source type before Q8→Q4_K requant.)*

---

## Step 5 — Verification & Acceptance Checklist
Build Release (`cmake --build build --config Release`, 0 warnings / 0 errors), pack lossless stripes with `scoria_pack.exe` (do **not** overwrite `AD-IQ4_XS` `.scpack` files — use distinct `ud_iq4xs_*.scpack` paths), then pass every gate:
- [ ] `.\build\test_gguf_audit.exe <ud_s1.gguf> <ud_s2.gguf>` — exit 0, all tensors & `ple_table` valid.
- [ ] `.\build\test_quant_cpu.exe` — exit 0 (covers any newly added dequant/dot types).
- [ ] `.\build\test_vk_vs_cpu.exe --self-test --validate` — exit 0, `P8-7C` fingerprint/version reject passes, `vk_val=0/0`.
- [ ] `.\build\test_vk_vs_cpu.exe --run <ud_s1> <ud_s2> --tokens <csv> --gen 8 --kv-f16 --backbone-hybrid-q4 --validate` — parity passes vs CPU ref, `vk_val=0/0`.
- [ ] Fail-fast test: synthetic/forced bad `(g,u,d)` tuple returns explicit init error (no silent fallback to `Q8_0`).
- [ ] Legacy `.pfx` test: loading an `AD-IQ4_XS` v1 prefix file into `UD-IQ4_XS` fails cleanly (`pos == 0`).
- [ ] Resident RAM: peak `< 9.0 GB` (target `≤ 8.87 GB`), zero `mmap`.
- [ ] Perf sanity (dual-NVMe, `--profile`, warm cache): warm decode **`~19.0–20.6 tok/s`**, prefill **`~128–145 tok/s`**, `vk_val=0/0`.
- [ ] Local commit only (Conventional Commits, stage P10 files only, no `git push`).

## Open Question Before Execution
- Commit/stash current P9-2 WIP first, or create a clean `git worktree` from `720aa0b` for P10?
