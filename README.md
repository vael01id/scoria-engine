# Scoria Engine

Scoria is a native C11 + Vulkan Compute inference engine for Windows 11 built from scratch to run 35B Mixture-of-Experts models (`Qwen4-35B-A3B`) at interactive speed inside `<= 10.0 GB` resident memory on AMD integrated GPUs. The core mechanism: an IoRing-backed, zero-`mmap` weight-streaming path that pulls only active experts and PLE rows per token directly off NVMe via Windows 11 `IoRing`, with no OS page-thrashing involved.

| Spec | Value |
| :--- | :--- |
| GPU (benchmark host) | AMD Radeon 680M — 12 CU RDNA2 (no WMMA) |
| RAM (usable UMA) | 13.75 GiB DDR5-4800 (`~58.9 GB/s` bus) |
| Active model stack | Full-256 `Qwen4-35B-A3B` `EXL3-KFC-3.25bpw` (`12.80 GB` experts) + `uncensored_overlay.scovl` |
| Drafter stack | `DFlash2` (`dflash2_bb_q4k.scdf2`, `df2_vtrim_48k`) + Track B regime-aware `DF2 + MTP1` hybrid |
| Storage | Dual NVMe (`C:` + `D:` even/odd striping, `BypassIO 4/4`) |
| Compatibility | Other Vulkan 1.3+ AMD RDNA2/RDNA3 iGPUs (Radeon 660M/780M) |

> **Note on model weights:** this repository contains engine source code only. No `.gguf` weights, `.scpack` files, `.scdf2` drafts, or `.reap` calibration blobs are bundled; download compatible `Qwen4-35B-A3B` weights separately from HuggingFace.

![Scoria Engine Core N=150 EXL3-KFC Benchmark](docs/benchmark_core_v3.png)

---

## Benchmarks

Tested on AMD Radeon 680M (`12 CU RDNA2`, `13.75 GiB` usable DDR5-4800 UMA), dual NVMe (`C:` + `D:` even/odd striping), Windows 11 (`Balanced` power plan, safe mode `--prefix-cache-slots 1 --max-cache-mib 6800`, `KL=0.0` default).

### Throughput & latency

| Profile | Decode (avg → peak) | Prefill | Peak resident RAM | Validation |
| :--- | :---: | :---: | :---: | :---: |
| Unoptimized base (256-expert Q8_0, Q8 KV, eval†) | 10.97 tok/s | 45.35 tok/s | 8.55 GB | vk_val=0/0 |
| Fast preset · 2048-eval (REAP-160 + HOBBIT Q2_K + ACE 0.55) | 26.29 tok/s (2.40×) | 81.02 tok/s (1.79×) | 8.46 GB | vk_val=0/0 |
| Scoria REAP-160 (pruned + KBVQ 2.5-bpw + ACE 0.35, eval†) | 26.65 tok/s (2.43×) | 124.4 (512) / 114.0 (2.4K) tok/s | 8.87 GB | vk_val=0/0 |
| Full-256 Q3_S + IQ4_XS (`8017712`, Core N=150) | 18.94 → 27.33 tok/s (P90 23.55) | 131.2 (512) / 142.8 (2.4K) tok/s | 8.87 GB | vk_val=0/0 |
| **Full-256 EXL3-KFC-3.25bpw + Track B (`77944c4`, Core N=150)** | **22.60 → 33.62 tok/s** (P90 30.30, warm t=0 34.68) | **242.1 (6.3K) / 219.1 (9.5K) tok/s** | **9.69 GB** | **vk_val=0/0** |

### Core N=150 reasoning accuracy (EXL3-KFC `77944c4` vs `8017712`)

| Configuration | MMLU-Pro | MATH-500 | BBH (27 sub) | Overall | Decode (avg / pk) | Wall |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| HF reference AD-IQ4_XS (N=300†) | 73.6% (103/140) | 94.0% (94/100) | 98.3% (59/60) | 85.3% (256/300) | — | — |
| Scoria REAP-160 (pruned, N=100†, lossy) | 67.7% | 93.9% | 100.0% | 87.0% | — | — |
| Full-256 `8017712` (Q3_S+IQ4_XS, N=150)* | 78.0% (39/50) | 74.0% raw / 96.0%* | 78.0% raw / 90.0% | 76.7% raw / 88.0%* | 18.94 / 27.33 | 108.0 min |
| **Full-256 EXL3 `77944c4` (N=150, 0 retry)** | **76.0%** (38/50, 0 trunc) | **92.0% raw / 94.0% aud** (3 trunc) | **86.0% raw / 90.0% aud** (0 trunc) | **84.7% raw / 86.7% aud** | **22.60 / 33.62** | **72.4 min (−33%)** |

Notes: `77944c4` ran `temp=0.6`, `top_k=20`, `top_p=0.95`, `repeat_penalty=1.04`, `presence_penalty=0.4`, `seed=42`, `think_budget=2048`, `max_tokens=2560`, `asd_regret=0.0`, `uncensored_overlay.scovl:1.0`, emitting `91,179` tokens (vs `114,700` on `8017712`). Audited parser-only fixes (0 retries): `BBH idx=14,95` (unescaped `}` in `\boxed{}`) and `MATH-500 idx=19` (`\quad \text{i.e.}`). `*8017712` used `repeat_penalty=1.08` and retried 7 truncated MATH-500 items at `max_tokens=4096` (`6/7` passed). `†`Different N / prompt suites (HF N=300, REAP N=100; Unopt & REAP-160 decode from earlier README eval suite). Warm `temp=0` reference (`34.68 tok/s`): verified `fb5e34c` `math W2`. Mobile chart: [docs/benchmark_core_v3_mobile.png](docs/benchmark_core_v3_mobile.png).

### Historical N=100 & extended domain suite (Q3_S+IQ4_XS baseline)

| Configuration | MMLU-Pro (n=34) | MATH-500 (n=33) | BBH (n=33) | Overall (N=100) |
| :--- | :---: | :---: | :---: | :---: |
| Scoria fast (REAP-160, n=30*) | 80.0% | 90.0% | 100.0% | 90.0%* |
| Scoria REAP-160 (pruned, N=100) | 67.7% | 93.9% | 100.0% | 87.0% |
| Scoria full 256-expert (lossless, N=100) | 85.3% (+17.6%) | 90.9% | 100.0% | 92.0% (+5.0%) |

### Extended domain suite (N=56, full 256 vs REAP-160)

| Benchmark | REAP-160 (pruned) | Full 256-expert (lossless) |
| :--- | :---: | :---: |
| Coding Python (n=15) | 12/15 (80.0%) | 14/15 (93.3%) |
| ID-Bench (n=15) | 15/15 (100%) | 15/15 (100%) |
| Science-MH (n=10) | 8/10 (80.0%) | 10/10 (100%) |
| JSON-IFEval (n=10) | 10/10 (100%) | 10/10 (100%) |
| NIAH 8k–24k (n=6) | 6/6 (100%) | 6/6 (100%) |
| Extended total (N=56) | 51/56 (91.1%) | 55/56 (98.2%, +7.1%) |
| Combined total (N=156) | 138/156 (88.5%) | 147/156 (94.2%, +5.8%) |

Efficiency (N=150, full vs REAP-160): emitted 91,470 vs 124,160 tokens (-26.3%), engine time 84.7 vs 84.6 min (+9 more correct), truncated 3 vs 8, think-capped 10 vs 25. Config: `temp=0.6`, `top_k=20`, `top_p=0.95`, `seed=42`, `think_budget=2048`, `max_tok=2560`. Disk prefix cache: 99.85 MiB (0 extra resident RAM), bit-exact.

### Pruning distortion: full 256-expert vs REAP-160

Teacher-forced full-vocab (248,320 tokens) perplexity and exact FP32 KL-divergence across 2,048 tokens/domain (0 sampling noise). Self-check (full vs full, 128 tok): KL = 0.000000, PPL ratio = 1.0000×, Top-1 = 100.00%.

![Pruning distortion: full 256-expert vs REAP-160](docs/benchmark_tier_s.png)

| Domain (2,048 tok) | Full 256 PPL | REAP-160 PPL | Exact KL (P\|\|Q) | Top-1 agree | ΔGT |
| :--- | :---: | :---: | :---: | :---: | :---: |
| WikiText-2 (EN test) | 4.81 | 7.39 (1.54× worse) | 0.698 (p95 2.92) | 72.5% | -5.8% |
| EN literary (bio/prose) | 2.52 | 5.67 (2.25× worse) | 1.099 (p95 5.34) | 69.6% | -14.0% |
| Indonesian (Wikipedia ID) | 11.48 | 19.46 (1.69× worse) | 0.941 (p95 4.44) | 64.9% | -7.6% |
| Python code (CPython stdlib) | 2.41 | 2.82 (1.17× worse) | 0.656 (p95 3.77) | 81.0% | -2.2% |
| Average | — | 1.66× worse | 0.85 (Q4 ref ~0.01–0.05) | 72.0% | — |

Why full 256-expert is the default: REAP-160 (+ ACE 0.35 + KBVQ 2.5-bpw) produces ~15–25× higher KL distortion than typical 4-bit quantization and drops -17.6% on MMLU-Pro and -14.0% on literary prose. Default launchers now auto-select Full-256 EXL3-KFC-3.25bpw (`exl3_kfc_325_backbone.gguf` + `experts_exl3_even/odd.scpack`) when present (falling back to Q3_S pool B / raw GGUF), keeping `--fast` strictly opt-in.

---

## Architecture & Features

- **Zero-mmap GGUF indexer** (`src/gguf_index.c`) — streams only active weights and PLE shard 2 rows through <= 48 MiB staging buffers under a strict < 10.0 GB RAM ceiling.
- **Windows 11 native IoRing I/O** (`src/io_win32_ioring.c`, `tools/scoria_pack.c`) — converts scattered GGUF expert reads into single 4 KB-aligned contiguous 1-SQE reads, striped even/odd across two NVMe drives or packed into matching files on one drive. Windows 10 falls back to `OVERLAPPED + IOCP`.
- **Vulkan RDNA2/RDNA3 compute pipeline** (`src/vk_core.c`, `src/vk_engine.c`, `shaders/*.glsl`) — SPIR-V compiled at build time via `glslc`; dynamic Vulkan 1.3 `subgroupSizeControl` (Wave32/Wave64); supports IQ4_XS, Q4_K, Q5_K, Q8_0, hybrid DeltaNet + QSA, HC=4, fused Q4_K/Q5_K LM-head top-3 argmax; BypassIO and 2 MB page fallback for weight streaming.
- **GPU-driven indirect MoE dispatch** — expert selection runs entirely on the GPU with no host round-trip per token.
- **3-tier S3-FIFO cache** (`src/cache_s3fifo.c`) — splits available memory across GPU VRAM (T1A), pinned host RAM (T1B/T2), and NVMe backing storage, overlapping GPU compute (wave A) with async NVMe I/O (wave B). Async T1B→T2 demotion with 2-hit hysteresis and a Markov hit-rate gate.
- **Token recycling & chunked KV** — token-recycling L3 table, `idx_raw` ring buffer, borrowable chunked KV cache.
- **Compression & adaptive skipping (opt-in)**
  - REAP offline expert pruning (`tools/scoria_reap_prune.c`, `src/reap_calib.c`) — e.g. 256 → 160 experts (19.48 GB → 12.50 GB Q8 stripes).
  - HOBBIT 2-bit Q2_K shadow miss offload (`tools/scoria_pack_hobbit.c`) with optional `--hobbit-thresh <f>` to keep high-weight router misses in full precision.
  - ACE token-adaptive expert skipping (`--ace-thresh`, `--ace-min-k`, `--ace-proxy`); `--backbone-hybrid-q4` plus `--ssm-q5k-fallback` to preserve DeltaNet recurrent tensors in Q5_K.
- **EXL3-KFC-3.25bpw pure-Vulkan MoE** (`shaders/moe_*exl3.glsl`, `tools/scoria_pack_exl3.py`) — native trellis-quantized Full-256 expert packs (`12.80 GB` total across dual NVMe) with optional rank-1 `--writer-overlay` (`.scovl`), keeping default inference 100% lossless (`KL=0.0`).
- **Layer-Major EXL3 prefill & Wave32 `dp4a` GEMM** (`shaders/gemm_q4k_q80_dp4a.glsl`, `shaders/moe_gemm_prefill_exl3.glsl`) — Layer-Major prefill (`P<=6400`), `TM_CFG=64` EXL3 GEMM (`kk+=4u`), batched QSA (`qm=64`), batched `LM_PLE`, and `TN=TM=64, KS=128` `dp4a` GEMM for `Q8_0`/`Q4_K` (`OP=0..3`), driving `242.1 tok/s` (`6.3K`) and `219.1 tok/s` (`9.5K`).
- **Lossless speculative decoding** (`src/mtp_spec.c`, `src/dflash2.c`) — `DFlash2` block-diffusion drafter (`conf=0.60`, `df2_vtrim_48k`, CE-4 bailout), Track B regime-aware `DF2 + MTP1` hybrid drafter (`--hybrid-drafter 1`), `DSpine2-b8` (`.scds2`), Burst SAM (`SamLookup`), `qwen4-lookahead` (`.scq4la`), multi-branch CPU suffix tree (`--suffix-tree`), and lossless cross-layer Markov prefetching (`--prefetch-markov`).
- **Slim state & edit-resilient prefix cache** — INF-2 slim `ckpt_slab` (`7 -> 1` slot via SSM+Conv+PLE replay, `+432.2 MiB -> T1A`), INF-3 rolling edit-resilient disk prefix cache (`.b0/.b1/.b2`), and Wave32 11/10/11-bit LDS radix `qsa_indexer` (CE-6).
- **Prefill & KV notes** — `SC_KV_MAX_CHUNKS=16` × `4096` (`64K` max ctx); borrowable chunked KV cache with `idx_raw` ring buffer and dynamic growth across Layer-Major prefill chunks.
- **TUI** (`src/main.c`) — TrueColor markdown chat with box-drawing tables, inline bold/italic rendering, collapsible `<think>` display (T / Tab / Alt+T / Ctrl+T / `/v` or click `[ ▸ Show thinking ]`), `/think` toggle, `--think-budget`, disk prefix cache.
- **OpenAI-compatible server** (`src/http_server.c`) — HTTP/SSE on `--serve 8080`, `/v1/chat/completions`, abort-safe parked prefix cache, stall watchdog (CE-10), top-level `reasoning_effort`, and clean salvage of complete JSON/XML `<tool_call>` payloads even when `</tool_call>` is omitted before EOS.

---

## Hardware Notes

- **Radeon 680M vs 660M / RDNA2+:** device selection checks AMD vendorID 0x1002 dynamically, no hardcoded CU lock. On the 660M (6 CU vs 12 CU) compute-heavy prefill is slower; decode depends heavily on RAM bandwidth (LPDDR5X-6400 helps compensate for fewer CUs during bandwidth-bound decode).
- **1× NVMe vs 2× NVMe:** dual-NVMe parallel even/odd striping delivers 2.51–2.56 GB/s vs 0.91–1.28 GB/s on a single NVMe (QD=1). On the warm fast preset (4.7% miss, 17.1 MB/tok) 1× NVMe remains within ~10–20%; cold prompts and base 256-Q8 (15.3% miss, 72.4 MB/tok) benefit noticeably from two drives.
- **16 GB vs 32 GB RAM:** default launchers cap expert cache at 7600 MiB (≤ 8.5 GB resident footprint). On 32 GB dual-channel systems you can raise `MAX_CACHE_MIB` (e.g. 18000–22000) to hold all REAP-160 (12.5 GB) or nearly all 256 experts (19.5 GB) in RAM, eliminating SSD paging after warm-up.

---

## Build (Windows)

Prerequisites:

- OS: Windows 11 (native IoRing; Windows 10 falls back to OVERLAPPED + IOCP)
- Compiler: Visual Studio / MSVC (C11, `/arch:AVX2`), CMake >= 3.20, Ninja (or VS generator)
- GPU SDK: [Vulkan SDK >= 1.4](https://vulkan.lunarg.com/) (`VULKAN_SDK` env var set; provides `vulkan-1.lib` and `glslc.exe`)
- Driver: current AMD Adrenalin driver with Vulkan 1.3 `subgroupSizeControl`

From an x64 Native Tools Command Prompt for VS:

```bat
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
```

If not using Ninja, omit `-G Ninja` for the default VS generator. This builds `build\scoria.exe`, the packing/pruning tools (`scoria_pack.exe`, `scoria_pack_hobbit.exe`, `scoria_pack_kbvq.exe`, `scoria_pack_q3s.exe`, `scoria_reap_prune.exe`), compiled shaders in `build\spv\`, and unit/parity test binaries.

---

## Model Setup

### 1. Download weights (2-shard Qwen4-35B-A3B GGUF)

Place both shards (`*-00001-of-00002.gguf` and `*-00002-of-00002.gguf`) in `.\models\` or set `SCORIA_MODEL_DIR`:

- Official base: [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (2-shard GGUF conversion)
- Benchmarked uncensored build: [AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF) (AD-IQ4_XS, 2-shard)

### 2. Optional: contiguous packs / REAP-160 / HOBBIT Q2_K

Both launchers run directly on raw GGUF shards and automatically pick up packed files if present.

Lossless contiguous packing (recommended; put `--odd` on a second NVMe drive, or both in `.\models\` for single SSD):

```bat
.\build\scoria_pack.exe -m .\models\shard1.gguf .\models\shard2.gguf ^
  --even .\models\experts_even.scpack ^
  --odd  .\models\experts_odd.scpack
```

Optional fast stack:

```bat
:: 1. Collect activation calibration stats (~25K–40K multi-domain tokens)
.\build\scoria.exe -m .\models\shard1.gguf .\models\shard2.gguf ^
  --reap-calib .\models\reap_30k.reap -n 256 -p "..."

:: 2. Prune experts (256 -> 160) into separate GGUF + .scpack stripes
.\build\scoria_reap_prune.exe -m .\models\shard1.gguf .\models\shard2.gguf ^
  --reap .\models\reap_30k.reap --keep 160 ^
  --out-gguf .\models\reap160_shard1.gguf ^
  --even .\models\reap160_even.scpack ^
  --odd  .\models\reap160_odd.scpack

:: 3. Pack 2-bit Q2_K shadow offload stripes for SSD misses
.\build\scoria_pack_hobbit.exe -m .\models\reap160_shard1.gguf .\models\shard2.gguf ^
  --even .\models\reap160_q2k_even.scpack ^
  --odd  .\models\reap160_q2k_odd.scpack
```

---

## Running

```bat
:: Interactive TrueColor terminal chat (default lossless; add --fast for the opt-in speed preset)
start_scoria_chat.bat
start_scoria_chat.bat --fast

:: OpenAI-compatible HTTP server on http://127.0.0.1:8080/v1 (safe mode override recommended on 16 GB)
set MAX_CACHE_MIB=6800
set PREFIX_SLOTS=1
start_scoria_server.bat

:: Connect Pi coding agent (minimal CLI harness, skip parent AGENTS.md with -nc)
pi -nc --provider scoria --model Qwen4-35B-A3B-Uncensored-AD-IQ4_XS
```

Recommended Qwen4 sampling: `--temp 0.6 --top-k 20 --top-p 0.95 --repeat-penalty 1.04 --presence-penalty 0.4` (keep `repeat_penalty <= 1.05`).

Environment overrides:

- `SCORIA_MODEL_DIR=D:\my_models\qwen4` — custom model folder (default checks `.\models`, then `C:\models\qwen4-35b-a3b`)
- `SCORIA_CACHE_DIR=E:\scoria_cache` — place odd `.scpack` stripes on a second NVMe drive
- `HOST=127.0.0.1` (or your Tailscale IP) — override the server bind address (default `0.0.0.0`)
- `SCORIA_USE_REAP160=1` — use the reap160_* pruned pack if present
- `SCORIA_USE_KBVQ=1` / `SCORIA_USE_Q2K=1` — select KBVQ-MoE or HOBBIT Q2_K shadow pack instead of default Q3_S
- Extra flags pass through, e.g. `start_scoria_chat.bat --ssm-q5k-fallback --hobbit-thresh 0.15` for higher mathematical precision

---

## Tests

Unit, Vulkan kernel, quantization, cache, and CPU-vs-GPU parity suites (no weights required):

```bat
.\build\test_quant_cpu.exe
.\build\test_cache_s3fifo.exe
.\build\test_requant.exe
.\build\test_hobbit_q2.exe
.\build\test_reap_calib.exe
.\build\test_mtp_verify.exe
.\build\test_http_server.exe
.\build\test_vk_kernels.exe
.\build\test_vk_vs_cpu.exe --self-test --validate
```

With model shards on disk:

```bat
.\build\test_gguf_audit.exe .\models\shard1.gguf .\models\shard2.gguf --header-only
.\build\test_tokenizer.exe .\models\shard1.gguf --encode "Hello, Scoria!"
```

---

## License

[MIT License](LICENSE) — Copyright (c) 2026 Vael (`vael01id`).
