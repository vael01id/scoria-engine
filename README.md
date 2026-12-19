# Scoria Engine

Scoria is a native C11 + Vulkan Compute inference engine for Windows 11 built from scratch to run 35B Mixture-of-Experts models (`Qwen4-35B-A3B`, ~35 GB GGUF) at interactive speed inside <= 8.5 GB resident memory on AMD integrated GPUs. The core mechanism: an IoRing-backed, zero-`mmap` weight-streaming path that pulls only the active experts and PLE rows per token directly off NVMe via Windows 11 `IoRing`, with no OS page-thrashing involved.

| Spec | Value |
| :--- | :--- |
| GPU (benchmark host) | AMD Radeon 680M — 12 CU RDNA2 |
| RAM (usable UMA) | 13.7 GB DDR5-4800 |
| Bus bandwidth | 58.9 GB/s |
| Model | Qwen4-35B-A3B, AD-IQ4_XS, 2 shards, 35.43 GB on disk |
| Storage | Dual NVMe (`C:` + `D:` even/odd striping) |
| Compatibility | Other Vulkan 1.3+ AMD RDNA2/RDNA3 iGPUs (Radeon 660M/780M) |

> **Note on model weights:** this repository contains engine source code only. No `.gguf` weights, `.scpack` files, or `.reap` calibration blobs are bundled; download compatible 2-shard `Qwen4-35B-A3B` GGUF weights separately from HuggingFace.

![Scoria Engine benchmark](docs/benchmark_p8.png)

---

## Benchmarks

Tested with `AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF` (`AD-IQ4_XS`, 2 shards, 35.43 GB on disk) on dual NVMe (`C:` + `D:` even/odd striping), Windows 11.

### Throughput & latency

| Profile | Decode | Prefill | Multi-turn TTFT (2,587 tok) | Peak resident RAM | Validation |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Unoptimized base (256-expert Q8_0, Q8 KV) | 10.97 tok/s | 45.35 tok/s | — | 8.55 GB | vk_val=0/0 |
| Fast preset · 2048-eval (REAP-160 + HOBBIT Q2_K + ACE 0.55) | 26.29 tok/s (2.40×) | 81.02 tok/s (1.79×) | — | 8.46 GB | vk_val=0/0 |
| Scoria REAP-160 (pruned + KBVQ 2.5-bpw + ACE 0.35) | 26.65 tok/s (2.43×) | 124.4 (512) / 114.0 (2.4k) tok/s | — | 8.87 GB | vk_val=0/0 |
| Scoria full 256-expert (lossless + Q3_S pool B, default) | 19.46 tok/s (1.77×) | 131.2 (512) / 142.8 (2.4k) tok/s | 292 ms (62× vs 18.14 s cold) | 8.87 GB | vk_val=0/0 |

### Core reasoning accuracy (N=100 apples-to-apples)

| Configuration | MMLU-Pro (n=34) | MATH-500 (n=33) | BBH (n=33) | Overall (N=100) |
| :--- | :---: | :---: | :---: | :---: |
| HF reference AD-IQ4_XS (n=300) | 73.6% (103/140) | 94.0% (94/100) | 98.3% (59/60) | 85.3% (256/300) |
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

Why full 256-expert is the default: REAP-160 (+ ACE 0.35 + KBVQ 2.5-bpw) produces ~15–25× higher KL distortion than typical 4-bit quantization and drops -17.6% on MMLU-Pro and -14.0% on literary prose. Default launchers ship full 256-expert + Q3_S pool B (0 pruning): 94.2% combined accuracy at 19.46 tok/s decode and 142.8 tok/s prefill, with `--fast` kept opt-in.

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
- **Lossless speculative decoding** (`src/mtp_spec.c`) — built-in Qwen4 MTP depth-1 drafting, multi-branch CPU suffix tree (`--suffix-tree`), `--asd-regret`, lossless cross-layer Markov prefetching (`--prefetch-markov`), SpecMoE self-assisted drafting, EVICT cost-aware draft truncation, async residual-lookahead L+1 router prefetch.
- **Prefill & KV optimizations** — M=128 weight-stationary tiled prefill; P=1024 / max_conc=64 with SC_PF_SUB=512 tiles; 16B-aligned SoA Q8_0 and IQ4_XS repack; LDS-tiled X reuse in `moe_gemm_prefill`; merged DeltaNet/QSA dispatches; zero-barrier Wave32 QSA; double-buffered wave T2 overlap; dense QSA.
- **TUI** (`src/main.c`) — TrueColor markdown chat with box-drawing tables, inline bold/italic rendering, collapsible `<think>` display (T / Tab / Alt+T / Ctrl+T / `/v` or click `[ ▸ Show thinking ]`), `/think` toggle, `--think-budget`, disk prefix cache.
- **OpenAI-compatible server** (`src/http_server.c`) — HTTP/SSE on `--serve 8080`, `/v1/chat/completions`, LRU prefix snapshot cache.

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

:: OpenAI-compatible HTTP server on http://127.0.0.1:8080/v1 (binds 0.0.0.0, prints Tailscale URL if active)
start_scoria_server.bat
```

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
