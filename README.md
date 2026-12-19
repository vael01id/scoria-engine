# Scoria Engine

**Bare-metal C11 + Vulkan Compute + Windows 11 `IoRing` inference engine built to run 35B Mixture-of-Experts models (`Qwen4-35B-A3B`, ~35 GB GGUF) at interactive speed inside <= 8.5 GB total RAM on AMD integrated GPUs.**

Designed and benchmarked on an **AMD Radeon 680M** (`12 CU RDNA2`, `13.7 GB` usable DDR5-4800 UMA, `58.9 GB/s` bus) without OS `mmap` page-thrashing. Compatible with other Vulkan 1.3+ AMD RDNA2/RDNA3 iGPUs (including Radeon 660M/780M).

> **Note on Model Weights:** This repository contains **engine source code only**. No `.gguf` weights, `.scpack` files, or `.reap` calibration blobs are bundled. You must download compatible 2-shard `Qwen4-35B-A3B` GGUF weights separately from HuggingFace.

![Scoria Engine Benchmark](docs/benchmark.png)

---

## Verified Benchmarks (AMD Radeon 680M, 13.7 GB RAM)

Tested with `AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF` (`AD-IQ4_XS`, 2 shards, `35.43 GB` on disk) on Dual NVMe (`C:` + `D:` even/odd striping), Windows 11:

### Throughput & Memory Efficiency

| Engine Profile | Decode Speed | Prefill Speed | NVMe Cold Miss | Peak Total RAM | Vulkan Validation |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Scoria Base** (`256-expert Q8_0`, lossless) | `10.97 tok/s` | `45.35 tok/s` | `15.3%` (`72.43 MB/tok`) | `8.55 GB` | `vk_val=0/0` |
| **Phase 5 Fast · 640-Chat** (`REAP-160 + HOBBIT Q2_K + ACE 0.55`) | `25.18 tok/s` (`2.30×`) | `74.53 tok/s` (`1.64×`) | `5.0%` (`17.45 MB/tok`) | `8.46 GB` | `vk_val=0/0` |
| **Phase 5 Fast · 2048-Eval** (`REAP-160 + HOBBIT Q2_K + ACE 0.55`) | `26.29 tok/s` (`2.40×`) | `81.02 tok/s` (`1.79×`) | **`4.7%`** (**`17.06 MB/tok`**, `4.25×` less SSD I/O) | **`8.46 GB`** | `vk_val=0/0` |
| **Phase 6 Locked · 2048-Eval** (`REAP-160 + KBVQ-MoE 2.5-bpw + ACE 0.35`, `N=100`) | **`26.6 tok/s`** (**`2.43×`**) | **`125.05`** (`PF512`) / **`118.69`** (`PF2433+`) `tok/s` warm | `23.1 MB/tok` | `8.87 GB` | `vk_val=0/0` |

### Reasoning Accuracy & Honest Lossy Trade-off Disclosure

Comparing HuggingFace's published `AD-IQ4_XS` (`v1.8`, `llama.cpp` on 2× A100, `max=2048`, `temp=0.7`, `n=300`) against our local `Phase 5` (`n=30*`) and stratified `Phase 6 Locked` (`N=100`: `34` MMLU-Pro across 14 categories, `33` MATH-500 L1–L5, `33` BBH) runs:

| Configuration | MMLU-Pro | MATH-500 | BBH | Overall |
| :--- | :---: | :---: | :---: | :---: |
| **HF Published `AD-IQ4_XS` (`v1.8`, `n=300`)** | `73.6%` (`103/140`) | `94.0%` (`94/100`) | `98.3%` (`59/60`) | `85.3%` (`256/300`) |
| **Phase 5 Fast · `2048-Eval` (`n=30*`)** | `80.0%` (`8/10`) | `90.0%` (`9/10`) | `100.0%` (`10/10`) | `90.0%` (`27/30*`) |
| **Phase 5 Fast · `640-Chat` (`n=30`)** | `50.0%` (`5/10`) | `90.0%` (`9/10`) | `80.0%` (`8/10`) | `73.3%` (`22/30`) |
| **Phase 6 Locked · `2048-Eval` (`N=100`)** | `67.7%` | **`93.9%`** | **`100.0%`** | **`87.0%`** (`95% CI [79.0%, 92.2%]`) |

*\*Methodology & caveats:*
- **`Phase 6 Locked` (`N=100`):** Stratified panel (`34` MMLU-Pro, `33` MATH-500 L1–L5, `33` BBH); `4` truncated at `-n 2560` (`3` misses, `1` passed). Overall 95% Wilson CI `[79.0%, 92.2%]`.
- **`640-Chat` drop (`73.3%`):** Caused primarily by `--think-budget 640`, which forced early `</think>` closure on all `10/10` MMLU-Pro prompts. Raising generation room to `--think-budget 1536 -n 2048` recovered MMLU-Pro to `80.0%` and BBH to `100%`.
- **`2048-Eval` (`n=30*`):** Re-ran all `10` MMLU-Pro items plus the `3` non-MMLU misses at `max=2048` (`10/13 = 76.9%`), combined with `17/17` MATH-500/BBH items that already passed under the stricter `640` budget.
- **Paired Base vs. Fast Audit (`6` matched prompts):** Running Scoria Base (`256-expert Q8_0`) on `3` suite controls plus all `3` `2048-Eval` failures yielded `5/6` (Base) vs. `3/6` (Fast): all `3` controls matched, `1` MMLU-Pro error (`#2`) failed identically on Base, and **`2/30` multi-step quantitative items** drifted under `REAP-160 + HOBBIT Q2_K + ACE 0.55`. Default launchers now ship the **Phase 7/8 Near-Lossless (`Base 256 + Q3_S 3.50-bpw`)** stack for higher fidelity while keeping `--fast` opt-in.

---

## Recent Engine Updates (Phase 6 → Phase 8)

- **Phase 6 (Silicon Saturation):** BypassIO, 2 MB pages fallback, GPU-driven indirect MoE dispatch, Phase-A secondary CB reuse, 16B-aligned SoA `Q8_0` KV, zero-barrier Wave32 QSA, `KBVQ-MoE 2.50-bpw` shadow misses, Token Recycling L3 table, and `M=128` weight-stationary tiled prefill.
- **Phase 7 (Near-Lossless Tier 3):** Default launchers switched to `Base 256 + Q3_S 3.50-bpw` shadow (+Pool B), `EVICT` cost-aware multi-step draft truncation, cache-only self-assisted drafting (`SpecMoE`), async residual-lookahead `L+1` router prefetch, LDS-tiled X reuse in `moe_gemm_prefill`, double-buffered zero-stall Wave T2 overlap, and opt-in session-aware domain affinity EWMA.
- **Phase 8 (`p8-1` → `p8-8` + Eval):** Fused GPU top-K / online softmax Z / penalty bitset, `idx_raw` ring buffer & borrowable chunked KV cache, stochastic self-draft top-K & tier-aware `EVICT`, async `T1B→T2` demotion with 2-hit hysteresis & Markov hit-rate gate, merged DeltaNet/QSA dispatches + `IQ4_XS` 16B SoA repack, `P=1024` / `max_conc=64` prefill with `SC_PF_SUB=512` tiles, dense QSA, disk prefix cache, opt-in `start_scoria_chat.bat --fast` preset, and teacher-forced `--eval-ppl` + exact FP32 KL-divergence.
- **TUI & Server:** Box-drawing markdown tables, inline bold/italic rendering, scroll-proof collapsible `<think>` UI, and `start_scoria_server.bat` binding to `--host 0.0.0.0` with auto-detected Tailscale base URL display.

---

## Core Architecture

- **Zero `mmap` GGUF Indexer (`src/gguf_index.c`):** Streams only active weights and PLE Shard 2 rows (`<= 48 MiB` staging buffers), respecting a strict `< 10.0 GB` RAM ceiling.
- **Vulkan RDNA2/RDNA3 Compute Pipeline (`src/vk_core.c`, `src/vk_engine.c`, `shaders/*.glsl`):** Native SPIR-V shaders compiled at build time via `glslc` with dynamic Vulkan 1.3 `subgroupSizeControl` (`Wave32`/`Wave64`), supporting `IQ4_XS`, `Q4_K`, `Q5_K`, `Q8_0`, Hybrid `DeltaNet` + `QSA`, `HC=4`, and fused `Q4_K`/`Q5_K` LM-Head top-3 argmax.
- **3-Tier S3-FIFO Cache (`src/cache_s3fifo.c`):** Splits available memory across GPU VRAM (`T1A`), pinned host RAM (`T1B`/`T2`), and NVMe backing storage while overlapping GPU compute (`Wave A`) with async NVMe I/O (`Wave B`).
- **Windows 11 Native `IoRing` + Expert Striping (`src/io_win32_ioring.c`, `tools/scoria_pack.c`):** Converts scattered GGUF expert reads into single 4 KB-aligned contiguous `1-SQE` reads striped even/odd across two NVMe drives (or into matching pack files on one drive).
- **Compression & Adaptive Skipping (Opt-in):**
  - `REAP` offline expert pruning (`tools/scoria_reap_prune.c`, `src/reap_calib.c`) — e.g. `256 → 160` experts (`19.48 GB → 12.50 GB` Q8 stripes).
  - `HOBBIT` 2-bit `Q2_K` shadow miss offload (`tools/scoria_pack_hobbit.c`) with optional `--hobbit-thresh <f>` to keep high-weight router misses in full precision.
  - `ACE` token-adaptive expert skipping (`--ace-thresh`, `--ace-min-k`, `--ace-proxy`) and `--backbone-hybrid-q4` (plus `--ssm-q5k-fallback` to preserve `DeltaNet` recurrent tensors in `Q5_K`).
- **Lossless Speculative Decoding (`src/mtp_spec.c`):** Built-in Qwen4 `MTP` depth-1 drafting, multi-branch CPU suffix tree (`--suffix-tree`), `--asd-regret`, and lossless cross-layer Markov prefetching (`--prefetch-markov`).
- **TUI & OpenAI API Server (`src/main.c`, `src/http_server.c`):**
  - Interactive TrueColor Markdown terminal chat with collapsible `<think>` display (`T` / `Tab` / `Alt+T` / `Ctrl+T` / `/v`, or click `[ ▸ Show thinking ]`), `/think` toggle, and `--think-budget`.
  - OpenAI-compatible HTTP/SSE server (`--serve 8080`, `/v1/chat/completions`, LRU prefix snapshot cache).

---

## Hardware Compatibility Notes

- **Radeon 680M vs. Radeon 660M / RDNA2+:** Device selection checks AMD `vendorID 0x1002` dynamically with no hardcoded CU lock. On `660M` (`6 CU` vs `680M` `12 CU`), compute-heavy prefill is slower, while decode speed depends heavily on RAM bandwidth (e.g. `LPDDR5X-6400` helps compensate for fewer CUs during bandwidth-bound decode).
- **1× NVMe vs. 2× NVMe (`C:` + `D:`):** Dual-NVMe parallel `even/odd` striping delivers `2.51–2.56 GB/s` vs `0.91–1.28 GB/s` on a single NVMe (`QD=1`). On the warm `Fast` preset (`4.7%` miss, `17.1 MB/tok`), 1× NVMe remains fast (`~10–20%` lower); cold prompts and `Base 256-Q8` (`15.3%` miss, `72.4 MB/tok`) benefit noticeably from dual NVMe drives.
- **16 GB vs. 32 GB RAM:** Default launchers cap expert cache at `7600 MiB` (`<= 8.5 GB` total RAM). On `32 GB` dual-channel systems, you can raise `MAX_CACHE_MIB` (e.g. `18000`–`22000`) to hold all `REAP-160` (`12.5 GB`) or nearly all `256` experts (`19.5 GB`) in RAM, eliminating SSD paging after warm-up.

---

## Prerequisites & Build (Windows)

- **OS:** Windows 11 (recommended for native `IoRing`; Windows 10 falls back to `OVERLAPPED + IOCP`)
- **Compiler:** Visual Studio / MSVC (`C11`, `/arch:AVX2`), CMake `>= 3.20`, Ninja (or Visual Studio generator)
- **GPU SDK:** [Vulkan SDK `>= 1.4`](https://vulkan.lunarg.com/) (`VULKAN_SDK` env var set, provides `vulkan-1.lib` and `glslc.exe`)
- **Driver:** Updated AMD Adrenalin driver supporting Vulkan 1.3 `subgroupSizeControl`

Open **x64 Native Tools Command Prompt for VS** and run:

```bat
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
```

*(If not using Ninja, omit `-G Ninja` to use your default Visual Studio generator.)*

This builds `build\scoria.exe`, packing/pruning tools (`scoria_pack.exe`, `scoria_pack_hobbit.exe`, `scoria_pack_kbvq.exe`, `scoria_pack_q3s.exe`, `scoria_reap_prune.exe`), compiled shaders in `build\spv\`, and unit/parity test binaries.

---

## Model Setup & Running

### 1. Download Weights (2-Shard Qwen4-35B-A3B GGUF)
Place both GGUF shards (`*-00001-of-00002.gguf` and `*-00002-of-00002.gguf`) in `.\models\` (or set `SCORIA_MODEL_DIR`):
- Official base: [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (2-shard GGUF conversion)
- Benchmarked uncensored build: [`AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF`](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF) (`AD-IQ4_XS` 2-shard)

### 2. Optional: Build Contiguous `.scpack` / `REAP-160` / `HOBBIT Q2_K` Packs
Both `start_scoria_chat.bat` and `start_scoria_server.bat` run directly on raw GGUF shards, or automatically pick up packed files if present.

**Lossless Contiguous Packing (`scoria_pack`, recommended):**
*(Put `--odd` on a second NVMe drive if available, or both in `.\models\` for 1-SSD)*
```bat
.\build\scoria_pack.exe -m .\models\shard1.gguf .\models\shard2.gguf ^
  --even .\models\experts_even.scpack ^
  --odd  .\models\experts_odd.scpack
```

**Optional Fast Stack (`REAP-160` + `HOBBIT Q2_K`):**
```bat
:: 1. Collect activation calibration stats (~25K-40K multi-domain tokens)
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

### 3. Launch Interactive Chat or OpenAI API Server

```bat
:: Interactive TrueColor terminal chat (default lossless; add --fast for opt-in speed preset)
start_scoria_chat.bat
start_scoria_chat.bat --fast

:: OpenAI-compatible HTTP server on http://127.0.0.1:8080/v1 (binds 0.0.0.0, prints Tailscale URL if active)
start_scoria_server.bat
```

Useful environment overrides before launching:
- `set SCORIA_MODEL_DIR=D:\my_models\qwen4` — custom model folder (default checks `.\models` then `C:\models\qwen4-35b-a3b`)
- `set SCORIA_CACHE_DIR=E:\scoria_cache` — place `odd` `.scpack` stripes on a second NVMe drive
- `set HOST=127.0.0.1` (or your Tailscale IP) — override `start_scoria_server.bat` bind address (default `0.0.0.0`)
- `set SCORIA_USE_REAP160=1` — use `reap160_*` pruned pack if present
- `set SCORIA_USE_KBVQ=1` / `set SCORIA_USE_Q2K=1` — select `KBVQ-MoE` or `HOBBIT Q2_K` shadow pack instead of default `Q3_S`
- Pass extra flags directly, e.g. `start_scoria_chat.bat --ssm-q5k-fallback --hobbit-thresh 0.15` for higher mathematical precision

---

## Verification & Tests

Run standalone unit, Vulkan kernel, quantization, cache, and CPU-vs-GPU parity suites (no model weights required):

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

With downloaded model shards on disk, you can also run GGUF and tokenizer audits:

```bat
.\build\test_gguf_audit.exe .\models\shard1.gguf .\models\shard2.gguf --header-only
.\build\test_tokenizer.exe .\models\shard1.gguf --encode "Hello, Scoria!"
```

---

## License

[MIT License](LICENSE) — Copyright (c) 2026 Vael (`vael01id`).
