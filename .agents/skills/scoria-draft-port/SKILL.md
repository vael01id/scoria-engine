---
name: scoria-draft-port
description: Port, quantize, validate, and A/B-benchmark speculative draft models (e.g., DFlash2 .scdf2, DSpine2 .scds2) for Scoria Full-256 Qwen4-35B-A3B without mmap and within the 10.0 GB ceiling. Use when inspecting HF draft checkpoints, writing packers/shaders, or running draft parity tests.
---

# Scoria Draft Model Port

## 1. Pre-Download HF Probe (Zero-Waste)
- Use HTTP `Range` requests (or metadata-only fetch) on `config.json` and the `safetensors` header first.
- Verify before downloading full weights:
  - Tensor names, dtypes, shapes, total BF16/FP16 size.
  - Hyperparameters: layers, hidden/intermediate size, Q/KV heads, `head_dim`, `rms_norm_eps`, `rope_theta`, sliding window, `block_size`, target layer tap IDs, `tie_word_embeddings` / borrowed `token_embd` & `output.weight`.
  - Exact mask/pad token ID and special biases (e.g. sink logits, `q_scale`, ALiBi, conv kernel/group size).

## 2. Reference Spec Read-Only Gate
- Before writing any shader or loader, read the official reference forward & kernel files end-to-end (e.g. for DSpine2: `qwen4_dspine2.py`, `kernels.py`, `tail_and_commit.py`).
- Pin exact commit/revision in the packer docstring (matching `tools/scoria_pack_dflash2.py`).
- Confirm chat template alignment (`<|im_start|>assistant\n<think>` vs `</think>`) against target GGUF `tokenizer.chat_template`.

## 3. Binary Pack & Quantization Split (Zero `mmap`)
Follow `tools/scoria_pack_dflash2.py` conventions:
- 64-byte aligned, little-endian layout:
  1. Fixed header (`magic`, `version`, geometry, offsets, `payload_fnv64`).
  2. Tensor directory (`name`, `dtype`, `shape`, `offset`, `nbytes`).
  3. Contiguous `DEVICE_LOCAL` weight slab.
  4. Optional contiguous Host RAM slab (e.g. selector codebooks).
- FNV-1a 64-bit checksum over `[gpu_data_offset, total_file_bytes)`.
- Quantization split:
  - Large 2D matmuls (`>= 256x256`): **Q4_K SoA** matching `gemm_q4_k_lds` (promote sensitive fusion/first layer to `Q8_0` if needed to lift cosine).
  - Norms, scalars, `base_kernel`, biases: **F32** (lossless from BF16).
  - Small projections/codebooks/centroids: **F16** or **Q8_0** based on memory budget.
- Load via `CreateFileA`/`ReadFile` (zero `mmap`). Account for `weight_slab` bytes **before** MoE Tier-1 cache sizing so total engine stays **`<= 10.0 GB` decimal**.
- Reuse target QSA KV pool / recurrent `dn_state` read-only when architecture supports zero-draft-KV; preserve `DeltaNet mode=3` reject-replay cleanly.

## 4. Golden Reference Parity Test
- Export a deterministic PyTorch golden fixture (e.g. prompt prefix + 1 draft block) containing intermediate stage tensors and final proposals (flat FP32/I32 `.bin`, matching `tests/test_dflash2_gpu.c`).
- Add a standalone test (`build\test_<draft>_gpu.exe`) comparing every stage + final logits/proposals with Vulkan validation enabled:
  - `Q8_0` vs CPU reference (`Q8_1+F16KV`): `cos_hid > 0.9995`.
  - `Q4_K` hybrid vs BF16 golden: `cos_ctx > 0.9999`, `cos_hid >= 0.995` (check logits & top-K hits).
  - `vk_val`: **`0` errors, `0` warnings**.
- Verify **100% exact greedy token parity** against `--no-df2` (`KL=0.0`, lossless).

## 5. VocabTrim Recall Guard
- Existing draft trim tables live at `C:\models\qwen4-35b-a3b\df2_vtrim_32k.bin` and `df2_vtrim_48k.bin`.
- When trimming draft vocab, verify recall on target top-1 tokens across English, Code, Math, and Indonesian (`id`).
- Never apply draft `VocabTrim` to target `output.weight` verification; never apply opt-in target `lm_head` LoRA (`--lm-lora`) to draft `VocabTrim`.

## 6. Interleaved A/B Promotion Gate
- Keep the previous drafter (`dflash2_vk.c` / `--dflash2`) intact behind separate flags until A/B finishes.
- Safe mode mandatory: `--prefix-cache-slots 1 --max-cache-mib 6800`, `Balanced` power plan, `cooldown=2s`.
- Interleave A/B runs across: Code (`t=0`, `t=0.6`), Math (`t=0`, `t=0.6`), ID (`t=0.6`), Tool-call JSON (`-n 256`).
- Report: `draft_ms`, `AL` (acceptance length), `verify_ms`, `tok/s`, peak memory (`<= 10.0 GB`), `vk_val=0/0`.
- Flip default **only** if candidate beats baseline across domains losslessly.
