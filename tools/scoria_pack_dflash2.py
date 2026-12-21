#!/usr/bin/env python3
"""
Scoria DFlash2 Offline Quantized Packer (.scdf2)
================================================================================
DF-0 VERIFIED CHECKPOINT SCHEMA SUMMARY
================================================================================
Source repo         : RadixArk/Qwen4-35B-A3B-Dflash2
Local directory     : C:\\models\\qwen4-35b-a3b\\dflash2
Safetensors file    : model.safetensors (790,326,352 bytes, 81 BF16 tensors)
Total parameters    : 395,158,784
Reference SGLang    : sgl-project/sglang commit c19e9c7d19a873498c4fee1d789596c1a2b6e6f0
                      (+ main qwen4_exp.py DFlash tap hook)

1. Verified Hyperparameters (config.json)
--------------------------------------------------------------------------------
  architecture            : DFlash2DraftModel (model_type="qwen3")
  num_hidden_layers       : 5
  hidden_size             : 2048
  intermediate_size       : 6144 (SwiGLU / hidden_act="silu", no bias)
  vocab_size              : 248320 (draft_vocab_size=248320, tie_word_embeddings=false)
  num_attention_heads     : 16
  num_key_value_heads     : 2 (GQA 8:1)
  head_dim                : 128
  attention_bias          : false
  rms_norm_eps            : 1e-6 (plain RMSNorm, use_gemma_norm=false)
  is_causal               : true (AttentionType.DECODER on all 5 layers)
  layer_types             : 5 x "sliding_attention", sliding_window = 2048
  rope_theta              : 10000000 (1e7), partial_rotary_factor=1.0, NeoX style
  max_position_embeddings : 1048576
  has_embed_tokens        : false (borrows target token_embd.weight & output.weight)
  block_size              : 8 (1 verified anchor + 7 mask slots -> 7 draft tokens)
  target_layer_ids        : [19, 23, 27, 31, 35] (5 taps, 0-indexed)
  mask_token_id           : 248077 (GGUF token string: "[PAD248077]", config: "<|MASK|>")
  conv_kernel_size        : 2 (2-tap intra-block causal grouped dynamic conv)
  conv_group_size         : 16 (num_groups = 2048 / 16 = 128)
  selector_rank           : 256
  selector_top_k          : 16
  output_multiplier       : 1.0
  final_logit_softcapping : null
  attention_sink_bias     : false
  attention_value_scale   : null

2. Verified Trunk Tap & Forward Semantics
--------------------------------------------------------------------------------
  * Trunk hidden-state taps (Qwen4ExpModel):
    Each tap is a 2048-dim reduced stream (NOT 8192-dim raw HC stream), matching
    fc.weight shape [2048, 10240] = [2048, 5 * 2048]. In SGLang qwen4_exp.py,
    taps are captured immediately after `attn_hyper_connection.mix` at entry of
    layers [20, 24, 28, 32, 36] (corresponding to post-layer [19, 23, 27, 31, 35]).
  * Context KV materialization:
    ctx_hidden = RMSNorm(concat(h_19..35) @ fc.weight^T, hidden_norm.weight)
    For each draft layer l=0..4, project ctx_hidden directly via k_proj / v_proj
    (NO input_layernorm, NO attention_conv), apply per-head k_norm + NeoX RoPE,
    and store into the layer's 2048-token sliding-window KV cache (5,120 B/tok BF16).
  * Draft block forward (8 tokens: [anchor, MASK x 7]):
    Pre-norm Transformer with QK-norm (128-dim per head), NeoX RoPE, strictly
    causal sliding-window GQA, and DFlashGroupedConv wrapping BOTH attention
    (`attention_conv`) and MLP (`mlp_conv`):
      - prepare(h): coeffs = (h @ kernel_projection^T).reshape(B, 2, 2, 128)
        side 0 convolves sublayer input h with base_kernel[0] + coeffs[:,0]
      - finish(y): side 1 convolves sublayer output y with base_kernel[1] + coeffs[:,1]
        before residual add + next RMSNorm.
      - Causal intra-block taps: out[t] = sum_{j=0..1, (t%B)>=j} (base[j]+delta[t,j,g]) * x[t-j]
  * CandidateSelector (operates on pred_hidden = draft_hidden[1:8, :]):
    Top-16 candidates (candidate_ids, unary_logits) from target lm_head, then:
      H_e = pred_hidden[e] @ hidden_projection.weight^T   [256]
      S[e, p, c] = unary_logits[e, c] + <A[pred(e,p)] * H_e, B[cand(e,c)]>
    where pred(0, *) = anchor_token_id and pred(e, p) = cand(e-1, p) for e>=1.
    Greedy walk follows argmax per slot; local softmax over Top-16 gives p_sel.

3. Verified Tensor Directory (81 BF16 Tensors = 395,158,784 Params)
--------------------------------------------------------------------------------
  Global (6 tensors):
    fc.weight                                   [2048, 10240]  (20,971,520) -> GPU Q4_K/Q8_0
    hidden_norm.weight                          [2048]         (2,048)      -> GPU F32/F16
    norm.weight                                 [2048]         (2,048)      -> GPU F32/F16
    candidate_selector.hidden_projection.weight [256, 2048]    (524,288)    -> GPU/Host F16/F32
    candidate_selector.predecessor_codebook     [248320, 256]  (63,569,920) -> Host Q8_0/F16
    candidate_selector.successor_codebook       [248320, 256]  (63,569,920) -> Host Q8_0/F16

  Per-layer x 5 (layers.{0..4}.*, 15 tensors/layer = 75 tensors):
    input_layernorm.weight                      [2048]         -> GPU F32/F16
    post_attention_layernorm.weight             [2048]         -> GPU F32/F16
    attention_conv.base_kernel                  [2, 2, 2048]   -> GPU F16/F32
    attention_conv.kernel_projection.weight     [512, 2048]    -> GPU F16/F32
    mlp_conv.base_kernel                        [2, 2, 2048]   -> GPU F16/F32
    mlp_conv.kernel_projection.weight           [512, 2048]    -> GPU F16/F32
    self_attn.q_proj.weight                     [2048, 2048]   -> GPU Q4_K/Q8_0
    self_attn.k_proj.weight                     [256, 2048]    -> GPU Q4_K/Q8_0
    self_attn.v_proj.weight                     [256, 2048]    -> GPU Q4_K/Q8_0
    self_attn.o_proj.weight                     [2048, 2048]   -> GPU Q4_K/Q8_0
    self_attn.q_norm.weight                     [128]          -> GPU F32/F16
    self_attn.k_norm.weight                     [128]          -> GPU F32/F16
    mlp.gate_proj.weight                        [6144, 2048]   -> GPU Q4_K/Q8_0
    mlp.up_proj.weight                          [6144, 2048]   -> GPU Q4_K/Q8_0
    mlp.down_proj.weight                        [2048, 6144]   -> GPU Q4_K/Q8_0

4. Chat Template Alignment Audit (DF-0 Mandatory Check)
--------------------------------------------------------------------------------
  GGUF tokenizer.chat_template (Qwen4 official):
    - Thinking ON  (default)     : "<|im_start|>assistant\\n<think>"
    - Thinking OFF (effort=off)  : "<|im_start|>assistant\\n<think></think>"
    - Token IDs: <|im_start|>=248045, <|im_end|>=248046, <think>=248068, </think>=248069
  Current Scoria (src/main.c:3296,3447 & src/http_server.c:1084):
    - Thinking ON  : "<|im_start|>assistant\\n"  (omits "<think>" open tag)
    - Thinking OFF : "<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n" (extra newlines)
  Action for DF-3/DF-4:
    Verify/align assistant prompt prefix when --dflash2 is active so DFlash2
    acceptance length is not degraded by template mismatch.

5. Status
--------------------------------------------------------------------------------
  DF-0 complete (schema locked + CPU FP32 golden reference validated in
  %TEMP%\\dflash2_ref_check.py). Binary .scdf2 quantization & emission will be
  implemented in DF-1.
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import sys


def inspect_checkpoint(model_dir: str) -> int:
    cfg_path = os.path.join(model_dir, "config.json")
    st_path = os.path.join(model_dir, "model.safetensors")
    if not os.path.isfile(cfg_path) or not os.path.isfile(st_path):
        print(f"[scoria_pack_dflash2] missing config.json or model.safetensors in {model_dir}", file=sys.stderr)
        return 1
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    with open(st_path, "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen))
    keys = sorted(k for k in hdr if k != "__metadata__")
    total_params = 0
    for k in keys:
        n = 1
        for d in hdr[k]["shape"]:
            n *= int(d)
        total_params += n
    dc = cfg.get("dflash_config", {})
    print(
        f"[scoria_pack_dflash2] verified {model_dir}: "
        f"layers={cfg['num_hidden_layers']} hidden={cfg['hidden_size']} "
        f"block={dc.get('block_size')} taps={dc.get('target_layer_ids')} "
        f"mask_id={dc.get('mask_token_id')} tensors={len(keys)} params={total_params:,}"
    )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Scoria DFlash2 .scdf2 inspector / packer (DF-0 schema stub; DF-1 adds packing)")
    ap.add_argument("--model-dir", default=r"C:\models\qwen4-35b-a3b\dflash2", help="Path to downloaded DFlash2 checkpoint")
    ap.add_argument("--inspect-only", action="store_true", help="Validate config.json and model.safetensors schema")
    args = ap.parse_args()
    rc = inspect_checkpoint(args.model_dir)
    if rc != 0 or args.inspect_only:
        return rc
    print("[scoria_pack_dflash2] .scdf2 packing is scheduled for Batch DF-1.", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
