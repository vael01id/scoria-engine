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

2. Verified Tensor Placement & Quantization Split (DF-1 .scdf2 v1)
--------------------------------------------------------------------------------
  GPU Q4_K (default: hybrid fc + layers.0 promoted to Q8_0, layers.1..4 Q4_K)
  or pure Q8_0 (reference) — 36 tensors (267,493,376 params):
    fc.weight                                   [2048, 10240]
    layers.{0..4}.self_attn.{q,k,v,o}_proj.weight
    layers.{0..4}.mlp.{gate,up,down}_proj.weight
  Note (DF-2): Promoting fc.weight + layers.0.* to Q8_0 adds +32.5 MiB
  (159.2 -> 191.7 MiB GPU slab, within 150-210 MiB target) and lifts Q4_K
  end-to-end cosine vs BF16 from 0.9316 to 0.9983.
  GPU F32 (lossless BF16->F32) — 32 tensors (107,648 params, ~420 KiB):
    hidden_norm.weight, norm.weight
    layers.{0..4}.{input_layernorm,post_attention_layernorm}.weight
    layers.{0..4}.self_attn.{q_norm,k_norm}.weight
    layers.{0..4}.{attention_conv,mlp_conv}.base_kernel
  GPU F16 (10-bit mantissa > BF16 7-bit) — 11 tensors (11,010,048 params, 21 MiB):
    layers.{0..4}.{attention_conv,mlp_conv}.kernel_projection.weight
    candidate_selector.hidden_projection.weight
  HOST RAM Q8_0 (default, 128.8 MiB) or F16 (242.5 MiB) — 2 tensors (127,139,840 params):
    candidate_selector.predecessor_codebook     [248320, 256]
    candidate_selector.successor_codebook       [248320, 256]

3. Binary Layout (.scdf2 v1, 64-byte aligned, little-endian)
--------------------------------------------------------------------------------
  [0, 256)                             sc_df2_header_t (magic=0x32464453, ver=1)
  [256, 256 + n_tensors * 128)         sc_df2_tensor_desc_t[n_tensors]
  [gpu_data_offset, +gpu_data_bytes)   Contiguous DEVICE_LOCAL slab
  [host_data_offset, +host_data_bytes) Contiguous Host RAM slab
  payload_fnv64 covers [gpu_data_offset, total_file_bytes) via FNV-1a 64-bit.

4. Chat Template Alignment Audit (DF-0)
--------------------------------------------------------------------------------
  GGUF tokenizer.chat_template (Qwen4 official):
    - Thinking ON  (default)     : "<|im_start|>assistant\\n<think>"
    - Thinking OFF (effort=off)  : "<|im_start|>assistant\\n<think></think>"
  Current Scoria (src/main.c & src/http_server.c):
    - Thinking ON  : "<|im_start|>assistant\\n"
    - Thinking OFF : "<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n"
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import sys
import time
import numpy as np

# Must match include/scoria_types.h & include/scoria_dflash2.h exactly
SC_TYPE_F32  = 0
SC_TYPE_F16  = 1
SC_TYPE_Q8_0 = 8
SC_TYPE_Q4_K = 12

SC_DF2_MAGIC   = 0x32464453  # "SDF2" LE
SC_DF2_VERSION = 1
SC_DF2_ALIGN   = 64
SC_DF2_MAX_TAPS = 16
SC_DF2_NAME_MAX = 64

SC_DF2_PLACE_GPU  = 0
SC_DF2_PLACE_HOST = 1

FNV64_INIT  = 14695981039346656037
FNV64_PRIME = 1099511628211
FNV64_MASK  = 0xFFFFFFFFFFFFFFFF

HEADER_FMT = "<22I2f2f16i7Q4Q"
DIR_FMT    = f"<{SC_DF2_NAME_MAX}s4I4I4Q"
assert struct.calcsize(HEADER_FMT) == 256, struct.calcsize(HEADER_FMT)
assert struct.calcsize(DIR_FMT) == 128, struct.calcsize(DIR_FMT)


def align_up(v: int, a: int = SC_DF2_ALIGN) -> int:
    return (v + (a - 1)) & ~(a - 1)


def fnv1a_64_update(h: int, data: bytes) -> int:
    # Fast chunked FNV-1a using NumPy isn't directly associative, so compute in
    # pure Python on memoryview chunks for exact bit-level match with C.
    prime = FNV64_PRIME
    mask = FNV64_MASK
    for b in data:
        h = ((h ^ b) * prime) & mask
    return h


def fnv1a_64_file_tail(path: str, start_off: int) -> int:
    """Compute FNV-1a 64-bit checksum over [start_off, EOF) in 4 MiB chunks."""
    h = FNV64_INIT
    prime = FNV64_PRIME
    mask = FNV64_MASK
    with open(path, "rb") as f:
        f.seek(start_off)
        while True:
            buf = f.read(4 * 1024 * 1024)
            if not buf:
                break
            for b in buf:
                h = ((h ^ b) * prime) & mask
    return h


def bf16_bytes_to_fp32(raw: bytes, shape: tuple[int, ...]) -> np.ndarray:
    u16 = np.frombuffer(raw, dtype=np.uint16)
    return (u16.astype(np.uint32) << 16).view(np.float32).reshape(shape)


def quantize_q8_0_rows(x: np.ndarray) -> bytes:
    """Quantize float32 [..., K] (K % 32 == 0) into exact sc_block_q8_0_t (34 B/32)."""
    flat = np.ascontiguousarray(x, dtype=np.float32).reshape(-1, 32)
    nb = flat.shape[0]
    amax = np.max(np.abs(flat), axis=1)
    d_f16 = (amax / np.float32(127.0)).astype(np.float16)
    d_f32 = d_f16.astype(np.float32)
    safe_d = np.where(d_f32 != 0.0, d_f32, np.float32(1.0))
    inv_d = np.where(d_f32 != 0.0, np.float32(1.0) / safe_d, np.float32(0.0))
    # Match C roundf() (ties away from zero) via sign * floor(|v| + 0.5)
    scaled = flat * inv_d[:, None]
    q = np.sign(scaled) * np.floor(np.abs(scaled) + np.float32(0.5))
    q_i8 = np.clip(q, -127.0, 127.0).astype(np.int8)

    out = np.empty((nb, 34), dtype=np.uint8)
    out[:, :2] = d_f16.view(np.uint8).reshape(nb, 2)
    out[:, 2:] = q_i8.view(np.uint8)
    return out.tobytes()


def _fit_subblocks_q4_k(xf_sb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Vectorized weighted-OLS 32-element sub-block fitter matching src/requant_backbone.c.
    xf_sb: [N_sb, 8, 32] float32. Returns (scales [N_sb, 8], mins [N_sb, 8]) >= 0.
    """
    x = xf_sb.reshape(-1, 32)
    n = x.shape[0]
    xmin = np.minimum(np.min(x, axis=1), np.float32(0.0))
    xmax = np.max(x, axis=1)
    span = xmax - xmin
    valid = span > np.float32(0.0)
    safe_span = np.where(valid, span, np.float32(1.0))
    inv_span = np.float32(1.0) / safe_span

    ax = np.abs(x)
    avx = np.mean(ax, axis=1) * np.float32(1.25)
    w = avx[:, None] + ax
    sum_w = np.sum(w, axis=1, dtype=np.float64)
    sum_x = np.sum(w.astype(np.float64) * x.astype(np.float64), axis=1)

    best_scale = np.where(valid, safe_span / np.float32(15.0), np.float32(0.0)).astype(np.float64)
    best_min = xmin.astype(np.float64)
    best_obj = np.full((n,), 1e300, dtype=np.float64)

    # Search grid matching requant_backbone.c (nmax=15, is=-1..2)
    eff_list = [15.0, 14.45, 15.25, 16.05]
    for idx_e, eff in enumerate(eff_list):
        isc = np.float32(eff) * inv_span
        q = np.clip(np.rint((x - xmin[:, None]) * isc[:, None]), 0.0, 15.0)
        wl = w.astype(np.float64) * q.astype(np.float64)
        sum_l = np.sum(wl, axis=1)
        sum_l2 = np.sum(wl * q.astype(np.float64), axis=1)
        sum_xl = np.sum(wl * x.astype(np.float64), axis=1)

        if idx_e == 0:
            best_obj = (
                best_scale * (best_scale * sum_l2 + 2.0 * (best_min * sum_l - sum_xl))
                + best_min * (best_min * sum_w - 2.0 * sum_x)
            )

        D = sum_w * sum_l2 - sum_l * sum_l
        ok = valid & (D > 1e-18)
        safe_D = np.where(ok, D, 1.0)
        sc = (sum_w * sum_xl - sum_x * sum_l) / safe_D
        mn = (sum_l2 * sum_x - sum_l * sum_xl) / safe_D

        clamp_mn = mn > 0.0
        mn = np.where(clamp_mn, 0.0, mn)
        safe_l2 = np.where(sum_l2 > 1e-18, sum_l2, 1.0)
        sc = np.where(clamp_mn, np.where(sum_l2 > 1e-18, sum_xl / safe_l2, 0.0), sc)
        sc = np.maximum(sc, 0.0)

        obj = sc * (sc * sum_l2 + 2.0 * (mn * sum_l - sum_xl)) + mn * (mn * sum_w - 2.0 * sum_x)
        better = ok & (obj < best_obj)
        best_obj = np.where(better, obj, best_obj)
        best_scale = np.where(better, sc, best_scale)
        best_min = np.where(better, mn, best_min)

    out_sc = np.where(valid & (best_scale > 0.0), best_scale, 0.0).astype(np.float32)
    out_mn = np.where(best_min < 0.0, -best_min, 0.0).astype(np.float32)
    return out_sc.reshape(-1, 8), out_mn.reshape(-1, 8)


def quantize_q4_k_rows(x: np.ndarray, chunk_superblocks: int = 32768) -> bytes:
    """Quantize float32 [..., K] (K % 256 == 0) into exact sc_block_q4_k_t (144 B/256)."""
    flat = np.ascontiguousarray(x, dtype=np.float32).reshape(-1, 8, 32)
    n_sb = flat.shape[0]
    out = np.empty((n_sb, 144), dtype=np.uint8)

    for s0 in range(0, n_sb, chunk_superblocks):
        s1 = min(s0 + chunk_superblocks, n_sb)
        xb = flat[s0:s1]
        m = s1 - s0

        scales, mins = _fit_subblocks_q4_k(xb)
        max_sc = np.max(scales, axis=1)
        max_mn = np.max(mins, axis=1)
        inv_sc = np.where(max_sc > 0.0, np.float32(63.0) / np.where(max_sc > 0.0, max_sc, np.float32(1.0)), np.float32(0.0))
        inv_mn = np.where(max_mn > 0.0, np.float32(63.0) / np.where(max_mn > 0.0, max_mn, np.float32(1.0)), np.float32(0.0))

        ls = np.clip(np.floor(scales * inv_sc[:, None] + np.float32(0.5)), 0, 63).astype(np.uint8)
        lm = np.clip(np.floor(mins * inv_mn[:, None] + np.float32(0.5)), 0, 63).astype(np.uint8)

        sc_bytes = np.zeros((m, 12), dtype=np.uint8)
        sc_bytes[:, 0:4] = ls[:, 0:4] | ((ls[:, 4:8] >> 4) << 6)
        sc_bytes[:, 4:8] = lm[:, 0:4] | ((lm[:, 4:8] >> 4) << 6)
        sc_bytes[:, 8:12] = (ls[:, 4:8] & 0x0F) | ((lm[:, 4:8] & 0x0F) << 4)

        d_f16 = (max_sc / np.float32(63.0)).astype(np.float16)
        dmin_f16 = (max_mn / np.float32(63.0)).astype(np.float16)
        d_f32 = d_f16.astype(np.float32)
        dmin_f32 = dmin_f16.astype(np.float32)

        d_eff = d_f32[:, None] * ls.astype(np.float32)
        dm_eff = dmin_f32[:, None] * lm.astype(np.float32)
        inv_deff = np.where(d_eff > 0.0, np.float32(1.0) / np.where(d_eff > 0.0, d_eff, np.float32(1.0)), np.float32(0.0))
        q = np.clip(np.floor((xb + dm_eff[:, :, None]) * inv_deff[:, :, None] + np.float32(0.5)), 0, 15).astype(np.uint8)

        # Pack nibble pairs matching quant_cpu.c:sc_dequant_row_q4_k:
        # jg=0..3: qs[jg*32 + l] = q[2*jg, l] | (q[2*jg+1, l] << 4)
        qs = np.empty((m, 4, 32), dtype=np.uint8)
        qs[:, :, :] = q[:, 0::2, :] | (q[:, 1::2, :] << 4)

        blk = out[s0:s1]
        blk[:, 0:2] = d_f16.view(np.uint8).reshape(m, 2)
        blk[:, 2:4] = dmin_f16.view(np.uint8).reshape(m, 2)
        blk[:, 4:16] = sc_bytes
        blk[:, 16:144] = qs.reshape(m, 128)

    return out.tobytes()


def classify_tensor(
    name: str,
    main_gemm_type: int,
    selector_type: int,
    hybrid_fc_l0_q8: bool = True,
) -> tuple[int, int]:
    """Return (ggml_type, placement) for each of the 81 DFlash2 tensors."""
    if name in (
        "candidate_selector.predecessor_codebook",
        "candidate_selector.successor_codebook",
    ):
        return selector_type, SC_DF2_PLACE_HOST

    if (
        name == "candidate_selector.hidden_projection.weight"
        or name.endswith(".kernel_projection.weight")
    ):
        return SC_TYPE_F16, SC_DF2_PLACE_GPU

    if (
        name.endswith("norm.weight")
        or name.endswith(".base_kernel")
    ):
        return SC_TYPE_F32, SC_DF2_PLACE_GPU

    if (
        name == "fc.weight"
        or ".self_attn." in name and name.endswith("_proj.weight")
        or ".mlp." in name and name.endswith("_proj.weight")
    ):
        if (
            hybrid_fc_l0_q8
            and main_gemm_type == SC_TYPE_Q4_K
            and (name == "fc.weight" or name.startswith("layers.0."))
        ):
            return SC_TYPE_Q8_0, SC_DF2_PLACE_GPU
        return main_gemm_type, SC_DF2_PLACE_GPU

    raise ValueError(f"Unclassified tensor: {name}")


def quantize_tensor_bytes(arr_f32: np.ndarray, ggml_type: int) -> bytes:
    if ggml_type == SC_TYPE_F32:
        return np.ascontiguousarray(arr_f32, dtype=np.float32).tobytes()
    if ggml_type == SC_TYPE_F16:
        return np.ascontiguousarray(arr_f32, dtype=np.float16).tobytes()
    if ggml_type == SC_TYPE_Q8_0:
        return quantize_q8_0_rows(arr_f32)
    if ggml_type == SC_TYPE_Q4_K:
        return quantize_q4_k_rows(arr_f32)
    raise ValueError(f"Unsupported ggml_type={ggml_type}")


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


def pack_scdf2(
    model_dir: str,
    out_path: str,
    gemm_mode: str,
    selector_mode: str,
    hybrid_fc_l0_q8: bool = True,
) -> int:
    t0 = time.perf_counter()
    cfg_path = os.path.join(model_dir, "config.json")
    st_path = os.path.join(model_dir, "model.safetensors")
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    dc = cfg["dflash_config"]

    main_gemm_type = SC_TYPE_Q4_K if gemm_mode == "q4k" else SC_TYPE_Q8_0
    selector_type = SC_TYPE_Q8_0 if selector_mode == "q8_0" else SC_TYPE_F16

    with open(st_path, "rb") as sf:
        hlen = struct.unpack("<Q", sf.read(8))[0]
        st_hdr = json.loads(sf.read(hlen))
        data_base = 8 + hlen
        keys = sorted(k for k in st_hdr if k != "__metadata__")
        if len(keys) > 128:
            raise ValueError(f"Too many tensors: {len(keys)}")

        gpu_entries: list[tuple[str, int, list[int], bytes]] = []
        host_entries: list[tuple[str, int, list[int], bytes]] = []

        for k in keys:
            info = st_hdr[k]
            assert info["dtype"] == "BF16", f"{k} expected BF16 got {info['dtype']}"
            py_shape = tuple(int(d) for d in info["shape"])
            gtype, placement = classify_tensor(k, main_gemm_type, selector_type, hybrid_fc_l0_q8)
            s, e = info["data_offsets"]
            sf.seek(data_base + s)
            raw = sf.read(e - s)
            arr_f32 = bf16_bytes_to_fp32(raw, py_shape)

            # Store dims in GGML innermost-first order: dims[0] = inner row_elems
            dims_ggml = list(reversed(py_shape))
            if len(dims_ggml) > 4:
                raise ValueError(f"{k} rank > 4: {py_shape}")
            payload = quantize_tensor_bytes(arr_f32, gtype)
            item = (k, gtype, dims_ggml, payload)
            if placement == SC_DF2_PLACE_GPU:
                gpu_entries.append(item)
            else:
                host_entries.append(item)

    n_tensors = len(gpu_entries) + len(host_entries)
    dir_offset = struct.calcsize(HEADER_FMT)
    dir_bytes = n_tensors * struct.calcsize(DIR_FMT)
    gpu_data_offset = align_up(dir_offset + dir_bytes, SC_DF2_ALIGN)

    dir_records: list[bytes] = []
    gpu_cursor = 0
    host_cursor = 0
    for k, gtype, dims_ggml, payload in gpu_entries:
        nb = len(payload)
        anb = align_up(nb, SC_DF2_ALIGN)
        d4 = dims_ggml + [0] * (4 - len(dims_ggml))
        name_b = k.encode("utf-8")
        if len(name_b) >= SC_DF2_NAME_MAX:
            raise ValueError(f"Tensor name too long: {k}")
        dir_records.append(struct.pack(
            DIR_FMT,
            name_b, gtype, SC_DF2_PLACE_GPU, len(dims_ggml), 0,
            d4[0], d4[1], d4[2], d4[3],
            gpu_data_offset + gpu_cursor, gpu_cursor, nb, anb
        ))
        gpu_cursor += anb

    gpu_data_bytes = gpu_cursor
    host_data_offset = align_up(gpu_data_offset + gpu_data_bytes, SC_DF2_ALIGN)

    for k, gtype, dims_ggml, payload in host_entries:
        nb = len(payload)
        anb = align_up(nb, SC_DF2_ALIGN)
        d4 = dims_ggml + [0] * (4 - len(dims_ggml))
        name_b = k.encode("utf-8")
        if len(name_b) >= SC_DF2_NAME_MAX:
            raise ValueError(f"Tensor name too long: {k}")
        dir_records.append(struct.pack(
            DIR_FMT,
            name_b, gtype, SC_DF2_PLACE_HOST, len(dims_ggml), 0,
            d4[0], d4[1], d4[2], d4[3],
            host_data_offset + host_cursor, host_cursor, nb, anb
        ))
        host_cursor += anb

    host_data_bytes = host_cursor
    total_file_bytes = host_data_offset + host_data_bytes

    taps = [int(v) for v in dc["target_layer_ids"]]
    taps_padded = taps + [-1] * (SC_DF2_MAX_TAPS - len(taps))

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    tmp_path = out_path + ".tmp"
    with open(tmp_path, "wb") as out_f:
        # Placeholder header (updated after FNV-64 is computed)
        out_f.write(b"\x00" * struct.calcsize(HEADER_FMT))
        for rec in dir_records:
            out_f.write(rec)
        pad0 = gpu_data_offset - (dir_offset + dir_bytes)
        if pad0 > 0:
            out_f.write(b"\x00" * pad0)
        for _, _, _, payload in gpu_entries:
            out_f.write(payload)
            p = align_up(len(payload), SC_DF2_ALIGN) - len(payload)
            if p > 0:
                out_f.write(b"\x00" * p)
        pad1 = host_data_offset - (gpu_data_offset + gpu_data_bytes)
        if pad1 > 0:
            out_f.write(b"\x00" * pad1)
        for _, _, _, payload in host_entries:
            out_f.write(payload)
            p = align_up(len(payload), SC_DF2_ALIGN) - len(payload)
            if p > 0:
                out_f.write(b"\x00" * p)

        out_f.flush()
        actual_len = out_f.tell()
        assert actual_len == total_file_bytes, f"{actual_len} != {total_file_bytes}"

    # Compute exact FNV-1a 64-bit over [gpu_data_offset, total_file_bytes)
    payload_fnv64 = fnv1a_64_file_tail(tmp_path, gpu_data_offset)

    softcap = dc.get("final_logit_softcapping")
    hdr_bytes = struct.pack(
        HEADER_FMT,
        SC_DF2_MAGIC,
        SC_DF2_VERSION,
        struct.calcsize(HEADER_FMT),
        0,
        n_tensors,
        int(cfg["num_hidden_layers"]),
        int(cfg["hidden_size"]),
        int(cfg["intermediate_size"]),
        int(cfg["num_attention_heads"]),
        int(cfg["num_key_value_heads"]),
        int(cfg["head_dim"]),
        int(cfg["vocab_size"]),
        int(cfg["sliding_window"]),
        int(dc["block_size"]),
        len(taps),
        int(dc["mask_token_id"]),
        int(dc["conv_kernel_size"]),
        int(dc["conv_group_size"]),
        int(dc["selector_rank"]),
        int(dc["selector_top_k"]),
        main_gemm_type,
        selector_type,
        float(cfg["rms_norm_eps"]),
        float(cfg["rope_theta"]),
        float(dc.get("output_multiplier", 1.0)),
        0.0 if softcap is None else float(softcap),
        *taps_padded,
        dir_offset,
        gpu_data_offset,
        gpu_data_bytes,
        host_data_offset,
        host_data_bytes,
        total_file_bytes,
        payload_fnv64,
        0, 0, 0, 0,
    )

    with open(tmp_path, "r+b") as out_f:
        out_f.seek(0)
        out_f.write(hdr_bytes)

    os.replace(tmp_path, out_path)
    dt = time.perf_counter() - t0
    print(
        f"[scoria_pack_dflash2] wrote {out_path} in {dt:.2f}s | "
        f"gemm={gemm_mode}{'+fcL0_q8' if (gemm_mode == 'q4k' and hybrid_fc_l0_q8) else ''} sel={selector_mode} | tensors={n_tensors} "
        f"(gpu={len(gpu_entries)} {gpu_data_bytes / (1024*1024):.2f} MiB, "
        f"host={len(host_entries)} {host_data_bytes / (1024*1024):.2f} MiB) | "
        f"total={total_file_bytes / (1024*1024):.2f} MiB | fnv64=0x{payload_fnv64:016X}"
    )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Scoria DFlash2 .scdf2 inspector & offline quantized packer")
    ap.add_argument("--model-dir", default=r"C:\models\qwen4-35b-a3b\dflash2", help="Path to downloaded DFlash2 checkpoint")
    ap.add_argument("--out", default="", help="Output .scdf2 file path")
    ap.add_argument("--gemm-dtype", choices=["q4k", "q8_0"], default="q4k", help="Main 2D GEMM quant type (default: q4k)")
    ap.add_argument("--selector-dtype", choices=["q8_0", "f16"], default="q8_0", help="Host CandidateSelector codebook dtype (default: q8_0)")
    ap.add_argument("--no-hybrid-fc-l0-q8", action="store_true", help="Disable promoting fc.weight and layers.0.* to Q8_0 in q4k packs")
    ap.add_argument("--inspect-only", action="store_true", help="Validate config.json and model.safetensors schema")
    args = ap.parse_args()

    rc = inspect_checkpoint(args.model_dir)
    if rc != 0 or args.inspect_only:
        return rc
    out_path = args.out
    if not out_path:
        tag = "q4k" if args.gemm_dtype == "q4k" else "q8"
        out_path = os.path.join(os.path.dirname(os.path.normpath(args.model_dir)), f"dflash2_{tag}.scdf2")
    return pack_scdf2(
        args.model_dir,
        out_path,
        args.gemm_dtype,
        args.selector_dtype,
        hybrid_fc_l0_q8=(not args.no_hybrid_fc_l0_q8),
    )


if __name__ == "__main__":
    raise SystemExit(main())
