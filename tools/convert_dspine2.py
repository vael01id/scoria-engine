#!/usr/bin/env python3
"""
Scoria DSpine2-b8 Offline Quantized Packer (.scds2, v1)
================================================================================
Source repo : tencent/Qwen4-35B-A3B-DSpine2-b8
HF SHA      : e7ec19cd8be5e94168ba24c5403c9edcafe2aff4
Reference   : Tencent/DSpine
Git SHA     : 63d70e56a381c0e11c648a1a57746f9bbdb273a7

Pre-folds (exact BF16->F32 math matching sglang_dspine/models/qwen4_dspine2.py):
  - mtp_slot0.eh_proj.weight     *= mtp_slot0.gate[:, None]
  - layers.{i}.ctx_inject_proj   *= layers.{i}.ctx_inject_gate[:, None]
  - layer_fusion_weights          = softmax(layer_fusion_weights, axis=-1)
  - qsa_reader.{q_norm,k_norm,q_scale} = 1.0 + weight
  - bridge.read_up.{h}.weight    *= bridge.read_res_scales[h]
  - bridge.steer_out_projs.{h}   *= bridge.steer_scales[h]
  - bridge.beta[4]                = 0.5 + 11.5 * sigmoid(bridge.raw_inv_temp)

Drops unused training-only buffers:
  - bridge.centroids_raw, bridge.centroids_unit, bridge.cluster_valid_mask
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import sys
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scoria_pack_dflash2 import (
    SC_TYPE_F32,
    SC_TYPE_F16,
    SC_TYPE_Q8_0,
    SC_TYPE_Q4_K,
    FNV64_INIT,
    FNV64_PRIME,
    FNV64_MASK,
    bf16_bytes_to_fp32,
    quantize_q8_0_rows,
    quantize_q4_k_rows,
)

SC_DS2_MAGIC    = 0x32534453  # "SDS2" LE
SC_DS2_VERSION  = 1
SC_DS2_ALIGN    = 64
SC_DS2_NAME_MAX = 64
SC_DS2_TYPE_I32 = 100
SC_DS2_TYPE_U8  = 101
SC_DS2_PLACE_GPU = 0

HEADER_FMT = "<32I2f20i5Q"
DIR_FMT    = f"<{SC_DS2_NAME_MAX}s4I4I4Q"
assert struct.calcsize(HEADER_FMT) == 256, struct.calcsize(HEADER_FMT)
assert struct.calcsize(DIR_FMT) == 128, struct.calcsize(DIR_FMT)

GDN_MODE_MAP = {"none": 0, "readonly": 1, "inblock_wy": 2}


def align_up(v: int, a: int = SC_DS2_ALIGN) -> int:
    return (v + (a - 1)) & ~(a - 1)


def fnv1a_64_file_tail(path: str, start_off: int) -> int:
    h = FNV64_INIT
    with open(path, "rb") as f:
        f.seek(start_off)
        while True:
            buf = f.read(4 * 1024 * 1024)
            if not buf:
                break
            for b in buf:
                h = ((h ^ b) * FNV64_PRIME) & FNV64_MASK
    return h


def load_safetensors_all(st_path: str) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    out: dict[str, np.ndarray] = {}
    dtypes: dict[str, str] = {}
    with open(st_path, "rb") as sf:
        hlen = struct.unpack("<Q", sf.read(8))[0]
        hdr = json.loads(sf.read(hlen))
        base = 8 + hlen
        for k in sorted(hdr):
            if k == "__metadata__":
                continue
            info = hdr[k]
            dt = info["dtype"]
            shape = tuple(int(d) for d in info["shape"])
            s, e = info["data_offsets"]
            sf.seek(base + s)
            raw = sf.read(e - s)
            if dt == "BF16":
                out[k] = bf16_bytes_to_fp32(raw, shape)
            elif dt == "F32":
                out[k] = np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()
            elif dt == "I32":
                out[k] = np.frombuffer(raw, dtype=np.int32).reshape(shape).copy()
            elif dt == "I64":
                out[k] = np.frombuffer(raw, dtype=np.int64).reshape(shape).copy()
            elif dt == "BOOL":
                out[k] = np.frombuffer(raw, dtype=np.uint8).reshape(shape).copy()
            else:
                raise ValueError(f"Unsupported dtype {dt} for {k}")
            dtypes[k] = dt
    return out, dtypes


def sigmoid_f32(x: np.ndarray) -> np.ndarray:
    return (1.0 / (1.0 + np.exp(-x.astype(np.float64)))).astype(np.float32)


def softmax_last(x: np.ndarray) -> np.ndarray:
    m = np.max(x, axis=-1, keepdims=True)
    e = np.exp((x - m).astype(np.float64))
    return (e / np.sum(e, axis=-1, keepdims=True)).astype(np.float32)


def encode_mat(arr: np.ndarray, gtype: int) -> bytes:
    if gtype == SC_TYPE_F32:
        return np.ascontiguousarray(arr, dtype=np.float32).tobytes()
    if gtype == SC_TYPE_F16:
        return np.ascontiguousarray(arr, dtype=np.float16).tobytes()
    if gtype == SC_TYPE_Q8_0:
        return quantize_q8_0_rows(arr)
    if gtype == SC_TYPE_Q4_K:
        return quantize_q4_k_rows(arr)
    if gtype == SC_DS2_TYPE_I32:
        return np.ascontiguousarray(arr, dtype=np.int32).tobytes()
    if gtype == SC_DS2_TYPE_U8:
        return np.ascontiguousarray(arr, dtype=np.uint8).tobytes()
    raise ValueError(f"Unsupported gtype={gtype}")


def choose_mat_type(name: str, shape: tuple[int, ...], gemm_mode: str) -> int:
    if len(shape) != 2:
        return SC_TYPE_F32
    n, k = shape
    if k < 256 or (k % 256) != 0:
        return SC_TYPE_F16
    if n < 128:
        return SC_TYPE_F16
    if gemm_mode == "q8_0":
        return SC_TYPE_Q8_0
    if gemm_mode == "q4k_hybrid":
        if (
            name == "context_proj.weight"
            or name.startswith("layers.0.")
            or name.startswith("slot_init.")
            or name.startswith("mtp_slot0.")
            or name.startswith("aux_fusion.")
        ):
            return SC_TYPE_Q8_0
    if gemm_mode == "q4k_sel":
        if (
            name == "context_proj.weight"
            or name.startswith("layers.0.")
            or name.startswith("layers.1.")
            or name.startswith("slot_init.")
            or name.startswith("mtp_slot0.")
            or name.startswith("aux_fusion.")
            or ".qsa_reader." in name
            or ".gdn_reader." in name
            or name.startswith("bridge.write_projs.")
            or name.startswith("bridge.steer_")
            or name.startswith("bridge.read_")
        ):
            return SC_TYPE_Q8_0
        return SC_TYPE_Q4_K
    if gemm_mode == "q4k_opt":
        if (
            name == "context_proj.weight"
            or name.startswith("layers.0.")
            or name.startswith("slot_init.down.")
            or name.startswith("mtp_slot0.")
            or name.startswith("aux_fusion.")
            or ".gdn_reader.q_proj." in name
            or ".gdn_reader.kv_proj." in name
            or ".gdn_reader.in_proj_z." in name
            or ".gdn_reader.out_proj." in name
        ):
            return SC_TYPE_Q8_0
        return SC_TYPE_Q4_K
    if gemm_mode in ("q4k", "q4k_hybrid"):
        # Small low-rank adapters stay F16 for precision at negligible byte cost
        if (
            ".o_adapt_" in name
            or ".clsm_gate." in name
            or ".kernel_projection." in name
            or name.startswith("bridge.read_")
            or name.startswith("bridge.innov_")
            or name.startswith("bridge.ctx_mods.")
            or name.startswith("bridge.steer_e_projs.")
            or name.startswith("bridge.gate_")
            or name.startswith("bridge.adj_v.")
            or name.startswith("bridge.pfx_")
        ):
            return SC_TYPE_F16 if (n * k <= 2048 * 512) else SC_TYPE_Q4_K
        return SC_TYPE_Q4_K
    raise ValueError(f"Unknown gemm_mode={gemm_mode}")


def pack_scds2(model_dir: str, out_path: str, gemm_mode: str) -> int:
    t0 = time.perf_counter()
    cfg_path = os.path.join(model_dir, "config.json")
    st_path = os.path.join(model_dir, "model.safetensors")
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    dc = cfg["dspine2_config"]
    dcfg = cfg["dflash_config"]

    raw, _ = load_safetensors_all(st_path)
    entries: list[tuple[str, int, list[int], bytes]] = []

    def add(name: str, arr: np.ndarray, gtype: int) -> None:
        assert len(name.encode("utf-8")) < SC_DS2_NAME_MAX, name
        dims_ggml = list(reversed(arr.shape))
        if not dims_ggml:
            dims_ggml = [1]
        payload = encode_mat(arr, gtype)
        entries.append((name, gtype, dims_ggml, payload))

    def add_mat(name: str, arr: np.ndarray) -> None:
        gt = choose_mat_type(name, arr.shape, gemm_mode)
        add(name, arr, gt)

    # 1. Global / entry / context tensors (with exact pre-folding!)
    for i in range(5):
        add(f"aux_fusion.norms.{i}.weight", raw[f"aux_fusion.norms.{i}.weight"], SC_TYPE_F32)
    add_mat("aux_fusion.down.weight", raw["aux_fusion.down.weight"])
    add_mat("aux_fusion.up.weight", raw["aux_fusion.up.weight"])

    add("mtp_slot0.enorm.weight", raw["mtp_slot0.enorm.weight"], SC_TYPE_F32)
    add("mtp_slot0.hnorm.weight", raw["mtp_slot0.hnorm.weight"], SC_TYPE_F32)
    eh_gated = raw["mtp_slot0.eh_proj.weight"] * raw["mtp_slot0.gate"][:, None]
    add_mat("mtp_slot0.eh_proj.weight", eh_gated)

    add("slot_init.enorm.weight", raw["slot_init.enorm.weight"], SC_TYPE_F32)
    add("slot_init.hnorm.weight", raw["slot_init.hnorm.weight"], SC_TYPE_F32)
    add_mat("slot_init.down.weight", raw["slot_init.down.weight"])
    # slot_init.up: [6, 512, 2048] -> pack as 2D [6*2048, 512] transposed for fast matvec per slot
    si_up = np.transpose(raw["slot_init.up"], (0, 2, 1)).reshape(6 * 2048, 512)
    add("slot_init.up", si_up, SC_TYPE_F16)
    add("slot_init.slot_embed", raw["slot_init.slot_embed"], SC_TYPE_F32)

    add_mat("context_proj.weight", raw["context_proj.weight"])
    add("context_norm.weight", raw["context_norm.weight"], SC_TYPE_F32)
    probs_5x6 = softmax_last(raw["layer_fusion_weights"])
    add("layer_fusion_probs", probs_5x6, SC_TYPE_F32)
    add("norm.weight", raw["norm.weight"], SC_TYPE_F32)

    # 2. Five decoder layers
    n_layers = int(cfg["num_hidden_layers"])
    for li in range(n_layers):
        p = f"layers.{li}"
        ci_gated = raw[f"{p}.ctx_inject_proj.weight"] * raw[f"{p}.ctx_inject_gate"][:, None]
        add_mat(f"{p}.ctx_inject_proj.weight", ci_gated)
        add(f"{p}.input_layernorm.weight", raw[f"{p}.input_layernorm.weight"], SC_TYPE_F32)
        add(f"{p}.post_attention_layernorm.weight", raw[f"{p}.post_attention_layernorm.weight"], SC_TYPE_F32)
        add(f"{p}.attn_conv.base_kernel", raw[f"{p}.attn_conv.base_kernel"], SC_TYPE_F32)
        add(f"{p}.attn_conv.kernel_projection.weight", raw[f"{p}.attn_conv.kernel_projection.weight"], SC_TYPE_F16)
        add(f"{p}.mlp_conv.base_kernel", raw[f"{p}.mlp_conv.base_kernel"], SC_TYPE_F32)
        add(f"{p}.mlp_conv.kernel_projection.weight", raw[f"{p}.mlp_conv.kernel_projection.weight"], SC_TYPE_F16)

        add_mat(f"{p}.qsa_reader.q_proj.weight", raw[f"{p}.qsa_reader.q_proj.weight"])
        add_mat(f"{p}.qsa_reader.k_proj.weight", raw[f"{p}.qsa_reader.k_proj.weight"])
        add_mat(f"{p}.qsa_reader.v_proj.weight", raw[f"{p}.qsa_reader.v_proj.weight"])
        add_mat(f"{p}.qsa_reader.o_proj.weight", raw[f"{p}.qsa_reader.o_proj.weight"])
        add(f"{p}.qsa_reader.q_norm.weight", 1.0 + raw[f"{p}.qsa_reader.q_norm.weight"], SC_TYPE_F32)
        add(f"{p}.qsa_reader.k_norm.weight", 1.0 + raw[f"{p}.qsa_reader.k_norm.weight"], SC_TYPE_F32)
        add(f"{p}.qsa_reader.q_scale", 1.0 + raw[f"{p}.qsa_reader.q_scale"], SC_TYPE_F32)
        add(f"{p}.qsa_reader.sink_logits", raw[f"{p}.qsa_reader.sink_logits"], SC_TYPE_F32)
        add(f"{p}.qsa_reader.o_adapt_down.weight", raw[f"{p}.qsa_reader.o_adapt_down.weight"], SC_TYPE_F16)
        add(f"{p}.qsa_reader.o_adapt_up.weight", raw[f"{p}.qsa_reader.o_adapt_up.weight"], SC_TYPE_F16)

        g_mode = dc["gdn_modes"][li]
        if g_mode != "none":
            gp = f"{p}.gdn_reader"
            cp = f"{p}.clsm_gate"
            add_mat(f"{gp}.q_proj.weight", raw[f"{gp}.q_proj.weight"])
            add_mat(f"{gp}.in_proj_z.weight", raw[f"{gp}.in_proj_z.weight"])
            add_mat(f"{gp}.out_proj.weight", raw[f"{gp}.out_proj.weight"])
            add(f"{gp}.conv_q_weight", raw[f"{gp}.conv_q_weight"], SC_TYPE_F32)
            add(f"{gp}.norm.weight", raw[f"{gp}.norm.weight"], SC_TYPE_F32)
            if g_mode == "inblock_wy":
                add_mat(f"{gp}.kv_proj.weight", raw[f"{gp}.kv_proj.weight"])
                add(f"{gp}.conv_kv_weight", raw[f"{gp}.conv_kv_weight"], SC_TYPE_F32)
                add(f"{gp}.in_proj_a.weight", raw[f"{gp}.in_proj_a.weight"], SC_TYPE_F32)
                add(f"{gp}.in_proj_b.weight", raw[f"{gp}.in_proj_b.weight"], SC_TYPE_F32)
                add(f"{gp}.A_log", raw[f"{gp}.A_log"], SC_TYPE_F32)
                add(f"{gp}.dt_bias", raw[f"{gp}.dt_bias"], SC_TYPE_F32)

            add(f"{cp}.base_scale", raw[f"{cp}.base_scale"], SC_TYPE_F32)
            add(f"{cp}.h_down.weight", raw[f"{cp}.h_down.weight"], SC_TYPE_F16)
            add(f"{cp}.gate_up.weight", raw[f"{cp}.gate_up.weight"], SC_TYPE_F16)
            add(f"{cp}.s_down.weight", raw[f"{cp}.s_down.weight"], SC_TYPE_F32)
            add(f"{cp}.s_down.bias", raw[f"{cp}.s_down.bias"], SC_TYPE_F32)

        add_mat(f"{p}.mlp.gate_proj.weight", raw[f"{p}.mlp.gate_proj.weight"])
        add_mat(f"{p}.mlp.up_proj.weight", raw[f"{p}.mlp.up_proj.weight"])
        add_mat(f"{p}.mlp.down_proj.weight", raw[f"{p}.mlp.down_proj.weight"])

    # 3. QSP-Bridge
    add("bridge.core_ids", raw["bridge.core_ids"].astype(np.int32), SC_DS2_TYPE_I32)
    add("bridge.cluster_token_ids", raw["bridge.cluster_token_ids"].astype(np.int32), SC_DS2_TYPE_I32)
    add("bridge.cluster_is_novel", raw["bridge.cluster_is_novel"].astype(np.uint8), SC_DS2_TYPE_U8)

    add("bridge.pfx_q.weight", raw["bridge.pfx_q.weight"], SC_TYPE_F16)
    add("bridge.pfx_k.weight", raw["bridge.pfx_k.weight"], SC_TYPE_F16)
    add("bridge.pfx_v.weight", raw["bridge.pfx_v.weight"], SC_TYPE_F16)
    add("bridge.adj_v.weight", raw["bridge.adj_v.weight"], SC_TYPE_F16)
    add("bridge.gate_q.weight", raw["bridge.gate_q.weight"], SC_TYPE_F16)
    add("bridge.gate_e.weight", raw["bridge.gate_e.weight"], SC_TYPE_F16)
    add("bridge.gate_biases", raw["bridge.gate_biases"], SC_TYPE_F32)
    add("bridge.rec_gate_biases", raw["bridge.rec_gate_biases"], SC_TYPE_F32)
    add("bridge.write_scales", raw["bridge.write_scales"], SC_TYPE_F32)
    beta_4 = 0.5 + 11.5 * sigmoid_f32(raw["bridge.raw_inv_temp"])
    add("bridge.beta", beta_4, SC_TYPE_F32)

    read_res = raw["bridge.read_res_scales"]
    steer_sc = raw["bridge.steer_scales"]
    for hop in range(n_layers - 1):
        add(f"bridge.read_norms.{hop}.weight", raw[f"bridge.read_norms.{hop}.weight"], SC_TYPE_F32)
        add(f"bridge.read_gate.{hop}.weight", raw[f"bridge.read_gate.{hop}.weight"], SC_TYPE_F16)
        add(f"bridge.read_down.{hop}.weight", raw[f"bridge.read_down.{hop}.weight"], SC_TYPE_F16)
        add(f"bridge.read_up.{hop}.weight", raw[f"bridge.read_up.{hop}.weight"] * float(read_res[hop]), SC_TYPE_F16)
        add_mat(f"bridge.cluster_routers.{hop}.weight", raw[f"bridge.cluster_routers.{hop}.weight"])
        add(f"bridge.emb_norms.{hop}.weight", raw[f"bridge.emb_norms.{hop}.weight"], SC_TYPE_F32)
        add(f"bridge.state_norms.{hop}.weight", raw[f"bridge.state_norms.{hop}.weight"], SC_TYPE_F32)
        add(f"bridge.ctx_mods.{hop}.weight", raw[f"bridge.ctx_mods.{hop}.weight"], SC_TYPE_F16)
        add(f"bridge.steer_e_projs.{hop}.weight", raw[f"bridge.steer_e_projs.{hop}.weight"], SC_TYPE_F16)
        add_mat(f"bridge.write_projs.{hop}.weight", raw[f"bridge.write_projs.{hop}.weight"])
        add_mat(f"bridge.steer_out_projs.{hop}.weight", raw[f"bridge.steer_out_projs.{hop}.weight"] * float(steer_sc[hop]))

    add("bridge.innov_norm.weight", raw["bridge.innov_norm.weight"], SC_TYPE_F32)
    add("bridge.spine_norm.weight", raw["bridge.spine_norm.weight"], SC_TYPE_F32)
    add("bridge.innov_down.weight", raw["bridge.innov_down.weight"], SC_TYPE_F16)
    add("bridge.innov_up.weight", raw["bridge.innov_up.weight"], SC_TYPE_F16)

    # 4. Tail corrector
    add("tail_corrector.h_norm.weight", raw["tail_corrector.h_norm.weight"], SC_TYPE_F32)
    add("tail_corrector.embed_norm.weight", raw["tail_corrector.embed_norm.weight"], SC_TYPE_F32)
    add("tail_corrector.lm_norm.weight", raw["tail_corrector.lm_norm.weight"], SC_TYPE_F32)
    add("tail_corrector.pfx_norm.weight", raw["tail_corrector.pfx_norm.weight"], SC_TYPE_F32)
    add_mat("tail_corrector.gate_proj.weight", raw["tail_corrector.gate_proj.weight"])
    add_mat("tail_corrector.up_proj.weight", raw["tail_corrector.up_proj.weight"])
    add_mat("tail_corrector.down_proj.weight", raw["tail_corrector.down_proj.weight"])
    add_mat("tail_corrector.pfx_q.weight", raw["tail_corrector.pfx_q.weight"])
    add_mat("tail_corrector.pfx_k.weight", raw["tail_corrector.pfx_k.weight"])
    add_mat("tail_corrector.pfx_v.weight", raw["tail_corrector.pfx_v.weight"])
    add_mat("tail_corrector.pfx_o.weight", raw["tail_corrector.pfx_o.weight"])

    n_tensors = len(entries)
    dir_offset = struct.calcsize(HEADER_FMT)
    dir_bytes = n_tensors * struct.calcsize(DIR_FMT)
    gpu_data_offset = align_up(dir_offset + dir_bytes, SC_DS2_ALIGN)

    dir_records: list[bytes] = []
    gpu_cursor = 0
    for name, gtype, dims_ggml, payload in entries:
        nbytes = len(payload)
        ab = align_up(nbytes, SC_DS2_ALIGN)
        dims4 = list(dims_ggml) + [1] * (4 - len(dims_ggml))
        rec = struct.pack(
            DIR_FMT,
            name.encode("utf-8"),
            gtype,
            SC_DS2_PLACE_GPU,
            len(dims_ggml),
            0,
            dims4[0], dims4[1], dims4[2], dims4[3],
            gpu_data_offset + gpu_cursor,
            gpu_cursor,
            nbytes,
            ab,
        )
        dir_records.append(rec)
        gpu_cursor += ab

    gpu_data_bytes = gpu_cursor
    total_file_bytes = gpu_data_offset + gpu_data_bytes

    taps = [int(x) for x in dc["target_layer_ids"]]
    qsa_l = [int(x) for x in dc["qsa_target_layers"]]
    gdn_map = [-1 if x is None else int(x) for x in dc["gdn_layer_map"]]
    gdn_modes = [GDN_MODE_MAP[m] for m in dc["gdn_modes"]]
    main_gt = SC_TYPE_Q8_0 if gemm_mode == "q8_0" else SC_TYPE_Q4_K

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    tmp_path = out_path + ".tmp"
    with open(tmp_path, "wb") as out_f:
        out_f.write(b"\x00" * gpu_data_offset)
        for _, _, _, payload in entries:
            out_f.write(payload)
            pad = align_up(len(payload), SC_DS2_ALIGN) - len(payload)
            if pad:
                out_f.write(b"\x00" * pad)

    fnv64 = fnv1a_64_file_tail(tmp_path, gpu_data_offset)
    hdr = struct.pack(
        HEADER_FMT,
        SC_DS2_MAGIC,
        SC_DS2_VERSION,
        struct.calcsize(HEADER_FMT),
        0,
        n_tensors,
        n_layers,
        int(cfg["hidden_size"]),
        int(cfg["intermediate_size"]),
        int(dc["qsa_num_heads"]),
        int(dc["qsa_num_kv_heads"]),
        int(dc["qsa_head_dim"]),
        int(dc["qsa_rotary_dim"]),
        int(cfg["vocab_size"]),
        int(dc["block_size"]),
        int(dc["num_proposals"]),
        len(taps),
        int(dcfg["mask_token_id"]),
        int(dc["aux_fusion_rank"]),
        int(dc["ctx_slot_rank"]),
        int(dc["conv_kernel_size"]),
        int(dc["conv_group_size"]),
        int(dc["qsp_core_k"]),
        int(dc["qsp_num_clusters"]),
        int(dc["qsp_cluster_cap"]),
        int(dc["qsp_top_clusters"]),
        int(dc["qsp_translator_rank"]),
        int(dc["qsp_spine_dim"]),
        int(dc["qsp_num_heads"]),
        int(dc["tail_intermediate_size"]),
        int(dc["tail_num_heads"]),
        main_gt,
        int(dc["k_sel"]),
        float(cfg["rms_norm_eps"]),
        float(cfg["rope_theta"]),
        *taps, *qsa_l, *gdn_map, *gdn_modes,
        dir_offset,
        gpu_data_offset,
        gpu_data_bytes,
        total_file_bytes,
        fnv64,
    )
    with open(tmp_path, "r+b") as out_f:
        out_f.seek(0)
        out_f.write(hdr)
        for rec in dir_records:
            out_f.write(rec)
    os.replace(tmp_path, out_path)

    dt = time.perf_counter() - t0
    by_t = {}
    for _, gt, _, p in entries:
        by_t[gt] = by_t.get(gt, 0) + len(p)
    print(
        f"[convert_dspine2] wrote {out_path} ({gemm_mode}): {n_tensors} tensors, "
        f"gpu_slab={gpu_data_bytes/1048576:.2f} MiB, total={total_file_bytes/1048576:.2f} MiB, "
        f"fnv64={fnv64:016x}, by_type={by_t}, {dt:.1f}s"
    )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=r"C:\models\qwen4-35b-a3b\dspine2")
    ap.add_argument("--out", required=True)
    ap.add_argument("--gemm", choices=["q4k", "q4k_hybrid", "q4k_opt", "q4k_sel", "q8_0"], default="q4k")
    args = ap.parse_args()
    return pack_scds2(args.model_dir, args.out, args.gemm)


if __name__ == "__main__":
    raise SystemExit(main())
