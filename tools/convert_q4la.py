#!/usr/bin/env python3
"""Convert eatingDream/qwen4-lookahead (v1.0.0) FP16 safetensors to Scoria .scq4la."""
import argparse
import json
import struct
import sys
from pathlib import Path

import numpy as np

MAGIC = 0x4C345153  # "SQ4L"
VERSION = 1
N_LAYERS = 40
RANK = 64
HC_COUNT = 4
HIDDEN = 2048
N_EXPERTS = 256
FEAT_DIM = HC_COUNT * HIDDEN + N_EXPERTS  # 8448


def load_safetensors(path: Path) -> dict[str, np.ndarray]:
    with path.open("rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen).decode("utf-8"))
        base = 8 + hlen
        out: dict[str, np.ndarray] = {}
        for k, v in hdr.items():
            if k == "__metadata__":
                continue
            s0, s1 = v["data_offsets"]
            f.seek(base + s0)
            raw = f.read(s1 - s0)
            dt = v["dtype"]
            if dt == "F16":
                arr = np.frombuffer(raw, dtype="<f2").copy()
            elif dt == "F32":
                arr = np.frombuffer(raw, dtype="<f4").copy()
            elif dt == "BF16":
                u16 = np.frombuffer(raw, dtype="<u2")
                arr = (u16.astype(np.uint32) << 16).view(np.float32)
            else:
                raise ValueError(f"Unsupported dtype {dt} for {k}")
            out[k] = arr.reshape(v["shape"])
        return out


def rms_norm_streams(h: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    # h: [M, 4, 2048] float32
    ms = np.mean(h * h, axis=-1, keepdims=True)
    return h / np.sqrt(ms + eps)


def layer_norm(z: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    # z: [M, 256] float32
    mu = np.mean(z, axis=-1, keepdims=True)
    var = np.mean((z - mu) ** 2, axis=-1, keepdims=True)
    return (z - mu) / np.sqrt(var + eps)


def write_golden(out_path: Path, tensors: dict[str, np.ndarray], M: int = 4) -> None:
    rng = np.random.default_rng(42)
    hc = rng.standard_normal((M, HC_COUNT, HIDDEN), dtype=np.float32) * 0.5
    z_prev = rng.standard_normal((M, N_EXPERTS), dtype=np.float32) * 2.0
    z_anchor = rng.standard_normal((M, N_EXPERTS), dtype=np.float32) * 2.0

    h_n = rms_norm_streams(hc).reshape(M, HC_COUNT * HIDDEN)
    z_n = layer_norm(z_prev)
    feat = np.concatenate([h_n, z_n], axis=-1).astype(np.float32)

    ref_logits = np.zeros((N_LAYERS - 1, M, N_EXPERTS), dtype=np.float32)
    for idx, layer in enumerate(range(1, N_LAYERS)):
        p = f"layer_{layer:02d}"
        u = tensors[f"{p}.u_proj.weight"].astype(np.float32)
        v = tensors[f"{p}.v_proj.weight"].astype(np.float32)
        b = tensors[f"{p}.v_proj.bias"].astype(np.float32)
        xs = float(tensors[f"{p}.x_scale"].astype(np.float32).item())
        u_out = feat @ u.T
        ref_logits[idx] = xs * z_anchor + u_out @ v.T + b

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        # magic "Q4LG", version=1, M, n_layers_packed=39, hc_dim, n_experts
        f.write(struct.pack("<IIIIII", 0x474C3451, 1, M, N_LAYERS - 1, HC_COUNT * HIDDEN, N_EXPERTS))
        f.write(np.ascontiguousarray(hc, dtype="<f4").tobytes())
        f.write(np.ascontiguousarray(z_prev, dtype="<f4").tobytes())
        f.write(np.ascontiguousarray(z_anchor, dtype="<f4").tobytes())
        f.write(np.ascontiguousarray(ref_logits, dtype="<f4").tobytes())
    print(f"Wrote golden fixture {out_path} (M={M}, layers=39, {out_path.stat().st_size} bytes)")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("input", help="Path to lookahead_routers.safetensors")
    ap.add_argument("-o", "--output", required=True, help="Output .scq4la path")
    ap.add_argument("--golden", default=None, help="Optional golden ref .bin path (M=4)")
    args = ap.parse_args()

    src = Path(args.input)
    tensors = load_safetensors(src)
    n_pack = N_LAYERS - 1  # layers 1..39

    u_i8 = np.empty((n_pack, RANK, FEAT_DIM), dtype=np.int8)
    u_scale = np.empty((n_pack, RANK), dtype=np.float32)
    v_f16 = np.empty((n_pack, N_EXPERTS, RANK), dtype="<f2")
    bias = np.empty((n_pack, N_EXPERTS), dtype="<f4")
    meta = np.zeros((N_LAYERS, 4), dtype="<f4")  # x_scale, cal_scale, cal_bias, valid

    max_u_err = 0.0
    for idx, layer in enumerate(range(1, N_LAYERS)):
        p = f"layer_{layer:02d}"
        u = tensors[f"{p}.u_proj.weight"].astype(np.float32)
        v = tensors[f"{p}.v_proj.weight"].astype(np.float32)
        b = tensors[f"{p}.v_proj.bias"].astype(np.float32)
        xs = float(tensors[f"{p}.x_scale"].astype(np.float32).item())
        cs = float(tensors[f"{p}.cal_scale"].astype(np.float32).item())
        cb = float(tensors[f"{p}.cal_bias"].astype(np.float32).item())

        if u.shape != (RANK, FEAT_DIM) or v.shape != (N_EXPERTS, RANK) or b.shape != (N_EXPERTS,):
            raise ValueError(f"Unexpected shape at {p}: u={u.shape} v={v.shape} b={b.shape}")
        if not (np.isfinite(u).all() and np.isfinite(v).all() and np.isfinite(b).all()):
            raise ValueError(f"Non-finite weights at {p}")
        if not (np.isfinite(xs) and np.isfinite(cs) and np.isfinite(cb) and cs > 0.0):
            raise ValueError(f"Invalid calibration scalars at {p}: xs={xs} cs={cs} cb={cb}")

        amax = np.max(np.abs(u), axis=1)
        sc = np.where(amax > 1e-12, amax / 127.0, 1.0).astype(np.float32)
        q = np.clip(np.rint(u / sc[:, None]), -127, 127).astype(np.int8)
        err = float(np.max(np.abs(u - q.astype(np.float32) * sc[:, None])))
        if err > max_u_err:
            max_u_err = err

        u_i8[idx] = q
        u_scale[idx] = sc
        v_f16[idx] = v.astype("<f2")
        bias[idx] = b
        meta[layer] = (xs, cs, cb, 1.0)

    payload_parts = [u_i8.tobytes(), u_scale.tobytes(), v_f16.tobytes(), bias.tobytes()]
    payload_bytes = sum(len(x) for x in payload_parts)
    meta_bytes = meta.nbytes  # 40 * 16 = 640

    header = struct.pack(
        "<IIIIIIIIQQQQ",
        MAGIC, VERSION, N_LAYERS, RANK, HC_COUNT, HIDDEN, N_EXPERTS, FEAT_DIM,
        payload_bytes, meta_bytes, 0, 0,
    )
    assert len(header) == 64

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        f.write(header)
        f.write(meta.tobytes())
        for part in payload_parts:
            f.write(part)

    total = len(header) + meta_bytes + payload_bytes
    print(f"Wrote {out_path} ({total} bytes, {total / 1048576:.2f} MiB, max_u_abs_err={max_u_err:.3e})")
    if args.golden:
        write_golden(Path(args.golden), tensors, M=4)
    return 0


if __name__ == "__main__":
    sys.exit(main())
