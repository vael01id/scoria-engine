#!/usr/bin/env python3
"""Convert PEFT lm_head LoRA safetensors to Scoria .sclm binary format (F16 A/B)."""
import argparse
import json
import struct
import sys
from pathlib import Path

import numpy as np

MAGIC = 0x4D4C4353  # "SCLM"
VERSION = 1


def load_safetensors_f32(path: Path) -> dict[str, np.ndarray]:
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
            if dt == "BF16":
                u16 = np.frombuffer(raw, dtype="<u2")
                arr = (u16.astype(np.uint32) << 16).view(np.float32)
            elif dt == "F16":
                arr = np.frombuffer(raw, dtype="<f2").astype(np.float32)
            elif dt == "F32":
                arr = np.frombuffer(raw, dtype="<f4").copy()
            else:
                raise ValueError(f"Unsupported dtype {dt} for {k}")
            out[k] = arr.reshape(v["shape"])
        return out


def find_ab(tensors: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    a_key = next((k for k in tensors if "lora_A" in k and "lm_head" in k), None)
    b_key = next((k for k in tensors if "lora_B" in k and "lm_head" in k), None)
    if not a_key or not b_key:
        raise KeyError(f"Missing lm_head lora_A/lora_B in keys: {list(tensors)}")
    return tensors[a_key], tensors[b_key]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("input_dir_or_file", help="PEFT dir or adapter_model.safetensors")
    ap.add_argument("-o", "--output", required=True, help="Output .sclm path")
    ap.add_argument("--scale", type=float, default=None, help="Override alpha/r scale")
    args = ap.parse_args()

    src = Path(args.input_dir_or_file)
    st_path = src / "adapter_model.safetensors" if src.is_dir() else src
    cfg_path = st_path.parent / "adapter_config.json"

    scale = args.scale
    if scale is None:
        if cfg_path.exists():
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            r = float(cfg["r"])
            alpha = float(cfg["lora_alpha"])
            scale = alpha / r
        else:
            scale = 1.0

    tensors = load_safetensors_f32(st_path)
    a, b = find_ab(tensors)
    if a.ndim != 2 or b.ndim != 2 or a.shape[0] != b.shape[1]:
        raise ValueError(f"Shape mismatch: A={a.shape}, B={b.shape}")
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("Non-finite values in LoRA tensors")

    rank, hidden = a.shape
    vocab = b.shape[0]
    a_f16 = np.ascontiguousarray(a.astype("<f2"))
    b_f16 = np.ascontiguousarray(b.astype("<f2"))
    if not (np.isfinite(a_f16).all() and np.isfinite(b_f16).all()):
        raise ValueError("Overflow converting LoRA tensors to F16")

    a_bytes = a_f16.tobytes()
    a_pad = (-len(a_bytes)) & 15
    b_bytes = b_f16.tobytes()

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    header = struct.pack("<IIIIIfII", MAGIC, VERSION, vocab, hidden, rank, float(scale), 0, 0)
    with out_path.open("wb") as f:
        f.write(header)
        f.write(a_bytes)
        if a_pad:
            f.write(b"\x00" * a_pad)
        f.write(b_bytes)

    a_err = float(np.max(np.abs(a - a_f16.astype(np.float32))))
    b_err = float(np.max(np.abs(b - b_f16.astype(np.float32))))
    total = len(header) + len(a_bytes) + a_pad + len(b_bytes)
    print(f"Wrote {out_path} ({total} bytes, {total / 1048576:.2f} MiB)")
    print(f"  vocab={vocab} hidden={hidden} rank={rank} scale={scale:.6f} a_err={a_err:.3e} b_err={b_err:.3e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
