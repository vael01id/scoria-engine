#!/usr/bin/env python3
"""Convert PEFT Qwen4 attention LoRA safetensors to Scoria .sclora binary format (FP16 A/B)."""
import argparse
import json
import re
import struct
import sys
from pathlib import Path

import numpy as np

MAGIC = 0x524C4353  # "SCLR"
VERSION = 1
PROJ_MAP = {"q_proj": 0, "k_proj": 1, "v_proj": 2, "o_proj": 3}
KEY_RE = re.compile(r"layers\.(\d+)\.self_attn\.([qkvo]_proj)\.lora_([AB])\.weight$")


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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("input_dir_or_file", help="PEFT dir or adapter_model.safetensors")
    ap.add_argument("-o", "--output", required=True, help="Output .sclora path")
    ap.add_argument("--scale", type=float, default=None, help="Override alpha/r scale")
    args = ap.parse_args()

    src = Path(args.input_dir_or_file)
    st_path = src / "adapter_model.safetensors" if src.is_dir() else src
    cfg_path = st_path.parent / "adapter_config.json"

    scale = args.scale
    if scale is None:
        if cfg_path.exists():
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            scale = float(cfg["lora_alpha"]) / float(cfg["r"])
        else:
            scale = 1.0

    tensors = load_safetensors_f32(st_path)
    pairs: dict[tuple[int, int], dict[str, np.ndarray]] = {}
    for k, arr in tensors.items():
        m = KEY_RE.search(k)
        if not m:
            raise ValueError(f"Unexpected tensor key: {k}")
        il = int(m.group(1))
        proj = PROJ_MAP[m.group(2)]
        ab = m.group(3)
        pairs.setdefault((il, proj), {})[ab] = arr

    entries = []
    payload = bytearray()
    mask = 0
    max_rank = 0
    max_a_err = 0.0
    max_b_err = 0.0

    for (il, proj) in sorted(pairs.keys()):
        d = pairs[(il, proj)]
        if "A" not in d or "B" not in d:
            raise ValueError(f"Incomplete A/B pair at layer {il} proj {proj}")
        a, b = d["A"], d["B"]
        if a.ndim != 2 or b.ndim != 2 or a.shape[0] != b.shape[1]:
            raise ValueError(f"Shape mismatch at L{il} p{proj}: A={a.shape}, B={b.shape}")
        if not (np.isfinite(a).all() and np.isfinite(b).all()):
            raise ValueError(f"Non-finite values at L{il} p{proj}")
        if il >= 64:
            raise ValueError(f"Layer index {il} exceeds 64-bit mask")

        r, k_dim = a.shape
        n_dim = b.shape[0]
        if r == 0 or r > 256:
            raise ValueError(f"Unsupported rank {r} at L{il} p{proj}")
        a_f16 = np.ascontiguousarray(a.astype("<f2"))
        b_f16 = np.ascontiguousarray(b.astype("<f2"))
        if not (np.isfinite(a_f16).all() and np.isfinite(b_f16).all()):
            raise ValueError(f"FP16 overflow at L{il} p{proj}")

        max_a_err = max(max_a_err, float(np.max(np.abs(a - a_f16.astype(np.float32)))))
        max_b_err = max(max_b_err, float(np.max(np.abs(b - b_f16.astype(np.float32)))))
        max_rank = max(max_rank, r)
        mask |= (1 << il)

        a_off = len(payload)
        payload.extend(a_f16.tobytes())
        if len(payload) & 15:
            payload.extend(b"\x00" * (16 - (len(payload) & 15)))
        b_off = len(payload)
        payload.extend(b_f16.tobytes())
        if len(payload) & 15:
            payload.extend(b"\x00" * (16 - (len(payload) & 15)))

        entries.append((il, proj, n_dim, k_dim, r, 0, a_off, b_off))

    if not entries:
        raise ValueError(f"No attention LoRA tensors found in {st_path}")

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    header = struct.pack(
        "<IIIIfIII",
        MAGIC, VERSION, len(entries), max_rank, float(scale),
        mask & 0xFFFFFFFF, (mask >> 32) & 0xFFFFFFFF, 0,
    )
    table = b"".join(struct.pack("<IIIIIIII", *e) for e in entries)
    with out_path.open("wb") as f:
        f.write(header)
        f.write(table)
        f.write(payload)

    total = len(header) + len(table) + len(payload)
    layers = sorted({e[0] for e in entries})
    print(f"Wrote {out_path} ({total} bytes, {total / 1048576:.2f} MiB)")
    print(f"  entries={len(entries)} layers={layers} max_r={max_rank} scale={scale:.6f} a_err={max_a_err:.3e} b_err={max_b_err:.3e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
