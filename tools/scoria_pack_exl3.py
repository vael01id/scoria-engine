#!/usr/bin/env python3
"""Offline zero-mmap packer for spiritbuun/Qwen4-35B-A3B-EXL3-KFC-3.25bpw -> Scoria format.

Produces:
  1) <out-dir>/exl3_kfc_325_backbone.gguf  (GGUF v3 dense backbone + Q8_0 embed/lm_head + tokenizer,
                                            tagged qwen4exp.exl3=true, reuses existing Shard 2 PLE!)
  2) <out-dir>/experts_exl3_even.scpack    (C: even eids, raw EXL3 16KB-header contiguous blobs)
  3) <odd-dir>/experts_exl3_odd.scpack     (D: odd  eids, raw EXL3 16KB-header contiguous blobs)
  4) <out-dir>/uncensored_overlay.scovl    (8,224 B rank-1 unit writer vector, if --lora-gguf given)

Zero mmap: uses pure open()/seek()/read() on safetensors shards.
"""
import argparse
import json
import os
import struct
import sys
import time
import numpy as np

SC_SCPACK_MAGIC = 0x4B504353
SC_SCPACK_VERSION_EXL3 = 6
SC_SCPACK_EXL3_META_OFF = 131072   # 128 KiB
SC_SCPACK_EXL3_DATA_OFF = 143360   # 140 KiB (4KB-aligned)
SC_TYPE_EXL3 = 33
SC_EXL3_EXP_MAGIC = 0x33584353
SC_EXL3_EXP_HDR_BYTES = 16384
SC_N_LAYERS = 41
SC_N_EXPERTS = 256
SC_OVL_MAGIC = 0x4C564F53  # "SOVL"

GGML_F32 = 0
GGML_Q8_0 = 8
GGML_BF16 = 30

# GGUF KV types
GV_U32 = 4
GV_I32 = 5
GV_F32 = 6
GV_BOOL = 7
GV_STR = 8
GV_ARR = 9
GV_U64 = 10
GV_U16 = 2


def build_mul1_lut() -> np.ndarray:
    idx = np.arange(65536, dtype=np.uint64)
    x = (idx * np.uint64(0x83DCD12D)) & np.uint64(0xFFFFFFFF)
    bsum = (
        (x & np.uint64(0xFF))
        + ((x >> np.uint64(8)) & np.uint64(0xFF))
        + ((x >> np.uint64(16)) & np.uint64(0xFF))
        + ((x >> np.uint64(24)) & np.uint64(0xFF))
    ).astype(np.float64)
    h = 1024.0 + bsum
    k_inv = float(np.uint16(0x1EEE).view(np.float16))
    k_bias = float(np.uint16(0xC931).view(np.float16))
    return (h * k_inv + k_bias).astype(np.float16).astype(np.float32)


def build_had128() -> np.ndarray:
    h = np.ones((1, 1), dtype=np.float32)
    while h.shape[0] < 128:
        h = np.block([[h, h], [h, -h]])
    return h * np.float32(1.0 / np.sqrt(128.0))


def build_tile_perm() -> np.ndarray:
    perm = np.zeros(256, dtype=np.int64)
    for t in range(32):
        for j in range(8):
            r = (t % 4) * 2 + (j & 1) + (8 if (j & 2) else 0)
            c = (t // 4) + (8 if (j & 4) else 0)
            perm[t * 8 + j] = r * 16 + c
    return perm


MUL1_LUT = build_mul1_lut()
HAD128 = build_had128()
TILE_PERM = build_tile_perm()
UNPACK_CACHE = {}


def get_unpack_params(bits2: int):
    if bits2 in UNPACK_CACHE:
        return UNPACK_CACHE[bits2]
    if bits2 % 2 == 0:
        k = bits2 // 2
        d = np.full(256, k, dtype=np.int64)
    else:
        ka = bits2 // 2
        d = np.array([ka + ((0xAAAA >> (i & 15)) & 1) for i in range(256)], dtype=np.int64)
    s = np.cumsum(d)
    r = int(s[-1])
    pos = (s[:, None] - 16 + np.arange(16)[None, :]) % r
    wgt = (1 << np.arange(15, -1, -1)).astype(np.uint32)
    # Build inverse permutation so output is directly in row-major tile order (r, c)
    UNPACK_CACHE[bits2] = (pos, wgt, r)
    return pos, wgt, r


class SafetensorsReader:
    """Zero-mmap reader over sharded safetensors using open()/seek()/read()."""

    def __init__(self, model_dir: str):
        self.dir = model_dir
        with open(os.path.join(model_dir, "model.safetensors.index.json"), "r", encoding="utf-8") as f:
            self.weight_map = json.load(f)["weight_map"]
        self.files = {}
        self.headers = {}
        self.data_off = {}
        for fn in sorted(set(self.weight_map.values())):
            if fn.startswith("ngram"):
                continue
            path = os.path.join(model_dir, fn)
            fh = open(path, "rb")
            hlen = struct.unpack("<Q", fh.read(8))[0]
            hdr = json.loads(fh.read(hlen).decode("utf-8"))
            self.files[fn] = fh
            self.headers[fn] = hdr
            self.data_off[fn] = 8 + hlen

    def close(self):
        for fh in self.files.values():
            fh.close()
        self.files.clear()

    def has(self, name: str) -> bool:
        return name in self.weight_map

    def tensor_info(self, name: str):
        fn = self.weight_map[name]
        meta = self.headers[fn][name]
        return fn, meta["dtype"], tuple(meta["shape"]), meta["data_offsets"]

    def read_raw(self, name: str) -> bytes:
        fn, _dt, _sh, (o0, o1) = self.tensor_info(name)
        fh = self.files[fn]
        fh.seek(self.data_off[fn] + o0)
        buf = fh.read(o1 - o0)
        if len(buf) != (o1 - o0):
            raise IOError(f"Short read for {name}: got {len(buf)} expected {o1 - o0}")
        return buf

    def read_raw_slice_rows(self, name: str, row0: int, nrows: int) -> bytes:
        fn, dt, shape, (o0, _o1) = self.tensor_info(name)
        esz = {"BF16": 2, "F16": 2, "I16": 2, "F32": 4, "I32": 4}[dt]
        row_elems = 1
        for d in shape[1:]:
            row_elems *= d
        rb = row_elems * esz
        fh = self.files[fn]
        fh.seek(self.data_off[fn] + o0 + row0 * rb)
        return fh.read(nrows * rb)

    def read_f32(self, name: str) -> np.ndarray:
        _fn, dt, shape, _offs = self.tensor_info(name)
        raw = self.read_raw(name)
        if dt == "F32":
            return np.frombuffer(raw, dtype=np.float32).copy().reshape(shape)
        if dt == "F16":
            return np.frombuffer(raw, dtype=np.float16).astype(np.float32).reshape(shape)
        if dt == "BF16":
            u16 = np.frombuffer(raw, dtype=np.uint16)
            return (u16.astype(np.uint32) << 16).view(np.float32).reshape(shape)
        raise ValueError(f"Unsupported dtype {dt} for {name}")

    def decode_exl3_tiles_chunk(self, raw_tiles_i16: np.ndarray, bits2: int) -> np.ndarray:
        """(kt, nt, 8*bits2) uint16 -> (kt*16, nt*16) float32 W_hat (unrotated)."""
        kt, nt, w16 = raw_tiles_i16.shape
        pos, wgt, _r = get_unpack_params(bits2)
        flat = raw_tiles_i16.reshape(-1, w16).view(np.uint16).astype(np.uint32)
        n_tiles = flat.shape[0]
        u32 = flat[:, 0::2] | (flat[:, 1::2] << 16)
        be = u32.astype(">u4").view(np.uint8).reshape(n_tiles, w16 * 2)
        out_w = np.empty((n_tiles, 256), dtype=np.float32)
        chunk = 1024
        for i in range(0, n_tiles, chunk):
            bits = np.unpackbits(be[i:i + chunk], axis=1)
            idx = (bits[:, pos].astype(np.uint32) * wgt).sum(axis=-1)
            out_w[i:i + chunk, TILE_PERM] = MUL1_LUT[idx]
        return out_w.reshape(kt, nt, 16, 16).transpose(0, 2, 1, 3).reshape(kt * 16, nt * 16)

    def read_exl3_nk_f32(self, prefix: str) -> np.ndarray:
        """Decode EXL3 matrix prefix -> float32 [N, K] (GGUF row-major)."""
        suh = self.read_f32(prefix + ".suh")
        svh = self.read_f32(prefix + ".svh")
        _fn, _dt, shape, _offs = self.tensor_info(prefix + ".trellis")
        kt, nt, w16 = shape
        assert w16 % 8 == 0
        bits2 = w16 // 8
        raw = np.frombuffer(self.read_raw(prefix + ".trellis"), dtype=np.int16).reshape(kt, nt, w16)
        w = self.decode_exl3_tiles_chunk(raw, bits2)
        k_dim, n_dim = kt * 16, nt * 16
        # H128 along K (rows) and along N (cols)
        w = (HAD128 @ w.reshape(k_dim // 128, 128, n_dim)).reshape(k_dim, n_dim)
        w = (w.reshape(k_dim, n_dim // 128, 128) @ HAD128).reshape(k_dim, n_dim)
        w *= suh[:, None]
        w *= svh[None, :]
        return np.ascontiguousarray(w.T, dtype=np.float32)

    def read_matrix_f32(self, prefix: str) -> np.ndarray:
        """Handles either EXL3 (prefix.trellis) or raw weight (prefix.weight)."""
        if self.has(prefix + ".trellis"):
            return self.read_exl3_nk_f32(prefix)
        return self.read_f32(prefix + ".weight")


def f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    u32 = np.ascontiguousarray(arr, dtype=np.float32).view(np.uint32)
    # Round-to-nearest-even
    lsb = (u32 >> 16) & 1
    u32 = u32 + (0x7FFF + lsb)
    return (u32 >> 16).astype(np.uint16)


def quantize_q8_0(arr: np.ndarray) -> bytes:
    """Vectorized GGML Q8_0 (32 weights -> f16 d + int8[32] = 34 B)."""
    a = np.ascontiguousarray(arr, dtype=np.float32)
    assert a.size % 32 == 0
    blocks = a.reshape(-1, 32)
    amax = np.abs(blocks).max(axis=1)
    d = (amax / 127.0).astype(np.float16)
    df = d.astype(np.float32)
    inv_d = np.where(df > 0.0, 1.0 / np.where(df > 0.0, df, 1.0), 0.0)
    q = np.clip(np.rint(blocks * inv_d[:, None]), -127, 127).astype(np.int8)
    out = np.empty((blocks.shape[0], 34), dtype=np.uint8)
    out[:, :2] = d.view(np.uint8).reshape(-1, 2)
    out[:, 2:] = q.view(np.uint8)
    return out.tobytes()


def perm32_dst(h: int) -> int:
    return (h & 1) * 16 + (h >> 1)


def perm32_rows(mat: np.ndarray, head_dim: int) -> np.ndarray:
    out = np.empty_like(mat)
    for h in range(32):
        hd = perm32_dst(h)
        out[hd * head_dim:(hd + 1) * head_dim] = mat[h * head_dim:(h + 1) * head_dim]
    return out


def perm32_cols(mat: np.ndarray, head_dim: int) -> np.ndarray:
    out = np.empty_like(mat)
    for h in range(32):
        hd = perm32_dst(h)
        out[:, hd * head_dim:(hd + 1) * head_dim] = mat[:, h * head_dim:(h + 1) * head_dim]
    return out


class GGUFWriter:
    def __init__(self, path: str, align: int = 32):
        self.path = path
        self.align = align
        self.kvs = []
        self.tensors = []  # (name, dims_gguf, gtype, payload_len, writer_fn)

    @staticmethod
    def _pack_str(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    def add_kv(self, key: str, vtype: int, val):
        self.kvs.append((key, vtype, val))

    def _encode_kv_val(self, vtype: int, val) -> bytes:
        if vtype == GV_STR:
            return self._pack_str(val)
        if vtype == GV_U32:
            return struct.pack("<I", val)
        if vtype == GV_I32:
            return struct.pack("<i", val)
        if vtype == GV_U16:
            return struct.pack("<H", val)
        if vtype == GV_U64:
            return struct.pack("<Q", val)
        if vtype == GV_F32:
            return struct.pack("<f", val)
        if vtype == GV_BOOL:
            return struct.pack("<B", 1 if val else 0)
        if vtype == GV_ARR:
            et, items = val
            hdr = struct.pack("<IQ", et, len(items))
            if et == GV_STR:
                return hdr + b"".join(self._pack_str(x) for x in items)
            if et == GV_I32:
                return hdr + np.asarray(items, dtype=np.int32).tobytes()
            if et == GV_U32:
                return hdr + np.asarray(items, dtype=np.uint32).tobytes()
            if et == GV_U64:
                return hdr + np.asarray(items, dtype=np.uint64).tobytes()
            raise ValueError(f"Unsupported array elem type {et}")
        raise ValueError(f"Unsupported kv type {vtype}")

    def add_tensor_bytes(self, name: str, dims_gguf: tuple, gtype: int, data: bytes):
        self.tensors.append((name, dims_gguf, gtype, len(data), lambda f, d=data: f.write(d)))

    def add_tensor_stream(self, name: str, dims_gguf: tuple, gtype: int, nbytes: int, write_fn):
        self.tensors.append((name, dims_gguf, gtype, nbytes, write_fn))

    def write(self):
        # Compute aligned relative offsets
        offs = []
        cur = 0
        for _n, _d, _t, nb, _fn in self.tensors:
            offs.append(cur)
            cur += nb
            rem = cur % self.align
            if rem:
                cur += self.align - rem

        with open(self.path, "wb") as f:
            f.write(b"GGUF")
            f.write(struct.pack("<IQQ", 3, len(self.tensors), len(self.kvs)))
            for k, vt, v in self.kvs:
                f.write(self._pack_str(k))
                f.write(struct.pack("<I", vt))
                f.write(self._encode_kv_val(vt, v))
            for (name, dims, gtype, _nb, _fn), rel_off in zip(self.tensors, offs):
                f.write(self._pack_str(name))
                f.write(struct.pack("<I", len(dims)))
                for d in dims:
                    f.write(struct.pack("<Q", d))
                f.write(struct.pack("<IQ", gtype, rel_off))
            pos = f.tell()
            rem = pos % self.align
            if rem:
                f.write(b"\x00" * (self.align - rem))
            data_start = f.tell()
            for (name, _d, _t, nb, fn), rel_off in zip(self.tensors, offs):
                assert f.tell() == data_start + rel_off, f"offset mismatch at {name}"
                fn(f)
                rem = nb % self.align
                if rem:
                    f.write(b"\x00" * (self.align - rem))


def populate_qwen4_kvs(gw: GGUFWriter, model_dir: str):
    with open(os.path.join(model_dir, "config.json"), "r", encoding="utf-8") as f:
        cfg = json.load(f)
    tc = cfg["text_config"]
    with open(os.path.join(model_dir, "tokenizer.json"), "r", encoding="utf-8") as f:
        tj = json.load(f)
    chat_tpl = ""
    tpl_path = os.path.join(model_dir, "chat_template.jinja")
    if os.path.exists(tpl_path):
        with open(tpl_path, "r", encoding="utf-8") as f:
            chat_tpl = f.read()

    # Exact 41-layer arrays (40 trunk + 1 MTP QSA)
    recr = [1 if lt == "linear_attention" else 0 for lt in tc["layer_types"]] + [0]
    crat = [0 if r else int(tc["indexer_compress_ratio"]) for r in recr]
    ple_layers = [int(x) - 1 for x in tc["ple_layer_ids"]]

    gw.add_kv("general.architecture", GV_STR, "qwen4exp")
    gw.add_kv("general.type", GV_STR, "model")
    gw.add_kv("general.name", GV_STR, "Qwen4-35B-A3B-EXL3-KFC-3.25bpw")
    gw.add_kv("general.alignment", GV_U32, 32)
    gw.add_kv("qwen4exp.exl3", GV_BOOL, True)
    gw.add_kv("qwen4exp.block_count", GV_U32, 41)
    gw.add_kv("qwen4exp.context_length", GV_U32, int(tc["max_position_embeddings"]))
    gw.add_kv("qwen4exp.embedding_length", GV_U32, int(tc["hidden_size"]))
    gw.add_kv("qwen4exp.attention.head_count", GV_U32, int(tc["num_attention_heads"]))
    gw.add_kv("qwen4exp.attention.head_count_kv", GV_U32, int(tc["num_key_value_heads"]))
    gw.add_kv("qwen4exp.rope.dimension_sections", GV_ARR, (GV_I32, [11, 11, 10, 0]))
    gw.add_kv("qwen4exp.rope.freq_base", GV_F32, 10000000.0)
    gw.add_kv("qwen4exp.attention.layer_norm_rms_epsilon", GV_F32, float(tc["rms_norm_eps"]))
    gw.add_kv("qwen4exp.expert_count", GV_U32, int(tc["num_experts"]))
    gw.add_kv("qwen4exp.expert_used_count", GV_U32, int(tc["num_experts_per_tok"]))
    gw.add_kv("qwen4exp.attention.key_length", GV_U32, int(tc["head_dim"]))
    gw.add_kv("qwen4exp.attention.value_length", GV_U32, int(tc["head_dim"]))
    gw.add_kv("qwen4exp.expert_feed_forward_length", GV_U32, int(tc["moe_intermediate_size"]))
    gw.add_kv("qwen4exp.expert_shared_feed_forward_length", GV_U32, int(tc["shared_expert_intermediate_size"]))
    gw.add_kv("qwen4exp.nextn_predict_layers", GV_U32, int(tc["mtp_num_hidden_layers"]))
    gw.add_kv("qwen4exp.ssm.conv_kernel", GV_U32, int(tc["linear_conv_kernel_dim"]))
    gw.add_kv("qwen4exp.ssm.state_size", GV_U32, int(tc["linear_key_head_dim"]))
    gw.add_kv("qwen4exp.ssm.group_count", GV_U32, int(tc["linear_num_key_heads"]))
    gw.add_kv("qwen4exp.ssm.time_step_rank", GV_U32, int(tc["linear_num_value_heads"]))
    gw.add_kv("qwen4exp.ssm.inner_size", GV_U32, int(tc["linear_num_value_heads"] * tc["linear_value_head_dim"]))
    gw.add_kv("qwen4exp.attention.recurrent_layers", GV_ARR, (GV_BOOL, [bool(v) for v in recr]))
    gw.add_kv("qwen4exp.full_attention_interval", GV_U32, int(tc["full_attention_interval"]))
    gw.add_kv("qwen4exp.rope.dimension_count", GV_U32, 64)
    gw.add_kv("qwen4exp.hyper_connection.count", GV_U32, int(tc["hc_count"]))
    gw.add_kv("qwen4exp.hyper_connection.low_rank", GV_U32, int(tc["hc_lowrank"]))
    gw.add_kv("qwen4exp.attention.indexer.head_count", GV_U32, int(tc["indexer_n_heads"]))
    gw.add_kv("qwen4exp.attention.indexer.key_length", GV_U32, int(tc["indexer_head_dim"]))
    gw.add_kv("qwen4exp.attention.indexer.top_k", GV_U32, int(tc["indexer_budget"]))
    gw.add_kv("qwen4exp.attention.compress_ratios", GV_ARR, (GV_I32, crat))
    gw.add_kv("qwen4exp.ple.layers", GV_ARR, (GV_I32, ple_layers))
    gw.add_kv("qwen4exp.ple.ngram_size", GV_U32, int(tc["ngram_size"]))
    gw.add_kv("qwen4exp.ple.heads_per_ngram", GV_U32, int(tc["heads_per_ngram"]))
    gw.add_kv("qwen4exp.ple.conv_kernel", GV_U32, int(tc["ple_conv_kernel_size"]))
    gw.add_kv("qwen4exp.ple.eos_token_id", GV_U32, int(tc["eos_token_id"]))
    gw.add_kv("qwen4exp.ple.image_token_id", GV_U32, int(cfg.get("image_token_id", 248056)))
    gw.add_kv("qwen4exp.embedding_length_per_layer_input", GV_U32, 128)
    gw.add_kv("qwen4exp.ple.layer_multipliers", GV_ARR, (GV_U64, [23703573157769, 20109073645365, 8052911324071]))
    gw.add_kv("qwen4exp.ple.head_offsets", GV_ARR, (GV_U64, [
        0, 10000019, 20000098, 30000201, 40000322, 50000461, 60000602, 70000771,
        80000960, 90001183, 100001412, 110001659, 120001912, 130002173, 140002444, 150002747
    ]))
    gw.add_kv("qwen4exp.ple.head_vocab_sizes", GV_ARR, (GV_U64, [
        10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189,
        10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339
    ]))

    # Tokenizer from tokenizer.json
    vocab_size = int(tc["vocab_size"])  # 248320
    toks = [f"[PAD{i}]" for i in range(vocab_size)]
    ttypes = [5] * vocab_size
    for tok_str, tid in tj["model"]["vocab"].items():
        toks[tid] = tok_str
        ttypes[tid] = 1
    for at in tj.get("added_tokens", []):
        tid = int(at["id"])
        toks[tid] = at["content"]
        ttypes[tid] = 3 if at.get("special", True) else 4
    merges = tj["model"]["merges"]
    if merges and isinstance(merges[0], list):
        merges = [" ".join(m) for m in merges]

    gw.add_kv("tokenizer.ggml.model", GV_STR, "gpt2")
    gw.add_kv("tokenizer.ggml.pre", GV_STR, "qwen4")
    gw.add_kv("tokenizer.ggml.eos_token_id", GV_U32, 248046)
    gw.add_kv("tokenizer.ggml.bos_token_id", GV_U32, 248044)
    gw.add_kv("tokenizer.ggml.padding_token_id", GV_U32, 248044)
    gw.add_kv("tokenizer.ggml.add_bos_token", GV_BOOL, False)
    gw.add_kv("tokenizer.ggml.add_eos_token", GV_BOOL, False)
    gw.add_kv("tokenizer.ggml.clean_spaces", GV_BOOL, False)
    gw.add_kv("tokenizer.ggml.tokens", GV_ARR, (GV_STR, toks))
    gw.add_kv("tokenizer.ggml.token_type", GV_ARR, (GV_I32, ttypes))
    gw.add_kv("tokenizer.ggml.merges", GV_ARR, (GV_STR, merges))
    if chat_tpl:
        gw.add_kv("tokenizer.chat_template", GV_STR, chat_tpl)
    gw.add_kv("split.no", GV_U16, 0)
    gw.add_kv("split.count", GV_U16, 2)
    gw.add_kv("split.tensors.count", GV_I32, 0)  # updated before write


def write_backbone_gguf(st: SafetensorsReader, model_dir: str, out_path: str):
    t0 = time.time()
    gw = GGUFWriter(out_path)
    populate_qwen4_kvs(gw, model_dir)

    def add_q8(name: str, arr: np.ndarray):
        n, k = arr.shape
        assert k % 32 == 0
        gw.add_tensor_bytes(name, (k, n), GGML_Q8_0, quantize_q8_0(arr))

    def add_f32(name: str, arr: np.ndarray):
        a = np.ascontiguousarray(arr, dtype=np.float32)
        dims = tuple(reversed(a.shape))
        gw.add_tensor_bytes(name, dims, GGML_F32, a.tobytes())

    def add_bf16(name: str, arr: np.ndarray):
        a = np.ascontiguousarray(arr, dtype=np.float32)
        dims = tuple(reversed(a.shape))
        gw.add_tensor_bytes(name, dims, GGML_BF16, f32_to_bf16_u16(a).tobytes())

    # 1. Stream token_embd.weight [248320, 2048] BF16 -> Q8_0 (chunked!)
    vocab, hidden = 248320, 2048
    emb_bytes = vocab * (hidden // 32) * 34

    def write_embed(f):
        chunk = 4096
        for r0 in range(0, vocab, chunk):
            nr = min(chunk, vocab - r0)
            raw = st.read_raw_slice_rows("model.language_model.embed_tokens.weight", r0, nr)
            u16 = np.frombuffer(raw, dtype=np.uint16)
            f32 = (u16.astype(np.uint32) << 16).view(np.float32).reshape(nr, hidden)
            f.write(quantize_q8_0(f32))

    gw.add_tensor_stream("token_embd.weight", (hidden, vocab), GGML_Q8_0, emb_bytes, write_embed)

    # 2. Stream lm_head (K=8 EXL3) -> output.weight [248320, 2048] Q8_0 (chunked by 128-row H128 blocks!)
    lm_bytes = emb_bytes

    def write_lm_head(f):
        suh = st.read_f32("lm_head.suh")          # [2048]
        svh = st.read_f32("lm_head.svh")          # [248320]
        fn, _dt, shape, (o0, _o1) = st.tensor_info("lm_head.trellis")
        kt, nt, w16 = shape  # [128, 15520, 128]
        assert kt == 128 and nt * 16 == vocab and w16 == 128
        bits2 = w16 // 8  # 16
        fh = st.files[fn]
        row_stride_bytes = nt * w16 * 2
        # Process 8 n-tiles (= 128 output cols) at a time? No: tile array is [kt, nt, w16].
        # Process 128 output cols (= 8 n-tiles) across all kt=128 rows:
        # Read 128 rows? Wait: reading 1024-col blocks by seeking per kt is 128 seeks * 243 = 31K seeks -> fast on NVMe!
        # Better: process 1024 output cols (= 64 n-tiles) at a time (25 iterations * 128 seeks = 3,200 seeks!).
        blk_nt = 64  # 1024 output cols per chunk
        pos_u, wgt_u, _r = get_unpack_params(bits2)
        for nt0 in range(0, nt, blk_nt):
            cnt_nt = min(blk_nt, nt - nt0)
            chunk_i16 = np.empty((kt, cnt_nt, w16), dtype=np.int16)
            bytes_per_kt_slice = cnt_nt * w16 * 2
            for r_kt in range(kt):
                fh.seek(st.data_off[fn] + o0 + r_kt * row_stride_bytes + nt0 * w16 * 2)
                chunk_i16[r_kt] = np.frombuffer(fh.read(bytes_per_kt_slice), dtype=np.int16).reshape(cnt_nt, w16)
            w = st.decode_exl3_tiles_chunk(chunk_i16, bits2)  # [2048, cnt_nt*16]
            n_c = cnt_nt * 16
            w = (HAD128 @ w.reshape(hidden // 128, 128, n_c)).reshape(hidden, n_c)
            w = (w.reshape(hidden, n_c // 128, 128) @ HAD128).reshape(hidden, n_c)
            w *= suh[:, None]
            w *= svh[nt0 * 16:(nt0 + cnt_nt) * 16][None, :]
            f.write(quantize_q8_0(np.ascontiguousarray(w.T, dtype=np.float32)))

    gw.add_tensor_stream("output.weight", (hidden, vocab), GGML_Q8_0, lm_bytes, write_lm_head)

    # 3. Top-level HC mixer
    add_f32("output_hc_norm.weight", st.read_f32("model.language_model.hyper_connection_mixer.hc_norm.weight") + 1.0)
    add_q8("output_hc_down.weight", st.read_f32("model.language_model.hyper_connection_mixer.input_mix_weight_down.weight"))
    add_q8("output_hc_up.weight", st.read_f32("model.language_model.hyper_connection_mixer.input_mix_weight_up.weight"))

    # 4. Layers 0..39 + Layer 40 (MTP)
    for L in range(SC_N_LAYERS):
        is_mtp = (L == 40)
        is_full = is_mtp or ((L % 4) == 3)
        hp = "mtp.layers.0." if is_mtp else f"model.language_model.layers.{L}."
        gp = f"blk.{L}."
        if L % 10 == 0 or is_mtp:
            print(f"  [backbone] layer {L}/40 ({time.time() - t0:.1f}s)", flush=True)

        # HC attn & ffn
        for hf_hc, gg_hc in [("attn_hyper_connection", "hc_attn"), ("mlp_hyper_connection", "hc_ffn")]:
            add_f32(gp + gg_hc + "_norm.weight", st.read_f32(hp + hf_hc + ".hc_norm.weight") + 1.0)
            dn = st.read_f32(hp + hf_hc + ".input_mix_weight_down.weight")
            inj = st.read_f32(hp + hf_hc + ".block_inject_weight.weight")
            add_q8(gp + gg_hc + "_down_inject.weight", np.vstack([dn, inj]))
            add_q8(gp + gg_hc + "_up.weight", st.read_f32(hp + hf_hc + ".input_mix_weight_up.weight"))

        # Router & shared expert
        add_f32(gp + "ffn_gate_inp.weight", st.read_f32(hp + "mlp.gate.weight"))
        add_f32(gp + "ffn_gate_inp_shexp.weight", st.read_f32(hp + "mlp.shared_expert_gate.weight").reshape(-1))
        add_q8(gp + "ffn_gate_shexp.weight", st.read_matrix_f32(hp + "mlp.shared_expert.gate_proj"))
        add_q8(gp + "ffn_up_shexp.weight", st.read_matrix_f32(hp + "mlp.shared_expert.up_proj"))
        add_q8(gp + "ffn_down_shexp.weight", st.read_matrix_f32(hp + "mlp.shared_expert.down_proj"))

        if not is_full:
            wqkv = st.read_matrix_f32(hp + "linear_attn.in_proj_qkv")  # [8192, 2048]
            wqkv[4096:8192] = perm32_rows(wqkv[4096:8192], 128)
            wz = perm32_rows(st.read_matrix_f32(hp + "linear_attn.in_proj_z"), 128)
            add_q8(gp + "attn_qkv_gate.weight", np.vstack([wqkv, wz]))

            wo = perm32_cols(st.read_matrix_f32(hp + "linear_attn.out_proj"), 128)
            add_q8(gp + "ssm_out.weight", wo)

            # CRITICAL: beta FIRST [0..31], alpha SECOND [32..63]!
            pb = perm32_rows(st.read_f32(hp + "linear_attn.in_proj_b.weight"), 1)
            pa = perm32_rows(st.read_f32(hp + "linear_attn.in_proj_a.weight"), 1)
            add_q8(gp + "ssm_beta_alpha.weight", np.vstack([pb, pa]))

            alog = perm32_rows(st.read_f32(hp + "linear_attn.A_log").reshape(-1), 1)
            add_f32(gp + "ssm_a", -np.exp(alog))
            add_f32(gp + "ssm_dt.bias", perm32_rows(st.read_f32(hp + "linear_attn.dt_bias").reshape(-1), 1))

            conv = st.read_f32(hp + "linear_attn.conv1d.weight").reshape(8192, 4)
            conv[4096:8192] = perm32_rows(conv[4096:8192], 128)
            add_f32(gp + "ssm_conv1d.weight", conv)

            # CRITICAL: linear_attn.norm is RAW gamma (NO +1.0!)
            add_f32(gp + "ssm_norm.weight", st.read_f32(hp + "linear_attn.norm.weight").reshape(-1))
        else:
            add_q8(gp + "attn_q.weight", st.read_matrix_f32(hp + "self_attn.q_proj"))
            add_q8(gp + "attn_k.weight", st.read_matrix_f32(hp + "self_attn.k_proj"))
            add_q8(gp + "attn_v.weight", st.read_matrix_f32(hp + "self_attn.v_proj"))
            add_q8(gp + "attn_output.weight", st.read_matrix_f32(hp + "self_attn.o_proj"))
            add_f32(gp + "attn_q_norm.weight", st.read_f32(hp + "self_attn.q_norm.weight").reshape(-1) + 1.0)
            add_f32(gp + "attn_k_norm.weight", st.read_f32(hp + "self_attn.k_norm.weight").reshape(-1) + 1.0)

            iqk = st.read_matrix_f32(hp + "self_attn.indexer.index_qk_proj")  # [640, 2048]
            add_bf16(gp + "indexer.q_proj.weight", iqk[:512])
            add_bf16(gp + "indexer.k_proj.weight", iqk[512:640])
            add_f32(gp + "indexer.q_norm.weight", st.read_f32(hp + "self_attn.indexer.q_layernorm.weight").reshape(-1) + 1.0)
            add_f32(gp + "indexer.k_norm.weight", st.read_f32(hp + "self_attn.indexer.k_layernorm.weight").reshape(-1) + 1.0)

        if L == 1:
            add_q8(gp + "ple_key.weight", st.read_matrix_f32(hp + "ple.key_proj"))
            add_q8(gp + "ple_value.weight", st.read_matrix_f32(hp + "ple.value_proj"))
            add_f32(gp + "ple_norm_key.weight", st.read_f32(hp + "ple.norm_key.weight").reshape(-1) + 1.0)
            add_f32(gp + "ple_norm_query.weight", st.read_f32(hp + "ple.norm_query.weight").reshape(-1) + 1.0)
            add_f32(gp + "ple_norm_conv.weight", st.read_f32(hp + "ple.norm_conv.weight").reshape(-1) + 1.0)
            pconv = st.read_f32(hp + "ple.conv1d.weight").reshape(8192, 4)
            add_bf16(gp + "ple_conv1d.weight", pconv)

        if is_mtp:
            add_f32(gp + "nextn.enorm.weight", st.read_f32("mtp.pre_fc_norm_embedding.weight").reshape(-1) + 1.0)
            add_f32(gp + "nextn.hnorm.weight", st.read_f32("mtp.pre_fc_norm_hidden.weight").reshape(-1) + 1.0)
            add_f32(gp + "nextn.hc_head_norm.weight", st.read_f32("mtp.hyper_connection_mixer.hc_norm.weight").reshape(-1) + 1.0)
            add_q8(gp + "nextn.hc_head_down.weight", st.read_f32("mtp.hyper_connection_mixer.input_mix_weight_down.weight"))
            add_q8(gp + "nextn.hc_head_up.weight", st.read_f32("mtp.hyper_connection_mixer.input_mix_weight_up.weight"))
            fe = st.read_matrix_f32("mtp.fc_embedding")  # [2048, 2048]
            fh = st.read_matrix_f32("mtp.fc_hidden")     # [2048, 2048]
            add_q8(gp + "nextn.eh_proj.weight", np.hstack([fe, fh]))  # [2048, 4096] -> GGUF (4096, 2048)

    # Update split.tensors.count (+1 for Shard 2 PLE tensor)
    for i, (k, vt, _v) in enumerate(gw.kvs):
        if k == "split.tensors.count":
            gw.kvs[i] = (k, vt, len(gw.tensors) + 1)
            break

    print(f"  [backbone] writing {len(gw.tensors)} tensors to {out_path}...", flush=True)
    gw.write()
    print(f"  [backbone] DONE in {time.time() - t0:.1f}s ({os.path.getsize(out_path) / 1e9:.3f} GB)", flush=True)


def write_expert_stripes(st: SafetensorsReader, even_path: str, odd_path: str):
    t0 = time.time()
    os.makedirs(os.path.dirname(even_path), exist_ok=True)
    os.makedirs(os.path.dirname(odd_path), exist_ok=True)
    paths = [even_path, odd_path]
    bits2_meta = np.zeros((SC_N_LAYERS, SC_N_EXPERTS), dtype=np.uint8)
    off_tab = [np.full((SC_N_LAYERS, SC_N_EXPERTS), np.uint64(0xFFFFFFFFFFFFFFFF), dtype=np.uint64) for _ in range(2)]
    len_tab = [np.zeros((SC_N_LAYERS, SC_N_EXPERTS), dtype=np.uint32) for _ in range(2)]
    n_stored = [0, 0]

    # Collect bitrates first
    for il in range(SC_N_LAYERS):
        hp = "mtp.layers.0." if il == 40 else f"model.language_model.layers.{il}."
        for eid in range(SC_N_EXPERTS):
            ep = f"{hp}mlp.experts.{eid}."
            _, _, sg, _ = st.tensor_info(ep + "gate_proj.trellis")
            _, _, su, _ = st.tensor_info(ep + "up_proj.trellis")
            _, _, sd, _ = st.tensor_info(ep + "down_proj.trellis")
            b2_g = sg[2] // 8
            b2_u = su[2] // 8
            b2_d = sd[2] // 8
            assert b2_g == b2_u, f"gate/up bpw mismatch at L{il}E{eid}: {b2_g} vs {b2_u}"
            assert b2_g in (4, 5, 6, 7, 8, 10) and b2_d in (4, 5, 6, 7, 8, 10), f"unexpected b2 at L{il}E{eid}: {b2_g},{b2_d}"
            bits2_meta[il, eid] = (b2_g << 4) | b2_d

    # Stream blobs to even/odd stripes
    for p in range(2):
        with open(paths[p], "wb") as f:
            f.write(b"\x00" * SC_SCPACK_EXL3_DATA_OFF)
            cur = SC_SCPACK_EXL3_DATA_OFF
            for il in range(SC_N_LAYERS):
                hp = "mtp.layers.0." if il == 40 else f"model.language_model.layers.{il}."
                for eid in range(p, SC_N_EXPERTS, 2):
                    ep = f"{hp}mlp.experts.{eid}."
                    b2_byte = int(bits2_meta[il, eid])
                    b2_gu = b2_byte >> 4
                    b2_dn = b2_byte & 0x0F
                    sz_gu = b2_gu * 65536
                    sz_dn = b2_dn * 65536
                    tot = SC_EXL3_EXP_HDR_BYTES + 2 * sz_gu + sz_dn
                    assert (cur & 4095) == 0 and (tot & 4095) == 0

                    hdr = bytearray(SC_EXL3_EXP_HDR_BYTES)
                    hdr[0:4096] = st.read_raw(ep + "gate_proj.suh")
                    hdr[4096:5120] = st.read_raw(ep + "gate_proj.svh")
                    hdr[5120:9216] = st.read_raw(ep + "up_proj.suh")
                    hdr[9216:10240] = st.read_raw(ep + "up_proj.svh")
                    hdr[10240:11264] = st.read_raw(ep + "down_proj.suh")
                    hdr[11264:15360] = st.read_raw(ep + "down_proj.svh")
                    struct.pack_into("<IIII", hdr, 15360, SC_EXL3_EXP_MAGIC, b2_gu, b2_dn, tot)
                    f.write(hdr)
                    gt = st.read_raw(ep + "gate_proj.trellis")
                    ut = st.read_raw(ep + "up_proj.trellis")
                    dt = st.read_raw(ep + "down_proj.trellis")
                    assert len(gt) == sz_gu and len(ut) == sz_gu and len(dt) == sz_dn
                    f.write(gt)
                    f.write(ut)
                    f.write(dt)
                    off_tab[p][il, eid] = cur
                    len_tab[p][il, eid] = tot
                    cur += tot
                    n_stored[p] += 1
                if il % 10 == 0 or il == 40:
                    print(f"  [stripe p={p}] layer {il}/40 cur={cur / 1e9:.3f} GB ({time.time() - t0:.1f}s)", flush=True)

            # Write header at 0 and bits2_meta at SC_SCPACK_EXL3_META_OFF
            f.seek(0)
            # sc_scpack_hdr_t: 4+4+4+4+4+4+16 + 41*256*8 + 41*256*4 = 125992 B
            f.write(struct.pack("<IIIIIIQQ",
                                SC_SCPACK_MAGIC, SC_SCPACK_VERSION_EXL3,
                                SC_N_LAYERS, SC_N_EXPERTS, p, n_stored[p],
                                SC_TYPE_EXL3, SC_SCPACK_EXL3_META_OFF))
            f.write(off_tab[p].tobytes())
            f.write(len_tab[p].tobytes())
            f.seek(SC_SCPACK_EXL3_META_OFF)
            f.write(bits2_meta.tobytes())
    print(f"  [stripes] DONE even={os.path.getsize(even_path)/1e9:.3f}GB odd={os.path.getsize(odd_path)/1e9:.3f}GB in {time.time() - t0:.1f}s", flush=True)


def extract_writer_overlay(lora_gguf_path: str, out_scovl_path: str):
    if not lora_gguf_path or not os.path.exists(lora_gguf_path):
        print(f"  [overlay] skipped (not found: {lora_gguf_path})")
        return
    with open(lora_gguf_path, "rb") as f:
        magic = f.read(4)
        assert magic == b"GGUF", f"not GGUF: {lora_gguf_path}"
        _ver, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))

        def rstr():
            return f.read(struct.unpack("<Q", f.read(8))[0]).decode("utf-8", "replace")

        def skip_kv(vt):
            sz = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
            if vt in sz:
                f.read(sz[vt])
            elif vt == 8:
                rstr()
            elif vt == 9:
                et, cnt = struct.unpack("<IQ", f.read(12))
                for _ in range(cnt):
                    skip_kv(et)
            else:
                raise ValueError(vt)

        for _ in range(n_kv):
            rstr()
            skip_kv(struct.unpack("<I", f.read(4))[0])

        tensors = []
        for _ in range(n_tensors):
            name = rstr()
            nd = struct.unpack("<I", f.read(4))[0]
            dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
            tt, off = struct.unpack("<IQ", f.read(12))
            tensors.append((name, dims, tt, off))
        data_start = (f.tell() + 31) & ~31

        r_ref = None
        min_cos = 1.0
        n_b = 0
        for name, dims, tt, off in tensors:
            if ".lora_b" not in name:
                continue
            f.seek(data_start + off)
            n_el = 1
            for d in dims:
                n_el *= d
            if tt == 0:
                arr = np.frombuffer(f.read(n_el * 4), dtype=np.float32).copy()
            elif tt == 1:
                arr = np.frombuffer(f.read(n_el * 2), dtype=np.float16).astype(np.float32)
            elif tt == 30:
                u16 = np.frombuffer(f.read(n_el * 2), dtype=np.uint16)
                arr = (u16.astype(np.uint32) << 16).view(np.float32)
            else:
                raise ValueError(f"Unexpected lora_b dtype {tt} in {name}")
            if arr.size == 2048:
                vec = arr
            elif arr.size % 2048 == 0 and dims[-1] == 2048:
                vec = arr.reshape(-1, 2048)[0]
            else:
                continue
            norm = float(np.linalg.norm(vec))
            if norm < 1e-8:
                continue
            u = vec / norm
            if r_ref is None:
                r_ref = u
            else:
                c = abs(float(np.dot(r_ref, u)))
                if c < min_cos:
                    min_cos = c
            n_b += 1

    if r_ref is None:
        raise RuntimeError(f"No valid lora_b[2048] found in {lora_gguf_path}")
    print(f"  [overlay] checked {n_b} lora_b writers: min |cos| = {min_cos:.8f}", flush=True)
    if min_cos < 0.9999:
        raise RuntimeError(f"lora_b vectors are NOT collinear (min |cos|={min_cos})")
    r_f32 = np.ascontiguousarray(r_ref, dtype=np.float32)
    with open(out_scovl_path, "wb") as f:
        f.write(struct.pack("<IIIfIIII", SC_OVL_MAGIC, 1, 2048, 1.8, 0, 0, 0, 0))
        f.write(r_f32.tobytes())
    print(f"  [overlay] wrote {out_scovl_path} ({os.path.getsize(out_scovl_path)} B)", flush=True)


def dequant_gguf_tensor(path: str, target_name: str):
    with open(path, "rb") as f:
        assert f.read(4) == b"GGUF"
        _ver, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))

        def rstr():
            return f.read(struct.unpack("<Q", f.read(8))[0]).decode("utf-8", "replace")

        def skip(vt):
            sz = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
            if vt in sz:
                f.read(sz[vt])
            elif vt == 8:
                rstr()
            elif vt == 9:
                et, cnt = struct.unpack("<IQ", f.read(12))
                for _ in range(cnt):
                    skip(et)

        for _ in range(n_kv):
            rstr()
            skip(struct.unpack("<I", f.read(4))[0])
        hit = None
        for _ in range(n_tensors):
            name = rstr()
            nd = struct.unpack("<I", f.read(4))[0]
            dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
            tt, off = struct.unpack("<IQ", f.read(12))
            if name == target_name:
                hit = (dims, tt, off)
        data_start = (f.tell() + 31) & ~31
        if hit is None:
            return None
        dims, tt, off = hit
        n_el = 1
        for d in dims:
            n_el *= d
        f.seek(data_start + off)
        if tt == GGML_F32:
            return np.frombuffer(f.read(n_el * 4), dtype=np.float32).copy()
        if tt == GGML_BF16:
            u16 = np.frombuffer(f.read(n_el * 2), dtype=np.uint16)
            return (u16.astype(np.uint32) << 16).view(np.float32).copy()
        if tt == GGML_Q8_0:
            raw = np.frombuffer(f.read((n_el // 32) * 34), dtype=np.uint8).reshape(-1, 34)
            d = raw[:, :2].copy().view(np.float16).astype(np.float32).reshape(-1, 1)
            q = raw[:, 2:].view(np.int8).astype(np.float32)
            return (d * q).reshape(-1)
        raise ValueError(f"Unsupported type {tt} for {target_name}")


def self_verify(new_gguf: str, ref_gguf: str):
    if not ref_gguf or not os.path.exists(ref_gguf):
        print("  [verify] skipped (no reference GGUF)")
        return
    names = [
        "blk.0.ssm_a",
        "blk.0.ssm_dt.bias",
        "blk.0.ssm_beta_alpha.weight",
        "blk.0.ssm_conv1d.weight",
        "blk.0.ssm_norm.weight",
        "blk.0.attn_qkv_gate.weight",
        "blk.0.ssm_out.weight",
        "blk.1.ple_key.weight",
        "blk.1.ple_norm_key.weight",
        "blk.1.ple_conv1d.weight",
        "blk.3.attn_q.weight",
        "blk.3.attn_q_norm.weight",
        "blk.3.indexer.q_proj.weight",
        "blk.3.indexer.k_proj.weight",
        "blk.40.nextn.enorm.weight",
        "blk.40.nextn.hnorm.weight",
        "blk.40.nextn.eh_proj.weight",
    ]
    print("\n=== Self-Verification Cosine vs Reference GGUF ===")
    all_ok = True
    for nm in names:
        a = dequant_gguf_tensor(new_gguf, nm)
        b = dequant_gguf_tensor(ref_gguf, nm)
        if a is None or b is None:
            print(f"  MISSING {nm}")
            all_ok = False
            continue
        assert a.shape == b.shape, f"shape mismatch {nm}: {a.shape} vs {b.shape}"
        cos = float(np.dot(a.astype(np.float64), b.astype(np.float64)) /
                    (np.linalg.norm(a.astype(np.float64)) * np.linalg.norm(b.astype(np.float64)) + 1e-30))
        min_cos = 0.92 if nm == "blk.40.nextn.eh_proj.weight" else 0.98
        tag = "PASS" if cos >= min_cos else "FAIL"
        if cos < min_cos:
            all_ok = False
        note = " (distilled c93e56)" if nm == "blk.40.nextn.eh_proj.weight" else ""
        print(f"  {nm:32s} cos={cos:.6f}  [{tag}]{note}")
    if not all_ok:
        raise RuntimeError("Self-verification FAILED (cos < 0.98)!")
    print("Self-verification ALL PASSED!\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--odd-dir", required=True)
    ap.add_argument("--ref-gguf", default="")
    ap.add_argument("--lora-gguf", default="")
    ap.add_argument("--skip-stripes", action="store_true")
    ap.add_argument("--skip-backbone", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.odd_dir, exist_ok=True)
    backbone_out = os.path.join(args.out_dir, "exl3_kfc_325_backbone.gguf")
    even_out = os.path.join(args.out_dir, "experts_exl3_even.scpack")
    odd_out = os.path.join(args.odd_dir, "experts_exl3_odd.scpack")
    ovl_out = os.path.join(args.out_dir, "uncensored_overlay.scovl")

    st = SafetensorsReader(args.model_dir)
    try:
        if not args.skip_backbone:
            write_backbone_gguf(st, args.model_dir, backbone_out)
        if not args.skip_stripes:
            write_expert_stripes(st, even_out, odd_out)
    finally:
        st.close()

    if args.lora_gguf:
        extract_writer_overlay(args.lora_gguf, ovl_out)
    if args.ref_gguf and os.path.exists(backbone_out):
        self_verify(backbone_out, args.ref_gguf)


if __name__ == "__main__":
    main()
