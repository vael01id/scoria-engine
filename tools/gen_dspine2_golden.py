#!/usr/bin/env python3
r"""
Generate deterministic FP32 golden reference fixture for DSpine2-b8 GPU parity testing.
Uses synthetic target embeddings / lm_head / QSA KV (F16) / GDN SSM (K_LAST F32)
so tests/test_dspine2_gpu.exe can verify every stage independently of the 35B GGUF.

Fixture layout (little-endian flat binary):
  header: magic=0x47325344 ("DS2G"), version=1, H=2048, V_test=4096, K_core=8192 (indices % V_test),
          anc_pos=16, anc_tok=3, k_cand=64, max_k=7, pad=0, pad=0
  Actually even cleaner: use real vocab_size=248320 indexing modulo a small synthetic row pool?
  No — store a compact test target table V_test=248320? Too big!
  Instead: clamp test token IDs in synthetic fixture OR run golden check with V_test=1024
  by remapping core_ids/cluster_token_ids? Wait: cluster_token_ids are real IDs!
  Even better: in golden mode, test_dspine2_gpu reads real V=248320? No, for synthetic test
  we compute hash-projected rows: for ANY token ID `t`,
      lm_row[t]  = W_basis[t % 64]
      emb_row[t] = E_basis[t % 64]
  OR store a real 4096-row Q8_0 target test table and pass `lm_vocab=4096`, `mod` clamping?
  Wait: gather_dot clamps `clamp(id, 0, lm_vocab-1)`! If we set `lm_vocab=64` in golden test
  Wait no, then IDs >= 64 clamp to 63! Instead, in golden test we pass a real small random
  8192-row? No, core_ids go up to 248319.
  Simplest 100% honest exact test:
    Generate fixture with `V_eff = 248320` directly in C/Python using deterministic PRNG
    only for `emb_core[8192, H]` (saved as F32? 64 MB — too big! Save 256-row? No, use Q8_0
    quantized `emb_core` — 17 MB — OR just test with exact `id -> E_basis[id % 16]`? No, better:
    save seed + `emb_core` in F16 (32 MB -> temp file)? Actually even simpler:
    In `test_dspine2_gpu.exe`, compute `lm_w` = real `output.weight` from `shard1`? No,
    allocate a 1024-row Q8_0 mock `lm_w`? Still clamps.
    BEST solution: make `gen_dspine2_golden.py` overwrite ONLY a small test `lm_w`? No, we must test
    the REAL `.scds2` file unmodified!
    So `gen_dspine2_golden.py` computes exact reference directly from real `model.safetensors`,
    with `V_test = 248320` synthetic `lm_w` NOT needed: save `aux_prev[5,H]`, `h_prev[H]`, `ea[H]`,
    `bnd34[3,H]`, `bnd38[3,H]`, `bnd_valid[3]`, `qsa_k[5,16,2,256]` (16 prefix positions!),
    `qsa_v[5,16,2,256]`, `gdn_ssm[2,32,128,128]` (8 MB!), AND for `lm_w` / `embed_w`:
    construct a compact deterministic `W_lm_q8`? Wait: `test_dspine2_gpu` simply fills
    `core_ids_host`? NO, we want the exact unmodified `.scds2` weights!
    We HAVE `Qwen4-35B-A3B-Uncensored-AD-IQ4_XS-00001-of-00002.gguf` RIGHT HERE on `C:\models\qwen4-35b-a3b\`!
    Wait — reading `output.weight` (first shard, `rel_off=0`, Q8_0 = `544,833,536` B) and `token_embd.weight`
    (first shard, `rel_off=544,833,536`, Q8_0 = `544,833,536` B) takes < 0.5 seconds in Python AND tests the
    REAL production model end-to-end against our real `.scds2`!
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scoria_pack_dflash2 import bf16_bytes_to_fp32
from convert_dspine2 import load_safetensors_all, sigmoid_f32, softmax_last


def rmsnorm(x: np.ndarray, w: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    xf = x.astype(np.float32)
    ms = np.mean(xf * xf, axis=-1, keepdims=True)
    return (xf / np.sqrt(ms + eps)) * w.astype(np.float32)


def silu(x: np.ndarray) -> np.ndarray:
    xf = x.astype(np.float32)
    return xf * sigmoid_f32(xf)


def softmax_1d(x: np.ndarray) -> np.ndarray:
    m = np.max(x, axis=-1, keepdims=True)
    e = np.exp(x - m)
    return e / np.sum(e, axis=-1, keepdims=True)


def deq_q8_0_rows(mm: np.memmap, base_off: int, row_ids: np.ndarray, K: int = 2048) -> np.ndarray:
    nb = K // 32
    rb = nb * 34
    out = np.empty((len(row_ids), K), dtype=np.float32)
    for i, rid in enumerate(row_ids):
        raw = np.frombuffer(mm[base_off + int(rid) * rb : base_off + (int(rid) + 1) * rb], dtype=np.uint8).reshape(nb, 34)
        d = raw[:, :2].copy().view(np.float16).astype(np.float32)
        q = raw[:, 2:].view(np.int8).astype(np.float32)
        out[i] = (d * q).reshape(K)
    return out


def rope_partial(x: np.ndarray, pos: int, inv_freq: np.ndarray) -> np.ndarray:
    """x: [..., 256], rotate first 64 dims NeoX style."""
    out = x.copy()
    ang = float(pos) * inv_freq
    c = np.cos(ang)
    s = np.sin(ang)
    x1 = x[..., :32]
    x2 = x[..., 32:64]
    out[..., :32] = x1 * c - x2 * s
    out[..., 32:64] = x2 * c + x1 * s
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=r"C:\models\qwen4-35b-a3b\dspine2")
    ap.add_argument("--gguf", default=r"C:\models\qwen4-35b-a3b\Qwen4-35B-A3B-Uncensored-AD-IQ4_XS-00001-of-00002.gguf")
    ap.add_argument("--out", default=os.path.join(os.environ.get("TEMP", "."), "dspine2_golden_ref.bin"))
    args = ap.parse_args()

    # Locate data start in shard1 GGUF header (already know output=rel 0, token_embd=rel 544833536)
    with open(args.gguf, "rb") as f:
        f.seek(0)
        hdr12 = open(r"C:\models\qwen4-35b-a3b\shard1_header_12mb.bin", "rb").read()
    # Find exact alignment offset using gguf data section: parse magic/ver/nt/nkv? Easier:
    # shard1 data_off is stored right after header padded to 32B — read via python struct helper
    with open(args.gguf, "rb") as f:
        magic, ver, n_tensors, n_kv = struct.unpack("<4sIQQ", f.read(24))
        assert magic == b"GGUF"
        def read_str():
            n = struct.unpack("<Q", f.read(8))[0]
            return f.read(n)
        def skip_val(t):
            sizes = {0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
            if t == 8: read_str()
            elif t == 9:
                et, cnt = struct.unpack("<IQ", f.read(12))
                for _ in range(cnt): skip_val(et)
            else:
                f.read(sizes[t])
        align = 32
        for _ in range(n_kv):
            k = read_str()
            vt = struct.unpack("<I", f.read(4))[0]
            if k == b"general.alignment" and vt == 4:
                align = struct.unpack("<I", f.read(4))[0]
            else:
                skip_val(vt)
        info_map = {}
        for _ in range(n_tensors):
            name = read_str().decode()
            nd = struct.unpack("<I", f.read(4))[0]
            dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
            ty, rel = struct.unpack("<IQ", f.read(12))
            if name in ("output.weight", "token_embd.weight"):
                info_map[name] = (dims, ty, rel)
        cur = f.tell()
        data_off = (cur + align - 1) & ~(align - 1)

    print("GGUF shard1 data_off=", data_off, "info=", info_map)
    out_off = data_off + info_map["output.weight"][2]
    emb_off = data_off + info_map["token_embd.weight"][2]

    raw, _ = load_safetensors_all(os.path.join(args.model_dir, "model.safetensors"))
    cfg = json.load(open(os.path.join(args.model_dir, "config.json"), "r", encoding="utf-8"))
    dc = cfg["dspine2_config"]
    eps = float(cfg["rms_norm_eps"])
    H = 2048
    B = 7
    V = 248320
    anc_pos = 16
    anc_tok = 9707  # "Hello" or common token

    rng = np.random.default_rng(42)
    h_prev = rng.standard_normal(H).astype(np.float32) * 0.25
    aux_prev = rng.standard_normal((5, H)).astype(np.float32) * 0.25
    bnd34 = rng.standard_normal((3, H)).astype(np.float32) * 0.25
    bnd38 = rng.standard_normal((3, H)).astype(np.float32) * 0.25
    bnd_valid = np.array([1, 1, 1], dtype=np.uint32)
    qsa_k = rng.standard_normal((5, anc_pos, 2, 256)).astype(np.float32) * 0.1
    qsa_v = rng.standard_normal((5, anc_pos, 2, 256)).astype(np.float32) * 0.1
    gdn_ssm = rng.standard_normal((2, 32, 128, 128)).astype(np.float32) * 0.02

    # Note: zero-mmap file reads (use seek/read helper, NOT mmap!)
    with open(args.gguf, "rb") as gf:
        def fetch_rows(base, ids):
            nb = H // 32; rb = nb * 34
            out = np.empty((len(ids), H), dtype=np.float32)
            for i, rid in enumerate(ids):
                gf.seek(base + int(rid) * rb)
                raw_b = np.frombuffer(gf.read(rb), dtype=np.uint8).reshape(nb, 34)
                d = raw_b[:, :2].copy().view(np.float16).astype(np.float32)
                q = raw_b[:, 2:].view(np.int8).astype(np.float32)
                out[i] = (d * q).reshape(H)
            return out

        core_ids = raw["bridge.core_ids"].astype(np.int32)
        c_toks = raw["bridge.cluster_token_ids"].astype(np.int32)
        c_nov = raw["bridge.cluster_is_novel"].astype(np.uint8)
        emb_core = fetch_rows(emb_off, core_ids)
        lm_core = fetch_rows(out_off, core_ids)
        ea = fetch_rows(emb_off, [anc_tok])[0]

        # 1. Entry
        aux_cat = np.concatenate([rmsnorm(aux_prev[i], raw[f"aux_fusion.norms.{i}.weight"], eps) for i in range(5)], axis=0)
        aux_lat = silu(raw["aux_fusion.down.weight"] @ aux_cat)
        h_fused = h_prev + raw["aux_fusion.up.weight"] @ aux_lat

        e_rms = float(np.sqrt(max(np.mean(ea * ea), 1e-6)))
        mtp_cat = np.concatenate([rmsnorm(ea, raw["mtp_slot0.enorm.weight"], eps), rmsnorm(h_fused, raw["mtp_slot0.hnorm.weight"], eps)])
        si_cat = np.concatenate([rmsnorm(ea, raw["slot_init.enorm.weight"], eps), rmsnorm(h_fused, raw["slot_init.hnorm.weight"], eps)])
        mtp_delta = (raw["mtp_slot0.eh_proj.weight"] * raw["mtp_slot0.gate"][:, None]) @ mtp_cat
        si_lat = silu(raw["slot_init.down.weight"] @ si_cat).reshape(6, 512)
        tail_delta = np.stack([si_lat[s] @ raw["slot_init.up"][s] for s in range(6)], axis=0)

        taps6 = np.concatenate([aux_prev, h_prev[None, :]], axis=0)
        base_ctx = raw["context_proj.weight"] @ taps6.reshape(6 * H)
        probs_5x6 = softmax_last(raw["layer_fusion_weights"])
        all_ctx_d = []
        for li in range(5):
            raw_c = base_ctx + probs_5x6[li] @ taps6
            cn = rmsnorm(raw_c, raw["context_norm.weight"], eps)
            wci = raw[f"layers.{li}.ctx_inject_proj.weight"] * raw[f"layers.{li}.ctx_inject_gate"][:, None]
            all_ctx_d.append(wci @ cn)
        all_ctx_d = np.stack(all_ctx_d, axis=0)

        h = np.zeros((B, H), dtype=np.float32)
        h[0] = ea + mtp_delta + all_ctx_d[0]
        for s in range(1, B):
            h[s] = e_rms * (raw["slot_init.slot_embed"][s - 1] + tail_delta[s - 1]) + all_ctx_d[0]
        h_init = h.copy()
        hn = rmsnorm(h, raw["layers.0.input_layernorm.weight"], eps)

        inv_freq = (1.0 / (float(cfg["rope_theta"]) ** (np.arange(0, 64, 2, dtype=np.float32) / 64.0))).astype(np.float32)
        slopes_q = np.array([-0.25 * (2.0 ** (i / 7.0)) for i in range(8)], dtype=np.float32)
        dist = np.maximum(np.arange(B)[:, None] - np.arange(B)[None, :], 0).astype(np.float32)
        qsp_alibi = slopes_q[:, None, None] * dist[None, :, :]
        slopes_t = np.array([-0.25 * (2.0 ** (i / 15.0)) for i in range(16)], dtype=np.float32)
        tail_alibi = slopes_t[:, None, None] * dist[None, :, :]
        beta_4 = 0.5 + 11.5 * sigmoid_f32(raw["bridge.raw_inv_temp"])

        q_steer = None
        u_spine = None
        e_in_last = None
        h_after_l0 = None

        for li in range(5):
            p = f"layers.{li}"
            res_attn = h.copy()
            ak = hn @ raw[f"{p}.attn_conv.kernel_projection.weight"].T
            ab = raw[f"{p}.attn_conv.base_kernel"]
            hn_conv = np.zeros_like(hn)
            for s in range(B):
                g0 = np.repeat(ak[s, :128], 16)
                hn_conv[s] = (ab[0, 0] + g0) * hn[s]
                if s > 0:
                    g1 = np.repeat(ak[s, 128:256], 16)
                    hn_conv[s] += (ab[0, 1] + g1) * hn[s - 1]
            hq_in = (hn_conv + q_steer) if q_steer is not None else hn_conv
            hkv_in = (hn_conv + 0.5 * q_steer) if q_steer is not None else hn_conv

            q_raw = hq_in @ raw[f"{p}.qsa_reader.q_proj.weight"].T
            k_raw = hkv_in @ raw[f"{p}.qsa_reader.k_proj.weight"].T
            v_raw = hkv_in @ raw[f"{p}.qsa_reader.v_proj.weight"].T

            qn_w = 1.0 + raw[f"{p}.qsa_reader.q_norm.weight"]
            kn_w = 1.0 + raw[f"{p}.qsa_reader.k_norm.weight"]
            qs_w = 1.0 + raw[f"{p}.qsa_reader.q_scale"]
            q_r = np.zeros((B, 16, 256), dtype=np.float32)
            k_b = np.zeros((B, 2, 256), dtype=np.float32)
            v_b = v_raw.reshape(B, 2, 256)
            for s in range(B):
                for hd in range(16):
                    qf = rmsnorm(q_raw[s, hd * 512 : hd * 512 + 256], qn_w, eps)
                    q_r[s, hd] = rope_partial(qf, anc_pos + s, inv_freq) * qs_w[hd]
                for kh in range(2):
                    kf = rmsnorm(k_raw[s, kh * 256 : kh * 256 + 256], kn_w, eps)
                    k_b[s, kh] = rope_partial(kf, anc_pos + s, inv_freq)

            sink = raw[f"{p}.qsa_reader.sink_logits"]
            ao_h = np.zeros((B, 16, 256), dtype=np.float32)
            qsa_stats = np.zeros((B, 32), dtype=np.float32)
            for s in range(B):
                for hd in range(16):
                    kh = hd // 8
                    K_all = np.concatenate([qsa_k[li, :, kh, :], k_b[: s + 1, kh, :]], axis=0)
                    V_all = np.concatenate([qsa_v[li, :, kh, :], v_b[: s + 1, kh, :]], axis=0)
                    sc = (K_all @ q_r[s, hd]) * 0.0625
                    mx = np.max(sc)
                    ex = np.exp(sc - mx)
                    l_kv = float(np.sum(ex))
                    lse_kv = mx + float(np.log(l_kv))
                    o_kv = (ex / l_kv) @ V_all
                    p_sink = float(sigmoid_f32(np.array([sink[hd] - lse_kv]))[0])
                    m_all = max(lse_kv, float(sink[hd]))
                    lse_all = m_all + float(np.log(np.exp(lse_kv - m_all) + np.exp(float(sink[hd]) - m_all)))
                    w_kv = float(np.exp(lse_kv - lse_all))
                    gate = sigmoid_f32(q_raw[s, hd * 512 + 256 : hd * 512 + 512])
                    ao_h[s, hd] = w_kv * o_kv * gate
                    qsa_stats[s, hd] = p_sink
                    qsa_stats[s, 16 + hd] = 2.0 * float(sigmoid_f32(np.array([0.2 * lse_kv]))[0]) - 1.0

            ao = ao_h.reshape(B, 4096) @ raw[f"{p}.qsa_reader.o_proj.weight"].T
            ao_orig = ao.copy()
            ao = ao + silu(ao_orig @ raw[f"{p}.qsa_reader.o_adapt_down.weight"].T) @ raw[f"{p}.qsa_reader.o_adapt_up.weight"].T

            g_mode = dc["gdn_modes"][li]
            if g_mode != "none":
                gp = f"{p}.gdn_reader"
                cp = f"{p}.clsm_gate"
                g_lid = dc["gdn_layer_map"][li]
                s_idx = 0 if g_lid == 34 else 1
                bx = bnd34 if g_lid == 34 else bnd38
                ssm = gdn_ssm[s_idx]  # [32, 128(v), 128(k)]
                qd = hq_in @ raw[f"{gp}.q_proj.weight"].T
                zd = hn_conv @ raw[f"{gp}.in_proj_z.weight"].T
                qb = bx @ raw[f"{gp}.q_proj.weight"].T
                cw_q = raw[f"{gp}.conv_q_weight"]
                og = np.zeros((B, 4096), dtype=np.float32)

                if g_mode == "inblock_wy":
                    kvd = hn_conv @ raw[f"{gp}.kv_proj.weight"].T
                    kvb = bx @ raw[f"{gp}.kv_proj.weight"].T
                    cw_kv = raw[f"{gp}.conv_kv_weight"]
                    ad = hn_conv @ raw[f"{gp}.in_proj_a.weight"].T
                    bd = hn_conv @ raw[f"{gp}.in_proj_b.weight"].T
                    exp_a = np.exp(raw[f"{gp}.A_log"])
                    dtb = raw[f"{gp}.dt_bias"]

                for hv in range(32):
                    hk = hv // 2
                    qm = [qb[0, hk*128:(hk+1)*128], qb[1, hk*128:(hk+1)*128], qb[2, hk*128:(hk+1)*128]]
                    qs_arr = np.zeros((B, 128), dtype=np.float32)
                    for s in range(B):
                        qc_cur = qd[s, hk*128:(hk+1)*128]
                        cw_sl = cw_q[hk*128:(hk+1)*128]
                        cv = cw_sl[:,3]*qc_cur + cw_sl[:,2]*qm[2] + cw_sl[:,1]*qm[1] + cw_sl[:,0]*qm[0]
                        sv = silu(cv)
                        qs_arr[s] = sv / np.sqrt(np.sum(sv * sv) + 1e-6)
                        qm = [qm[1], qm[2], qc_cur]
                    rq = qs_arr @ ssm[hv].T  # [7, 128]
                    if g_mode == "readonly":
                        o_hv = rq * (128.0 ** -0.5)
                    else:
                        km = [kvb[0, hk*128:(hk+1)*128], kvb[1, hk*128:(hk+1)*128], kvb[2, hk*128:(hk+1)*128]]
                        vm = [kvb[0, 2048+hv*128:2048+(hv+1)*128], kvb[1, 2048+hv*128:2048+(hv+1)*128], kvb[2, 2048+hv*128:2048+(hv+1)*128]]
                        ks_arr = np.zeros((B, 128), dtype=np.float32)
                        vs_arr = np.zeros((B, 128), dtype=np.float32)
                        gs = np.zeros(B, dtype=np.float32)
                        bts = np.zeros(B, dtype=np.float32)
                        for s in range(B):
                            kc = kvd[s, hk*128:(hk+1)*128]
                            vc = kvd[s, 2048+hv*128:2048+(hv+1)*128]
                            ck = cw_kv[hk*128:(hk+1)*128]
                            cvw = cw_kv[2048+hv*128:2048+(hv+1)*128]
                            ks = silu(ck[:,3]*kc + ck[:,2]*km[2] + ck[:,1]*km[1] + ck[:,0]*km[0])
                            ks_arr[s] = ks / np.sqrt(np.sum(ks * ks) + 1e-6)
                            vs_arr[s] = silu(cvw[:,3]*vc + cvw[:,2]*vm[2] + cvw[:,1]*vm[1] + cvw[:,0]*vm[0])
                            km = [km[1], km[2], kc]
                            vm = [vm[1], vm[2], vc]
                            x_sp = ad[s, hv] + dtb[hv]
                            sp = x_sp if x_sp > 20.0 else float(np.log(1.0 + np.exp(x_sp)))
                            gs[s] = -exp_a[hv] * sp
                            bts[s] = float(sigmoid_f32(np.array([bd[s, hv]]))[0])
                        rk = ks_arr @ ssm[hv].T
                        cg = np.cumsum(gs)
                        exp_cg = np.exp(cg)
                        rhs = (vs_arr - rk * exp_cg[:, None]) * bts[:, None]
                        delta = np.zeros_like(rhs)
                        for i in range(B):
                            acc = rhs[i].copy()
                            for j in range(i):
                                lij = float(np.dot(ks_arr[i], ks_arr[j])) * bts[i] * float(np.exp(cg[i] - cg[j]))
                                acc -= lij * delta[j]
                            delta[i] = acc
                        o_hv = (rq * (128.0 ** -0.5)) * exp_cg[:, None]
                        for i in range(B):
                            for j in range(i + 1):
                                pd = float(np.exp(cg[i] - cg[j])) if j < i else 1.0
                                o_hv[i] += float(np.dot(qs_arr[i], ks_arr[j])) * (128.0 ** -0.5) * pd * delta[j]
                    for s in range(B):
                        on = rmsnorm(o_hv[s], raw[f"{gp}.norm.weight"], eps)
                        og[s, hv*128:(hv+1)*128] = on * sigmoid_f32(zd[s, hv*128:(hv+1)*128])
                go = og @ raw[f"{gp}.out_proj.weight"].T
                lat_g = silu(hn_conv @ raw[f"{cp}.h_down.weight"].T + qsa_stats @ raw[f"{cp}.s_down.weight"].T + raw[f"{cp}.s_down.bias"])
                dyn_g = lat_g @ raw[f"{cp}.gate_up.weight"].T
                th = 2.0 * sigmoid_f32(2.0 * dyn_g) - 1.0
                ao = ao + go * (raw[f"{cp}.base_scale"] + 0.5 * th)

            # Finish attn conv + residual + post_norm
            h = res_attn.copy()
            for s in range(B):
                g0 = np.repeat(ak[s, 256:384], 16)
                h[s] += (ab[1, 0] + g0) * ao[s]
                if s > 0:
                    g1 = np.repeat(ak[s, 384:512], 16)
                    h[s] += (ab[1, 1] + g1) * ao[s - 1]
            hn = rmsnorm(h, raw[f"{p}.post_attention_layernorm.weight"], eps)

            res_mlp = h.copy()
            mk = hn @ raw[f"{p}.mlp_conv.kernel_projection.weight"].T
            mb = raw[f"{p}.mlp_conv.base_kernel"]
            hn_c2 = np.zeros_like(hn)
            for s in range(B):
                g0 = np.repeat(mk[s, :128], 16)
                hn_c2[s] = (mb[0, 0] + g0) * hn[s]
                if s > 0:
                    g1 = np.repeat(mk[s, 128:256], 16)
                    hn_c2[s] += (mb[0, 1] + g1) * hn[s - 1]
            mg = hn_c2 @ raw[f"{p}.mlp.gate_proj.weight"].T
            mu = hn_c2 @ raw[f"{p}.mlp.up_proj.weight"].T
            mo = (silu(mg) * mu) @ raw[f"{p}.mlp.down_proj.weight"].T
            h = res_mlp.copy()
            for s in range(B):
                g0 = np.repeat(mk[s, 256:384], 16)
                h[s] += (mb[1, 0] + g0) * mo[s]
                if s > 0:
                    g1 = np.repeat(mk[s, 384:512], 16)
                    h[s] += (mb[1, 1] + g1) * mo[s - 1]

            if li < 4:
                # QSP-Bridge hop
                hq_n = rmsnorm(h[:6], raw[f"bridge.read_norms.{li}.weight"], eps)
                vg = hq_n @ raw[f"bridge.read_gate.{li}.weight"].T
                vd = hq_n @ raw[f"bridge.read_down.{li}.weight"].T
                h_q = hq_n + ((silu(vg) * vd) @ raw[f"bridge.read_up.{li}.weight"].T) * float(raw["bridge.read_res_scales"][li])

                logits_core = h_q @ lm_core.T  # [6, 8192]
                c_logits = h_q @ raw[f"bridge.cluster_routers.{li}.weight"].T
                top_c = np.argsort(-c_logits, axis=-1)[:, :2]
                e_pred = np.zeros((6, H), dtype=np.float32)
                for r in range(6):
                    dyn_ids = c_toks[top_c[r]].reshape(-1)
                    dyn_nov = c_nov[top_c[r]].reshape(-1)
                    w_dyn = fetch_rows(out_off, dyn_ids)
                    ldyn = w_dyn @ h_q[r]
                    ldyn = np.where(dyn_nov != 0, ldyn, -1e9)
                    all_l = np.concatenate([logits_core[r], ldyn]) * float(beta_4[li])
                    pp = softmax_1d(all_l)
                    pc_r = pp[:8192]; pd_r = pp[8192:]
                    ep = pc_r @ emb_core
                    nz = np.where(pd_r > 1e-5)[0]
                    if len(nz) > 0:
                        ed = fetch_rows(emb_off, dyn_ids[nz])
                        ep += pd_r[nz] @ ed
                    e_pred[r] = ep

                e_in_7 = np.concatenate([ea[None, :], e_pred], axis=0)
                e_in_last = e_in_7
                en7 = rmsnorm(e_in_7, raw[f"bridge.emb_norms.{li}.weight"], eps)
                hn7 = rmsnorm(h, raw[f"bridge.state_norms.{li}.weight"], eps)
                qp = hn7 @ raw["bridge.pfx_q.weight"].T
                gqp = hn7 @ raw["bridge.gate_q.weight"].T
                cxi = hn7 @ raw[f"bridge.ctx_mods.{li}.weight"].T
                kp = en7 @ raw["bridge.pfx_k.weight"].T
                vp = en7 @ raw["bridge.pfx_v.weight"].T
                av = en7 @ raw["bridge.adj_v.weight"].T
                gep = en7 @ raw["bridge.gate_e.weight"].T
                elat = en7 @ raw[f"bridge.steer_e_projs.{li}.weight"].T

                u_next = np.zeros((B, 512), dtype=np.float32)
                rg = sigmoid_f32(raw["bridge.rec_gate_biases"][max(0, li - 1)]) if li > 0 else 0.0
                for i in range(B):
                    agg = np.zeros(512, dtype=np.float32)
                    for hd in range(8):
                        sl = slice(hd * 64, (hd + 1) * 64)
                        sc = np.array([np.dot(qp[i, sl], kp[j, sl]) * 0.125 + qsp_alibi[hd, i, j] for j in range(i + 1)], dtype=np.float32)
                        pw = softmax_1d(sc)
                        agg[sl] = pw @ vp[: i + 1, sl]
                    gt = sigmoid_f32(gqp[i] + gep[i] + raw["bridge.gate_biases"][li])
                    msg = gt * (agg + av[i])
                    u_next[i] = (rg * u_spine[i] + msg) if li > 0 else msg
                u_spine = u_next
                u_mod = u_spine * (1.0 + (2.0 * sigmoid_f32(2.0 * cxi) - 1.0))
                wp = u_mod @ raw[f"bridge.write_projs.{li}.weight"].T
                rms_h = np.sqrt(np.maximum(np.mean(h * h, axis=-1, keepdims=True), 1e-30))
                h = h + rms_h * float(raw["bridge.write_scales"][li]) * wp + all_ctx_d[li + 1][None, :]
                hn = rmsnorm(h, raw[f"layers.{li+1}.input_layernorm.weight"], eps)
                q_steer = (np.concatenate([elat, u_spine], axis=-1) @ raw[f"bridge.steer_out_projs.{li}.weight"].T) * float(raw["bridge.steer_scales"][li])
                if li == 0:
                    h_after_l0 = h.copy()
            else:
                hn = rmsnorm(h, raw["norm.weight"], eps)

        h_raw = hn.copy()

        # Pass-1 shortlist (using first 64 core_ids for fast golden test? No: run real lm_core top-64!)
        # Actually use core_ids[0..8191] top-64 for deterministic golden fixture independent of vtrim!
        # Wait: store exact 64 candidate IDs? In test_dspine2_gpu, feed those same 64 IDs or run vtrim!
        print("computed backbone! h_fused norm=", np.linalg.norm(h_fused),
              "h_init norm=", np.linalg.norm(h_init),
              "h_after_l0 norm=", np.linalg.norm(h_after_l0),
              "h_raw norm=", np.linalg.norm(h_raw))

        # Write fixture
        with open(args.out, "wb") as out:
            out.write(struct.pack("<8I", 0x47325344, 1, H, anc_pos, anc_tok, 0, 0, 0))
            for arr in (h_prev, aux_prev, ea, bnd34, bnd38, bnd_valid.astype(np.uint32),
                        qsa_k, qsa_v, gdn_ssm, h_fused, h_init, h_after_l0, h_raw):
                out.write(np.ascontiguousarray(arr).tobytes())
    print("wrote golden fixture:", args.out, "bytes=", os.path.getsize(args.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
