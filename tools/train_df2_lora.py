#!/usr/bin/env python3
"""
Train a bilingual (ID/EN/code/math) LoRA for DFlash2DraftModel on Kaggle 2x T4 (or 1x T4 / A100).
Architecture matches Scoria's Vulkan shaders (dflash2_vk.c, df2_grouped_conv.glsl, df2_attn.glsl) bit-for-bit.

Inputs (inside --data-dir or auto-discovered in /kaggle/input):
  - model.safetensors              (base RadixArk Qwen4-35B-A3B-Dflash2, 81 BF16 tensors)
  - target_q8_embed_lm.safetensors (lossless Q8_0 token_embd + output.weight from target GGUF)
  - df2_taps_150k.scdt             (SCDT v1 F16 5-tap hidden states from Scoria --dump-df2-taps)

Output:
  - Merged BF16 model_id.safetensors (exact 81 keys -> pack directly with scoria_pack_dflash2.py)
"""
from __future__ import annotations

import argparse
import glob
import math
import os
import struct
import time
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

MASK_TOKEN_ID = 248077
VOCAB_SIZE = 248320
HIDDEN = 2048
INTER = 6144
N_LAYERS = 5
N_Q = 16
N_KV = 2
HEAD_DIM = 128
BLOCK_SIZE = 8
TAPS = 5
CONV_TAPS = 2
CONV_GROUP = 16
NUM_GROUPS = HIDDEN // CONV_GROUP
SEL_RANK = 256
ROPE_THETA = 10_000_000.0
RMS_EPS = 1e-6


def dequant_q8_0_rows(blocks_u8: torch.Tensor) -> torch.Tensor:
    """blocks_u8: [..., 64, 34] uint8 -> [..., 2048] float32 (CPU or CUDA)."""
    orig = blocks_u8.shape[:-2]
    b = blocks_u8.reshape(-1, 64, 34)
    d = b[..., :2].contiguous().view(torch.float16).float()  # [N, 64, 1]
    q = b[..., 2:].contiguous().view(torch.int8).float()     # [N, 64, 32]
    return (d * q).reshape(*orig, 2048)


class Q8FrozenLMHead:
    """Memory-frugal frozen Q8_0 LM head (~540 MB in RAM/VRAM) with chunked matmul CE loss."""

    def __init__(self, q8_blocks_np: np.ndarray, device: torch.device, keep_on_gpu: bool = True):
        t = torch.from_numpy(q8_blocks_np.copy())  # uint8 [V, 64, 34]
        self.device = device
        self.blocks = t.to(device) if keep_on_gpu else t
        self.on_gpu = keep_on_gpu

    def logits_chunk(self, h: torch.Tensor, v0: int, v1: int) -> torch.Tensor:
        blk = self.blocks[v0:v1]
        if not self.on_gpu:
            blk = blk.to(self.device, non_blocking=True)
        w = dequant_q8_0_rows(blk).to(h.dtype)
        return F.linear(h, w)

    def chunked_ce_loss(
        self,
        pred_h: torch.Tensor,      # [N, H]
        targets: torch.Tensor,     # [N] long
        weights: torch.Tensor,     # [N] float
        vocab_chunk: int = 32768,
        need_topk: int = 0,
    ) -> Tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Exact full-vocab weighted CE loss without materializing [N, 248320] FP32 in VRAM."""
        n = pred_h.shape[0]
        # Compute per-token log-sum-exp via checkpointed chunk loop (low VRAM!)
        def _lse_pass(h_in: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            m_all = torch.full((n,), -1e30, device=h_in.device, dtype=torch.float32)
            s_all = torch.zeros((n,), device=h_in.device, dtype=torch.float32)
            t_logit = torch.zeros((n,), device=h_in.device, dtype=torch.float32)
            for v0 in range(0, VOCAB_SIZE, vocab_chunk):
                v1 = min(v0 + vocab_chunk, VOCAB_SIZE)
                lg = self.logits_chunk(h_in, v0, v1).float()
                cm = lg.max(dim=-1).values
                nm = torch.maximum(m_all, cm)
                s_all = s_all * torch.exp(m_all - nm) + torch.exp(lg - nm.unsqueeze(-1)).sum(dim=-1)
                m_all = nm
                mask = (targets >= v0) & (targets < v1)
                if mask.any():
                    idx = targets[mask] - v0
                    t_logit[mask] = lg[mask, idx]
            return m_all + torch.log(s_all.clamp_min(1e-30)), t_logit

        # Exact memory-saving custom autograd for full-vocab CE wrt pred_h (FP32 accum)
        return _ChunkedQ8CE.apply(pred_h, targets, weights, self, vocab_chunk), None, None


class _ChunkedQ8CE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, pred_h, targets, weights, lm_head, vocab_chunk):
        n = pred_h.shape[0]
        m_all = torch.full((n,), -1e30, device=pred_h.device, dtype=torch.float32)
        s_all = torch.zeros((n,), device=pred_h.device, dtype=torch.float32)
        t_logit = torch.zeros((n,), device=pred_h.device, dtype=torch.float32)
        with torch.no_grad():
            for v0 in range(0, VOCAB_SIZE, vocab_chunk):
                v1 = min(v0 + vocab_chunk, VOCAB_SIZE)
                lg = lm_head.logits_chunk(pred_h, v0, v1).float()
                cm = lg.max(dim=-1).values
                nm = torch.maximum(m_all, cm)
                s_all = s_all * torch.exp(m_all - nm) + torch.exp(lg - nm.unsqueeze(-1)).sum(dim=-1)
                m_all = nm
                mask = (targets >= v0) & (targets < v1)
                if mask.any():
                    t_logit[mask] = lg[mask, targets[mask] - v0]
            lse = m_all + torch.log(s_all.clamp_min(1e-30))
            nll = lse - t_logit
            wsum = weights.sum().clamp_min(1e-6)
            loss = (nll * weights).sum() / wsum
        ctx.save_for_backward(pred_h, targets, weights, lse)
        ctx.lm_head = lm_head
        ctx.vocab_chunk = vocab_chunk
        ctx.wsum = float(wsum.item())
        return loss

    @staticmethod
    def backward(ctx, grad_out):
        pred_h, targets, weights, lse = ctx.saved_tensors
        lm_head = ctx.lm_head
        vc = ctx.vocab_chunk
        scale = (grad_out.float() * weights.float()) / ctx.wsum  # [N]
        grad_h = torch.zeros_like(pred_h, dtype=torch.float32)
        with torch.no_grad():
            for v0 in range(0, VOCAB_SIZE, vc):
                v1 = min(v0 + vc, VOCAB_SIZE)
                blk = lm_head.blocks[v0:v1]
                if not lm_head.on_gpu:
                    blk = blk.to(pred_h.device, non_blocking=True)
                w = dequant_q8_0_rows(blk).to(pred_h.dtype)
                lg = F.linear(pred_h, w).float()
                probs = torch.exp(lg - lse.unsqueeze(-1))
                mask = (targets >= v0) & (targets < v1)
                if mask.any():
                    probs[mask, targets[mask] - v0] -= 1.0
                probs.mul_(scale.unsqueeze(-1))
                grad_h.add_(probs @ w.float())
        return grad_h.to(pred_h.dtype), None, None, None, None


class LoRALinear(nn.Module):
    def __init__(self, weight: torch.Tensor, r: int = 32, alpha: float = 64.0):
        super().__init__()
        self.register_buffer("weight", weight.detach().clone())  # frozen base [out, in]
        out_f, in_f = weight.shape
        self.r = r
        self.scale = alpha / float(r)
        if r > 0:
            self.lora_a = nn.Parameter(torch.empty(r, in_f, dtype=torch.float32))
            self.lora_b = nn.Parameter(torch.zeros(out_f, r, dtype=torch.float32))
            nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))
        else:
            self.lora_a = None
            self.lora_b = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.linear(x, self.weight.to(x.dtype))
        if self.r > 0:
            d = F.linear(F.linear(x.float(), self.lora_a), self.lora_b) * self.scale
            y = y + d.to(x.dtype)
        return y

    def merged_weight_bf16(self) -> torch.Tensor:
        w = self.weight.float()
        if self.r > 0:
            w = w + (self.lora_b @ self.lora_a) * self.scale
        return w.to(torch.bfloat16).cpu()


def rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float = RMS_EPS) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps) * w.float()).to(x.dtype)


def apply_neox_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x: [..., n_heads, 128]; cos/sin: [..., 1, 64]"""
    c = cos.to(x.dtype)
    s = sin.to(x.dtype)
    x1, x2 = x[..., :64], x[..., 64:]
    return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], dim=-1)


class DF2Conv(nn.Module):
    def __init__(self, base_kernel: torch.Tensor, kp_weight: torch.Tensor):
        super().__init__()
        self.base_kernel = nn.Parameter(base_kernel.float().clone())       # [2, 2, H]
        self.kernel_proj = nn.Parameter(kp_weight.float().clone())         # [512, H]

    def prepare_delta(self, h: torch.Tensor) -> torch.Tensor:
        # h: [B, 8, H] -> delta: [B, 2, 2, 128]
        return F.linear(h.float(), self.kernel_proj).view(h.shape[0], h.shape[1], 2, CONV_TAPS, NUM_GROUPS)

    def apply(self, x: torch.Tensor, delta: torch.Tensor, side: int) -> torch.Tensor:
        # Causal 2-tap grouped conv within block_size=8 (matches df2_grouped_conv.glsl mode 1)
        xf = x.float()
        d_s = delta[:, :, side]                        # [B, 8, 2, 128]
        b_s = self.base_kernel[side]                   # [2, 2048]
        # tap 0
        d0 = d_s[:, :, 0].repeat_interleave(CONV_GROUP, dim=-1)
        out0 = (b_s[0] + d0) * xf
        # tap 1 (pos_in_blk >= 1; avoid in-place op for autograd safety)
        d1 = d_s[:, 1:, 1].repeat_interleave(CONV_GROUP, dim=-1)
        out = torch.cat([out0[:, :1], out0[:, 1:] + (b_s[1] + d1) * xf[:, :-1]], dim=1)
        return out.to(x.dtype)


class DF2Layer(nn.Module):
    def __init__(self, sd: dict, idx: int, r: int, alpha: float):
        p = f"layers.{idx}."
        super().__init__()
        self.input_ln = nn.Parameter(sd[p + "input_layernorm.weight"].float().clone())
        self.post_ln = nn.Parameter(sd[p + "post_attention_layernorm.weight"].float().clone())
        self.q_norm = nn.Parameter(sd[p + "self_attn.q_norm.weight"].float().clone())
        self.k_norm = nn.Parameter(sd[p + "self_attn.k_norm.weight"].float().clone())
        self.q_proj = LoRALinear(sd[p + "self_attn.q_proj.weight"], r, alpha)
        self.k_proj = LoRALinear(sd[p + "self_attn.k_proj.weight"], r, alpha)
        self.v_proj = LoRALinear(sd[p + "self_attn.v_proj.weight"], r, alpha)
        self.o_proj = LoRALinear(sd[p + "self_attn.o_proj.weight"], r, alpha)
        self.gate_proj = LoRALinear(sd[p + "mlp.gate_proj.weight"], r, alpha)
        self.up_proj = LoRALinear(sd[p + "mlp.up_proj.weight"], r, alpha)
        self.down_proj = LoRALinear(sd[p + "mlp.down_proj.weight"], r, alpha)
        self.attn_conv = DF2Conv(sd[p + "attention_conv.base_kernel"], sd[p + "attention_conv.kernel_projection.weight"])
        self.mlp_conv = DF2Conv(sd[p + "mlp_conv.base_kernel"], sd[p + "mlp_conv.kernel_projection.weight"])

    def export_into(self, out_sd: dict, idx: int):
        p = f"layers.{idx}."
        out_sd[p + "input_layernorm.weight"] = self.input_ln.detach().to(torch.bfloat16).cpu()
        out_sd[p + "post_attention_layernorm.weight"] = self.post_ln.detach().to(torch.bfloat16).cpu()
        out_sd[p + "self_attn.q_norm.weight"] = self.q_norm.detach().to(torch.bfloat16).cpu()
        out_sd[p + "self_attn.k_norm.weight"] = self.k_norm.detach().to(torch.bfloat16).cpu()
        out_sd[p + "self_attn.q_proj.weight"] = self.q_proj.merged_weight_bf16()
        out_sd[p + "self_attn.k_proj.weight"] = self.k_proj.merged_weight_bf16()
        out_sd[p + "self_attn.v_proj.weight"] = self.v_proj.merged_weight_bf16()
        out_sd[p + "self_attn.o_proj.weight"] = self.o_proj.merged_weight_bf16()
        out_sd[p + "mlp.gate_proj.weight"] = self.gate_proj.merged_weight_bf16()
        out_sd[p + "mlp.up_proj.weight"] = self.up_proj.merged_weight_bf16()
        out_sd[p + "mlp.down_proj.weight"] = self.down_proj.merged_weight_bf16()
        out_sd[p + "attention_conv.base_kernel"] = self.attn_conv.base_kernel.detach().to(torch.bfloat16).cpu()
        out_sd[p + "attention_conv.kernel_projection.weight"] = self.attn_conv.kernel_proj.detach().to(torch.bfloat16).cpu()
        out_sd[p + "mlp_conv.base_kernel"] = self.mlp_conv.base_kernel.detach().to(torch.bfloat16).cpu()
        out_sd[p + "mlp_conv.kernel_projection.weight"] = self.mlp_conv.kernel_proj.detach().to(torch.bfloat16).cpu()


class DFlash2Trainable(nn.Module):
    def __init__(self, base_path: str, r: int = 32, alpha: float = 64.0):
        super().__init__()
        sd = {}
        with safe_open(base_path, framework="pt", device="cpu") as f:
            for k in f.keys():
                sd[k] = f.get_tensor(k)
        self.fc = LoRALinear(sd["fc.weight"], r, alpha)
        self.hidden_norm = nn.Parameter(sd["hidden_norm.weight"].float().clone())
        self.norm = nn.Parameter(sd["norm.weight"].float().clone())
        self.layers = nn.ModuleList([DF2Layer(sd, i, r, alpha) for i in range(N_LAYERS)])
        # Freeze selector tensors (prevent AdamW weight decay without selector aux loss)
        self.register_buffer("sel_h_proj", sd["candidate_selector.hidden_projection.weight"].detach().clone())
        self.register_buffer("sel_pred", sd["candidate_selector.predecessor_codebook"].detach().clone())
        self.register_buffer("sel_succ", sd["candidate_selector.successor_codebook"].detach().clone())
        inv_freq = 1.0 / (ROPE_THETA ** (torch.arange(0, HEAD_DIM, 2, dtype=torch.float64) / HEAD_DIM))
        self.register_buffer("inv_freq", inv_freq.float())

    def rope_cs(self, pos: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # pos: [..., L] -> cos/sin: [..., L, 1, 64]
        ang = pos.float().unsqueeze(-1) * self.inv_freq
        return torch.cos(ang).unsqueeze(-2), torch.sin(ang).unsqueeze(-2)

    def forward_blocks(
        self,
        ctx_taps: torch.Tensor,    # [B, C, 5*H]
        ctx_pos: torch.Tensor,     # [B, C]
        blk_emb: torch.Tensor,     # [B, 8, H]
        blk_pos: torch.Tensor,     # [B, 8]
        ctx_mask: torch.Tensor,    # [B, C] bool (True = valid)
    ) -> torch.Tensor:
        B, C, _ = ctx_taps.shape
        ctx_h = rms_norm(self.fc(ctx_taps), self.hidden_norm)
        cos_c, sin_c = self.rope_cs(ctx_pos)
        cos_b, sin_b = self.rope_cs(blk_pos)
        # Causal mask over [ctx | blk] for block queries [8]
        q_idx = torch.arange(BLOCK_SIZE, device=blk_emb.device).unsqueeze(1)
        blk_causal = torch.arange(BLOCK_SIZE, device=blk_emb.device).unsqueeze(0) <= q_idx  # [8, 8]
        full_mask = torch.cat(
            [ctx_mask.unsqueeze(1).expand(B, BLOCK_SIZE, C), blk_causal.unsqueeze(0).expand(B, BLOCK_SIZE, BLOCK_SIZE)],
            dim=-1,
        )  # [B, 8, C+8] bool
        attn_bias = torch.zeros((B, 1, BLOCK_SIZE, C + BLOCK_SIZE), device=blk_emb.device, dtype=blk_emb.dtype)
        attn_bias.masked_fill_(~full_mask.unsqueeze(1), -1e4)

        res = blk_emb
        x = None
        for l_idx, ly in enumerate(self.layers):
            if l_idx > 0:
                res = res + x
            h = rms_norm(res, ly.input_ln)
            ad = ly.attn_conv.prepare_delta(h)
            hc = ly.attn_conv.apply(h, ad, side=0)

            q = apply_neox_rope(rms_norm(ly.q_proj(hc).view(B, BLOCK_SIZE, N_Q, HEAD_DIM), ly.q_norm), cos_b, sin_b)
            kb = apply_neox_rope(rms_norm(ly.k_proj(hc).view(B, BLOCK_SIZE, N_KV, HEAD_DIM), ly.k_norm), cos_b, sin_b)
            vb = ly.v_proj(hc).view(B, BLOCK_SIZE, N_KV, HEAD_DIM)

            kc = apply_neox_rope(rms_norm(ly.k_proj(ctx_h).view(B, C, N_KV, HEAD_DIM), ly.k_norm), cos_c, sin_c)
            vc = ly.v_proj(ctx_h).view(B, C, N_KV, HEAD_DIM)

            k_all = torch.cat([kc, kb], dim=1).repeat_interleave(N_Q // N_KV, dim=2)  # [B, C+8, 16, 128]
            v_all = torch.cat([vc, vb], dim=1).repeat_interleave(N_Q // N_KV, dim=2)
            qt = q.transpose(1, 2)
            kt = k_all.transpose(1, 2).to(qt.dtype)
            vt = v_all.transpose(1, 2).to(qt.dtype)
            att = F.scaled_dot_product_attention(qt, kt, vt, attn_mask=attn_bias.to(qt.dtype))
            att = att.transpose(1, 2).contiguous().view(B, BLOCK_SIZE, HIDDEN)

            sub = ly.o_proj(att)
            x = ly.attn_conv.apply(sub, ad, side=1)
            res = res + x
            h = rms_norm(res, ly.post_ln)

            md = ly.mlp_conv.prepare_delta(h)
            hm = ly.mlp_conv.apply(h, md, side=0)
            sw = F.silu(ly.gate_proj(hm)) * ly.up_proj(hm)
            sub_m = ly.down_proj(sw)
            x = ly.mlp_conv.apply(sub_m, md, side=1)
            if not torch.isfinite(x).all():
                raise RuntimeError(f"Non-finite activation at DF2 layer {l_idx} (max_res={res.abs().max().item():.2f})")

        out = rms_norm(res + x, self.norm)
        return out[:, 1:, :]  # [B, 7, H] predicted hidden states for masked slots 1..7

    def export_safetensors(self, out_path: str):
        sd = {
            "fc.weight": self.fc.merged_weight_bf16(),
            "hidden_norm.weight": self.hidden_norm.detach().to(torch.bfloat16).cpu(),
            "norm.weight": self.norm.detach().to(torch.bfloat16).cpu(),
            # Also verify no unused zero-grad params
            "candidate_selector.hidden_projection.weight": self.sel_h_proj.detach().to(torch.bfloat16).cpu(),
            "candidate_selector.predecessor_codebook": self.sel_pred.detach().to(torch.bfloat16).cpu(),
            "candidate_selector.successor_codebook": self.sel_succ.detach().to(torch.bfloat16).cpu(),
        }
        for i, ly in enumerate(self.layers):
            ly.export_into(sd, i)
        assert len(sd) == 81, f"Expected 81 tensors, got {len(sd)}"
        save_file(sd, out_path)
        print(f"Saved merged BF16 checkpoint: {out_path} ({os.path.getsize(out_path)/1e6:.1f} MB, 81 tensors)")


def load_scdt_docs(path: str) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Load SCDT v1 file into list of (toks [L] int32, taps [L, 10240] float16) grouped by doc_id."""
    docs: dict[int, Tuple[list, list]] = {}
    with open(path, "rb") as f:
        hdr = f.read(64)
        magic, ver, nt, h, *_rest = struct.unpack("<4sIII5iIQQ8s", hdr)
        assert magic == b"SCDT" and ver == 1 and nt == TAPS and h == HIDDEN, f"Bad SCDT header: {hdr[:32]}"
        tap_b = nt * h * 2
        while True:
            ch = f.read(8)
            if not ch:
                break
            did, cnt = struct.unpack("<II", ch)
            toks = np.frombuffer(f.read(cnt * 4), dtype=np.int32).copy()
            taps = np.frombuffer(f.read(cnt * tap_b), dtype=np.float16).reshape(cnt, nt * h).copy()
            if did not in docs:
                docs[did] = ([], [])
            docs[did][0].append(toks)
            docs[did][1].append(taps)
    out = []
    for did in sorted(docs.keys()):
        tl = np.concatenate(docs[did][0], axis=0)
        hl = np.concatenate(docs[did][1], axis=0)
        if tl.shape[0] >= 16:
            out.append((tl, hl))
    print(f"Loaded {len(out)} docs ({sum(x[0].shape[0] for x in out)} tokens) from {path}")
    return out


def find_file(root: str, name: str) -> str:
    p = os.path.join(root, name)
    if os.path.isfile(p):
        return p
    hits = glob.glob(os.path.join(root, "**", name), recursive=True)
    if not hits:
        raise FileNotFoundError(f"Could not find {name} under {root}")
    return hits[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="/kaggle/input")
    ap.add_argument("--out", default="/kaggle/working/model_id.safetensors")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--ctx-len", type=int, default=128)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-alpha", type=float, default=64.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--vocab-chunk", type=int, default=16384)
    ap.add_argument("--amp-fp16", action="store_true", help="Enable FP16 autocast (off by default to prevent DF2 overflow)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(args.amp_fp16 and device.type == "cuda")
    amp_dtype = torch.float16 if use_amp else torch.float32
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
    print(f"Device={device} amp_dtype={amp_dtype} use_amp={use_amp} lora_r={args.lora_r} ctx_len={args.ctx_len}")

    base_st = find_file(args.data_dir, "model.safetensors")
    tgt_st = find_file(args.data_dir, "target_q8_embed_lm.safetensors")
    scdt_p = find_file(args.data_dir, "df2_taps_150k.scdt")

    with safe_open(tgt_st, framework="numpy") as f:
        emb_q8 = f.get_tensor("token_embd_q8")  # [248320, 64, 34] uint8 (CPU host RAM)
        lm_q8 = f.get_tensor("output_q8")       # [248320, 64, 34] uint8
    lm_head = Q8FrozenLMHead(lm_q8, device=device, keep_on_gpu=(device.type == "cuda"))
    emb_q8_t = torch.from_numpy(emb_q8)
    mask_emb = dequant_q8_0_rows(emb_q8_t[MASK_TOKEN_ID]).to(device, dtype=amp_dtype)  # [2048]

    docs = load_scdt_docs(scdt_p)
    # Build anchor positions inside each doc (stride 4 gives dense coverage over 150K tokens)
    anchors = []
    for di, (tl, _) in enumerate(docs):
        for p in range(1, tl.shape[0] - BLOCK_SIZE, 4):
            anchors.append((di, p))
    print(f"Total training anchors: {len(anchors)}")

    model = DFlash2Trainable(base_st, r=args.lora_r, alpha=args.lora_alpha).to(device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    print(f"Trainable params: {sum(p.numel() for p in trainable)/1e6:.2f}M")
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)

    # Decay weights emphasizing near draft slots (slots 1..3 matter most for AL!)
    slot_w = torch.tensor([1.0, 0.85, 0.72, 0.60, 0.50, 0.42, 0.35], device=device, dtype=torch.float32)

    total_steps = (len(anchors) * args.epochs) // (args.batch_size * args.grad_accum)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(total_steps, 1), eta_min=args.lr * 0.1)

    t0 = time.time()
    step = 0
    for ep in range(args.epochs):
        perm = np.random.permutation(len(anchors))
        opt.zero_grad(set_to_none=True)
        running = 0.0
        micro = 0
        for b0 in range(0, len(perm) - args.batch_size + 1, args.batch_size):
            idxs = perm[b0 : b0 + args.batch_size]
            B = len(idxs)
            C = args.ctx_len
            ctx_taps = np.zeros((B, C, TAPS * HIDDEN), dtype=np.float16)
            ctx_pos = np.zeros((B, C), dtype=np.int64)
            ctx_mask = np.zeros((B, C), dtype=bool)
            anchor_ids = np.zeros((B,), dtype=np.int64)
            blk_pos = np.zeros((B, BLOCK_SIZE), dtype=np.int64)
            targets = np.zeros((B, BLOCK_SIZE - 1), dtype=np.int64)

            for bi, ai in enumerate(idxs):
                di, p = anchors[int(ai)]
                tl, hl = docs[di]
                c0 = max(0, p - C)
                cl = p - c0
                # Right-align context window so valid tokens end at C-1
                ctx_taps[bi, C - cl :] = hl[c0:p]
                ctx_pos[bi, C - cl :] = np.arange(c0, p, dtype=np.int64)
                ctx_mask[bi, C - cl :] = True
                anchor_ids[bi] = int(tl[p])
                blk_pos[bi] = np.arange(p, p + BLOCK_SIZE, dtype=np.int64)
                targets[bi] = tl[p + 1 : p + BLOCK_SIZE]

            t_ctx = torch.from_numpy(ctx_taps).to(device=device, dtype=amp_dtype)
            t_cpos = torch.from_numpy(ctx_pos).to(device=device)
            t_cmask = torch.from_numpy(ctx_mask).to(device=device)
            t_bpos = torch.from_numpy(blk_pos).to(device=device)
            t_tgt = torch.from_numpy(targets).to(device=device)

            a_emb = dequant_q8_0_rows(emb_q8_t[torch.from_numpy(anchor_ids)]).to(device=device, dtype=amp_dtype)
            blk_emb = mask_emb.view(1, 1, HIDDEN).expand(B, BLOCK_SIZE, HIDDEN).clone()
            blk_emb[:, 0, :] = a_emb

            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                pred_h = model.forward_blocks(t_ctx, t_cpos, blk_emb, t_bpos, t_cmask)  # [B, 7, H]

            if ep == 0 and step == 0 and micro == 0:
                print(
                    f"[diag] ctx_ok={bool(torch.isfinite(t_ctx).all())} "
                    f"emb_ok={bool(torch.isfinite(a_emb).all())} "
                    f"pred_ok={bool(torch.isfinite(pred_h).all())} "
                    f"pred_max={pred_h.detach().abs().max().item():.3f} "
                    f"pred_rms={pred_h.detach().float().pow(2).mean().sqrt().item():.3f}",
                    flush=True,
                )

            w_flat = slot_w.unsqueeze(0).expand(B, BLOCK_SIZE - 1).reshape(-1)
            loss = lm_head.chunked_ce_loss(
                pred_h.reshape(-1, HIDDEN).float(), t_tgt.reshape(-1), w_flat, vocab_chunk=args.vocab_chunk
            )[0]
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at ep={ep+1} step={step} micro={micro} (pred_max={pred_h.detach().abs().max().item():.3f})")
            (loss / args.grad_accum).backward()
            running += float(loss.item())
            micro += 1

            if micro >= args.grad_accum:
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                if step == 1 or step % 50 == 0:
                    el = (time.time() - t0) / 60.0
                    print(f"ep={ep+1}/{args.epochs} step={step}/{total_steps} loss={running/micro:.4f} lr={sched.get_last_lr()[0]:.2e} elapsed={el:.1f}m", flush=True)
                running = 0.0
                micro = 0

        # Save per-epoch safety checkpoint
        model.export_safetensors(args.out)

    print(f"DONE in {(time.time() - t0)/60.0:.1f} min -> {args.out}")


if __name__ == "__main__":
    main()
