#!/usr/bin/env python3
"""
Train a bilingual (ID/EN/code/math) LoRA for DFlash2DraftModel on Kaggle 2x T4 (or 1x T4 / A100).
Architecture matches Scoria's Vulkan shaders (dflash2_vk.c, df2_grouped_conv.glsl, df2_attn.glsl) bit-for-bit.

Inputs (inside --data-dir or auto-discovered in /kaggle/input):
  - model.safetensors              (base RadixArk Qwen4-35B-A3B-Dflash2, 81 BF16 tensors)
  - target_q8_embed_lm.safetensors (lossless Q8_0 token_embd + output.weight from target GGUF)
  - df2_taps_150k.scdt             (SCDT v1 F16 5-tap hidden states from Scoria --dump-df2-taps)
  - df2_topk_150k.sctk             (SCTK v1 exact target top-K logits aligned to .scdt, for v2 KL)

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

    def chunked_kl_loss(
        self,
        pred_h: torch.Tensor,      # [N, H]
        tgt_ids: torch.Tensor,     # [N, K] long
        tgt_probs: torch.Tensor,   # [N, K] float (sum=1 per row)
        weights: torch.Tensor,     # [N] float
        temp: float = 0.6,
        vocab_chunk: int = 16384,
        unary_topk: int = 16,
    ) -> Tuple[torch.Tensor, torch.Tensor | None]:
        """Exact full-vocab KL(P_topK || Q_full(T)) without materializing [N, V] FP32."""
        return _ChunkedQ8KL.apply(pred_h, tgt_ids, tgt_probs, weights, self, float(temp), vocab_chunk, unary_topk)

    def rows_dequant(self, ids: torch.Tensor) -> torch.Tensor:
        """ids: [N, C] long -> [N, C, H] float32 (sparse lookup for selector unary logits)."""
        flat = ids.reshape(-1)
        blk = self.blocks[flat.to(self.blocks.device)]
        if not self.on_gpu:
            blk = blk.to(self.device, non_blocking=True)
        return dequant_q8_0_rows(blk).reshape(*ids.shape, HIDDEN)


class _ChunkedQ8KL(torch.autograd.Function):
    @staticmethod
    def forward(ctx, pred_h, tgt_ids, tgt_probs, weights, lm_head, temp, vocab_chunk, unary_topk):
        n = pred_h.shape[0]
        inv_t = 1.0 / temp
        vocab = lm_head.blocks.shape[0]
        m_all = torch.full((n,), -1e30, device=pred_h.device, dtype=torch.float32)
        s_all = torch.zeros((n,), device=pred_h.device, dtype=torch.float32)
        t_dot = torch.zeros((n,), device=pred_h.device, dtype=torch.float32)
        top_v = torch.full((n, unary_topk), -1e30, device=pred_h.device, dtype=torch.float32) if unary_topk > 0 else None
        top_i = torch.zeros((n, unary_topk), device=pred_h.device, dtype=torch.long) if unary_topk > 0 else None
        with torch.no_grad():
            for v0 in range(0, vocab, vocab_chunk):
                v1 = min(v0 + vocab_chunk, vocab)
                lg = lm_head.logits_chunk(pred_h, v0, v1).float() * inv_t
                cm = lg.max(dim=-1).values
                nm = torch.maximum(m_all, cm)
                s_all = s_all * torch.exp(m_all - nm) + torch.exp(lg - nm.unsqueeze(-1)).sum(dim=-1)
                m_all = nm
                mask = (tgt_ids >= v0) & (tgt_ids < v1)
                if mask.any():
                    ri, ki = torch.nonzero(mask, as_tuple=True)
                    vals = lg[ri, tgt_ids[ri, ki] - v0] * tgt_probs[ri, ki]
                    t_dot.index_add_(0, ri, vals)
                if unary_topk > 0:
                    kc = min(unary_topk, v1 - v0)
                    cv, ci = torch.topk(lg, kc, dim=-1)
                    ci = ci + v0
                    mv = torch.cat([top_v, cv], dim=-1)
                    mi = torch.cat([top_i, ci], dim=-1)
                    top_v, idx = torch.topk(mv, unary_topk, dim=-1)
                    top_i = torch.gather(mi, 1, idx)
            lse = m_all + torch.log(s_all.clamp_min(1e-30))
            ent = (tgt_probs * torch.log(tgt_probs.clamp_min(1e-12))).sum(dim=-1)
            kl = (lse - t_dot + ent).clamp_min(0.0)
            wsum = weights.sum().clamp_min(1e-6)
            loss = (kl * weights).sum() / wsum
        ctx.save_for_backward(pred_h, tgt_ids, tgt_probs, weights, lse)
        ctx.lm_head = lm_head
        ctx.vocab_chunk = vocab_chunk
        ctx.inv_t = inv_t
        ctx.wsum = float(wsum.item())
        if top_i is not None:
            ctx.mark_non_differentiable(top_i)
        return loss, top_i

    @staticmethod
    def backward(ctx, grad_out, _grad_topi):
        pred_h, tgt_ids, tgt_probs, weights, lse = ctx.saved_tensors
        lm_head = ctx.lm_head
        vc = ctx.vocab_chunk
        inv_t = ctx.inv_t
        vocab = lm_head.blocks.shape[0]
        scale = (grad_out.float() * weights.float()) * (inv_t / ctx.wsum)
        grad_h = torch.zeros_like(pred_h, dtype=torch.float32)
        with torch.no_grad():
            for v0 in range(0, vocab, vc):
                v1 = min(v0 + vc, vocab)
                blk = lm_head.blocks[v0:v1]
                if not lm_head.on_gpu:
                    blk = blk.to(pred_h.device, non_blocking=True)
                w = dequant_q8_0_rows(blk).to(pred_h.dtype)
                lg = F.linear(pred_h, w).float() * inv_t
                probs = torch.exp(lg - lse.unsqueeze(-1))
                mask = (tgt_ids >= v0) & (tgt_ids < v1)
                if mask.any():
                    ri, ki = torch.nonzero(mask, as_tuple=True)
                    probs.index_put_((ri, tgt_ids[ri, ki] - v0), -tgt_probs[ri, ki], accumulate=True)
                probs.mul_(scale.unsqueeze(-1))
                grad_h.add_(probs @ w.float())
        return grad_h.to(pred_h.dtype), None, None, None, None, None, None, None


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
        # Unfreeze sel_h_proj (0.52M params) for end-to-end CandidateSelector alignment;
        # keep large codebooks frozen in BF16 (254 MB) so rare vocab tokens don't overfit.
        self.sel_h_proj = nn.Parameter(sd["candidate_selector.hidden_projection.weight"].float().clone())
        self.register_buffer("sel_pred", sd["candidate_selector.predecessor_codebook"].detach().to(torch.bfloat16))
        self.register_buffer("sel_succ", sd["candidate_selector.successor_codebook"].detach().to(torch.bfloat16))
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

    def selector_kl_loss(
        self,
        pred_h_flat: torch.Tensor,  # [N, H] float32
        prev_ids: torch.Tensor,     # [N] long
        tgt_ids: torch.Tensor,      # [N, K] long
        tgt_probs: torch.Tensor,    # [N, K] float (sum=1 per row)
        unary_top16: torch.Tensor,  # [N, 16] long
        lm_head: Q8FrozenLMHead,
        weights: torch.Tensor,      # [N] float
        temp: float = 0.6,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact CandidateSelector KL over deduped union(tgt_top16, unary_top16)."""
        n = pred_h_flat.shape[0]
        cand = torch.cat([tgt_ids[:, :16], unary_top16[:, :16]], dim=-1)  # [N, 32]
        c_len = cand.shape[1]
        tril = torch.tril(torch.ones((c_len, c_len), device=cand.device, dtype=torch.bool), diagonal=-1)
        dup = ((cand.unsqueeze(2) == cand.unsqueeze(1)) & tril.unsqueeze(0)).any(dim=-1)
        valid = ~dup

        w_cand = lm_head.rows_dequant(cand)  # [N, 32, H]
        u_cand = torch.einsum("nh,nch->nc", pred_h_flat, w_cand)
        a_prev = self.sel_pred[prev_ids].float()
        b_cand = self.sel_succ[cand].float()
        sh = F.linear(pred_h_flat, self.sel_h_proj)
        pair = torch.einsum("nr,ncr->nc", a_prev * sh, b_cand)
        sel_lg = (u_cand + pair) / temp
        sel_lg = sel_lg.masked_fill(~valid, -1e9)

        # Gather target probs onto cand positions (re-normalized over matched valid entries)
        match = (cand.unsqueeze(2) == tgt_ids.unsqueeze(1)) & valid.unsqueeze(2)  # [N, 32, K]
        p_cand = (match.float() * tgt_probs.unsqueeze(1)).sum(dim=-1)
        p_cand = p_cand / p_cand.sum(dim=-1, keepdim=True).clamp_min(1e-12)

        log_q = F.log_softmax(sel_lg, dim=-1)
        q_cand = torch.exp(log_q)
        ent = (p_cand * torch.log(p_cand.clamp_min(1e-12))).sum(dim=-1)
        kl = (ent - (p_cand * log_q).sum(dim=-1)).clamp_min(0.0)
        wsum = weights.sum().clamp_min(1e-6)
        loss = (kl * weights).sum() / wsum
        accept = torch.minimum(p_cand, q_cand).sum(dim=-1)
        top1_ok = (sel_lg.argmax(dim=-1) == p_cand.argmax(dim=-1)).float()
        return loss, (accept * weights).sum() / wsum, (top1_ok * weights).sum() / wsum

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


def load_scdt_docs(path: str) -> List[Tuple[int, np.ndarray, np.ndarray]]:
    """Load SCDT v1 file into list of (doc_id, toks [L] int32, taps [L, 10240] float16) grouped by doc_id."""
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
            out.append((int(did), tl, hl))
    print(f"Loaded {len(out)} docs ({sum(x[1].shape[0] for x in out)} tokens) from {path}")
    return out


def load_sctk_docs(path: str) -> dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Load SCTK v1 exact target top-K logits keyed by doc_id."""
    out: dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    with open(path, "rb") as f:
        hdr = f.read(32)
        magic, ver, k, vocab, tot_tok, tot_doc = struct.unpack("<4sIIIQQ", hdr)
        assert magic == b"SCTK" and ver == 1 and vocab == VOCAB_SIZE, f"Bad SCTK header: {hdr[:16]}"
        while True:
            rh = f.read(8)
            if not rh:
                break
            did, n = struct.unpack("<II", rh)
            toks = np.frombuffer(f.read(n * 4), dtype=np.int32).copy()
            tk_ids = np.frombuffer(f.read(n * k * 4), dtype=np.int32).reshape(n, k).copy()
            tk_lg = np.frombuffer(f.read(n * k * 2), dtype=np.float16).reshape(n, k).copy()
            out[int(did)] = (toks, tk_ids, tk_lg)
    print(f"Loaded SCTK top-{k}: {len(out)} docs ({sum(v[0].shape[0] for v in out.values())} tokens) from {path}")
    return out


def build_mixed_targets(
    tgt_ids: torch.Tensor,     # [N, K]
    tgt_lg: torch.Tensor,      # [N, K] float
    true_tok: torch.Tensor,    # [N]
    temp: float,
    ce_mix: float = 0.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return (ids [N, K+1 or K], probs [N, K+1 or K]) for single-pass KL + optional CE anchor."""
    p = torch.softmax(tgt_lg / temp, dim=-1)
    if ce_mix <= 0.0:
        return tgt_ids, p
    p = p * (1.0 - ce_mix)
    p_extra = torch.full((tgt_ids.shape[0], 1), ce_mix, device=tgt_ids.device, dtype=p.dtype)
    return torch.cat([tgt_ids, true_tok.unsqueeze(-1)], dim=-1), torch.cat([p, p_extra], dim=-1)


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
    ap.add_argument("--scdt", default="df2_taps_150k.scdt", help="SCDT filename under --data-dir or absolute path")
    ap.add_argument("--sctk", default="df2_topk_150k.sctk", help="SCTK filename under --data-dir or absolute path")
    ap.add_argument("--base-model", default="model.safetensors", help="Base DF2 safetensors filename or path")
    ap.add_argument("--target-embed", default="target_q8_embed_lm.safetensors", help="Target Q8_0 embed/lm_head filename or path")
    ap.add_argument("--out", default="/kaggle/working/model_id_v2.safetensors")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--ctx-len", type=int, default=128)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-alpha", type=float, default=64.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--sel-lr", type=float, default=1e-4)
    ap.add_argument("--kl-temp", type=float, default=0.6)
    ap.add_argument("--sel-weight", type=float, default=0.35)
    ap.add_argument("--ce-mix", type=float, default=0.05)
    ap.add_argument("--dstill-w", type=float, default=0.0, help="DR-7 DStill trajectory consistency weight (recommend 0.30)")
    ap.add_argument("--dstill-k-max", type=int, default=5, help="Max revealed prefix slots for DStill teacher trajectory (1..6)")
    ap.add_argument("--dstill-temp", type=float, default=1.0, help="Temperature for DStill sparse top-K logit consistency KL")
    ap.add_argument("--vocab-chunk", type=int, default=16384)
    ap.add_argument("--amp-fp16", action="store_true", help="Enable FP16 autocast (off by default to prevent DF2 overflow)")
    ap.add_argument("--amp-bf16", action="store_true", help="Enable BF16 autocast (recommended on L4/A100 Colab GPUs)")
    ap.add_argument("--dry-run-steps", type=int, default=0, help="Stop after N optimizer steps (for quick CPU/GPU sanity)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool((args.amp_fp16 or args.amp_bf16) and device.type == "cuda")
    amp_dtype = torch.bfloat16 if (args.amp_bf16 and device.type == "cuda") else (torch.float16 if use_amp else torch.float32)
    print(f"Device={device} amp_dtype={amp_dtype} lora_r={args.lora_r} ctx={args.ctx_len} kl_temp={args.kl_temp} sel_w={args.sel_weight} ce_mix={args.ce_mix} dstill_w={args.dstill_w} kmax={args.dstill_k_max}")

    def resolve_inp(spec: str) -> str:
        return spec if os.path.isfile(spec) else find_file(args.data_dir, spec)

    base_st = resolve_inp(args.base_model)
    tgt_st = resolve_inp(args.target_embed)
    scdt_p = resolve_inp(args.scdt)
    sctk_p = resolve_inp(args.sctk)

    with safe_open(tgt_st, framework="numpy") as f:
        emb_q8 = f.get_tensor("token_embd_q8")
        lm_q8 = f.get_tensor("output_q8")
    lm_head = Q8FrozenLMHead(lm_q8, device=device, keep_on_gpu=(device.type == "cuda"))
    emb_q8_t = torch.from_numpy(emb_q8)
    mask_emb = dequant_q8_0_rows(emb_q8_t[MASK_TOKEN_ID]).to(device, dtype=amp_dtype)

    docs = load_scdt_docs(scdt_p)
    topk_map = load_sctk_docs(sctk_p)
    aligned = []
    for did, tl, hl in docs:
        if did not in topk_map:
            continue
        kt, ki, kl = topk_map[did]
        assert np.array_equal(tl, kt), f"Doc {did} token mismatch between .scdt and .sctk!"
        aligned.append((tl, hl, ki, kl))
    print(f"Aligned docs: {len(aligned)} ({sum(x[0].shape[0] for x in aligned)} tokens, 100% token-exact)")

    train_anchors, val_anchors = [], []
    for di, (tl, _, _, _) in enumerate(aligned):
        is_val = (di % 20 == 19)
        stride = 16 if is_val else 4
        dst = val_anchors if is_val else train_anchors
        for p in range(1, tl.shape[0] - BLOCK_SIZE, stride):
            dst.append((di, p))
    val_anchors = val_anchors[:256]
    print(f"Anchors: train={len(train_anchors)} val={len(val_anchors)}")

    model = DFlash2Trainable(base_st, r=args.lora_r, alpha=args.lora_alpha).to(device)
    sel_params = [model.sel_h_proj]
    main_params = [p for n, p in model.named_parameters() if p.requires_grad and n != "sel_h_proj"]
    print(f"Trainable params: main={sum(p.numel() for p in main_params)/1e6:.2f}M sel_h={model.sel_h_proj.numel()/1e6:.2f}M")
    opt = torch.optim.AdamW(
        [{"params": main_params, "lr": args.lr, "weight_decay": 0.01},
         {"params": sel_params, "lr": args.sel_lr, "weight_decay": 0.01}],
    )
    slot_w = torch.tensor([1.0, 0.85, 0.72, 0.60, 0.50, 0.42, 0.35], device=device, dtype=torch.float32)

    def make_batch(idxs):
        B = len(idxs)
        C = args.ctx_len
        ctx_taps = np.zeros((B, C, TAPS * HIDDEN), dtype=np.float16)
        ctx_pos = np.zeros((B, C), dtype=np.int64)
        ctx_mask = np.zeros((B, C), dtype=bool)
        anchor_ids = np.zeros((B,), dtype=np.int64)
        prev_ids = np.zeros((B, BLOCK_SIZE - 1), dtype=np.int64)
        blk_pos = np.zeros((B, BLOCK_SIZE), dtype=np.int64)
        targets = np.zeros((B, BLOCK_SIZE - 1), dtype=np.int64)
        K_tk = aligned[0][2].shape[1]
        tk_ids = np.zeros((B, BLOCK_SIZE - 1, K_tk), dtype=np.int64)
        tk_lgs = np.zeros((B, BLOCK_SIZE - 1, K_tk), dtype=np.float32)
        for bi, ai in enumerate(idxs):
            di, p = ai
            tl, hl, ki, kl = aligned[di]
            c0 = max(0, p - C)
            cl = p - c0
            ctx_taps[bi, C - cl :] = hl[c0:p]
            ctx_pos[bi, C - cl :] = np.arange(c0, p, dtype=np.int64)
            ctx_mask[bi, C - cl :] = True
            anchor_ids[bi] = int(tl[p])
            blk_pos[bi] = np.arange(p, p + BLOCK_SIZE, dtype=np.int64)
            prev_ids[bi] = tl[p : p + BLOCK_SIZE - 1]
            targets[bi] = tl[p + 1 : p + BLOCK_SIZE]
            # Target distribution predicting tl[p+1+e] sits at position p+e
            tk_ids[bi] = ki[p : p + BLOCK_SIZE - 1]
            tk_lgs[bi] = kl[p : p + BLOCK_SIZE - 1].astype(np.float32)
        a_emb = dequant_q8_0_rows(emb_q8_t[torch.from_numpy(anchor_ids)]).to(device=device, dtype=amp_dtype)
        blk_emb = mask_emb.view(1, 1, HIDDEN).expand(B, BLOCK_SIZE, HIDDEN).clone()
        blk_emb[:, 0, :] = a_emb
        return (
            torch.from_numpy(ctx_taps).to(device=device, dtype=amp_dtype),
            torch.from_numpy(ctx_pos).to(device=device),
            torch.from_numpy(ctx_mask).to(device=device),
            blk_emb,
            torch.from_numpy(blk_pos).to(device=device),
            torch.from_numpy(prev_ids).to(device=device).reshape(-1),
            torch.from_numpy(targets).to(device=device).reshape(-1),
            torch.from_numpy(tk_ids).to(device=device).reshape(-1, K_tk),
            torch.from_numpy(tk_lgs).to(device=device).reshape(-1, K_tk),
            slot_w.unsqueeze(0).expand(B, BLOCK_SIZE - 1).reshape(-1),
            targets,
        )

    def build_dstill_teacher_emb(blk_emb: torch.Tensor, targets_np: np.ndarray, k_rev: int) -> torch.Tensor:
        """Reveal slots 1..k_rev (ground-truth tokens) so tail slots k_rev+1..7 form a clean denoising trajectory target."""
        t_emb = blk_emb.clone()
        rev_ids = torch.from_numpy(targets_np[:, :k_rev].copy())  # [B, k_rev]
        rev_vec = dequant_q8_0_rows(emb_q8_t[rev_ids]).to(device=blk_emb.device, dtype=blk_emb.dtype)
        t_emb[:, 1 : 1 + k_rev, :] = rev_vec
        return t_emb

    @torch.no_grad()
    def eval_val(tag: str) -> float:
        model.eval()
        kl_u_sum = kl_s_sum = acc_s_sum = t1_s_sum = 0.0
        nb = 0
        for v0 in range(0, len(val_anchors), args.batch_size):
            batch = make_batch(val_anchors[v0 : v0 + args.batch_size])
            t_ctx, t_cpos, t_cmask, blk_emb, t_bpos, prev_f, tgt_f, tk_i, tk_l, w_f, _ = batch
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                pred_h = model.forward_blocks(t_ctx, t_cpos, blk_emb, t_bpos, t_cmask)
            ph_f = pred_h.reshape(-1, HIDDEN).float()
            p_ids, p_probs = build_mixed_targets(tk_i, tk_l, tgt_f, args.kl_temp, ce_mix=0.0)
            kl_u, u_top16 = lm_head.chunked_kl_loss(ph_f, p_ids, p_probs, w_f, temp=args.kl_temp, vocab_chunk=args.vocab_chunk, unary_topk=16)
            kl_s, acc_s, t1_s = model.selector_kl_loss(ph_f, prev_f, tk_i, p_probs, u_top16, lm_head, w_f, temp=args.kl_temp)
            kl_u_sum += float(kl_u.item())
            kl_s_sum += float(kl_s.item())
            acc_s_sum += float(acc_s.item())
            t1_s_sum += float(t1_s.item())
            nb += 1
        model.train()
        acc_avg = acc_s_sum / max(nb, 1)
        print(f"[val {tag}] kl_u={kl_u_sum/max(nb,1):.4f} kl_s={kl_s_sum/max(nb,1):.4f} accept_sel(T={args.kl_temp})={acc_avg:.4f} top1_sel={t1_s_sum/max(nb,1):.4f}", flush=True)
        return acc_avg

    total_steps = (len(train_anchors) * args.epochs) // (args.batch_size * args.grad_accum)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(total_steps, 1), eta_min=args.lr * 0.1)

    best_acc = eval_val("ep0")
    t0 = time.time()
    step = 0
    for ep in range(args.epochs):
        perm = np.random.permutation(len(train_anchors))
        opt.zero_grad(set_to_none=True)
        run_u = run_s = run_d = 0.0
        micro = 0
        for b0 in range(0, len(perm) - args.batch_size + 1, args.batch_size):
            idxs = [train_anchors[int(ai)] for ai in perm[b0 : b0 + args.batch_size]]
            t_ctx, t_cpos, t_cmask, blk_emb, t_bpos, prev_f, tgt_f, tk_i, tk_l, w_f, tgt_np = make_batch(idxs)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                pred_h = model.forward_blocks(t_ctx, t_cpos, blk_emb, t_bpos, t_cmask)
            if ep == 0 and step == 0 and micro == 0:
                print(
                    f"[diag] ctx_ok={bool(torch.isfinite(t_ctx).all())} "
                    f"pred_ok={bool(torch.isfinite(pred_h).all())} "
                    f"pred_max={pred_h.detach().abs().max().item():.3f} "
                    f"pred_rms={pred_h.detach().float().pow(2).mean().sqrt().item():.3f}",
                    flush=True,
                )
            ph_f = pred_h.reshape(-1, HIDDEN).float()
            p_ids, p_probs = build_mixed_targets(tk_i, tk_l, tgt_f, args.kl_temp, ce_mix=args.ce_mix)
            kl_u, u_top16 = lm_head.chunked_kl_loss(ph_f, p_ids, p_probs, w_f, temp=args.kl_temp, vocab_chunk=args.vocab_chunk, unary_topk=16)
            _, pure_probs = build_mixed_targets(tk_i, tk_l, tgt_f, args.kl_temp, ce_mix=0.0)
            kl_s, _, _ = model.selector_kl_loss(ph_f, prev_f, tk_i, pure_probs, u_top16, lm_head, w_f, temp=args.kl_temp)
            loss = (1.0 - args.sel_weight) * kl_u + args.sel_weight * kl_s

            loss_d = torch.zeros((), device=device, dtype=torch.float32)
            if args.dstill_w > 0.0:
                k_max = max(1, min(BLOCK_SIZE - 2, int(args.dstill_k_max)))
                k_rev = int(np.random.randint(1, k_max + 1))
                with torch.no_grad():
                    t_emb = build_dstill_teacher_emb(blk_emb, tgt_np, k_rev)
                    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                        teach_h = model.forward_blocks(t_ctx, t_cpos, t_emb, t_bpos, t_cmask)
                # Tail masked slots j in [k_rev .. BLOCK_SIZE-2] have causal sight of clean prefix 1..k_rev
                sh_tail = pred_h[:, k_rev:, :].reshape(-1, HIDDEN).float()
                th_tail = teach_h[:, k_rev:, :].reshape(-1, HIDDEN).float()
                cos_l = (1.0 - F.cosine_similarity(sh_tail, th_tail, dim=-1, eps=1e-6)).mean()
                tk_tail = tk_i.view(args.batch_size, BLOCK_SIZE - 1, -1)[:, k_rev:, :].reshape(-1, tk_i.shape[1])
                w_cand = lm_head.rows_dequant(tk_tail)
                inv_td = 1.0 / max(float(args.dstill_temp), 0.1)
                with torch.no_grad():
                    tz = torch.einsum("nh,nch->nc", th_tail, w_cand) * inv_td
                    tp = F.softmax(tz, dim=-1)
                    tent = (tp * torch.log(tp.clamp_min(1e-12))).sum(dim=-1)
                sz = torch.einsum("nh,nch->nc", sh_tail, w_cand) * inv_td
                tkl_l = (tent - (tp * F.log_softmax(sz, dim=-1)).sum(dim=-1)).clamp_min(0.0).mean()
                loss_d = 0.5 * cos_l + 0.5 * tkl_l
                loss = loss + args.dstill_w * loss_d

            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at ep={ep+1} step={step} micro={micro} (kl_u={kl_u.item()} kl_s={kl_s.item()} d={loss_d.item()})")
            (loss / args.grad_accum).backward()
            run_u += float(kl_u.item())
            run_s += float(kl_s.item())
            run_d += float(loss_d.item())
            micro += 1

            if micro >= args.grad_accum:
                torch.nn.utils.clip_grad_norm_(main_params + sel_params, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                if step == 1 or step % 10 == 0 or step == total_steps:
                    el = (time.time() - t0) / 60.0
                    pct = 100.0 * step / max(total_steps, 1)
                    eta = (el * (total_steps - step) / step) if step > 0 else 0.0
                    print(f"[{pct:5.1f}%] ep={ep+1}/{args.epochs} step={step}/{total_steps} kl_u={run_u/micro:.4f} kl_s={run_s/micro:.4f} dstill={run_d/micro:.4f} lr={sched.get_last_lr()[0]:.2e} elapsed={el:.1f}m eta={eta:.1f}m", flush=True)
                run_u = run_s = run_d = 0.0
                micro = 0
                if args.dry_run_steps > 0 and step >= args.dry_run_steps:
                    model.export_safetensors(args.out)
                    print(f"DRY RUN COMPLETE at step={step} -> {args.out}")
                    return

        acc_ep = eval_val(f"ep{ep+1}")
        if acc_ep >= best_acc:
            best_acc = acc_ep
            model.export_safetensors(args.out)
        else:
            print(f"[ckpt] ep{ep+1} accept_sel={acc_ep:.4f} < best={best_acc:.4f}, keeping previous best {args.out}")

    print(f"DONE in {(time.time() - t0)/60.0:.1f} min | best_accept_sel={best_acc:.4f} -> {args.out}")


if __name__ == "__main__":
    main()
