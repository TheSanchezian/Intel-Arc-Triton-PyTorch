# Copyright 2026 TheSanchezian
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
"""Standalone memory-lean PyTorch XPU autograd ops for Dual Intel Arc A770 training.

Includes:
  1. ChunkedSoftcapCEKLFn:
     Single-pass fused Cut-Cross-Entropy + Top-K Logit-KL + stop-token boost over 262k vocab
     with logit softcapping. Keeps LM-head VRAM flat at ~0.4 GiB at ANY sequence length.
  2. BlockwiseCausalFlashAttnFn:
     Exact FlashAttention-2 tiled causal / sliding-window GQA supporting head_dim=512 global
     layers (avoids PyTorch XPU eager [B, H, L, L] fallback -> 4 GiB at 8k, 16 GiB at 16k)
     and sliding-window W=1024 layers at ~32 MB flat transient VRAM. Automatically skips
     dK/dV when K/V are frozen (Frozen-Memory Multi-Hop L17).
  3. FrozenMoEChunkFn:
     16-expert chunked BITCOS-Ternary (2-bit) / INT4 group-64 MoE with pure no_grad analytic
     GeGLU (gelu_pytorch_tanh) + orthonormal Hadamard-64 backward. Never retains unpacked BF16
     expert weights in autograd and avoids nested autograd.grad hangs under checkpointing.
"""
from __future__ import annotations

import math
from functools import lru_cache
from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F

GROUP_SIZE = 64
_LUT_CACHE: Dict[Tuple[str, str, torch.dtype], torch.Tensor] = {}


@lru_cache(maxsize=16)
def _hadamard_cpu_fp32(n: int) -> torch.Tensor:
    if n <= 0 or (n & (n - 1)) != 0:
        raise ValueError(f"Hadamard size must be a power of two, got {n}")
    h = torch.ones((1, 1), dtype=torch.float32)
    size = 1
    while size < n:
        top = torch.cat([h, h], dim=-1)
        bottom = torch.cat([h, -h], dim=-1)
        h = torch.cat([top, bottom], dim=0)
        size *= 2
    return (h / math.sqrt(n)).contiguous()


def hadamard_matrix(n: int, device: torch.device | str = "cpu", dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Return normalized orthonormal Walsh-Hadamard matrix H of shape [n, n] (H @ H.T == I)."""
    return _hadamard_cpu_fp32(n).to(device=device, dtype=dtype)


def _get_lut(mode: str, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    key = (mode, str(device), dtype)
    lut = _LUT_CACHE.get(key)
    if lut is None:
        b = torch.arange(256, dtype=torch.int16)
        if mode == "ternary":
            lut = torch.stack(
                [(b & 3) - 2, ((b >> 2) & 3) - 2, ((b >> 4) & 3) - 2, ((b >> 6) & 3) - 2],
                dim=-1,
            ).to(device=device, dtype=dtype)
        elif mode == "int4":
            lut = torch.stack([(b & 15) - 8, ((b >> 4) & 15) - 8], dim=-1).to(device=device, dtype=dtype)
        else:
            raise ValueError(f"Unknown quant mode: {mode}")
        _LUT_CACHE[key] = lut
    return lut


def dequantize_group64(
    packed: torch.Tensor,
    scales: torch.Tensor,
    mode: str,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """LUT dequantization of group-64 packed ternary (2-bit) or symmetric INT4 (4-bit) weights."""
    lut = _get_lut(mode, packed.device, dtype)
    q = lut[packed.to(torch.int32)]
    in_dim = packed.shape[-1] * lut.shape[-1]
    w = q.reshape(*packed.shape[:-1], in_dim // GROUP_SIZE, GROUP_SIZE) * scales.to(dtype=dtype).unsqueeze(-1)
    return w.reshape(*packed.shape[:-1], in_dim)


class FrozenMoEChunkFn(torch.autograd.Function):
    """Memory-lean 16-expert chunked BITCOS-Ternary/INT4 MoE with pure no_grad analytic backward."""

    @staticmethod
    def forward(
        ctx,
        chunk_x: torch.Tensor,
        chunk_w: torch.Tensor,
        e_ids: torch.Tensor,
        gate_up_qs: torch.Tensor,
        gate_up_scales: torch.Tensor,
        down_qs: torch.Tensor,
        down_scales: torch.Tensor,
        mode: str,
        hadamard_inter: int,
        act_fn,
        slice_lens: Tuple[int, ...],
    ) -> torch.Tensor:
        ctx.save_for_backward(chunk_x, chunk_w, e_ids, gate_up_qs, gate_up_scales, down_qs, down_scales)
        ctx.mode = mode
        ctx.hadamard_inter = hadamard_inter
        ctx.slice_lens = slice_lens

        with torch.no_grad():
            dt = chunk_x.dtype
            w_gu = dequantize_group64(gate_up_qs[e_ids], gate_up_scales[e_ids], mode, dtype=dt)
            w_dn = dequantize_group64(down_qs[e_ids], down_scales[e_ids], mode, dtype=dt)
            h_inter = hadamard_matrix(hadamard_inter, device=chunk_x.device, dtype=torch.float32)
            out = torch.empty_like(chunk_x)
            off = 0
            for pos, c in enumerate(slice_lens):
                cur = chunk_x[off : off + c]
                gate, up = F.linear(cur, w_gu[pos]).chunk(2, dim=-1)
                act = act_fn(gate) * up
                act_rot = torch.matmul(
                    act.float().reshape(-1, act.shape[-1] // hadamard_inter, hadamard_inter), h_inter.t()
                ).reshape_as(act).to(dt)
                out[off : off + c] = F.linear(act_rot, w_dn[pos]) * chunk_w[off : off + c]
                off += c
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        chunk_x, chunk_w, e_ids, gate_up_qs, gate_up_scales, down_qs, down_scales = ctx.saved_tensors
        mode = ctx.mode
        hadamard_inter = ctx.hadamard_inter
        slice_lens = ctx.slice_lens
        k_sqrt_2_over_pi = math.sqrt(2.0 / math.pi)
        c_gelu = 0.044715

        with torch.no_grad():
            dt = chunk_x.dtype
            w_gu = dequantize_group64(gate_up_qs[e_ids], gate_up_scales[e_ids], mode, dtype=dt)
            w_dn = dequantize_group64(down_qs[e_ids], down_scales[e_ids], mode, dtype=dt)
            h_inter = hadamard_matrix(hadamard_inter, device=chunk_x.device, dtype=torch.float32)

            grad_x = torch.empty_like(chunk_x)
            grad_w = torch.empty_like(chunk_w)
            off = 0
            for pos, c in enumerate(slice_lens):
                cur = chunk_x[off : off + c]
                cw = chunk_w[off : off + c]
                go = grad_out[off : off + c]

                gate, up = F.linear(cur, w_gu[pos]).chunk(2, dim=-1)
                gf = gate.float()
                u = k_sqrt_2_over_pi * (gf + c_gelu * gf * gf * gf)
                th = torch.tanh(u)
                g_val = (0.5 * gf * (1.0 + th)).to(dt)
                act = g_val * up
                act_rot = torch.matmul(
                    act.float().reshape(-1, act.shape[-1] // hadamard_inter, hadamard_inter), h_inter.t()
                ).reshape_as(act).to(dt)
                dn = F.linear(act_rot, w_dn[pos])

                grad_w[off : off + c] = (go.float() * dn.float()).sum(dim=-1, keepdim=True).to(cw.dtype)
                g_dn = go * cw
                g_act_rot = torch.matmul(g_dn, w_dn[pos])
                g_act = torch.matmul(
                    g_act_rot.float().reshape(-1, g_act_rot.shape[-1] // hadamard_inter, hadamard_inter), h_inter
                ).reshape_as(g_act_rot)
                d_gelu = 0.5 * (1.0 + th) + 0.5 * gf * (1.0 - th * th) * k_sqrt_2_over_pi * (1.0 + 3.0 * c_gelu * gf * gf)
                g_gate = (g_act * up.float() * d_gelu).to(dt)
                g_up = (g_act * g_val.float()).to(dt)
                g_gu = torch.cat([g_gate, g_up], dim=-1)
                grad_x[off : off + c] = torch.matmul(g_gu, w_gu[pos])
                off += c
        return grad_x, grad_w, None, None, None, None, None, None, None, None, None


class BlockwiseCausalFlashAttnFn(torch.autograd.Function):
    """Exact FlashAttention-2 tiled causal / sliding-window GQA (~32 MB transient VRAM at any L)."""

    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        scale: float,
        bq: int = 512,
        bk: int = 1024,
        sliding_window: int = 0,
    ):
        bsz, hq, seq_len, hd = q.shape
        hkv = k.shape[1]
        groups = hq // hkv
        dt = q.dtype
        dev = q.device

        out = torch.empty_like(q)
        lse = torch.empty((bsz, hq, seq_len), device=dev, dtype=torch.float32)

        with torch.no_grad():
            for q0 in range(0, seq_len, bq):
                q1 = min(q0 + bq, seq_len)
                ql = q1 - q0
                qb = q[:, :, q0:q1, :]
                m_i = torch.full((bsz, hq, ql), -float("inf"), device=dev, dtype=torch.float32)
                l_i = torch.zeros((bsz, hq, ql), device=dev, dtype=torch.float32)
                acc = torch.zeros((bsz, hq, ql, hd), device=dev, dtype=torch.float32)

                k_min = max(0, q0 - sliding_window + 1) if sliding_window > 0 else 0
                for k0 in range(k_min, q1, bk):
                    k1 = min(k0 + bk, q1)
                    kl = k1 - k0
                    kb = k[:, :, k0:k1, :]
                    vb = v[:, :, k0:k1, :]
                    if groups > 1:
                        kb = kb.unsqueeze(2).expand(bsz, hkv, groups, kl, hd).reshape(bsz, hq, kl, hd)
                        vb = vb.unsqueeze(2).expand(bsz, hkv, groups, kl, hd).reshape(bsz, hq, kl, hd)

                    scores = torch.matmul(qb, kb.transpose(-2, -1)).float()
                    if scale != 1.0:
                        scores = scores * scale
                    need_causal = k1 > q0
                    need_win = (sliding_window > 0) and ((q1 - 1) - k0 >= sliding_window)
                    if need_causal or need_win:
                        q_idx = torch.arange(q0, q1, device=dev).unsqueeze(1)
                        k_idx = torch.arange(k0, k1, device=dev).unsqueeze(0)
                        invalid = k_idx > q_idx
                        if need_win:
                            invalid = invalid | ((q_idx - k_idx) >= sliding_window)
                        scores = scores.masked_fill(invalid, -float("inf"))

                    tile_max = scores.max(dim=-1).values
                    m_new = torch.maximum(m_i, tile_max)
                    alpha = torch.where(torch.isfinite(m_i), torch.exp(m_i - m_new), torch.zeros_like(m_i))
                    p = torch.where(torch.isfinite(scores), torch.exp(scores - m_new.unsqueeze(-1)), torch.zeros_like(scores))
                    l_i = l_i * alpha + p.sum(dim=-1)
                    acc = acc * alpha.unsqueeze(-1) + torch.matmul(p.to(dt), vb).float()
                    m_i = m_new

                out[:, :, q0:q1, :] = (acc / l_i.unsqueeze(-1)).to(dt)
                lse[:, :, q0:q1] = m_i + torch.log(l_i)

        ctx.save_for_backward(q, k, v, out, lse)
        ctx.scale = scale
        ctx.bq = bq
        ctx.bk = bk
        ctx.sliding_window = sliding_window
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        q, k, v, out, lse = ctx.saved_tensors
        scale = ctx.scale
        bq = ctx.bq
        bk = ctx.bk
        sliding_window = ctx.sliding_window
        need_dq, need_dk, need_dv = ctx.needs_input_grad[0], ctx.needs_input_grad[1], ctx.needs_input_grad[2]

        bsz, hq, seq_len, hd = q.shape
        hkv = k.shape[1]
        groups = hq // hkv
        dt = q.dtype
        dev = q.device

        dq = torch.zeros_like(q) if need_dq else None
        dk = torch.zeros((bsz, hkv, seq_len, hd), device=dev, dtype=torch.float32) if need_dk else None
        dv = torch.zeros((bsz, hkv, seq_len, hd), device=dev, dtype=torch.float32) if need_dv else None

        with torch.no_grad():
            d_vec = (grad_out.float() * out.float()).sum(dim=-1)
            for q0 in range(0, seq_len, bq):
                q1 = min(q0 + bq, seq_len)
                ql = q1 - q0
                qb = q[:, :, q0:q1, :]
                gob = grad_out[:, :, q0:q1, :]
                lse_b = lse[:, :, q0:q1]
                db = d_vec[:, :, q0:q1]
                dq_b = torch.zeros((bsz, hq, ql, hd), device=dev, dtype=torch.float32) if need_dq else None

                k_min = max(0, q0 - sliding_window + 1) if sliding_window > 0 else 0
                for k0 in range(k_min, q1, bk):
                    k1 = min(k0 + bk, q1)
                    kl = k1 - k0
                    kb_raw = k[:, :, k0:k1, :]
                    vb_raw = v[:, :, k0:k1, :]
                    if groups > 1:
                        kb = kb_raw.unsqueeze(2).expand(bsz, hkv, groups, kl, hd).reshape(bsz, hq, kl, hd)
                        vb = vb_raw.unsqueeze(2).expand(bsz, hkv, groups, kl, hd).reshape(bsz, hq, kl, hd)
                    else:
                        kb, vb = kb_raw, vb_raw

                    scores = torch.matmul(qb, kb.transpose(-2, -1)).float()
                    if scale != 1.0:
                        scores = scores * scale
                    need_causal = k1 > q0
                    need_win = (sliding_window > 0) and ((q1 - 1) - k0 >= sliding_window)
                    if need_causal or need_win:
                        q_idx = torch.arange(q0, q1, device=dev).unsqueeze(1)
                        k_idx = torch.arange(k0, k1, device=dev).unsqueeze(0)
                        invalid = k_idx > q_idx
                        if need_win:
                            invalid = invalid | ((q_idx - k_idx) >= sliding_window)
                        scores = scores.masked_fill(invalid, -float("inf"))

                    p = torch.where(torch.isfinite(scores), torch.exp(scores - lse_b.unsqueeze(-1)), torch.zeros_like(scores))
                    if need_dv:
                        dv_tile = torch.matmul(p.to(dt).transpose(-2, -1), gob).float()
                        if groups > 1:
                            dv_tile = dv_tile.reshape(bsz, hkv, groups, kl, hd).sum(dim=2)
                        dv[:, :, k0:k1, :] += dv_tile

                    dp = torch.matmul(gob, vb.transpose(-2, -1)).float()
                    ds = p * (dp - db.unsqueeze(-1))
                    if scale != 1.0:
                        ds = ds * scale
                    ds_dt = ds.to(dt)

                    if need_dq:
                        dq_b += torch.matmul(ds_dt, kb).float()
                    if need_dk:
                        dk_tile = torch.matmul(ds_dt.transpose(-2, -1), qb).float()
                        if groups > 1:
                            dk_tile = dk_tile.reshape(bsz, hkv, groups, kl, hd).sum(dim=2)
                        dk[:, :, k0:k1, :] += dk_tile

                if need_dq:
                    dq[:, :, q0:q1, :] = dq_b.to(dt)

        return dq, (dk.to(dt) if need_dk else None), (dv.to(dt) if need_dv else None), None, None, None, None


def gqa_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    is_sliding: bool,
    sliding_window: int = 1024,
    scale: float = 1.0,
) -> torch.Tensor:
    """Exact Gemma-4 GQA SDPA using tiled FlashAttention-2 whenever L > 2048 (global) or L > W (sliding)."""
    bsz, hq, seq_len, hd = q.shape
    hkv = k.shape[1]
    groups = hq // hkv

    if (not is_sliding) and seq_len > 2048:
        return BlockwiseCausalFlashAttnFn.apply(q, k, v, float(scale), 512, 1024, 0).transpose(1, 2)
    if is_sliding and seq_len > sliding_window:
        return BlockwiseCausalFlashAttnFn.apply(q, k, v, float(scale), 512, 1024, int(sliding_window)).transpose(1, 2)

    if groups > 1:
        k_exp = k.unsqueeze(2).expand(bsz, hkv, groups, seq_len, hd).reshape(bsz, hq, seq_len, hd)
        v_exp = v.unsqueeze(2).expand(bsz, hkv, groups, seq_len, hd).reshape(bsz, hq, seq_len, hd)
    else:
        k_exp, v_exp = k, v
    return F.scaled_dot_product_attention(q, k_exp, v_exp, attn_mask=None, dropout_p=0.0, is_causal=True, scale=scale).transpose(1, 2)


class ChunkedSoftcapCEKLFn(torch.autograd.Function):
    """Fused Cut-Cross-Entropy + Top-K KL + stop-token boost over 262k vocab (flat ~0.4 GiB VRAM)."""

    @staticmethod
    def forward(
        ctx,
        h_sel: torch.Tensor,
        lm_head_weight: torch.Tensor,
        tgt_ids: torch.Tensor,
        teacher_top_ids: Optional[torch.Tensor],
        teacher_top_vals: Optional[torch.Tensor],
        teacher_lse: Optional[torch.Tensor],
        softcap: float,
        ce_weight: float,
        kl_weight: float,
        stop_token_id: int,
        stop_weight: float,
        chunk_tokens: int,
    ):
        m_tot = h_sel.shape[0]
        device = h_sel.device
        need_grad = h_sel.requires_grad

        stop_cnt = int((tgt_ids == stop_token_id).sum().item()) if (stop_token_id >= 0 and stop_weight > 0.0) else 0
        w_ce = ce_weight / float(m_tot) if ce_weight > 0.0 else 0.0
        w_kl = kl_weight / float(m_tot) if (kl_weight > 0.0 and teacher_top_ids is not None) else 0.0
        w_stop = (stop_weight / float(stop_cnt)) if (stop_cnt > 0 and stop_weight > 0.0) else 0.0

        ce_sum = torch.zeros((), device=device, dtype=torch.float32)
        kl_sum = torch.zeros((), device=device, dtype=torch.float32)
        stop_sum = torch.zeros((), device=device, dtype=torch.float32)
        grad_h = torch.zeros_like(h_sel) if need_grad else None

        with torch.no_grad():
            for c0 in range(0, m_tot, chunk_tokens):
                c1 = min(c0 + chunk_tokens, m_tot)
                n_c = c1 - c0
                raw = F.linear(h_sel[c0:c1], lm_head_weight).float()
                th = torch.tanh(raw / softcap)
                logits = th * softcap
                s_lse = torch.logsumexp(logits, dim=-1)

                tgt_c = tgt_ids[c0:c1]
                row_idx = torch.arange(n_c, device=device)
                is_stop = (tgt_c == stop_token_id) if w_stop > 0.0 else None

                if w_ce > 0.0 or w_stop > 0.0:
                    ce_tok = s_lse - logits[row_idx, tgt_c]
                    if w_ce > 0.0:
                        ce_sum = ce_sum + ce_tok.sum()
                    if is_stop is not None and is_stop.any():
                        stop_sum = stop_sum + ce_tok[is_stop].sum()

                t_ids_c = t_prob_c = None
                if w_kl > 0.0:
                    t_ids_c = teacher_top_ids[c0:c1]
                    s_top_logp = logits.gather(-1, t_ids_c) - s_lse.unsqueeze(-1)
                    t_logp = teacher_top_vals[c0:c1] - teacher_lse[c0:c1].unsqueeze(-1)
                    t_prob_c = torch.exp(t_logp)
                    kl_sum = kl_sum + (t_prob_c * (t_logp - s_top_logp)).sum()

                if need_grad:
                    probs = torch.exp(logits - s_lse.unsqueeze(-1))
                    row_scale = torch.full((n_c,), w_ce, device=device, dtype=torch.float32)
                    if is_stop is not None and is_stop.any():
                        row_scale = row_scale + is_stop.float() * w_stop
                    if w_kl > 0.0:
                        row_scale = row_scale + w_kl * t_prob_c.sum(dim=-1)

                    d_logits = probs * row_scale.unsqueeze(-1)
                    if w_ce > 0.0:
                        d_logits[row_idx, tgt_c] -= w_ce
                    if is_stop is not None and is_stop.any():
                        d_logits[row_idx[is_stop], tgt_c[is_stop]] -= w_stop
                    if w_kl > 0.0:
                        d_logits.scatter_add_(-1, t_ids_c, -w_kl * t_prob_c)

                    d_raw = d_logits * (1.0 - th * th)
                    grad_h[c0:c1] = torch.matmul(d_raw.to(lm_head_weight.dtype), lm_head_weight)

        ce_mean = ce_sum / float(m_tot)
        kl_mean = kl_sum / float(m_tot)
        total = ce_weight * ce_mean + kl_weight * kl_mean
        if stop_cnt > 0 and stop_weight > 0.0:
            total = total + stop_weight * (stop_sum / float(stop_cnt))

        if need_grad:
            ctx.save_for_backward(grad_h)
        return total, ce_mean, kl_mean

    @staticmethod
    def backward(ctx, grad_total, grad_ce, grad_kl):
        (grad_h,) = ctx.saved_tensors
        return grad_h * grad_total.to(grad_h.dtype), None, None, None, None, None, None, None, None, None, None, None
