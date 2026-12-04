"""Frozen-Memory Multi-Hop 256k Looped Gemma-4-26B-A4B for Dual Intel Arc A770 (XPU).

Architecture:
  - Prelude  L0..L11 : 100% frozen BITCOS-Ternary/INT4 trunk (runs once under torch.no_grad).
  - Core     L12..L17: 1 macro-block (5x sliding W=1024 + 1x global L17), run T passes.
      * Pass 0 runs 100% frozen (no adapters, torch.no_grad), producing:
          - anchor = L11_out
          - s0     = L17_pass0_out
          - (l17_k0, l17_v0) = exact frozen Google 256k K/V memory bank for L17.
      * Passes p = 1..T-1 apply:
          - WorkspaceEntry(anchor, m_prev, p_idx, rem_idx)
          - Per-layer CrossPassMixer(x, m_prev, p_idx, rem_idx)
          - Pass-conditioned LoRA (r=16, alpha=32) on q/o/mlp/router (and k/v on sliding L12..L16 ONLY)
          - Frozen-Memory Multi-Hop L17: computes ONLY refined Q_p via q_proj LoRA and
            attends against frozen Pass-0 (l17_k0, l17_v0) — zero 256k KV drift & 3x less global KV!
      * All 128 routed experts remain 100% frozen in packed BITCOS-Ternary/INT4.
  - Coda     L18..L29: frozen trunk + unconditioned LoRA (r=16, alpha=32) on L24..L29.

Memory / Speed Features:
  - FrozenQuantLinear avoids storing unpacked BF16 expert weights in autograd (~1.5 GB saved/layer).
  - Exact O(L * W) chunked sliding-window SDPA (W=1024) avoids dense [L, L] masks (8x faster at 16k).
  - Optional pos_offset shifts RoPE position_ids up to 240k+ for 256k context preservation.
  - Exports canonical F32 safetensors adapter directly loadable by the OpenVINO Arc backend.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file as load_safetensors
from safetensors.torch import save_file as save_safetensors
from torch.utils.checkpoint import checkpoint
from transformers.models.gemma4.modeling_gemma4 import apply_rotary_pos_emb

import os

PKG_ROOT = Path(__file__).resolve().parent.parent
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from gemma4_loader import DEFAULT_MODEL_DIR, Gemma4ShardReader
from kernels.multihop_ops import dequantize_group64, hadamard_matrix

DEFAULT_QUANT_DIR = Path(os.environ.get("GEMMA4_QUANT_DIR", "/path/to/bitcos_quant_dir"))


# ---------------------------------------------------------------------------
# Fast Frozen Packed BITCOS-Ternary / INT4 Experts (Zero Expert LoRA)
# ---------------------------------------------------------------------------

class _FrozenMoEChunkFn(torch.autograd.Function):
    """Memory-lean, 16x-fewer-launch autograd fn for a chunk of <=16 frozen packed experts.

    Unpacks the 16 experts ONCE in forward and ONCE in backward without retaining unpacked
    BF16 weights in autograd (~126 MB transient VRAM instead of 1.5 GB/layer).
    """

    @staticmethod
    def forward(
        ctx,
        chunk_x: torch.Tensor,         # [N_chunk, 2816] BF16 (already Hadamard-256 rotated)
        chunk_w: torch.Tensor,         # [N_chunk, 1] router weights
        e_ids: torch.Tensor,           # [K_chunk] long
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
        ctx.act_fn = act_fn
        ctx.slice_lens = slice_lens

        with torch.no_grad():
            w_gu = dequantize_group64(gate_up_qs[e_ids], gate_up_scales[e_ids], mode, dtype=chunk_x.dtype)
            w_dn = dequantize_group64(down_qs[e_ids], down_scales[e_ids], mode, dtype=chunk_x.dtype)
            h_inter = hadamard_matrix(hadamard_inter, device=chunk_x.device, dtype=torch.float32)
            out = torch.empty_like(chunk_x)
            off = 0
            for pos, c in enumerate(slice_lens):
                cur = chunk_x[off : off + c]
                gate, up = F.linear(cur, w_gu[pos]).chunk(2, dim=-1)
                act = act_fn(gate) * up
                act_rot = torch.matmul(act.float().reshape(-1, act.shape[-1] // hadamard_inter, hadamard_inter), h_inter.t()).reshape_as(act).to(chunk_x.dtype)
                out[off : off + c] = F.linear(act_rot, w_dn[pos]) * chunk_w[off : off + c]
                off += c
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        """Pure no_grad analytic backward of GeGLU(gelu_pytorch_tanh) + Hadamard-64 + down_proj * w."""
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

                # Recompute forward intermediates in pure no_grad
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

                # Analytic backward
                grad_w[off : off + c] = (go.float() * dn.float()).sum(dim=-1, keepdim=True).to(cw.dtype)
                g_dn = go * cw
                g_act_rot = torch.matmul(g_dn, w_dn[pos])
                # H64 is symmetric orthonormal (H64.T == H64)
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


class FrozenRotatedExperts(nn.Module):
    """100% frozen packed BITCOS-Ternary / INT4 Hadamard-rotated 128 routed experts."""

    def __init__(self, quant_payload: dict, act_fn, chunk_experts: int = 16):
        super().__init__()
        self.mode: str = quant_payload["mode"]  # "ternary" or "int4"
        self.hadamard_in: int = int(quant_payload["hadamard_in"])        # 256
        self.hadamard_inter: int = int(quant_payload["hadamard_inter"])  # 64
        self.act_fn = act_fn
        self.num_experts = int(quant_payload["gate_up_qs"].shape[0])
        self.chunk_experts = chunk_experts

        self.register_buffer("gate_up_qs", quant_payload["gate_up_qs"], persistent=True)
        self.register_buffer("gate_up_scales", quant_payload["gate_up_scales"], persistent=True)
        self.register_buffer("down_qs", quant_payload["down_qs"], persistent=True)
        self.register_buffer("down_scales", quant_payload["down_scales"], persistent=True)

    @staticmethod
    def _rotate_blocks(x: torch.Tensor, block_size: int) -> torch.Tensor:
        h_mat = hadamard_matrix(block_size, device=x.device, dtype=torch.float32)
        orig = x.shape
        x32 = x.float().reshape(-1, orig[-1] // block_size, block_size)
        return torch.matmul(x32, h_mat.t()).reshape(orig).to(x.dtype)

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        x_rot = self._rotate_blocks(hidden_states, self.hadamard_in)
        t_len, k = top_k_index.shape
        with torch.no_grad():
            flat_exp = top_k_index.reshape(-1)
            flat_tok = torch.arange(t_len, device=hidden_states.device).unsqueeze(1).expand(t_len, k).reshape(-1)
            order = torch.argsort(flat_exp, stable=True)
            sorted_exp = flat_exp[order]
            sorted_tok = flat_tok[order]
            counts = torch.bincount(sorted_exp, minlength=self.num_experts).tolist()

        sorted_w = top_k_weights.reshape(-1, 1)[order]
        sorted_x = x_rot[sorted_tok]
        final = torch.zeros_like(hidden_states)

        active_entries: List[Tuple[int, int, int]] = []
        offset = 0
        for e, c in enumerate(counts):
            if c > 0:
                active_entries.append((e, offset, c))
                offset += c

        need_grad = torch.is_grad_enabled() and (hidden_states.requires_grad or top_k_weights.requires_grad)

        for b0 in range(0, len(active_entries), self.chunk_experts):
            batch = active_entries[b0 : b0 + self.chunk_experts]
            e_ids = torch.tensor([x[0] for x in batch], device=x_rot.device, dtype=torch.long)
            start_off = batch[0][1]
            end_off = batch[-1][1] + batch[-1][2]
            slice_lens = tuple(x[2] for x in batch)
            tok_chunk = sorted_tok[start_off:end_off]

            if not need_grad:
                w_gu = dequantize_group64(self.gate_up_qs[e_ids], self.gate_up_scales[e_ids], self.mode, dtype=x_rot.dtype)
                w_dn = dequantize_group64(self.down_qs[e_ids], self.down_scales[e_ids], self.mode, dtype=x_rot.dtype)
                for pos, (_, off, c) in enumerate(batch):
                    cur = sorted_x[off : off + c]
                    gate, up = F.linear(cur, w_gu[pos]).chunk(2, dim=-1)
                    act = self.act_fn(gate) * up
                    act_rot = self._rotate_blocks(act, self.hadamard_inter)
                    out_e = F.linear(act_rot, w_dn[pos]) * sorted_w[off : off + c]
                    # Per-expert index_add_ has strictly unique token indices (no XPU BF16 race!)
                    final.index_add_(0, sorted_tok[off : off + c], out_e.to(final.dtype))
            else:
                out_chunk = _FrozenMoEChunkFn.apply(
                    sorted_x[start_off:end_off],
                    sorted_w[start_off:end_off],
                    e_ids,
                    self.gate_up_qs,
                    self.gate_up_scales,
                    self.down_qs,
                    self.down_scales,
                    self.mode,
                    self.hadamard_inter,
                    self.act_fn,
                    slice_lens,
                )
                local_off = 0
                for _, off, c in batch:
                    final.index_add_(0, sorted_tok[off : off + c], out_chunk[local_off : local_off + c].to(final.dtype))
                    local_off += c
        return final


# ---------------------------------------------------------------------------
# Exact O(L * W) Chunked Sliding-Window SDPA + Global SDPA
# ---------------------------------------------------------------------------

_SLIDING_MASK_CACHE: Dict[Tuple[str, int, int, int, int], torch.Tensor] = {}


def _get_sliding_block_mask(
    device: torch.device,
    q_len: int,
    k_len: int,
    q_offset_in_k: int,
    window: int,
) -> torch.Tensor:
    key = (str(device), q_len, k_len, q_offset_in_k, window)
    m = _SLIDING_MASK_CACHE.get(key)
    if m is None:
        q_idx = torch.arange(q_len, device=device).unsqueeze(1) + q_offset_in_k
        k_idx = torch.arange(k_len, device=device).unsqueeze(0)
        diff = q_idx - k_idx
        m = (diff >= 0) & (diff < window)  # bool [q_len, k_len]
        _SLIDING_MASK_CACHE[key] = m
    return m


class _BlockwiseCausalFlashAttnFn(torch.autograd.Function):
    """Exact FlashAttention-2 blockwise causal/sliding GQA on Intel Arc XPU.

    Keeps transient attention VRAM flat at ~32 MB at ANY sequence length (4k, 8k, 16k, 32k+)
    for both global (head_dim=512) and sliding-window (W=1024, head_dim=256) layers,
    and skips dk/dv completely when k/v are frozen (Frozen-Memory Multi-Hop L17!).
    """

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
        # q: [B, Hq, L, D], k/v: [B, Hkv, L, D]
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
                qb = q[:, :, q0:q1, :]  # [B, Hq, ql, D]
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
            d_vec = (grad_out.float() * out.float()).sum(dim=-1)  # [B, Hq, L]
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

                    p = torch.where(torch.isfinite(scores), torch.exp(scores - lse_b.unsqueeze(-1)), torch.zeros_like(scores))  # [B, Hq, ql, kl] FP32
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
    """Exact Gemma-4 GQA SDPA: [B, Hq, L, D] x [B, Hkv, L, D] -> [B, L, Hq, D].

    Uses exact FlashAttention-2 tiled causal/sliding SDPA whenever L > 2048 (global) or
    L > sliding_window (sliding), keeping transient attention VRAM flat at ~32 MB up to 16k+!
    """
    bsz, hq, seq_len, hd = q.shape
    hkv = k.shape[1]
    groups = hq // hkv

    if (not is_sliding) and seq_len > 2048:
        out = _BlockwiseCausalFlashAttnFn.apply(q, k, v, float(scale), 512, 1024, 0)
        return out.transpose(1, 2)

    if is_sliding and seq_len > sliding_window:
        out = _BlockwiseCausalFlashAttnFn.apply(q, k, v, float(scale), 512, 1024, int(sliding_window))
        return out.transpose(1, 2)

    if groups > 1:
        k_exp = k.unsqueeze(2).expand(bsz, hkv, groups, seq_len, hd).reshape(bsz, hq, seq_len, hd)
        v_exp = v.unsqueeze(2).expand(bsz, hkv, groups, seq_len, hd).reshape(bsz, hq, seq_len, hd)
    else:
        k_exp, v_exp = k, v

    out = F.scaled_dot_product_attention(q, k_exp, v_exp, attn_mask=None, dropout_p=0.0, is_causal=True, scale=scale)
    return out.transpose(1, 2)


# ---------------------------------------------------------------------------
# Canonical Loop Modules (Exact Match to gemmaloop & OpenVINO Backend)
# ---------------------------------------------------------------------------

def _rms_norm_f32(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * inv_rms * weight.float()).to(x.dtype)


def _rms_match_f32(src: torch.Tensor, ref: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    sf = src.float()
    rf = ref.float()
    s_rms = torch.sqrt(sf.pow(2).mean(dim=-1, keepdim=True) + eps)
    r_rms = torch.sqrt(rf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (sf * (r_rms / s_rms)).to(src.dtype)


class PassConditionedLoRA(nn.Module):
    """Pass-conditioned LoRA branch matching gemmaloop & OpenVINO fold_lora_ab_eff.

    Forward delta: ((x @ lora_a.T) * (1 + pass_delta[pi] + rem_delta[ri])) @ lora_b.T * (alpha / r).
    Zero-initialized lora_b ensures exact identity (delta == 0) at step 0.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        r: int = 16,
        alpha: float = 32.0,
        max_passes: int = 8,
        pass_conditioned: bool = True,
    ):
        super().__init__()
        self.r = r
        self.alpha = float(alpha)
        self.scaling = self.alpha / float(r)
        self.pass_conditioned = pass_conditioned
        self.max_passes = max_passes

        self.lora_a = nn.Parameter(torch.empty((r, in_features), dtype=torch.float32))
        self.lora_b = nn.Parameter(torch.zeros((out_features, r), dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))
        if pass_conditioned:
            self.pass_delta = nn.Parameter(torch.zeros((max_passes, r), dtype=torch.float32))
            self.rem_delta = nn.Parameter(torch.zeros((max_passes, r), dtype=torch.float32))

    def forward(self, x: torch.Tensor, p_idx: Optional[int] = None, rem_idx: Optional[int] = None) -> torch.Tensor:
        dt = x.dtype
        h = F.linear(x, self.lora_a.to(dt))
        if self.pass_conditioned and p_idx is not None and rem_idx is not None:
            cap = self.max_passes - 1
            pi = max(0, min(int(p_idx), cap))
            ri = max(0, min(int(rem_idx), cap))
            gate = (1.0 + self.pass_delta[pi] + self.rem_delta[ri]).to(dt)
            h = h * gate
        return F.linear(h, self.lora_b.to(dt)) * self.scaling


class WorkspaceEntry(nn.Module):
    """Anchor + previous-pass state fusion before each core pass p >= 1."""

    def __init__(self, hidden_size: int = 2816, rank: int = 128, max_passes: int = 8, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.max_passes = max_passes
        self.norm_s = nn.Parameter(torch.ones((hidden_size,), dtype=torch.float32))
        self.norm_a = nn.Parameter(torch.ones((hidden_size,), dtype=torch.float32))
        self.entry_a = nn.Parameter(torch.empty((rank, 2 * hidden_size), dtype=torch.float32))
        self.entry_b = nn.Parameter(torch.zeros((hidden_size, rank), dtype=torch.float32))
        nn.init.kaiming_uniform_(self.entry_a, a=math.sqrt(5))

        self.g_state_base = nn.Parameter(torch.zeros((hidden_size,), dtype=torch.float32))
        self.g_state_pass = nn.Parameter(torch.zeros((max_passes, hidden_size), dtype=torch.float32))
        self.g_state_rem = nn.Parameter(torch.zeros((max_passes, hidden_size), dtype=torch.float32))

        # Init g_mix_base = 1.0 while entry_b = 0.0 -> exact zero output at step 0 with non-zero grad (no saddle point!)
        self.g_mix_base = nn.Parameter(torch.ones((hidden_size,), dtype=torch.float32))
        self.g_mix_pass = nn.Parameter(torch.zeros((max_passes, hidden_size), dtype=torch.float32))
        self.g_mix_rem = nn.Parameter(torch.zeros((max_passes, hidden_size), dtype=torch.float32))

    def forward(self, anchor: torch.Tensor, s_prev: torch.Tensor, p_idx: int, rem_idx: int) -> torch.Tensor:
        dt = anchor.dtype
        ns = _rms_norm_f32(s_prev, self.norm_s, self.eps)
        na = _rms_norm_f32(anchor, self.norm_a, self.eps)
        s_hat = _rms_match_f32(ns, anchor, self.eps)

        cap = self.max_passes - 1
        pi = max(0, min(int(p_idx), cap))
        ri = max(0, min(int(rem_idx), cap))
        gs = torch.tanh(self.g_state_base + self.g_state_pass[pi] + self.g_state_rem[ri]).to(dt)
        gm = (self.g_mix_base + self.g_mix_pass[pi] + self.g_mix_rem[ri]).to(dt)

        cat = torch.cat([ns, na], dim=-1)
        delta = F.linear(F.linear(cat, self.entry_a.to(dt)), self.entry_b.to(dt)) * gm
        return anchor + gs * (s_hat - anchor) + delta


class CrossPassMixer(nn.Module):
    """Per-layer cross-pass residual mixer for core layers L12..L17 on pass p >= 1."""

    def __init__(self, hidden_size: int = 2816, rank: int = 128, max_passes: int = 8, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.max_passes = max_passes
        self.norm_weight = nn.Parameter(torch.ones((hidden_size,), dtype=torch.float32))
        self.mix_a = nn.Parameter(torch.empty((rank, hidden_size), dtype=torch.float32))
        self.mix_b = nn.Parameter(torch.zeros((hidden_size, rank), dtype=torch.float32))
        nn.init.kaiming_uniform_(self.mix_a, a=math.sqrt(5))

        # Init gamma = 1.0 while mix_b = 0.0 -> exact zero output at step 0 with non-zero grad (no saddle point!)
        self.gamma = nn.Parameter(torch.ones((hidden_size,), dtype=torch.float32))
        self.gamma_pass = nn.Parameter(torch.zeros((max_passes, hidden_size), dtype=torch.float32))
        self.gamma_rem = nn.Parameter(torch.zeros((max_passes, hidden_size), dtype=torch.float32))

        self.delta_kappa = nn.Parameter(torch.zeros((hidden_size,), dtype=torch.float32))
        self.dkappa_pass = nn.Parameter(torch.zeros((max_passes, hidden_size), dtype=torch.float32))
        self.dkappa_rem = nn.Parameter(torch.zeros((max_passes, hidden_size), dtype=torch.float32))

    def forward(self, x: torch.Tensor, m_prev: torch.Tensor, p_idx: int, rem_idx: int) -> torch.Tensor:
        dt = x.dtype
        cap = self.max_passes - 1
        pi = max(0, min(int(p_idx), cap))
        ri = max(0, min(int(rem_idx), cap))
        g = (self.gamma + self.gamma_pass[pi] + self.gamma_rem[ri]).to(dt)
        dk = (self.delta_kappa + self.dkappa_pass[pi] + self.dkappa_rem[ri]).to(dt)

        u = _rms_norm_f32(m_prev, self.norm_weight, self.eps)
        delta = F.linear(F.linear(u, self.mix_a.to(dt)), self.mix_b.to(dt)) * g
        return x * (1.0 + dk) + delta


class LayerLoRABundle(nn.Module):
    """Holds all LoRA branches for one decoder layer (core pass-conditioned or coda unconditioned)."""

    def __init__(
        self,
        layer,
        *,
        r: int = 16,
        alpha: float = 32.0,
        max_passes: int = 8,
        pass_conditioned: bool = True,
        freeze_kv: bool = False,
    ):
        super().__init__()
        self.freeze_kv = freeze_kv
        attn = layer.self_attn
        mlp = layer.mlp

        self.q_proj = PassConditionedLoRA(attn.q_proj.in_features, attn.q_proj.out_features, r, alpha, max_passes, pass_conditioned)
        if not freeze_kv:
            self.k_proj = PassConditionedLoRA(attn.k_proj.in_features, attn.k_proj.out_features, r, alpha, max_passes, pass_conditioned)
            self.v_proj = (
                PassConditionedLoRA(attn.v_proj.in_features, attn.v_proj.out_features, r, alpha, max_passes, pass_conditioned)
                if attn.v_proj is not None
                else None
            )
        else:
            self.k_proj = None
            self.v_proj = None
        self.o_proj = PassConditionedLoRA(attn.o_proj.in_features, attn.o_proj.out_features, r, alpha, max_passes, pass_conditioned)

        self.gate_proj = PassConditionedLoRA(mlp.gate_proj.in_features, mlp.gate_proj.out_features, r, alpha, max_passes, pass_conditioned)
        self.up_proj = PassConditionedLoRA(mlp.up_proj.in_features, mlp.up_proj.out_features, r, alpha, max_passes, pass_conditioned)
        self.down_proj = PassConditionedLoRA(mlp.down_proj.in_features, mlp.down_proj.out_features, r, alpha, max_passes, pass_conditioned)
        self.router_proj = PassConditionedLoRA(layer.router.proj.in_features, layer.router.proj.out_features, r, alpha, max_passes, pass_conditioned)


class _ChunkedSoftcapCEKLFn(torch.autograd.Function):
    """Fused Cut-Cross-Entropy + Top-K KL over 262k vocab with flat ~0.4 GiB VRAM at ANY seq_len.

    Because lm_head_weight is frozen, computes exact FP32 loss AND exact grad_h_sel in a single
    chunked pass (never retaining [M, 262144] logits in autograd!).
    """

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

        stop_cnt = 0
        if stop_token_id >= 0 and stop_weight > 0.0:
            stop_cnt = int((tgt_ids == stop_token_id).sum().item())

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
                raw = F.linear(h_sel[c0:c1], lm_head_weight).float()  # [c, V]
                th = torch.tanh(raw / softcap)
                logits = th * softcap
                s_lse = torch.logsumexp(logits, dim=-1)  # [c]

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
                        z_top = t_prob_c.sum(dim=-1)
                        row_scale = row_scale + w_kl * z_top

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


# ---------------------------------------------------------------------------
# Dual-Arc A770 Multi-Hop 256k Looped Gemma-4 Model
# ---------------------------------------------------------------------------

class MultiHopLoopedGemma4(nn.Module):
    """Frozen-Memory Multi-Hop 256k Looped Gemma-4-26B-A4B across 2x Intel Arc A770."""

    def __init__(
        self,
        quant_dir: Path | str = DEFAULT_QUANT_DIR,
        model_dir: Path | str = DEFAULT_MODEL_DIR,
        *,
        core_start: int = 12,
        core_end: int = 18,
        coda_lora_layers: int = 6,
        lora_r: int = 16,
        lora_alpha: float = 32.0,
        mixer_rank: int = 128,
        max_passes: int = 8,
        layout: str = "balanced",  # "balanced" (xpu:0=embed+L0..17, xpu:1=L18..29+lm_head) or "core_heavy"
        use_grad_checkpoint: bool = True,
    ):
        super().__init__()
        self.quant_dir = Path(quant_dir)
        self.core_start = core_start
        self.core_end = core_end
        self.core_len = core_end - core_start
        self.coda_lora_layers = coda_lora_layers
        self.coda_lora_start = 30 - coda_lora_layers
        self.lora_r = lora_r
        self.lora_alpha = float(lora_alpha)
        self.mixer_rank = mixer_rank
        self.max_passes = max_passes
        self.layout = layout
        self.use_grad_checkpoint = use_grad_checkpoint

        self.dev0 = torch.device("xpu:0")
        self.dev1 = torch.device("xpu:1" if torch.xpu.device_count() >= 2 else "xpu:0")

        with open(self.quant_dir / "quant_manifest.json", "r", encoding="utf-8") as f:
            self.manifest = json.load(f)
        promoted = set(self.manifest["promoted_int4_layers"])

        reader = Gemma4ShardReader(model_dir)
        self.text_config = reader.text_config
        self.num_layers = self.text_config.num_hidden_layers
        self.hidden_size = self.text_config.hidden_size
        self.sliding_window = int(self.text_config.sliding_window)
        self.softcap = float(self.text_config.final_logit_softcapping)
        self.rms_eps = float(self.text_config.rms_norm_eps)

        assert self.num_layers == 30
        assert self.text_config.layer_types[core_end - 1] == "full_attention", "Core exit L17 must be full_attention!"

        # Device map
        if layout == "balanced":
            self.prelude_dev = self.dev0
            self.core_dev = self.dev0
            self.coda_dev = self.dev1
            self.embed_dev = self.dev0
            self.lm_head_dev = self.dev1
        elif layout == "core_heavy":
            self.prelude_dev = self.dev1
            self.core_dev = self.dev0
            self.coda_dev = self.dev1
            self.embed_dev = self.dev1
            self.lm_head_dev = self.dev1
        else:
            raise ValueError(f"Unknown layout: {layout}")

        print(
            f"[MultiHopLoopedGemma4] layout={layout} | prelude={self.prelude_dev} core(L{core_start}..{core_end-1})={self.core_dev} "
            f"coda(L{core_end}..29)={self.coda_dev}",
            flush=True,
        )

        # Embeddings & tied LM head
        self.embed_tokens = reader.load_embed_tokens(device=self.embed_dev, dtype=torch.bfloat16)
        for p in self.embed_tokens.parameters():
            p.requires_grad_(False)

        if self.lm_head_dev == self.embed_dev:
            self.lm_head_weight = self.embed_tokens.weight  # zero duplication!
        else:
            self.register_buffer(
                "lm_head_weight",
                reader.get_tensor("model.language_model.embed_tokens.weight", device=self.lm_head_dev, dtype=torch.bfloat16),
                persistent=False,
            )

        self.rotary_0 = reader.build_rotary_emb(device=self.dev0)
        self.rotary_1 = reader.build_rotary_emb(device=self.dev1)

        # Load all 30 frozen trunk layers with packed BITCOS-Ternary/INT4 experts
        self.layers = nn.ModuleList()
        self.layer_devs: List[torch.device] = []
        for i in range(self.num_layers):
            if i < core_start:
                dev = self.prelude_dev
            elif i < core_end:
                dev = self.core_dev
            else:
                dev = self.coda_dev
            self.layer_devs.append(dev)

            layer = reader.load_decoder_layer(i, device="cpu", dtype=torch.bfloat16)
            for p in layer.parameters():
                p.requires_grad_(False)

            mode = "int4" if i in promoted else "ternary"
            q_path = self.quant_dir / "layers" / f"layer_{i:02d}_{mode}.pt"
            q_payload = torch.load(q_path, map_location="cpu", weights_only=False)
            act_fn = layer.experts.act_fn
            del layer.experts
            layer.experts = FrozenRotatedExperts(q_payload, act_fn=act_fn)
            layer = layer.to(device=dev)
            self.layers.append(layer)

        self.final_norm = reader.load_final_norm(device=self.coda_dev, dtype=torch.bfloat16)
        for p in self.final_norm.parameters():
            p.requires_grad_(False)
        reader.close()

        # Trainable Multi-Hop Loop Adapter (~13.8M FP32 params)
        self.workspace_entry = WorkspaceEntry(
            hidden_size=self.hidden_size, rank=mixer_rank, max_passes=max_passes, eps=self.rms_eps
        ).to(self.core_dev)

        self.core_mixers = nn.ModuleList(
            [
                CrossPassMixer(hidden_size=self.hidden_size, rank=mixer_rank, max_passes=max_passes, eps=self.rms_eps).to(self.core_dev)
                for _ in range(self.core_len)
            ]
        )

        # Core LoRAs: L17 (global) has freeze_kv=True (Frozen-Memory Multi-Hop L17!)
        self.core_loras = nn.ModuleList()
        for li in range(core_start, core_end):
            is_global = self.text_config.layer_types[li] == "full_attention"
            bundle = LayerLoRABundle(
                self.layers[li],
                r=lora_r,
                alpha=lora_alpha,
                max_passes=max_passes,
                pass_conditioned=True,
                freeze_kv=is_global,
            ).to(self.core_dev)
            self.core_loras.append(bundle)

        # Coda LoRAs: L24..L29 (unconditioned)
        self.coda_loras = nn.ModuleList()
        for li in range(self.coda_lora_start, self.num_layers):
            bundle = LayerLoRABundle(
                self.layers[li],
                r=lora_r,
                alpha=lora_alpha,
                max_passes=max_passes,
                pass_conditioned=False,
                freeze_kv=False,
            ).to(self.coda_dev)
            self.coda_loras.append(bundle)

        n_core = sum(p.numel() for p in self.core_trainable_params())
        n_coda = sum(p.numel() for p in self.coda_trainable_params())
        print(
            f"[MultiHopLoopedGemma4] Loaded! Trainable FP32 params: {(n_core + n_coda)/1e6:.2f}M "
            f"(core={n_core/1e6:.2f}M on {self.core_dev}, coda={n_coda/1e6:.2f}M on {self.coda_dev}; "
            f"L17 k_proj strictly frozen; all 128 routed experts strictly frozen).",
            flush=True,
        )

    def core_trainable_params(self) -> List[nn.Parameter]:
        return [
            p
            for m in (self.workspace_entry, self.core_mixers, self.core_loras)
            for p in m.parameters()
            if p.requires_grad
        ]

    def coda_trainable_params(self) -> List[nn.Parameter]:
        return [p for p in self.coda_loras.parameters() if p.requires_grad]

    def _rotary_for(self, device: torch.device):
        return self.rotary_0 if device == self.dev0 else self.rotary_1

    def _run_decoder_layer(
        self,
        layer_idx: int,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        *,
        lora: Optional[LayerLoRABundle] = None,
        p_idx: Optional[int] = None,
        rem_idx: Optional[int] = None,
        frozen_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        return_kv: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        """Run one Gemma-4 decoder layer with optional LoRA + optional Frozen-Memory KV reuse."""
        layer = self.layers[layer_idx]
        attn = layer.self_attn
        is_sliding = attn.is_sliding

        residual = hidden_states
        h_ln = layer.input_layernorm(hidden_states)

        bsz, seq_len, _ = h_ln.shape
        hidden_shape = (bsz, seq_len, -1, attn.head_dim)

        # Query projection (+ optional LoRA)
        q_raw = attn.q_proj(h_ln)
        if lora is not None:
            q_raw = q_raw + lora.q_proj(h_ln, p_idx, rem_idx)
        q = attn.q_norm(q_raw.view(hidden_shape))
        q = apply_rotary_pos_emb(q, cos, sin, unsqueeze_dim=2).transpose(1, 2)

        # Key & Value: either re-read frozen Pass-0 memory bank (L17 multi-hop!) or compute fresh
        if frozen_kv is not None:
            k, v = frozen_kv
        else:
            k_raw = attn.k_proj(h_ln)
            if lora is not None and lora.k_proj is not None:
                k_raw = k_raw + lora.k_proj(h_ln, p_idx, rem_idx)
            if attn.v_proj is not None:
                v_raw = attn.v_proj(h_ln)
                if lora is not None and lora.v_proj is not None:
                    v_raw = v_raw + lora.v_proj(h_ln, p_idx, rem_idx)
                v_view = v_raw.view(hidden_shape)
            else:
                v_view = k_raw.view(hidden_shape)

            k = attn.k_norm(k_raw.view(hidden_shape))
            k = apply_rotary_pos_emb(k, cos, sin, unsqueeze_dim=2).transpose(1, 2)
            v = attn.v_norm(v_view).transpose(1, 2)

        kv_out = (k, v) if return_kv else None

        attn_out = gqa_sdpa(q, k, v, is_sliding=is_sliding, sliding_window=self.sliding_window, scale=attn.scaling)
        attn_out = attn_out.reshape(bsz, seq_len, -1).contiguous()
        o = attn.o_proj(attn_out)
        if lora is not None:
            o = o + lora.o_proj(attn_out, p_idx, rem_idx)

        h = residual + layer.post_attention_layernorm(o)

        # Parallel Shared Dense MLP + 128-Expert MoE
        residual = h
        h_mlp_in = layer.pre_feedforward_layernorm(h)
        gate = layer.mlp.gate_proj(h_mlp_in)
        up = layer.mlp.up_proj(h_mlp_in)
        if lora is not None:
            gate = gate + lora.gate_proj(h_mlp_in, p_idx, rem_idx)
            up = up + lora.up_proj(h_mlp_in, p_idx, rem_idx)
        mlp_mid = layer.mlp.act_fn(gate) * up
        mlp_out = layer.mlp.down_proj(mlp_mid)
        if lora is not None:
            mlp_out = mlp_out + lora.down_proj(mlp_mid, p_idx, rem_idx)
        h1 = layer.post_feedforward_layernorm_1(mlp_out)

        # Router (+ optional router.proj LoRA, top_k_index naturally detached)
        h_flat = residual.reshape(-1, residual.shape[-1])
        r_mod = layer.router
        r_in = r_mod.norm(h_flat) * r_mod.scale * r_mod.scalar_root_size
        r_scores = r_mod.proj(r_in)
        if lora is not None:
            r_scores = r_scores + lora.router_proj(r_in, p_idx, rem_idx)
        r_probs = F.softmax(r_scores, dim=-1, dtype=torch.float32).to(r_scores.dtype)
        top_k_weights, top_k_index = torch.topk(r_probs, k=self.text_config.top_k_experts, dim=-1)
        top_k_weights = (top_k_weights / top_k_weights.sum(dim=-1, keepdim=True)) * r_mod.per_expert_scale[top_k_index]

        h2_in = layer.pre_feedforward_layernorm_2(h_flat)
        h2 = layer.experts(h2_in, top_k_index.detach(), top_k_weights).reshape(residual.shape)
        h2 = layer.post_feedforward_layernorm_2(h2)

        h = residual + layer.post_feedforward_layernorm(h1 + h2)
        h = h * layer.layer_scalar
        return h, kv_out

    def _compute_rotary_pair(self, ref_tensor: torch.Tensor, pos_ids: torch.Tensor):
        rot = self._rotary_for(ref_tensor.device)
        cos_sl, sin_sl = rot(ref_tensor, pos_ids, layer_type="sliding_attention")
        cos_gl, sin_gl = rot(ref_tensor, pos_ids, layer_type="full_attention")
        return (cos_sl, sin_sl), (cos_gl, sin_gl)

    @torch.no_grad()
    def forward_frozen_stem_and_pass0(
        self,
        input_ids: torch.Tensor,
        pos_offset: int = 0,
    ) -> Dict[str, torch.Tensor]:
        """Run 100% frozen Prelude (L0..L11) + frozen Pass 0 (L12..L17) under torch.no_grad().

        Returns dict on core_dev:
          - anchor: [B, L, H] (L11 output)
          - s0:     [B, L, H] (L17 Pass-0 output)
          - l17_k0: [B, 2, L, 512] (frozen Pass-0 L17 Key bank)
          - l17_v0: [B, 2, L, 512] (frozen Pass-0 L17 Value bank)
          - pos_ids_core: [B, L]
        """
        ids = input_ids.to(device=self.embed_dev, dtype=torch.long)
        bsz, seq_len = ids.shape
        pos_pre = (torch.arange(seq_len, device=self.prelude_dev, dtype=torch.long) + pos_offset).unsqueeze(0).expand(bsz, -1)

        h = self.embed_tokens(ids).to(self.prelude_dev)
        (cos_sl, sin_sl), (cos_gl, sin_gl) = self._compute_rotary_pair(h, pos_pre)

        for li in range(self.core_start):
            is_gl = self.text_config.layer_types[li] == "full_attention"
            c, s = (cos_gl, sin_gl) if is_gl else (cos_sl, sin_sl)
            h, _ = self._run_decoder_layer(li, h, c, s)

        anchor = h.to(self.core_dev)
        if self.core_dev == self.prelude_dev:
            pos_core = pos_pre
            c_sl_c, s_sl_c, c_gl_c, s_gl_c = cos_sl, sin_sl, cos_gl, sin_gl
        else:
            pos_core = pos_pre.to(self.core_dev)
            (c_sl_c, s_sl_c), (c_gl_c, s_gl_c) = self._compute_rotary_pair(anchor, pos_core)

        # Pass 0 of Core L12..L17 (100% frozen, captures exact L17 K0/V0 memory bank)
        x = anchor
        l17_kv = None
        for li in range(self.core_start, self.core_end):
            is_gl = self.text_config.layer_types[li] == "full_attention"
            c, s = (c_gl_c, s_gl_c) if is_gl else (c_sl_c, s_sl_c)
            x, kv = self._run_decoder_layer(li, x, c, s, return_kv=is_gl)
            if is_gl:
                l17_kv = kv
        assert l17_kv is not None
        return {
            "anchor": anchor,
            "s0": x,
            "l17_k0": l17_kv[0],
            "l17_v0": l17_kv[1],
            "pos_ids_core": pos_core,
        }

    def forward_core_passes(
        self,
        stem: Dict[str, torch.Tensor],
        num_passes: int = 3,
    ) -> List[torch.Tensor]:
        """Run trainable Core Passes p = 1..num_passes-1 on core_dev using Frozen-Memory Multi-Hop L17.

        Returns list `[s0, s1, ..., s_{T-1}]` on core_dev.
        """
        anchor = stem["anchor"]
        s0 = stem["s0"]
        l17_kv0 = (stem["l17_k0"], stem["l17_v0"])
        pos_core = stem["pos_ids_core"]
        (cos_sl, sin_sl), (cos_gl, sin_gl) = self._compute_rotary_pair(anchor, pos_core)

        outputs = [s0]
        if num_passes <= 1:
            return outputs

        m_prev = s0
        for p in range(1, num_passes):
            p_idx = p - 1
            rem_idx = num_passes - 1 - p
            x = self.workspace_entry(anchor, m_prev, p_idx, rem_idx)
            for step_i, li in enumerate(range(self.core_start, self.core_end)):
                is_gl = self.text_config.layer_types[li] == "full_attention"
                c, s = (cos_gl, sin_gl) if is_gl else (cos_sl, sin_sl)
                mixer = self.core_mixers[step_i]
                lora = self.core_loras[step_i]

                def _step_fn(
                    x_in: torch.Tensor,
                    mp_in: torch.Tensor,
                    _li: int = li,
                    _c: torch.Tensor = c,
                    _s: torch.Tensor = s,
                    _mx: CrossPassMixer = mixer,
                    _lr: LayerLoRABundle = lora,
                    _pi: int = p_idx,
                    _ri: int = rem_idx,
                    _fkv: Optional[Tuple[torch.Tensor, torch.Tensor]] = l17_kv0 if is_gl else None,
                ) -> torch.Tensor:
                    mixed = _mx(x_in, mp_in, _pi, _ri)
                    out_h, _ = self._run_decoder_layer(
                        _li, mixed, _c, _s, lora=_lr, p_idx=_pi, rem_idx=_ri, frozen_kv=_fkv
                    )
                    return out_h

                if self.use_grad_checkpoint and self.training:
                    x = checkpoint(_step_fn, x, m_prev, use_reentrant=False)
                else:
                    x = _step_fn(x, m_prev)
            outputs.append(x)
            m_prev = x
        return outputs

    def forward_coda(
        self,
        h_core: torch.Tensor,
        pos_ids_core: torch.Tensor,
        *,
        use_coda_lora: bool = True,
    ) -> torch.Tensor:
        """Run Coda L18..L29 + final_norm on coda_dev."""
        h = h_core.to(self.coda_dev)
        pos1 = pos_ids_core.to(self.coda_dev)
        (cos_sl, sin_sl), (cos_gl, sin_gl) = self._compute_rotary_pair(h, pos1)

        for li in range(self.core_end, self.num_layers):
            is_gl = self.text_config.layer_types[li] == "full_attention"
            c, s = (cos_gl, sin_gl) if is_gl else (cos_sl, sin_sl)
            lora = (
                self.coda_loras[li - self.coda_lora_start]
                if (use_coda_lora and li >= self.coda_lora_start)
                else None
            )

            def _coda_fn(
                x_in: torch.Tensor,
                _li: int = li,
                _c: torch.Tensor = c,
                _s: torch.Tensor = s,
                _lr: Optional[LayerLoRABundle] = lora,
            ) -> torch.Tensor:
                out_h, _ = self._run_decoder_layer(_li, x_in, _c, _s, lora=_lr)
                return out_h

            if self.use_grad_checkpoint and self.training and torch.is_grad_enabled():
                h = checkpoint(_coda_fn, h, use_reentrant=False)
            else:
                h = _coda_fn(h)
        return self.final_norm(h)

    @torch.no_grad()
    def compute_teacher_topk_on_the_fly(
        self,
        stem: Dict[str, torch.Tensor],
        loss_mask: torch.Tensor,
        topk: int = 64,
        chunk_tokens: int = 128,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute exact frozen T=1 stock BITCOS-Ternary teacher top-K logits on selected tokens.

        Returns `(sel_idx_cpu, t_ids, t_vals, t_lse)` on coda_dev for masked positions `loss_mask[:, 1:]`.
        """
        h_t1 = self.forward_coda(stem["s0"], stem["pos_ids_core"], use_coda_lora=False)
        h_pred = h_t1[:, :-1, :].reshape(-1, self.hidden_size)
        mask_flat = loss_mask[:, 1:].reshape(-1).bool()
        idx = mask_flat.nonzero(as_tuple=False).squeeze(-1)
        h_sel = h_pred[idx.to(self.coda_dev)]
        m_tot = h_sel.shape[0]

        all_ids, all_vals, all_lse = [], [], []
        for c0 in range(0, m_tot, chunk_tokens):
            c1 = min(c0 + chunk_tokens, m_tot)
            logits = F.linear(h_sel[c0:c1], self.lm_head_weight).float()
            logits = torch.tanh(logits / self.softcap) * self.softcap
            lse = torch.logsumexp(logits, dim=-1)
            vals, tids = torch.topk(logits, k=topk, dim=-1)
            all_ids.append(tids)
            all_vals.append(vals)
            all_lse.append(lse)
        return idx, torch.cat(all_ids, dim=0), torch.cat(all_vals, dim=0), torch.cat(all_lse, dim=0)

    def compute_chunked_loss(
        self,
        hidden_normed: torch.Tensor,
        input_ids: torch.Tensor,
        sel_idx: torch.Tensor,
        *,
        teacher_top_ids: Optional[torch.Tensor] = None,
        teacher_top_vals: Optional[torch.Tensor] = None,
        teacher_lse: Optional[torch.Tensor] = None,
        ce_weight: float = 1.0,
        kl_weight: float = 0.0,
        stop_token_id: Optional[int] = None,
        stop_weight: float = 0.0,
        chunk_tokens: int = 128,
    ) -> Tuple[torch.Tensor, float, float]:
        """Exact full-vocab (262,144) FP32 logsumexp CE + Top-K KL with flat ~0.4 GiB VRAM."""
        if sel_idx.numel() == 0:
            zero = hidden_normed.sum() * 0.0
            return zero, 0.0, 0.0

        h_pred = hidden_normed[:, :-1, :].reshape(-1, self.hidden_size)
        h_sel = h_pred[sel_idx.to(self.coda_dev)]
        tgt_ids = input_ids[:, 1:].reshape(-1)[sel_idx].to(device=self.coda_dev, dtype=torch.long)

        total, ce_mean, kl_mean = _ChunkedSoftcapCEKLFn.apply(
            h_sel,
            self.lm_head_weight,
            tgt_ids,
            teacher_top_ids,
            teacher_top_vals,
            teacher_lse,
            self.softcap,
            float(ce_weight),
            float(kl_weight),
            int(stop_token_id) if stop_token_id is not None else -1,
            float(stop_weight),
            int(chunk_tokens),
        )
        return total, float(ce_mean.detach().item()), float(kl_mean.detach().item())

    # -----------------------------------------------------------------------
    # Canonical F32 Safetensors Checkpoint Save / Load
    # -----------------------------------------------------------------------

    def adapter_state_dict(self) -> Dict[str, torch.Tensor]:
        """Export trainable adapter with canonical gemmaloop-compatible F32 keys."""
        sd: Dict[str, torch.Tensor] = {}
        we = self.workspace_entry
        sd["workspace_entry.norm_s.weight"] = we.norm_s.detach().float().cpu()
        sd["workspace_entry.norm_a.weight"] = we.norm_a.detach().float().cpu()
        sd["workspace_entry.entry_a"] = we.entry_a.detach().float().cpu()
        sd["workspace_entry.entry_b"] = we.entry_b.detach().float().cpu()
        sd["workspace_entry.g_state_base"] = we.g_state_base.detach().float().cpu()
        sd["workspace_entry.g_state_pass"] = we.g_state_pass.detach().float().cpu()
        sd["workspace_entry.g_state_rem"] = we.g_state_rem.detach().float().cpu()
        sd["workspace_entry.g_mix_base"] = we.g_mix_base.detach().float().cpu()
        sd["workspace_entry.g_mix_pass"] = we.g_mix_pass.detach().float().cpu()
        sd["workspace_entry.g_mix_rem"] = we.g_mix_rem.detach().float().cpu()

        for i in range(self.core_len):
            mx = self.core_mixers[i]
            mp = f"core_steps.{i}.mixer."
            sd[mp + "norm.weight"] = mx.norm_weight.detach().float().cpu()
            sd[mp + "mix_a"] = mx.mix_a.detach().float().cpu()
            sd[mp + "mix_b"] = mx.mix_b.detach().float().cpu()
            sd[mp + "gamma"] = mx.gamma.detach().float().cpu()
            sd[mp + "gamma_pass"] = mx.gamma_pass.detach().float().cpu()
            sd[mp + "gamma_rem"] = mx.gamma_rem.detach().float().cpu()
            sd[mp + "delta_kappa"] = mx.delta_kappa.detach().float().cpu()
            sd[mp + "dkappa_pass"] = mx.dkappa_pass.detach().float().cpu()
            sd[mp + "dkappa_rem"] = mx.dkappa_rem.detach().float().cpu()

            lb = self.core_loras[i]
            lp = f"core_steps.{i}.layer."
            self._dump_bundle(sd, lp, lb)

        for ci, lb in enumerate(self.coda_loras):
            self._dump_bundle(sd, f"coda.{ci}.", lb)
        return sd

    @staticmethod
    def _dump_bundle(sd: Dict[str, torch.Tensor], prefix: str, lb: LayerLoRABundle) -> None:
        mapping = [
            ("self_attn.q_proj", lb.q_proj),
            ("self_attn.k_proj", lb.k_proj),
            ("self_attn.v_proj", lb.v_proj),
            ("self_attn.o_proj", lb.o_proj),
            ("mlp.gate_proj", lb.gate_proj),
            ("mlp.up_proj", lb.up_proj),
            ("mlp.down_proj", lb.down_proj),
            ("router.proj", lb.router_proj),
        ]
        for sub, mod in mapping:
            if mod is None:
                continue
            sd[f"{prefix}{sub}.lora_a"] = mod.lora_a.detach().float().cpu()
            sd[f"{prefix}{sub}.lora_b"] = mod.lora_b.detach().float().cpu()
            if mod.pass_conditioned:
                sd[f"{prefix}{sub}.pass_delta"] = mod.pass_delta.detach().float().cpu()
                sd[f"{prefix}{sub}.rem_delta"] = mod.rem_delta.detach().float().cpu()

    def save_adapter(self, path: str | Path, extra_meta: Optional[Dict[str, str]] = None) -> None:
        meta = {
            "architecture": "gemma4_multihop_loop256k",
            "core_start": str(self.core_start),
            "core_end": str(self.core_end),
            "coda_lora_layers": str(self.coda_lora_layers),
            "lora_r": str(self.lora_r),
            "lora_alpha": str(self.lora_alpha),
            "mixer_rank": str(self.mixer_rank),
            "l17_frozen_kv": "true",
        }
        if extra_meta:
            meta.update({k: str(v) for k, v in extra_meta.items()})
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        save_safetensors(self.adapter_state_dict(), str(p), metadata=meta)

    def load_adapter(self, path: str | Path) -> None:
        sd = load_safetensors(str(path))
        own = self.adapter_state_dict()
        missing = set(own.keys()) - set(sd.keys())
        unexpected = set(sd.keys()) - set(own.keys())
        if missing or unexpected:
            raise RuntimeError(f"Adapter key mismatch: missing={sorted(missing)[:5]}, unexpected={sorted(unexpected)[:5]}")

        with torch.no_grad():
            we = self.workspace_entry
            we.norm_s.copy_(sd["workspace_entry.norm_s.weight"].to(we.norm_s.device))
            we.norm_a.copy_(sd["workspace_entry.norm_a.weight"].to(we.norm_a.device))
            we.entry_a.copy_(sd["workspace_entry.entry_a"].to(we.entry_a.device))
            we.entry_b.copy_(sd["workspace_entry.entry_b"].to(we.entry_b.device))
            we.g_state_base.copy_(sd["workspace_entry.g_state_base"].to(we.g_state_base.device))
            we.g_state_pass.copy_(sd["workspace_entry.g_state_pass"].to(we.g_state_pass.device))
            we.g_state_rem.copy_(sd["workspace_entry.g_state_rem"].to(we.g_state_rem.device))
            we.g_mix_base.copy_(sd["workspace_entry.g_mix_base"].to(we.g_mix_base.device))
            we.g_mix_pass.copy_(sd["workspace_entry.g_mix_pass"].to(we.g_mix_pass.device))
            we.g_mix_rem.copy_(sd["workspace_entry.g_mix_rem"].to(we.g_mix_rem.device))

            for i in range(self.core_len):
                mx = self.core_mixers[i]
                mp = f"core_steps.{i}.mixer."
                mx.norm_weight.copy_(sd[mp + "norm.weight"].to(mx.norm_weight.device))
                mx.mix_a.copy_(sd[mp + "mix_a"].to(mx.mix_a.device))
                mx.mix_b.copy_(sd[mp + "mix_b"].to(mx.mix_b.device))
                mx.gamma.copy_(sd[mp + "gamma"].to(mx.gamma.device))
                mx.gamma_pass.copy_(sd[mp + "gamma_pass"].to(mx.gamma_pass.device))
                mx.gamma_rem.copy_(sd[mp + "gamma_rem"].to(mx.gamma_rem.device))
                mx.delta_kappa.copy_(sd[mp + "delta_kappa"].to(mx.delta_kappa.device))
                mx.dkappa_pass.copy_(sd[mp + "dkappa_pass"].to(mx.dkappa_pass.device))
                mx.dkappa_rem.copy_(sd[mp + "dkappa_rem"].to(mx.dkappa_rem.device))
                self._load_bundle(sd, f"core_steps.{i}.layer.", self.core_loras[i])

            for ci, lb in enumerate(self.coda_loras):
                self._load_bundle(sd, f"coda.{ci}.", lb)

    @staticmethod
    def _load_bundle(sd: Dict[str, torch.Tensor], prefix: str, lb: LayerLoRABundle) -> None:
        mapping = [
            ("self_attn.q_proj", lb.q_proj),
            ("self_attn.k_proj", lb.k_proj),
            ("self_attn.v_proj", lb.v_proj),
            ("self_attn.o_proj", lb.o_proj),
            ("mlp.gate_proj", lb.gate_proj),
            ("mlp.up_proj", lb.up_proj),
            ("mlp.down_proj", lb.down_proj),
            ("router.proj", lb.router_proj),
        ]
        for sub, mod in mapping:
            if mod is None:
                continue
            mod.lora_a.copy_(sd[f"{prefix}{sub}.lora_a"].to(mod.lora_a.device))
            mod.lora_b.copy_(sd[f"{prefix}{sub}.lora_b"].to(mod.lora_b.device))
            if mod.pass_conditioned:
                mod.pass_delta.copy_(sd[f"{prefix}{sub}.pass_delta"].to(mod.pass_delta.device))
                mod.rem_delta.copy_(sd[f"{prefix}{sub}.rem_delta"].to(mod.rem_delta.device))
