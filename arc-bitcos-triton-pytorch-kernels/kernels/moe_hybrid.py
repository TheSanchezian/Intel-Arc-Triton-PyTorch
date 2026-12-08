# Copyright 2026 TheSanchezian
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
"""Hybrid grouped MoE for packed BITCOS (ternary / int4) experts with unmerged rank-r LoRA: forward + analytic backward.

Design (found on the Arc A770, where Triton `tl.dot` is FMA-class and does NOT use the matrix engines, see README):
  * GEMMs (gate_up, down, rank-r LoRA, grad_x GEMMs) stay torch.bmm (oneDNN, ~65 TFLOPS bf16 on an A770)
  * packed-weight unpack with in-kernel expert-id gather            -> Triton (bitcos_unpack.unpack_group2)
  * gating-weight multiply + unique-row scatter, row-dot gating grad, GELU' chain, k-slot combine -> small Triton kernels
  * GELU-tanh forward uses TORCH's own gelu: a Triton tanh differs from torch's by fp32 ulps, flips ~1% of bf16 GELU outputs
    and moved a 30-layer KL by 2-3e-3
  * routing plan (moe_plan.build_plan) built once per layer call and reused for the checkpoint recompute (env TK_PLAN_REUSE)
Frozen experts: only grad wrt the (rotated) input and wrt the gating weights is produced; no expert-weight grads.

Expected module interface (see PackedExperts below, or bring your own object with the same attributes):
  mode ('ternary'|'int4'), hadamard_in (block size for the input rotation), hadamard_inter (64), act_fn, num_experts,
  gate_up_qs/gate_up_scales/down_qs/down_scales (packed, contiguous), optional LoRA gu_A [E,r,H] gu_B [E,2I,r] dn_A [E,r,I]
  dn_B [E,H,r] (bf16), _rotate_blocks(x, block).
Timing note: torch.xpu.synchronize() does not wait for Triton kernels on this stack; time with a host readback.
"""
from __future__ import annotations

import math
import os
from typing import Optional

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from . import bitcos_unpack as _U
from .moe_plan import DEFAULT_GSZ, build_plan, hadamard_matrix

K0 = math.sqrt(2.0 / math.pi)
CG = 0.044715
BLK = 1024
PLAN_REUSE = os.environ.get("TK_PLAN_REUSE", "1") == "1"
UNPACK_V = os.environ.get("TK_UNPACK", "2")


@triton.jit
def _tanh(x):
    return 1.0 - 2.0 / (tl.exp(2.0 * x) + 1.0)


@triton.jit
def _k_geglu_bwd2(gu_ptr, gel_ptr, gact_ptr, ggu_ptr, TOT, I: tl.constexpr, K0: tl.constexpr, CG: tl.constexpr, BLOCK: tl.constexpr):
    """Backward GELU chain; g_val (bf16 gelu(gate)) comes from torch's own gelu."""
    o = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    m = o < TOT
    r = o // I
    c = o - r * I
    gf = tl.load(gu_ptr + r * (2 * I) + c, mask=m, other=0.0).to(tl.float32)
    u = tl.load(gu_ptr + r * (2 * I) + I + c, mask=m, other=0.0).to(tl.float32)
    ga = tl.load(gact_ptr + o, mask=m, other=0.0)
    gval = tl.load(gel_ptr + o, mask=m, other=0.0).to(tl.float32)
    th = _tanh(K0 * (gf + CG * (gf * gf * gf)))
    dg = 0.5 * (1.0 + th) + 0.5 * gf * (1.0 - th * th) * K0 * (1.0 + 3.0 * CG * gf * gf)
    tl.store(ggu_ptr + r * (2 * I) + c, (ga * u * dg).to(tl.bfloat16), mask=m)
    tl.store(ggu_ptr + r * (2 * I) + I + c, (ga * gval).to(tl.bfloat16), mask=m)


@triton.jit
def _k_scatter_fwd(dn_ptr, flat_ptr, dest_ptr, w_ptr, out_ptr, H: tl.constexpr, BH: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    h = tl.arange(0, BH)
    m = h < H
    wt = tl.load(w_ptr + tl.load(flat_ptr + row).to(tl.int64)).to(tl.float32)
    d = tl.load(dn_ptr + row * H + h, mask=m, other=0.0).to(tl.float32)
    dest = tl.load(dest_ptr + row).to(tl.int64)
    tl.store(out_ptr + dest * H + h, (d * wt).to(tl.bfloat16), mask=m)


@triton.jit
def _k_rowdot(go_ptr, dn_ptr, flat_ptr, w_ptr, gdn_ptr, gw_ptr, H: tl.constexpr, BH: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    h = tl.arange(0, BH)
    m = h < H
    cw = tl.load(w_ptr + tl.load(flat_ptr + row).to(tl.int64)).to(tl.float32)
    go = tl.load(go_ptr + row * H + h, mask=m, other=0.0)
    dn = tl.load(dn_ptr + row * H + h, mask=m, other=0.0)
    tl.store(gw_ptr + row, tl.sum(go.to(tl.float32) * dn.to(tl.float32), axis=0))
    tl.store(gdn_ptr + row * H + h, (go.to(tl.float32) * cw).to(tl.bfloat16), mask=m)


@triton.jit
def _k_comb_fwd(o_ptr, out_ptr, K: tl.constexpr, H: tl.constexpr, BH: tl.constexpr, DT: tl.constexpr):
    """Sequential bf16 adds over the k slots (same order / rounding as the reference loop)."""
    t = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1) * BH + tl.arange(0, BH)
    m = h < H
    acc = tl.load(o_ptr + (t * K) * H + h, mask=m, other=0.0)
    for j in tl.static_range(1, K):
        v = tl.load(o_ptr + (t * K + j) * H + h, mask=m, other=0.0)
        acc = (acc.to(tl.float32) + v.to(tl.float32)).to(DT)
    tl.store(out_ptr + t * H + h, acc, mask=m)


@triton.jit
def _k_comb_bwd(gx_ptr, out_ptr, K: tl.constexpr, H: tl.constexpr, BH: tl.constexpr, DT: tl.constexpr):
    """fp32 sum over the k slots -> grad_x."""
    t = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1) * BH + tl.arange(0, BH)
    m = h < H
    acc = tl.zeros((BH,), dtype=tl.float32)
    for j in tl.static_range(0, K):
        acc += tl.load(gx_ptr + (t * K + j) * H + h, mask=m, other=0.0).to(tl.float32)
    tl.store(out_ptr + t * H + h, acc.to(DT), mask=m)


def _lin_t(x, w):
    return torch.bmm(x, w.transpose(1, 2))


def _geglu_t(mod, gu, I):
    gate = gu[..., :I]
    up = gu[..., I:]
    gel = mod.act_fn(gate)
    return gel * up, gel


def unpack_group(qs, sc, e, mode):
    return (_U.unpack_group2 if UNPACK_V == "2" else _U.unpack_group)(qs, sc, e, mode)


class _HybridMoEFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x_rot, top_k_w, mod, plan_t, plan_meta):
        flat_all, tok_all, dest_all, eids = plan_t
        groups, P, T, k, NR = plan_meta
        ctx.mod, ctx.plan_meta = mod, plan_meta
        ctx.save_for_backward(x_rot, top_k_w, flat_all, tok_all, dest_all, eids)
        H = x_rot.shape[-1]
        assert x_rot.dtype == torch.bfloat16
        with torch.no_grad():
            I = mod.down_qs.shape[2] * (4 if mod.mode == "ternary" else 2)
            hn = mod.hadamard_inter
            Hm = hadamard_matrix(hn, device=x_rot.device, dtype=torch.float32)
            x_pad = torch.cat([x_rot, x_rot.new_zeros(1, H)])
            w_pad = torch.cat([top_k_w.reshape(-1), top_k_w.new_zeros(1)]).to(torch.bfloat16).contiguous()
            out_tok = torch.zeros(NR, H, device=x_rot.device, dtype=torch.bfloat16)
            lora = getattr(mod, "gu_A", None) is not None
            if lora:
                gA, gB, dA, dB = (t_.index_select(0, eids) for t_ in (mod.gu_A, mod.gu_B, mod.dn_A, mod.dn_B))
            for (r0, n, C, e0) in groups:
                e = eids[e0:e0 + n]
                sl = slice(r0, r0 + n * C)
                Xg = x_pad.index_select(0, tok_all[sl]).view(n, C, H)
                Wgu = unpack_group(mod.gate_up_qs, mod.gate_up_scales, e, mod.mode)
                gu = _lin_t(Xg, Wgu)
                del Wgu
                if lora:
                    gu = gu + _lin_t(_lin_t(Xg, gA[e0:e0 + n]), gB[e0:e0 + n])
                act, _ = _geglu_t(mod, gu, I)
                act_rot = torch.matmul(act.float().reshape(-1, I // hn, hn), Hm.t()).reshape_as(act).to(torch.bfloat16)
                Wdn = unpack_group(mod.down_qs, mod.down_scales, e, mod.mode)
                dn = _lin_t(act_rot, Wdn)
                del Wdn
                if lora:
                    dn = dn + _lin_t(_lin_t(act_rot, dA[e0:e0 + n]), dB[e0:e0 + n])
                _k_scatter_fwd[(n * C,)](dn, flat_all[sl], dest_all[sl], w_pad, out_tok, H=H, BH=triton.next_power_of_2(H))
            final = torch.zeros(T, H, device=x_rot.device, dtype=torch.bfloat16)
            _k_comb_fwd[(T, triton.cdiv(H, 1024))](out_tok, final, K=k, H=H, BH=1024, DT=tl.bfloat16)
        return final

    @staticmethod
    def backward(ctx, grad_final):
        with torch.xpu.device(grad_final.device):          # Triton launches on a non-current XPU device need this context
            return _HybridMoEFn._bwd(ctx, grad_final)

    @staticmethod
    def _bwd(ctx, grad_final):
        x_rot, top_k_w, flat_all, tok_all, dest_all, eids = ctx.saved_tensors
        mod = ctx.mod
        groups, P, T, k, NR = ctx.plan_meta
        dt = torch.bfloat16
        H = x_rot.shape[-1]
        need_x, need_w = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        with torch.no_grad():
            I = mod.down_qs.shape[2] * (4 if mod.mode == "ternary" else 2)
            hn = mod.hadamard_inter
            Hm = hadamard_matrix(hn, device=x_rot.device, dtype=torch.float32)
            x_pad = torch.cat([x_rot, x_rot.new_zeros(1, H)])
            g_pad = torch.cat([grad_final.to(dt), x_rot.new_zeros(1, H)])
            w_pad = torch.cat([top_k_w.reshape(-1), top_k_w.new_zeros(1)]).to(dt).contiguous()
            gx_tok = torch.zeros(NR, H, device=x_rot.device, dtype=dt) if need_x else None
            gw_all = torch.zeros(P, device=x_rot.device, dtype=torch.float32)
            lora = getattr(mod, "gu_A", None) is not None
            if lora:
                gA, gB, dA, dB = (t_.index_select(0, eids) for t_ in (mod.gu_A, mod.gu_B, mod.dn_A, mod.dn_B))
            for (r0, n, C, e0) in groups:
                e = eids[e0:e0 + n]
                sl = slice(r0, r0 + n * C)
                fl = flat_all[sl]
                Xg = x_pad.index_select(0, tok_all[sl]).view(n, C, H)
                go = g_pad.index_select(0, tok_all[sl]).view(n, C, H)
                Wgu = unpack_group(mod.gate_up_qs, mod.gate_up_scales, e, mod.mode)
                gu = _lin_t(Xg, Wgu)
                if lora:
                    gu = gu + _lin_t(_lin_t(Xg, gA[e0:e0 + n]), gB[e0:e0 + n])
                act, gel = _geglu_t(mod, gu, I)
                act_rot = torch.matmul(act.float().reshape(-1, I // hn, hn), Hm.t()).reshape_as(act).to(dt)
                del act
                Wdn = unpack_group(mod.down_qs, mod.down_scales, e, mod.mode)
                dn = _lin_t(act_rot, Wdn)
                if lora:
                    dn = dn + _lin_t(_lin_t(act_rot, dA[e0:e0 + n]), dB[e0:e0 + n])
                g_dn = torch.empty_like(go)
                gwg = gw_all[r0:r0 + n * C]
                _k_rowdot[(n * C,)](go, dn, fl, w_pad, g_dn, gwg, H=H, BH=triton.next_power_of_2(H))
                del dn, act_rot
                if not need_x:
                    del Wgu, Wdn
                    continue
                g_act_rot = torch.bmm(g_dn, Wdn)
                if lora:
                    g_act_rot = g_act_rot + torch.bmm(torch.bmm(g_dn, dB[e0:e0 + n]), dA[e0:e0 + n])
                del Wdn
                g_act = torch.matmul(g_act_rot.float().reshape(-1, I // hn, hn), Hm).reshape(n, C, I)
                g_gu = torch.empty_like(gu)
                _k_geglu_bwd2[(triton.cdiv(n * C * I, BLK),)](gu, gel, g_act, g_gu, n * C * I, I=I, K0=K0, CG=CG, BLOCK=BLK)
                gx = torch.bmm(g_gu, Wgu)
                if lora:
                    gx = gx + torch.bmm(torch.bmm(g_gu, gB[e0:e0 + n]), gA[e0:e0 + n])
                del Wgu
                gx_tok.index_copy_(0, dest_all[sl], gx.reshape(n * C, H))
            grad_x = None
            if need_x:
                grad_x = torch.zeros(T, H, device=x_rot.device, dtype=dt)
                _k_comb_bwd[(T, triton.cdiv(H, 1024))](gx_tok, grad_x, K=k, H=H, BH=1024, DT=tl.bfloat16)
            grad_w = None
            if need_w:
                gwf = torch.zeros(T * k + 1, device=x_rot.device, dtype=top_k_w.dtype)
                gwf.index_put_((flat_all,), gw_all.to(top_k_w.dtype))
                grad_w = gwf[:T * k].view(T, k)
        return grad_x, grad_w, None, None, None


def hybrid_forward(mod, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor,
                   gsz: Optional[int] = None) -> torch.Tensor:
    """hidden_states bf16 [T,H], top_k_index int [T,k], top_k_weights [T,k] -> bf16 [T,H] (autograd: grad wrt hidden / weights)."""
    x_rot = mod._rotate_blocks(hidden_states, mod.hadamard_in)
    cache = getattr(mod, "_tk_plan", None)
    if PLAN_REUSE and cache is not None and cache[0].shape == top_k_index.shape and bool(torch.equal(cache[0], top_k_index)):
        plan = cache[1]            # checkpoint recompute: same routing -> reuse the plan (no D2H / numpy / H2D / sync)
    else:
        plan = build_plan(top_k_index, mod.num_experts, gsz or getattr(mod, "moe_gsz", DEFAULT_GSZ))
        if PLAN_REUSE:
            mod._tk_plan = (top_k_index.detach().clone(), plan)
    with torch.xpu.device(x_rot.device):
        return _HybridMoEFn.apply(x_rot, top_k_weights, mod, (plan.flat_all, plan.tok_all, plan.dest_all, plan.eids),
                                  (plan.groups, plan.P, plan.T, plan.k, plan.n_rows))


class PackedExperts(torch.nn.Module):
    """Minimal container with the interface hybrid_forward needs (frozen packed experts + optional unmerged LoRA)."""

    def __init__(self, mode, gate_up_qs, gate_up_scales, down_qs, down_scales, hadamard_in=256, hadamard_inter=64,
                 lora=None, act_fn=None, gsz=DEFAULT_GSZ):
        super().__init__()
        assert mode in ("ternary", "int4")
        self.mode, self.hadamard_in, self.hadamard_inter, self.moe_gsz = mode, hadamard_in, hadamard_inter, gsz
        self.num_experts = int(gate_up_qs.shape[0])
        self.act_fn = act_fn or (lambda x: F.gelu(x, approximate="tanh"))
        for name, t in (("gate_up_qs", gate_up_qs), ("gate_up_scales", gate_up_scales), ("down_qs", down_qs), ("down_scales", down_scales)):
            self.register_buffer(name, t.contiguous())
        if lora is not None:                       # dict(gu_A=[E,r,H], gu_B=[E,2I,r], dn_A=[E,r,I], dn_B=[E,H,r]) bf16
            for name in ("gu_A", "gu_B", "dn_A", "dn_B"):
                self.register_buffer(name, lora[name].contiguous())
        else:
            self.gu_A = None

    def _rotate_blocks(self, x: torch.Tensor, block_size: int) -> torch.Tensor:
        h_mat = hadamard_matrix(block_size, device=x.device, dtype=torch.float32)
        orig = x.shape
        x32 = x.float().reshape(-1, orig[-1] // block_size, block_size)
        return torch.matmul(x32, h_mat.t()).reshape(orig).to(x.dtype)

    def forward(self, hidden_states, top_k_index, top_k_weights):
        return hybrid_forward(self, hidden_states, top_k_index, top_k_weights)
