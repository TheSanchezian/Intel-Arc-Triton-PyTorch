# Copyright 2026 TheSanchezian
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
"""Fused dequant of a trainable-scale quantised Linear (INT8 per-row or W4G64 asymmetric) on Intel Arc / XPU.

The deployed scales are fp16; training keeps a relative fp32 delta:  s_eff = fp16_snap(scale0 * (1 + delta))  (straight-through
estimator through the fp16 snap), and  W = bf16((q - zp) * s_eff).  The plain torch version of this is ~11 elementwise launches
per forward plus autograd saves (and repeats in every checkpoint recompute). Here:

  forward   2 launches: tiny per-group scale kernel (IEEE round-to-nearest ops) + one dequant kernel.
            Output is bit-identical (torch.equal) to the torch version in tests/test_qlin_fused.py.
  backward  1 launch:   gdelta[g] = scale0[g] * sum_{k in g}( gW[k].float() * (q[k] - zp[g]) )   (STE through the fp16 snap)

Why the scale kernel uses libdevice mul_rn/add_rn: plain fp32 mul/add in Triton on this XPU stack is NOT IEEE round-to-nearest
(see README). The dequant product (<= 8-bit integer) x (fp16-representable scale) is exact in fp32, so it can use plain ops.

Shapes:  int8: q int8 [N, K], scale0 / delta fp32 [N, 1], zp None.   w4: q uint8 [N, G, 64], scale0 / delta fp32 [N, G, 1], zp fp32 [N, G, 1].
"""
import torch
import triton
import triton.language as tl
from triton.language.extra.intel import libdevice as _L


@triton.jit
def _qdq_scale(s0_ptr, d_ptr, se_ptr, NG, BLOCK: tl.constexpr):
    g = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = g < NG
    s0 = tl.load(s0_ptr + g, mask=m, other=0.0)
    d = tl.load(d_ptr + g, mask=m, other=0.0)
    one = tl.full([BLOCK], 1.0, tl.float32)
    s = _L.mul_rn(s0, _L.add_rn(one, d))       # RTNE ops
    h = s.to(tl.float16).to(tl.float32)
    tl.store(se_ptr + g, _L.add_rn(s, _L.sub_rn(h, s)), mask=m)


@triton.jit
def _qdq_fwd(q_ptr, se_ptr, zp_ptr, out_ptr, TOT, GS, HAS_ZP: tl.constexpr, BLOCK: tl.constexpr):
    idx = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    m = idx < TOT
    g = idx // GS
    qv = tl.load(q_ptr + idx, mask=m, other=0).to(tl.float32)
    s = tl.load(se_ptr + g, mask=m, other=0.0)
    if HAS_ZP:
        z = tl.load(zp_ptr + g, mask=m, other=0.0)
        qv = qv - z
    w = (qv * s).to(tl.bfloat16)               # exact product
    tl.store(out_ptr + idx, w, mask=m)


@triton.jit
def _qdq_bwd(q_ptr, gw_ptr, s0_ptr, zp_ptr, gd_ptr, GS, HAS_ZP: tl.constexpr, BLOCK: tl.constexpr):
    g = tl.program_id(0).to(tl.int64)
    base = g * GS
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    if HAS_ZP:
        z = tl.load(zp_ptr + g)
    else:
        z = 0.0
    for off in range(0, GS, BLOCK):
        o = off + tl.arange(0, BLOCK)
        m = o < GS
        qv = tl.load(q_ptr + base + o, mask=m, other=0).to(tl.float32) - z
        gv = tl.load(gw_ptr + base + o, mask=m, other=0.0).to(tl.float32)
        acc += tl.where(m, qv * gv, 0.0)
    tot = tl.sum(acc, axis=0)
    tl.store(gd_ptr + g, tot * tl.load(s0_ptr + g))


class _QDQFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, s0, delta, zp, out_shape, gs):
        ctx.save_for_backward(q, s0, zp if zp is not None else q)
        ctx.has_zp = zp is not None
        ctx.gs = gs
        ctx.dshape = delta.shape
        out = torch.empty(out_shape, device=q.device, dtype=torch.bfloat16)
        tot = out.numel()
        with torch.xpu.device(q.device):
            ng = s0.numel()
            se = torch.empty(ng, device=q.device, dtype=torch.float32)
            _qdq_scale[(triton.cdiv(ng, 1024),)](s0, delta.detach(), se, ng, BLOCK=1024)
            _qdq_fwd[(triton.cdiv(tot, 1024),)](q, se, zp if zp is not None else s0, out, tot, gs,
                                                HAS_ZP=zp is not None, BLOCK=1024)
        return out

    @staticmethod
    def backward(ctx, gw):
        q, s0, zp = ctx.saved_tensors
        gw = gw.contiguous()
        ng = s0.numel()
        gd = torch.empty(ng, device=q.device, dtype=torch.float32)
        with torch.xpu.device(q.device):
            _qdq_bwd[(ng,)](q, gw, s0, zp, gd, ctx.gs, HAS_ZP=ctx.has_zp, BLOCK=min(1024, triton.next_power_of_2(ctx.gs)))
        return None, None, gd.reshape(ctx.dshape), None, None, None


def fused_dequant(q: torch.Tensor, scale0: torch.Tensor, delta: torch.Tensor, zp: torch.Tensor | None = None) -> torch.Tensor:
    """-> bf16 weight [N, K] with autograd to `delta` (everything else is frozen). All tensors contiguous, fp32 scales."""
    q = q if q.is_contiguous() else q.contiguous()
    if zp is None:                      # int8, one scale per output row
        n, k = q.shape
        gs, out_shape = k, (n, k)
    else:                               # w4 group-64, asymmetric
        n, g, gsz = q.shape
        gs, out_shape = gsz, (n, g * gsz)
    return _QDQFn.apply(q, scale0, delta, zp, out_shape, gs)
