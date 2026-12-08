# Copyright 2026 TheSanchezian
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
"""Fused Gemma-style RMSNorm (forward + backward) for Intel Arc / XPU.

Reference (Gemma4RMSNorm):  normed = x.float() * pow(mean(x.float()^2) + eps, -0.5);  out = (normed * w.float()).type_as(x)
  forward   the per-row rsqrt scale is computed by torch with torch's own reduction order and torch.pow, so it is identical to the
            reference; one Triton launch applies x * rs * w. Output is bit-identical (torch.equal) to the torch reference.
  backward  one Triton launch for grad_x (bf16 out) and the fp32 p = g * normed rows; the weight grad is then
            ones[1, rows] @ p (an fp32 GEMM, no column-sum reduction: torch-XPU column sums intermittently returned garbage on fresh
            memory on this stack). grad_x / grad_w agree with the autograd reference to bf16 / fp32 rounding (tolerances in the test).
Two multiplies use tl.fma(a, b, 0.0): plain fp32 mul in Triton on this XPU stack is NOT IEEE round-to-nearest (it differed from
torch in ~49% of fp32 values); a single-rounding fma with a zero addend is exact round-to-nearest and fast. x may be bf16/fp16/fp32.
w is fp32 [hd] (requires_grad) or None for a scale-free norm.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _rms_apply(x_ptr, w_ptr, rs_ptr, out_ptr, HD, HAS_W: tl.constexpr, BLOCK: tl.constexpr):
    r = tl.program_id(0).to(tl.int64)
    o = tl.arange(0, BLOCK)
    m = o < HD
    x = tl.load(x_ptr + r * HD + o, mask=m, other=0.0).to(tl.float32)
    y = tl.fma(x, tl.load(rs_ptr + r), 0.0)            # RN(x * rs)
    if HAS_W:
        y = tl.fma(y, tl.load(w_ptr + o, mask=m, other=0.0), 0.0)
    tl.store(out_ptr + r * HD + o, y.to(out_ptr.dtype.element_ty), mask=m)


@triton.jit
def _rms_bwd(g_ptr, x_ptr, w_ptr, rs_ptr, gx_ptr, p_ptr, HD, HAS_W: tl.constexpr, WANT_P: tl.constexpr, BLOCK: tl.constexpr):
    r = tl.program_id(0).to(tl.int64)
    o = tl.arange(0, BLOCK)
    m = o < HD
    g = tl.load(g_ptr + r * HD + o, mask=m, other=0.0).to(tl.float32)
    x = tl.load(x_ptr + r * HD + o, mask=m, other=0.0).to(tl.float32)
    rs = tl.load(rs_ptr + r)
    if HAS_W:
        dn = g * tl.load(w_ptr + o, mask=m, other=0.0)
    else:
        dn = g
    s = tl.sum(dn * x, axis=0)
    gx = rs * dn - (rs * rs * rs) * x * (s / HD)
    tl.store(gx_ptr + r * HD + o, gx.to(gx_ptr.dtype.element_ty), mask=m)
    if WANT_P:
        tl.store(p_ptr + r * HD + o, g * (x * rs), mask=m)


class _RMSFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, eps):
        shp = x.shape
        hd = shp[-1]
        x2 = x.reshape(-1, hd).contiguous()
        rows = x2.shape[0]
        blk = triton.next_power_of_2(hd)
        out = torch.empty_like(x2)
        with torch.xpu.device(x.device):
            rs = torch.pow(x2.float().pow(2).mean(-1, keepdim=True) + eps, -0.5).reshape(-1)
            _rms_apply[(rows,)](x2, w if w is not None else x2, rs, out, hd, HAS_W=w is not None, BLOCK=blk)
        ctx.save_for_backward(x2, w if w is not None else x2, rs)
        ctx.has_w = w is not None
        ctx.wshape = None if w is None else w.shape
        ctx.shp = shp
        return out.reshape(shp)

    @staticmethod
    def backward(ctx, g):
        x2, w, rs = ctx.saved_tensors
        hd = x2.shape[-1]
        rows = x2.shape[0]
        g2 = g.reshape(-1, hd).contiguous()
        blk = triton.next_power_of_2(hd)
        gx = torch.empty_like(x2)
        want_p = ctx.has_w and ctx.needs_input_grad[1]
        p = torch.empty((rows, hd), device=x2.device, dtype=torch.float32) if want_p else gx
        with torch.xpu.device(x2.device):
            _rms_bwd[(rows,)](g2, x2, w, rs, gx, p, hd, HAS_W=ctx.has_w, WANT_P=want_p, BLOCK=blk)
        gw = None
        if want_p:
            gw = (torch.ones(1, rows, device=p.device, dtype=p.dtype) @ p).reshape(ctx.wshape)
        return gx.reshape(ctx.shp), gw, None


def rms_fused(x: torch.Tensor, w: torch.Tensor | None, eps: float) -> torch.Tensor:
    """x [..., hd] (bf16); w fp32 [hd] or None; returns same shape/dtype as x."""
    return _RMSFn.apply(x, w, eps)
