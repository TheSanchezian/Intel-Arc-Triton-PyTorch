# Copyright 2026 TheSanchezian
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
"""Standalone test for kernels/rms_fused.py (fused Gemma-style RMSNorm fwd + bwd). Random data.

Reference (plain torch, autograd, Gemma4RMSNorm math):
    normed = x.float() * pow(mean(x.float()^2) + eps, -0.5);  out = (normed * w.float()).type_as(x)
The reference weight grad uses the same ones @ p fp32-GEMM form as the kernel (the plain column-sum is the unreliable path on torch-XPU).
  forward   torch.equal against the reference.
  grad_x    bf16 output of both; relative max error <= 5e-3 (one bf16 ulp is ~4e-3: rsqrt-chain evaluated in a different order).
  grad_w    relative max error <= 1e-5 (fp32 GEMM of the same p rows; summation order only).

  python tests/test_rms_fused.py [--device xpu]
"""
import torch

from _common import Checker, parse, timeit, versions
from kernels.rms_fused import rms_fused

EPS = 1e-6


def torch_rms(x, w):
    x32 = x.float()
    normed = x32 * torch.pow(x32.pow(2).mean(-1, keepdim=True) + EPS, -0.5)
    if w is not None:
        normed = normed * w
    return normed.type_as(x)


def torch_rms_gw(x, w, g):
    """reference grads: autograd for x; weight grad via ones @ (g * normed) in fp32 (no column-sum reduction)."""
    xr = x.clone().requires_grad_(True)
    wd = None if w is None else w.detach()
    out = torch_rms(xr, wd)
    out.backward(g)
    gw = None
    if w is not None:
        x32 = x.float()
        normed = x32 * torch.pow(x32.pow(2).mean(-1, keepdim=True) + EPS, -0.5)
        p = g.float() * normed
        gw = torch.ones(1, p.shape[0], device=p.device) @ p
        gw = gw.reshape(w.shape)
    return out.detach(), xr.grad.detach(), gw


def main():
    a = parse("fused RMSNorm vs torch")
    dev = a.device
    print(versions(dev), flush=True)
    c = Checker()
    rows = []
    for hd, rows_n, has_w in ((2816, 4096, True), (256, 4096 * 16, True), (256, 4096 * 8, False), (512, 4096 * 4, True)):
        gen = torch.Generator().manual_seed(hd + rows_n)
        x = (torch.randn(rows_n, hd, generator=gen) * 3).to(torch.bfloat16).to(dev)
        w = ((torch.randn(hd, generator=gen) * 0.3 + 1).float().to(dev)) if has_w else None
        g = torch.randn(rows_n, hd, generator=gen).to(torch.bfloat16).to(dev)
        o_ref, gx_ref, gw_ref = torch_rms_gw(x, w, g)
        xn = x.clone().requires_grad_(True)
        wn = None if w is None else w.clone().requires_grad_(True)
        o_new = rms_fused(xn, wn, EPS)
        o_new.backward(g)
        tag = f"hd={hd} rows={rows_n} {'with w' if has_w else 'no w  '}"
        c.check(f"{tag}: forward == torch (torch.equal)", torch.equal(o_ref, o_new.detach()))
        ex = float((gx_ref.float() - xn.grad.float()).abs().max() / gx_ref.float().abs().max())
        c.check(f"{tag}: grad_x rel max err {ex:.2e} <= 5e-3", ex <= 5e-3)
        if has_w:
            ew = float((gw_ref - wn.grad).abs().max() / gw_ref.abs().max())
            c.check(f"{tag}: grad_w rel max err {ew:.2e} <= 1e-5", ew <= 1e-5)

        def old():
            xr = x.clone().requires_grad_(True)
            o = torch_rms(xr, None if w is None else w.detach().clone().requires_grad_(True)); o.backward(g); return xr.grad

        def new():
            xr = x.clone().requires_grad_(True)
            o = rms_fused(xr, None if w is None else w.clone().requires_grad_(True), EPS); o.backward(g); return xr.grad
        rows.append((hd, rows_n, has_w, timeit(old), timeit(new)))
    print("\nfwd + bwd per call (host readback, mean of 10; torch column = plain autograd chain)\nhd     rows    w      torch ms  fused ms")
    for r in rows:
        print(f"{r[0]:5d} {r[1]:7d} {str(r[2]):6s} {r[3]:8.2f} {r[4]:8.2f}")
    c.finish()


if __name__ == "__main__":
    main()
