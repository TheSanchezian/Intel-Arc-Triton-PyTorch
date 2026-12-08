# Copyright 2026 TheSanchezian
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
"""Standalone test for kernels/qlin_fused.py (fused INT8 / W4G64 dequant with trainable fp32 scale delta). Random data.

Reference (plain torch, autograd):  s = scale0 * (1 + delta);  s = s + (s.half().float() - s).detach()   (STE through the fp16 snap)
                                    w = q.float() * s              (int8)      |  w = ((q.float() - zp) * s).reshape(N, K)  (w4)
                                    w = w.to(bf16)
  forward  torch.equal against the reference (bit-identical).
  backward grad wrt delta for a random bf16 upstream grad: relative max error <= 1e-5 (the reference sums the group in
           fp32 with torch's order, the kernel with its own; both fp32, so only summation-order noise remains).

  python tests/test_qlin_fused.py [--device xpu]
"""
import torch

from _common import Checker, parse, timeit, versions
from kernels.qlin_fused import fused_dequant


def torch_dequant(q, s0, delta, zp):
    s = s0 * (1.0 + delta)
    s = s + (s.half().float() - s).detach()
    if zp is None:
        w = q.float() * s
    else:
        w = ((q.float() - zp) * s).reshape(q.shape[0], -1)
    return w.to(torch.bfloat16)


def make(kind, N, K, dev, seed):
    g = torch.Generator().manual_seed(seed)
    if kind == "int8":
        q = torch.randint(-127, 128, (N, K), generator=g, dtype=torch.int8)
        s0 = (torch.rand(N, 1, generator=g) * 0.02 + 1e-3).half().float()
        zp = None
    else:
        q = torch.randint(0, 16, (N, K // 64, 64), generator=g, dtype=torch.uint8)
        s0 = (torch.rand(N, K // 64, 1, generator=g) * 0.02 + 1e-3).half().float()
        zp = torch.randint(0, 16, (N, K // 64, 1), generator=g).float().to(dev)
    delta = (torch.randn_like(s0) * 0.01)
    return q.to(dev), s0.to(dev), delta.to(dev), zp


def main():
    a = parse("fused dequant vs torch")
    dev = a.device
    print(versions(dev), flush=True)
    c = Checker()
    rows = []
    for kind, N, K in (("int8", 2816, 2048), ("int8", 1024, 2816), ("w4", 2112, 2816), ("w4", 2816, 2112)):
        q, s0, delta, zp = make(kind, N, K, dev, seed=N + K)
        gw = torch.randn(N, K, generator=torch.Generator().manual_seed(2)).to(torch.bfloat16).to(dev)
        d_ref = delta.clone().requires_grad_(True)
        w_ref = torch_dequant(q, s0, d_ref, zp)
        w_ref.backward(gw)
        d_new = delta.clone().requires_grad_(True)
        w_new = fused_dequant(q, s0, d_new, zp)
        w_new.backward(gw)
        c.check(f"{kind} [{N},{K}] forward == torch (torch.equal)", torch.equal(w_ref, w_new))
        err = float((d_ref.grad - d_new.grad).abs().max() / d_ref.grad.abs().max())
        c.check(f"{kind} [{N},{K}] delta-grad relative max err {err:.2e} <= 1e-5", err <= 1e-5)

        def old():
            d = delta.clone().requires_grad_(True)
            w = torch_dequant(q, s0, d, zp); w.backward(gw); return d.grad

        def new():
            d = delta.clone().requires_grad_(True)
            w = fused_dequant(q, s0, d, zp); w.backward(gw); return d.grad
        rows.append((kind, N, K, timeit(old), timeit(new)))
    print("\nfwd + bwd per call (host readback, mean of 10)\nkind   N      K      torch ms   fused ms")
    for r in rows:
        print(f"{r[0]:6s} {r[1]:6d} {r[2]:6d} {r[3]:9.2f} {r[4]:9.2f}")
    c.finish()


if __name__ == "__main__":
    main()
