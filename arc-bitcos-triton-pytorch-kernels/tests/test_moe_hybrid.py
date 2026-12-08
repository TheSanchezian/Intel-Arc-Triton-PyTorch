# Copyright 2026 TheSanchezian
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
"""Standalone test for the hybrid grouped MoE (kernels/moe_hybrid.py). Random packed experts + routing, no model.

Three implementations on the same inputs:
  hybrid    kernels.moe_hybrid.hybrid_forward (Triton unpack/scatter + torch.bmm)           bf16
  grouped   tests/reference_moe.grouped_forward  (pure torch, same plan, same rounding points) bf16
  fp32 ref  tests/reference_moe.fp32_reference   (per-expert loop, plain autograd)             fp32  <- ground truth
Compared: forward output, grad wrt the hidden states (through the Hadamard-256 input rotation) and grad wrt the gating weights.

Why this is not torch.equal: the bf16 GEMM accumulation order and the final token-sum of grad_x differ between the two bf16 paths,
so outputs differ at the bf16 rounding level (~4e-3 relative per element). The criterion is therefore: the hybrid's relative L2 error
against the fp32 reference must be within 1.5x of the grouped bf16 path's own error (+1e-3 slack), and below an absolute bound of 3e-2.
Also checked: outputs finite, and two identical runs give bit-identical results (determinism).

  python tests/test_moe_hybrid.py [--device xpu] [--hidden 512] [--inter 256] [--experts 32] [--topk 4] [--tokens 1024] [--full]
  --full   uses the real layer size (H=2816, I=704, E=128, k=8, T=4096)
"""
import torch

from _common import Checker, parse, versions
from kernels.moe_hybrid import hybrid_forward
from reference_moe import fp32_reference, grouped_forward, make_experts


def rel(a, b):
    a, b = a.float(), b.float()
    return float((a - b).norm() / b.norm().clamp_min(1e-30))


def run(fn, mod, hidden, idx, wts, g):
    h = hidden.clone().requires_grad_(True)
    w = wts.clone().requires_grad_(True)
    out = fn(mod, h, idx, w)
    out.backward(g)
    return out.detach(), h.grad.detach(), w.grad.detach()


def main():
    def extra(ap):
        ap.add_argument("--hidden", type=int, default=512)
        ap.add_argument("--inter", type=int, default=256)
        ap.add_argument("--experts", type=int, default=32)
        ap.add_argument("--topk", type=int, default=4)
        ap.add_argument("--tokens", type=int, default=1024)
        ap.add_argument("--full", action="store_true")
    a = parse("hybrid MoE vs grouped torch vs fp32 reference", extra)
    if a.full:
        a.hidden, a.inter, a.experts, a.topk, a.tokens = 2816, 704, 128, 8, 4096
    dev = a.device
    print(versions(dev), f"| H={a.hidden} I={a.inter} E={a.experts} k={a.topk} T={a.tokens}", flush=True)
    c = Checker()
    for mode in ("ternary", "int4"):
        mod, hidden, idx, wts = make_experts(mode, a.experts, a.hidden, a.inter, a.topk, a.tokens, seed=3, device=dev)
        g = torch.randn(a.tokens, a.hidden, generator=torch.Generator().manual_seed(5)).to(torch.bfloat16).to(dev)
        hy = run(hybrid_forward, mod, hidden, idx, wts, g)
        hy2 = run(hybrid_forward, mod, hidden, idx, wts, g)
        gr = run(grouped_forward, mod, hidden, idx, wts, g)
        h32 = hidden.float().clone().requires_grad_(True)
        w32 = wts.float().clone().requires_grad_(True)
        o32 = fp32_reference(mod, h32, idx, w32)
        o32.backward(g.float())
        ref = (o32.detach(), h32.grad.detach(), w32.grad.detach())
        c.check(f"{mode}: hybrid outputs finite", all(bool(torch.isfinite(t).all()) for t in hy))
        c.check(f"{mode}: hybrid deterministic (two runs bit-identical)", all(torch.equal(x, y) for x, y in zip(hy, hy2)))
        for name, i in (("forward", 0), ("grad_x (hidden)", 1), ("grad_w (gating)", 2)):
            e_h, e_g = rel(hy[i], ref[i]), rel(gr[i], ref[i])
            ok = e_h <= 1.5 * e_g + 1e-3 and e_h < 3e-2
            c.check(f"{mode}: {name:16s} hybrid-vs-fp32 {e_h:.2e}  (grouped-vs-fp32 {e_g:.2e}, hybrid-vs-grouped {rel(hy[i], gr[i]):.2e}, "
                    f"bit-equal to grouped: {torch.equal(hy[i], gr[i])})", ok)
    c.finish()


if __name__ == "__main__":
    main()
