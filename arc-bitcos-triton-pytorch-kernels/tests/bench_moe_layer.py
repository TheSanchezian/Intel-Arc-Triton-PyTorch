# Copyright 2026 TheSanchezian
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
"""Layer-level MoE timing: hybrid (Triton unpack + torch.bmm) vs the pure-torch grouped path, random weights and random routing,
real layer size by default (H=2816, I=704, E=128, k=8, T=4096 tokens, rank-4 LoRA). Host-readback timing, mean of 5.
Routing here is uniform-random, so expert loads are more even than in a trained router.

  python tests/bench_moe_layer.py [--device xpu] [--tokens 4096]
"""
import torch

from _common import parse, timeit, versions
from kernels.moe_hybrid import hybrid_forward
from reference_moe import grouped_forward, make_experts


def main():
    def extra(ap):
        ap.add_argument("--tokens", type=int, default=4096)
    a = parse("MoE layer timing", extra)
    dev = a.device
    print(versions(dev), flush=True)
    print("mode     path     fwd ms   fwd+bwd ms   bwd ms (diff)   peak MiB (fwd+bwd)")
    for mode in ("ternary", "int4"):
        mod, hidden, idx, wts = make_experts(mode, 128, 2816, 704, 8, a.tokens, seed=1, device=dev)
        g = torch.randn(a.tokens, 2816).to(torch.bfloat16).to(dev)
        for name, fn in (("grouped", grouped_forward), ("hybrid", hybrid_forward)):
            def fwd():
                mod._tk_plan = None          # rebuild the routing plan every call (grouped does too): no plan-reuse advantage
                with torch.no_grad():
                    return fn(mod, hidden, idx, wts)

            def both():
                mod._tk_plan = None
                h = hidden.clone().requires_grad_(True)
                w = wts.clone().requires_grad_(True)
                o = fn(mod, h, idx, w)
                o.backward(g)
                return h.grad
            both()
            torch.xpu.reset_peak_memory_stats(torch.device(dev))
            both(); float(both().flatten()[0])
            peak = torch.xpu.max_memory_allocated(torch.device(dev)) / 2**20
            tf, tb = timeit(fwd, 5), timeit(both, 5)
            print(f"{mode:8s} {name:8s} {tf:7.1f} {tb:11.1f} {tb - tf:14.1f} {peak:14.0f}")


if __name__ == "__main__":
    main()

