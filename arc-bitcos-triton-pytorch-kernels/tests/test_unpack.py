# Copyright 2026 TheSanchezian
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
"""Standalone test for the BITCOS unpack kernels. Random packed data, no model.

torch.equal against a plain torch reference (shift, mask, subtract offset, multiply by bf16(scale), cast to bf16) for ternary and
int4, for the gate_up shape (N = 2*I, K = H) and the down shape (N = H, K = I), both kernel variants. Then times them with a host
readback against the torch reference (a LUT-gather path is also timed: tests via kernels.moe_plan.dequant_group).

  python tests/test_unpack.py [--device xpu] [--hidden 2816] [--inter 704] [--experts 32] [--group 16]
"""
import torch

from _common import Checker, parse, timeit, versions
from kernels.bitcos_unpack import unpack_group, unpack_group2
from kernels.moe_plan import dequant_group


def reference(qs, sc, eids, mode):
    div, bits, mask, off = (4, 2, 3, 2) if mode == "ternary" else (2, 4, 15, 8)
    b = qs.index_select(0, eids).to(torch.int32)                                  # [G,N,Kp]
    sh = torch.arange(div, device=qs.device, dtype=torch.int32) * bits
    code = (b.unsqueeze(-1) >> sh) & mask                                          # [G,N,Kp,div]
    G, N, Kp = b.shape
    w = (code - off).to(torch.float32).reshape(G, N, Kp * div)
    s = sc.index_select(0, eids).to(torch.bfloat16).to(torch.float32).repeat_interleave(64, dim=-1)
    return (w * s).to(torch.bfloat16)


def make(mode, E, N, K, dev, seed):
    g = torch.Generator().manual_seed(seed)
    div = 4 if mode == "ternary" else 2
    hi = 3 if mode == "ternary" else 16          # valid codes only (ternary: 0..2; code 3 does not occur)
    nb = 4 if mode == "ternary" else 2
    b = torch.randint(0, hi, (E, N, K // div, nb), generator=g, dtype=torch.uint8)
    bits = 2 if mode == "ternary" else 4
    qs = torch.zeros(E, N, K // div, dtype=torch.uint8)
    for j in range(nb):
        qs |= (b[..., j] << (bits * j)).to(torch.uint8)
    sc = (torch.rand(E, N, K // 64, generator=g) * 0.05 + 1e-3).to(torch.float16)
    return qs.to(dev).contiguous(), sc.to(dev).contiguous()


def main():
    def extra(ap):
        ap.add_argument("--hidden", type=int, default=2816)
        ap.add_argument("--inter", type=int, default=704)
        ap.add_argument("--experts", type=int, default=32)
        ap.add_argument("--group", type=int, default=16)
    a = parse("BITCOS unpack kernels vs torch reference", extra)
    dev = a.device
    print(versions(dev), flush=True)
    c = Checker()
    rows = []
    for mode in ("ternary", "int4"):
        for kind, N, K in (("gate_up", 2 * a.inter, a.hidden), ("down", a.hidden, a.inter)):
            qs, sc = make(mode, a.experts, N, K, dev, seed=(0 if mode == "ternary" else 100) + (0 if kind == "gate_up" else 1))
            eids = torch.randperm(a.experts, generator=torch.Generator().manual_seed(1))[:a.group].to(dev)
            ref = reference(qs, sc, eids, mode)
            o1, o2 = unpack_group(qs, sc, eids, mode), unpack_group2(qs, sc, eids, mode)
            c.check(f"{mode:7s} {kind:7s} unpack_group  == torch reference", torch.equal(o1, ref))
            c.check(f"{mode:7s} {kind:7s} unpack_group2 == torch reference", torch.equal(o2, ref))
            lut = dequant_group(qs.index_select(0, eids), sc.index_select(0, eids), mode)
            c.check(f"{mode:7s} {kind:7s} reference == LUT-gather dequant", torch.equal(lut, ref))
            t_ref = timeit(lambda: reference(qs, sc, eids, mode))
            t_lut = timeit(lambda: dequant_group(qs.index_select(0, eids), sc.index_select(0, eids), mode))
            t1 = timeit(lambda: unpack_group(qs, sc, eids, mode))
            t2 = timeit(lambda: unpack_group2(qs, sc, eids, mode))
            gb = o2.numel() * 2 / 1e9
            rows.append((mode, kind, t_ref, t_lut, t1, t2, gb / (t2 / 1e3)))
    print(f"\nG={a.group} experts per call, bf16 output; timed with host readback (mean of 10)")
    print("mode     kind     torch-shift ms  torch-LUT ms  unpack_group ms  unpack_group2 ms  unpack_group2 GB/s (output)")
    for r in rows:
        print(f"{r[0]:8s} {r[1]:8s} {r[2]:13.2f} {r[3]:13.2f} {r[4]:16.2f} {r[5]:17.2f} {r[6]:18.0f}")
    c.finish()


if __name__ == "__main__":
    main()
