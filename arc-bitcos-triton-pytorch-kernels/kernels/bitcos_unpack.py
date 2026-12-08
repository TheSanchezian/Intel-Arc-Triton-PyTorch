# Copyright 2026 TheSanchezian
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
"""One-pass Triton unpack of packed BITCOS expert weights (Intel Arc / XPU).

Layout (one MoE layer, E experts, matrix N x K, K a multiple of 64):
  qs : uint8   [E, N, K/div]     div = 4 for ternary (2-bit codes, offset 2), div = 2 for int4 (4-bit codes, offset 8)
  sc : float16 [E, N, K/64]      one scale per block of 64 columns
decode:  W[e, n, k] = bf16( (code - off) * float(bf16(sc[e, n, k // 64])) )     code = (byte >> (bits * (k % div))) & mask

The expert ids are gathered INSIDE the kernel (no qs[eids] copy). Output is bf16 [G, N, K] for the G experts in `eids`
and is bit-identical (torch.equal) to the plain torch reference in tests/test_unpack.py.

Two kernels:
  unpack_group   one thread per output element (reference variant).
  unpack_group2  byte-wise: every packed byte is loaded once, DIV outputs per byte are stored contiguously (faster).
Both need contiguous qs / sc.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl


def _fmt(mode: str):
    if mode == "ternary":
        return 4, 2, 3, 2           # div, bits, mask, off
    if mode == "int4":
        return 2, 4, 15, 8
    raise ValueError(f"unknown mode {mode!r} (expected 'ternary' or 'int4')")


@triton.jit
def _unpack_kernel(qs_ptr, sc_ptr, eid_ptr, out_ptr, NK, K, KP, KS, QS_E, SC_E,
                   DIV: tl.constexpr, BITS: tl.constexpr, MASK: tl.constexpr, OFF: tl.constexpr, BLOCK: tl.constexpr):
    g = tl.program_id(0)
    o = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    m = o < NK
    e = tl.load(eid_ptr + g).to(tl.int64)
    r = o // K
    c = o - r * K
    byte = tl.load(qs_ptr + e * QS_E + r * KP + c // DIV, mask=m, other=0).to(tl.int32)
    code = (byte >> ((c % DIV) * BITS)) & MASK
    s = tl.load(sc_ptr + e * SC_E + r * KS + c // 64, mask=m, other=0.0).to(tl.float32)
    s = s.to(tl.bfloat16).to(tl.float32)
    w = ((code - OFF).to(tl.float32) * s).to(tl.bfloat16)
    tl.store(out_ptr + g.to(tl.int64) * NK + o, w, mask=m)


def unpack_group(qs: torch.Tensor, sc: torch.Tensor, eids: torch.Tensor, mode: str, out: torch.Tensor | None = None,
                 block: int = 2048) -> torch.Tensor:
    """qs uint8 [E,N,Kp], sc fp16 [E,N,K/64], eids int [G] (device tensor) -> bf16 [G,N,K]."""
    E, N, Kp = qs.shape
    div, bits, mask, off = _fmt(mode)
    K = Kp * div
    G = int(eids.shape[0])
    assert qs.is_contiguous() and sc.is_contiguous() and K % 64 == 0
    if out is None:
        out = torch.empty(G, N, K, device=qs.device, dtype=torch.bfloat16)
    with torch.xpu.device(qs.device):
        _unpack_kernel[(G, triton.cdiv(N * K, block))](qs, sc, eids, out, N * K, K, Kp, K // 64, N * Kp, N * (K // 64),
                                                       DIV=div, BITS=bits, MASK=mask, OFF=off, BLOCK=block)
    return out


@triton.jit
def _unpack_kernel2(qs_ptr, sc_ptr, eid_ptr, out_ptr, NK, QS_E, SC_E,
                    DIV: tl.constexpr, BITS: tl.constexpr, MASK: tl.constexpr, OFF: tl.constexpr, BB: tl.constexpr):
    """Byte-wise: each packed byte is loaded once (coalesced), DIV outputs per byte are stored contiguously, one scale per
    byte (K % 64 == 0, so a 64-element scale block never splits a byte and the scale index is flat_elem // 64)."""
    g = tl.program_id(0)
    b = tl.program_id(1) * BB + tl.arange(0, BB)
    nb = NK // DIV
    m = b < nb
    e = tl.load(eid_ptr + g).to(tl.int64)
    byte = tl.load(qs_ptr + e * QS_E + b, mask=m, other=0).to(tl.int32)
    s = tl.load(sc_ptr + e * SC_E + b // (64 // DIV), mask=m, other=0.0).to(tl.float32)
    s = s.to(tl.bfloat16).to(tl.float32)
    j = tl.arange(0, DIV)
    code = (byte[:, None] >> (j[None, :] * BITS)) & MASK
    w = ((code - OFF).to(tl.float32) * s[:, None]).to(tl.bfloat16)
    o = b[:, None] * DIV + j[None, :]
    tl.store(out_ptr + g.to(tl.int64) * NK + o, w, mask=m[:, None])


def unpack_group2(qs: torch.Tensor, sc: torch.Tensor, eids: torch.Tensor, mode: str, out: torch.Tensor | None = None,
                  bb: int = 1024) -> torch.Tensor:
    """Byte-wise variant of unpack_group; same inputs, same (bit-identical) output."""
    E, N, Kp = qs.shape
    div, bits, mask, off = _fmt(mode)
    K = Kp * div
    G = int(eids.shape[0])
    assert qs.is_contiguous() and sc.is_contiguous() and K % 64 == 0
    if out is None:
        out = torch.empty(G, N, K, device=qs.device, dtype=torch.bfloat16)
    with torch.xpu.device(qs.device):
        _unpack_kernel2[(G, triton.cdiv(N * Kp, bb))](qs, sc, eids, out, N * K, N * Kp, N * (K // 64),
                                                      DIV=div, BITS=bits, MASK=mask, OFF=off, BB=bb)
    return out
