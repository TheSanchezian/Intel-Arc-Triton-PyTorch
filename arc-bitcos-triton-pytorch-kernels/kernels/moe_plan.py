# Copyright 2026 TheSanchezian
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
"""Host-side helpers shared by the grouped MoE paths: routing plan, plain-torch dequant reference, Hadamard matrix.

build_plan sorts the (token, slot) assignments by expert, orders experts by row count (descending), packs them into groups of
<= gsz experts with rows padded to the group's capacity, and ships the index tensors to the device with ONE D2H copy of
top_k_index and ONE H2D copy. Scatter destinations are unique rows (pad rows get unique dummy rows) so no duplicate-index
bf16 adds are needed (those are non-deterministic on XPU).
"""
from __future__ import annotations

import math
import os
from functools import lru_cache

import numpy as np
import torch

DEFAULT_GSZ = int(os.environ.get("MOE_GSZ", "16"))     # max experts per group
ROUND_TO = 16           # padded rows per expert rounded up to a multiple of this
ROWCAP = 8192           # max padded rows per group
SPLIT_FRAC = 0.5        # start a new group when the next expert has < SPLIT_FRAC * (group capacity) rows
CHECK_PLAN = False


# --------------------------------------------------------------------------------------------------------------------
# Hadamard (Sylvester construction, orthonormal; same helper as in the BITCOS quantisation code, vendored here)
# --------------------------------------------------------------------------------------------------------------------
@lru_cache(maxsize=16)
def _hadamard_cpu_fp32(n: int) -> torch.Tensor:
    if n <= 0 or (n & (n - 1)) != 0:
        raise ValueError(f"Hadamard size must be a power of two, got {n}")
    h = torch.ones((1, 1), dtype=torch.float32)
    size = 1
    while size < n:
        h = torch.cat([torch.cat([h, h], dim=-1), torch.cat([h, -h], dim=-1)], dim=0)
        size *= 2
    return (h / math.sqrt(n)).contiguous()


def hadamard_matrix(n: int, device="cpu", dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Orthonormal Walsh-Hadamard matrix [n, n] (H @ H.T == I). For n = 64 every entry is +-0.125 (exact in bf16)."""
    return _hadamard_cpu_fp32(n).to(device=device, dtype=dtype)


# --------------------------------------------------------------------------------------------------------------------
# Plain-torch dequant reference (LUT gather); the Triton unpack kernels are bit-identical to this
# --------------------------------------------------------------------------------------------------------------------
_LUTS = {}


def _lutw(mode: str, device) -> torch.Tensor:
    """256-entry LUT, each entry's 4 (ternary) / 2 (int4) bf16 values packed into one int64 / int32."""
    key = (mode, str(device))
    if key not in _LUTS:
        b = torch.arange(256, dtype=torch.int16)
        if mode == "ternary":
            t = torch.stack([(b & 3) - 2, ((b >> 2) & 3) - 2, ((b >> 4) & 3) - 2, ((b >> 6) & 3) - 2], -1)
            wide = torch.int64
        elif mode == "int4":
            t = torch.stack([(b & 15) - 8, ((b >> 4) & 15) - 8], -1)
            wide = torch.int32
        else:
            raise ValueError(mode)
        _LUTS[key] = t.to(device=device, dtype=torch.bfloat16).contiguous().view(wide).reshape(256)
    return _LUTS[key]


def dequant_group(qs: torch.Tensor, sc: torch.Tensor, mode: str) -> torch.Tensor:
    """qs uint8 [n,N,Kp], sc fp16 [n,N,K/64] -> bf16 [n,N,K]:  bf16((code - off) * bf16(scale))."""
    n, N, Kp = qs.shape
    div = 4 if mode == "ternary" else 2
    w = _lutw(mode, qs.device).index_select(0, qs.reshape(-1).int()).view(torch.bfloat16).reshape(n, N, Kp * div // 64, 64)
    w.mul_(sc.to(torch.bfloat16).unsqueeze(-1))
    return w.reshape(n, N, Kp * div)


# --------------------------------------------------------------------------------------------------------------------
# Routing plan
# --------------------------------------------------------------------------------------------------------------------
class Plan:
    __slots__ = ("groups", "P", "T", "k", "n_rows", "flat_all", "tok_all", "dest_all", "eids")


def build_plan(top_k_index: torch.Tensor, num_experts: int, gsz: int = DEFAULT_GSZ) -> Plan:
    T, k = top_k_index.shape
    idx2 = top_k_index.detach().to("cpu").numpy().astype(np.int64)      # the one D2H sync
    idx = idx2.reshape(-1)
    order = np.argsort(idx, kind="stable")
    counts = np.bincount(idx, minlength=num_experts)
    starts = np.cumsum(counts) - counts
    act = np.nonzero(counts)[0]
    act = act[np.argsort(-counts[act], kind="stable")]
    groups, flats, r0, i = [], [], 0, 0
    while i < len(act):
        c0 = int(counts[act[i]])
        C = -(-c0 // ROUND_TO) * ROUND_TO
        j = i + 1
        while j < len(act) and (j - i) < gsz and (j - i + 1) * C <= ROWCAP and counts[act[j]] >= SPLIT_FRAC * C:
            j += 1
        ids = act[i:j]
        n = len(ids)
        jj = np.arange(C)[None, :]
        pos = starts[ids][:, None] + jj
        valid = jj < counts[ids][:, None]
        flats.append(np.where(valid, order[np.where(valid, pos, 0)], T * k).reshape(-1))
        groups.append((r0, n, C, i))          # row offset, experts, capacity, offset into eids
        r0 += n * C
        i = j
    flat_all = np.concatenate(flats)
    P = r0
    # destination row in the token-major buffer: t*k + (rank of that expert among the token's experts, ascending)
    rank = np.argsort(np.argsort(idx2, axis=1), axis=1)
    dest_flat = np.empty(T * k + 1, dtype=np.int64)
    dest_flat[:T * k] = (np.arange(T)[:, None] * k + rank).reshape(-1)
    dest_flat[T * k] = T * k
    dest_all = dest_flat[flat_all]
    padm = flat_all == T * k                                          # pad rows -> UNIQUE dummy rows
    n_pad = int(padm.sum())
    if CHECK_PLAN:
        vf = np.sort(flat_all[~padm])
        assert idx.min() >= 0 and idx.max() < num_experts and np.array_equal(vf, np.arange(T * k)), "invalid plan"
    dest_all[padm] = T * k + np.arange(n_pad)
    pack = np.concatenate([flat_all, flat_all // k, dest_all, act]).astype(np.int64)
    t = torch.from_numpy(pack).to(top_k_index.device)
    # H2D from pageable numpy memory can be enqueued asynchronously on XPU and `pack` is freed on return: finish the copy first
    # (symptom without this: sporadic NaN grads / run-to-run drift, never visible in single-layer tests)
    torch.xpu.synchronize(top_k_index.device)
    p = Plan()
    p.groups, p.P, p.T, p.k = groups, P, T, k
    p.n_rows = T * k + n_pad
    p.flat_all, p.tok_all, p.dest_all, p.eids = t[:P], t[P:2 * P], t[2 * P:3 * P], t[3 * P:]
    return p
