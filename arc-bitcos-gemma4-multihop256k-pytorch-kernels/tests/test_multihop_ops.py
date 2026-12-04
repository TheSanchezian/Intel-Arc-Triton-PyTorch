# Copyright 2026 TheSanchezian
# Licensed under the Apache License, Version 2.0 (the "License");
"""Standalone correctness tests for all custom ops (random data, no model weights needed).

Run on CPU (zero GPU contention) or XPU:
    python tests/test_multihop_ops.py --device cpu
    python tests/test_multihop_ops.py --device xpu
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from kernels.multihop_ops import (
    BlockwiseCausalFlashAttnFn,
    ChunkedSoftcapCEKLFn,
    FrozenMoEChunkFn,
    dequantize_group64,
    hadamard_matrix,
)


def test_cut_ce_kl(device: torch.device) -> None:
    """Verify ChunkedSoftcapCEKLFn matches plain PyTorch autograd (exact in FP32, <5e-3 in BF16)."""
    torch.manual_seed(7)
    m, d, v, k = 32, 64, 512, 16
    softcap = 30.0
    for dtype, tol_l, tol_g in [(torch.float32, 1e-6, 1e-5), (torch.bfloat16, 1e-4, 5e-3)]:
        h0 = torch.randn(m, d, device=device, dtype=dtype)
        w = torch.randn(v, d, device=device, dtype=dtype) * 0.1
        tgt = torch.randint(0, v, (m,), device=device)
        tgt[3] = 5
        tgt[11] = 5
        t_logits = torch.randn(m, v, device=device, dtype=torch.float32) * 2.0
        t_lse = torch.logsumexp(t_logits, dim=-1)
        t_vals, t_ids = torch.topk(t_logits, k=k, dim=-1)

        ha = h0.clone().detach().requires_grad_(True)
        loss_a, _, _ = ChunkedSoftcapCEKLFn.apply(ha, w, tgt, t_ids, t_vals, t_lse, softcap, 0.8, 0.2, 5, 0.3, 10)
        loss_a.backward()

        hb = h0.clone().detach().requires_grad_(True)
        logits = torch.tanh(F.linear(hb, w).float() / softcap) * softcap
        lse = torch.logsumexp(logits, dim=-1)
        ce_tok = lse - logits[torch.arange(m, device=device), tgt]
        t_logp = t_vals - t_lse.unsqueeze(-1)
        s_top = logits.gather(-1, t_ids) - lse.unsqueeze(-1)
        kl_b = (torch.exp(t_logp) * (t_logp - s_top)).sum(dim=-1).mean()
        loss_b = 0.8 * ce_tok.mean() + 0.2 * kl_b + 0.3 * ce_tok[tgt == 5].mean()
        loss_b.backward()

        l_err = float((loss_a - loss_b).abs().item())
        g_err = float((ha.grad - hb.grad).float().abs().max().item())
        print(f"[PASS] ChunkedSoftcapCEKLFn ({dtype}): loss_err={l_err:.3e}, max_grad_err={g_err:.3e}")
        assert l_err <= tol_l and g_err <= tol_g, f"Mismatch ({dtype}): {l_err}, {g_err}"


def test_flash_attn2_global_and_sliding(device: torch.device) -> None:
    """Verify BlockwiseCausalFlashAttnFn forward + (dq, dk, dv) vs plain PyTorch SDPA."""
    torch.manual_seed(9)
    bsz, hq, hkv, seq_len, hd = 1, 16, 2, 700, 64
    q0 = torch.randn(bsz, hq, seq_len, hd, device=device, dtype=torch.float32) * 0.15
    k0 = torch.randn(bsz, hkv, seq_len, hd, device=device, dtype=torch.float32) * 0.15
    v0 = torch.randn(bsz, hkv, seq_len, hd, device=device, dtype=torch.float32) * 0.15
    go = torch.randn_like(q0)

    for sw, label in [(0, "global_causal"), (256, "sliding_W256")]:
        qa, ka, va = q0.clone().requires_grad_(True), k0.clone().requires_grad_(True), v0.clone().requires_grad_(True)
        out_a = BlockwiseCausalFlashAttnFn.apply(qa, ka, va, 1.0, 192, 224, sw)
        (out_a * go).sum().backward()

        qb, kb, vb = q0.clone().requires_grad_(True), k0.clone().requires_grad_(True), v0.clone().requires_grad_(True)
        ke = kb.unsqueeze(2).expand(bsz, hkv, hq // hkv, seq_len, hd).reshape(bsz, hq, seq_len, hd)
        ve = vb.unsqueeze(2).expand(bsz, hkv, hq // hkv, seq_len, hd).reshape(bsz, hq, seq_len, hd)
        if sw == 0:
            out_b = F.scaled_dot_product_attention(qb, ke, ve, is_causal=True, scale=1.0)
        else:
            qi = torch.arange(seq_len, device=device).unsqueeze(1)
            ki = torch.arange(seq_len, device=device).unsqueeze(0)
            mask = (qi - ki >= 0) & (qi - ki < sw)
            out_b = F.scaled_dot_product_attention(qb, ke, ve, attn_mask=mask, is_causal=False, scale=1.0)
        (out_b * go).sum().backward()

        o_e = float((out_a - out_b).abs().max().item())
        dq_e = float((qa.grad - qb.grad).abs().max().item())
        dk_e = float((ka.grad - kb.grad).abs().max().item())
        dv_e = float((va.grad - vb.grad).abs().max().item())
        print(f"[PASS] BlockwiseCausalFlashAttnFn ({label}, FP32): out={o_e:.3e}, dq={dq_e:.3e}, dk={dk_e:.3e}, dv={dv_e:.3e}")
        assert o_e < 1e-5 and dq_e < 1e-4 and dk_e < 1e-4 and dv_e < 1e-4

    # Also verify Frozen-KV path (k, v requires_grad=False -> dk=None, dv=None, exact dq)
    qf = q0.clone().requires_grad_(True)
    kf, vf = k0.detach(), v0.detach()
    out_f = BlockwiseCausalFlashAttnFn.apply(qf, kf, vf, 1.0, 192, 224, 0)
    (out_f * go).sum().backward()
    assert qf.grad is not None and kf.grad is None and vf.grad is None
    print("[PASS] BlockwiseCausalFlashAttnFn (frozen_kv L17 multi-hop path): dq valid, dk/dv skipped")


def test_frozen_moe_chunk_analytic_backward(device: torch.device) -> None:
    """Verify FrozenMoEChunkFn analytic GeGLU + Hadamard-64 backward matches PyTorch autograd."""
    torch.manual_seed(11)
    n_exp, in_d, inter_d = 4, 128, 64
    slice_lens = (5, 3, 7)
    n_tok = sum(slice_lens)

    # Pack random valid ternary bytes (codes 1,2,3 in every 2-bit slot)
    def _rand_packed_ternary(shape_last_div4):
        c = torch.randint(1, 4, (*shape_last_div4, 4), device=device, dtype=torch.uint8)
        return (c[..., 0] | (c[..., 1] << 2) | (c[..., 2] << 4) | (c[..., 3] << 6)).contiguous()

    gu_qs = _rand_packed_ternary((n_exp, 2 * inter_d, in_d // 4))
    gu_sc = (torch.rand(n_exp, 2 * inter_d, in_d // 64, device=device, dtype=torch.float16) * 0.1 + 0.02)
    dn_qs = _rand_packed_ternary((n_exp, in_d, inter_d // 4))
    dn_sc = (torch.rand(n_exp, in_d, inter_d // 64, device=device, dtype=torch.float16) * 0.1 + 0.02)

    e_ids = torch.tensor([0, 2, 3], device=device, dtype=torch.long)
    x0 = torch.randn(n_tok, in_d, device=device, dtype=torch.float32) * 0.3
    w0 = torch.rand(n_tok, 1, device=device, dtype=torch.float32)
    go = torch.randn_like(x0)
    act_fn = lambda g: F.gelu(g, approximate="tanh")

    xa, wa = x0.clone().requires_grad_(True), w0.clone().requires_grad_(True)
    out_a = FrozenMoEChunkFn.apply(xa, wa, e_ids, gu_qs, gu_sc, dn_qs, dn_sc, "ternary", 64, act_fn, slice_lens)
    (out_a * go).sum().backward()

    xb, wb = x0.clone().requires_grad_(True), w0.clone().requires_grad_(True)
    w_gu = dequantize_group64(gu_qs[e_ids], gu_sc[e_ids], "ternary", dtype=torch.float32)
    w_dn = dequantize_group64(dn_qs[e_ids], dn_sc[e_ids], "ternary", dtype=torch.float32)
    h64 = hadamard_matrix(64, device=device, dtype=torch.float32)
    outs = []
    off = 0
    for pos, c in enumerate(slice_lens):
        cur = xb[off : off + c]
        gate, up = F.linear(cur, w_gu[pos]).chunk(2, dim=-1)
        act = act_fn(gate) * up
        act_rot = torch.matmul(act.reshape(-1, inter_d // 64, 64), h64.t()).reshape_as(act)
        outs.append(F.linear(act_rot, w_dn[pos]) * wb[off : off + c])
        off += c
    out_b = torch.cat(outs, dim=0)
    (out_b * go).sum().backward()

    o_e = float((out_a - out_b).abs().max().item())
    gx_e = float((xa.grad - xb.grad).abs().max().item())
    gw_e = float((wa.grad - wb.grad).abs().max().item())
    print(f"[PASS] FrozenMoEChunkFn (ternary + GeGLU + H64, FP32): out={o_e:.3e}, gx={gx_e:.3e}, gw={gw_e:.3e}")
    assert o_e < 1e-6 and gx_e < 1e-5 and gw_e < 1e-5


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu", help="cpu or xpu")
    args = ap.parse_args()
    dev = torch.device(args.device)
    print(f"=== Standalone Random-Data Correctness Tests (device={dev}) ===")
    test_cut_ce_kl(dev)
    test_flash_attn2_global_and_sliding(dev)
    test_frozen_moe_chunk_analytic_backward(dev)
    print("=== ALL TESTS PASSED ===")


if __name__ == "__main__":
    main()
