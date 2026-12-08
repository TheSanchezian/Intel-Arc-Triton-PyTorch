# Copyright 2026 TheSanchezian
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
"""Plain-torch references for the MoE tests (no Triton kernels used here).

  grouped_forward   the pure-torch grouped path the hybrid kernel was derived from: same routing plan, LUT dequant, torch.bmm,
                    torch GELU, same bf16 rounding points; per-group index_select of packed weights; analytic backward.
                    This is also the speed baseline in tests/bench_moe_layer.py.
  fp32_reference    per-expert loop in fp32 on the dequantised weights with plain autograd (ground truth for grad_x / gating grad).
  make_experts      random packed experts + routing for a layer of a given size.
"""
import math
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from kernels.moe_hybrid import PackedExperts                      # noqa: E402
from kernels.moe_plan import DEFAULT_GSZ, build_plan, dequant_group, hadamard_matrix  # noqa: E402


def _lin_t(x, w):
    return torch.bmm(x, w.transpose(1, 2))


class _GroupedMoEFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x_rot, top_k_w, mod, plan_t, plan_meta):
        flat_all, tok_all, dest_all, eids = plan_t
        groups, P, T, k, NR = plan_meta
        ctx.mod, ctx.plan_meta = mod, plan_meta
        ctx.save_for_backward(x_rot, top_k_w, flat_all, tok_all, dest_all, eids)
        dt = x_rot.dtype
        H = x_rot.shape[-1]
        with torch.no_grad():
            hn = mod.hadamard_inter
            Hm = hadamard_matrix(hn, device=x_rot.device, dtype=torch.float32)
            x_pad = torch.cat([x_rot, x_rot.new_zeros(1, H)])
            w_pad = torch.cat([top_k_w.reshape(-1), top_k_w.new_zeros(1)])
            out_tok = torch.zeros(NR, H, device=x_rot.device, dtype=dt)
            lora = getattr(mod, "gu_A", None) is not None
            for (r0, n, C, e0) in groups:
                e = eids[e0:e0 + n]
                sl = slice(r0, r0 + n * C)
                Xg = x_pad.index_select(0, tok_all[sl]).view(n, C, H)
                wg = w_pad.index_select(0, flat_all[sl]).view(n, C, 1)
                Wgu = dequant_group(mod.gate_up_qs.index_select(0, e), mod.gate_up_scales.index_select(0, e), mod.mode)
                gu = _lin_t(Xg, Wgu)
                del Wgu
                if lora:
                    gu = gu + _lin_t(_lin_t(Xg, mod.gu_A.index_select(0, e)), mod.gu_B.index_select(0, e))
                gate, up = gu.chunk(2, dim=-1)
                act = mod.act_fn(gate) * up
                act_rot = torch.matmul(act.float().reshape(-1, act.shape[-1] // hn, hn), Hm.t()).reshape_as(act).to(dt)
                Wdn = dequant_group(mod.down_qs.index_select(0, e), mod.down_scales.index_select(0, e), mod.mode)
                dn = _lin_t(act_rot, Wdn)
                del Wdn
                if lora:
                    dn = dn + _lin_t(_lin_t(act_rot, mod.dn_A.index_select(0, e)), mod.dn_B.index_select(0, e))
                out_tok.index_copy_(0, dest_all[sl], (dn * wg).to(dt).reshape(n * C, H))
            o3 = out_tok[:T * k].view(T, k, H)
            final = o3[:, 0].clone()
            for j in range(1, k):
                final.add_(o3[:, j])
        return final

    @staticmethod
    def backward(ctx, grad_final):
        x_rot, top_k_w, flat_all, tok_all, dest_all, eids = ctx.saved_tensors
        mod = ctx.mod
        groups, P, T, k, NR = ctx.plan_meta
        dt = x_rot.dtype
        H = x_rot.shape[-1]
        k0, cg = math.sqrt(2.0 / math.pi), 0.044715
        need_x, need_w = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        with torch.no_grad():
            hn = mod.hadamard_inter
            Hm = hadamard_matrix(hn, device=x_rot.device, dtype=torch.float32)
            x_pad = torch.cat([x_rot, x_rot.new_zeros(1, H)])
            g_pad = torch.cat([grad_final.to(dt), x_rot.new_zeros(1, H)])
            w_pad = torch.cat([top_k_w.reshape(-1), top_k_w.new_zeros(1)])
            gx_tok = torch.zeros(NR, H, device=x_rot.device, dtype=dt) if need_x else None
            gw_all = torch.zeros(P, device=x_rot.device, dtype=top_k_w.dtype)
            lora = getattr(mod, "gu_A", None) is not None
            for (r0, n, C, e0) in groups:
                e = eids[e0:e0 + n]
                sl = slice(r0, r0 + n * C)
                Xg = x_pad.index_select(0, tok_all[sl]).view(n, C, H)
                go = g_pad.index_select(0, tok_all[sl]).view(n, C, H)
                cw = w_pad.index_select(0, flat_all[sl]).view(n, C, 1)
                Wgu = dequant_group(mod.gate_up_qs.index_select(0, e), mod.gate_up_scales.index_select(0, e), mod.mode)
                if lora:
                    Ag, Bg = mod.gu_A.index_select(0, e), mod.gu_B.index_select(0, e)
                gu = _lin_t(Xg, Wgu)
                if lora:
                    gu = gu + _lin_t(_lin_t(Xg, Ag), Bg)
                gate, up = gu.chunk(2, dim=-1)
                gf = gate.float()
                th = torch.tanh(k0 * (gf + cg * gf * gf * gf))
                g_val = (0.5 * gf * (1.0 + th)).to(dt)
                act = g_val * up
                act_rot = torch.matmul(act.float().reshape(-1, act.shape[-1] // hn, hn), Hm.t()).reshape_as(act).to(dt)
                Wdn = dequant_group(mod.down_qs.index_select(0, e), mod.down_scales.index_select(0, e), mod.mode)
                dn = _lin_t(act_rot, Wdn)
                if lora:
                    Ad, Bd = mod.dn_A.index_select(0, e), mod.dn_B.index_select(0, e)
                    dn = dn + _lin_t(_lin_t(act_rot, Ad), Bd)
                gw_all[sl] = (go.float() * dn.float()).sum(-1).to(top_k_w.dtype).reshape(-1)
                if not need_x:
                    continue
                g_dn = go * cw
                g_act_rot = torch.bmm(g_dn, Wdn)
                if lora:
                    g_act_rot = g_act_rot + torch.bmm(torch.bmm(g_dn, Bd), Ad)
                g_act = torch.matmul(g_act_rot.float().reshape(-1, g_act_rot.shape[-1] // hn, hn), Hm).reshape_as(g_act_rot)
                d_gelu = 0.5 * (1.0 + th) + 0.5 * gf * (1.0 - th * th) * k0 * (1.0 + 3.0 * cg * gf * gf)
                g_gu = torch.cat([(g_act * up.float() * d_gelu).to(dt), (g_act * g_val.float()).to(dt)], dim=-1)
                gx = torch.bmm(g_gu, Wgu)
                if lora:
                    gx = gx + torch.bmm(torch.bmm(g_gu, Bg), Ag)
                gx_tok.index_copy_(0, dest_all[sl], gx.reshape(n * C, H))
            grad_x = gx_tok[:T * k].view(T, k, H).sum(1, dtype=torch.float32).to(dt) if need_x else None
            grad_w = None
            if need_w:
                gwf = torch.zeros(T * k + 1, device=x_rot.device, dtype=top_k_w.dtype)
                gwf.index_put_((flat_all,), gw_all)
                grad_w = gwf[:T * k].view(T, k)
        return grad_x, grad_w, None, None, None


def grouped_forward(mod, hidden_states, top_k_index, top_k_weights, gsz=None):
    x_rot = mod._rotate_blocks(hidden_states, mod.hadamard_in)
    plan = build_plan(top_k_index, mod.num_experts, gsz or getattr(mod, "moe_gsz", DEFAULT_GSZ))
    return _GroupedMoEFn.apply(x_rot, top_k_weights, mod, (plan.flat_all, plan.tok_all, plan.dest_all, plan.eids),
                               (plan.groups, plan.P, plan.T, plan.k, plan.n_rows))


def fp32_reference(mod, hidden, idx, w):
    """Per-expert loop in fp32 with plain autograd. hidden fp32 [T,H] (requires_grad), idx [T,k], w fp32 [T,k] (requires_grad)."""
    dev = hidden.device
    H = hidden.shape[-1]
    Hin = hadamard_matrix(mod.hadamard_in, device=dev)
    hn = mod.hadamard_inter
    Hi = hadamard_matrix(hn, device=dev)
    x = (hidden.reshape(-1, H // mod.hadamard_in, mod.hadamard_in) @ Hin.t()).reshape(-1, H)
    out = torch.zeros_like(x)
    lora = getattr(mod, "gu_A", None) is not None
    for e in torch.unique(idx).tolist():
        t, j = (idx == e).nonzero(as_tuple=True)
        xe = x[t]
        Wgu = dequant_group(mod.gate_up_qs[e:e + 1], mod.gate_up_scales[e:e + 1], mod.mode)[0].float()
        Wdn = dequant_group(mod.down_qs[e:e + 1], mod.down_scales[e:e + 1], mod.mode)[0].float()
        gu = xe @ Wgu.t()
        if lora:
            gu = gu + (xe @ mod.gu_A[e].float().t()) @ mod.gu_B[e].float().t()
        gate, up = gu.chunk(2, dim=-1)
        act = torch.nn.functional.gelu(gate, approximate="tanh") * up
        act_rot = (act.reshape(-1, act.shape[-1] // hn, hn) @ Hi.t()).reshape_as(act)
        dn = act_rot @ Wdn.t()
        if lora:
            dn = dn + (act_rot @ mod.dn_A[e].float().t()) @ mod.dn_B[e].float().t()
        out = out.index_add(0, t, dn * w[t, j].unsqueeze(-1))
    return out


def _pack(n_exp, N, K, mode, gen, device):
    div = 4 if mode == "ternary" else 2
    qs = torch.randint(0, 256, (n_exp, N, K // div), generator=gen, dtype=torch.uint8)
    if mode == "ternary":                               # codes 0..2 only (valid ternary), no code 3
        b = torch.randint(0, 3, (n_exp, N, K // div, 4), generator=gen, dtype=torch.uint8)
        qs = (b[..., 0] | (b[..., 1] << 2) | (b[..., 2] << 4) | (b[..., 3] << 6)).contiguous()
    sc = (torch.rand(n_exp, N, K // 64, generator=gen) * 0.02 + 1e-3).to(torch.float16)
    return qs.to(device), sc.to(device)


def make_experts(mode, E, H, I, k, T, rank=4, seed=0, device="xpu", lora=True):
    g = torch.Generator().manual_seed(seed)
    guq, gus = _pack(E, 2 * I, H, mode, g, device)
    dnq, dns = _pack(E, H, I, mode, g, device)
    lo = None
    if lora:
        r = lambda *s: (torch.randn(*s, generator=g) * 0.02).to(torch.bfloat16).to(device)
        lo = dict(gu_A=r(E, rank, H), gu_B=r(E, 2 * I, rank), dn_A=r(E, rank, I), dn_B=r(E, H, rank))
    mod = PackedExperts(mode, guq, gus, dnq, dns, hadamard_in=256, hadamard_inter=64, lora=lo)
    hidden = (torch.randn(T, H, generator=g)).to(torch.bfloat16).to(device)
    logits = torch.randn(T, E, generator=g)
    idx = logits.topk(k, dim=-1).indices.to(device)
    wts = torch.softmax(logits.gather(1, idx.cpu()), dim=-1).to(torch.bfloat16).to(device)
    return mod, hidden, idx, wts
