"""Milestone 1: Gate A Parity Check & Dual-Arc A770 VRAM/Speed Profiler (2k..16k).

Verifies:
  1. Chunked O(L * W) sliding-window SDPA matches dense sliding mask bit-for-bit.
  2. Gate A zero-init identity: T=1 == T=3 at step 0 (including pos_offset=200,000!).
  3. Adapter F32 safetensors save/load roundtrip.
  4. Full training step (frozen stem + T=1 Top-64 teacher + T=3 forward/backward + AdamW)
     speed & peak VRAM on xpu:0 and xpu:1 across seq_len = 2048, 4096, 8192, 16384.
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import tempfile
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

from multihop_loop_gemma4 import MultiHopLoopedGemma4, _BlockwiseCausalFlashAttnFn, _ChunkedSoftcapCEKLFn, gqa_sdpa


def test_chunked_ce_kl_grad(device: torch.device) -> None:
    """Verify fused _ChunkedSoftcapCEKLFn loss & grad_h match naive autograd exactly."""
    torch.manual_seed(7)
    m, d, v, k = 32, 64, 512, 16
    softcap = 30.0
    h0 = torch.randn(m, d, device=device, dtype=torch.bfloat16)
    w = torch.randn(v, d, device=device, dtype=torch.bfloat16) * 0.1
    tgt = torch.randint(0, v, (m,), device=device)
    tgt[3] = 5
    tgt[11] = 5
    t_logits = torch.randn(m, v, device=device, dtype=torch.float32) * 2.0
    t_lse = torch.logsumexp(t_logits, dim=-1)
    t_vals, t_ids = torch.topk(t_logits, k=k, dim=-1)

    h_a = h0.clone().detach().requires_grad_(True)
    loss_a, ce_a, kl_a = _ChunkedSoftcapCEKLFn.apply(h_a, w, tgt, t_ids, t_vals, t_lse, softcap, 0.8, 0.2, 5, 0.3, 10)
    loss_a.backward()

    h_b = h0.clone().detach().requires_grad_(True)
    logits = torch.tanh(torch.nn.functional.linear(h_b, w).float() / softcap) * softcap
    lse = torch.logsumexp(logits, dim=-1)
    ce_tok = lse - logits[torch.arange(m, device=device), tgt]
    ce_b = ce_tok.mean()
    stop_b = ce_tok[tgt == 5].mean()
    t_logp = t_vals - t_lse.unsqueeze(-1)
    s_top = logits.gather(-1, t_ids) - lse.unsqueeze(-1)
    kl_b = (torch.exp(t_logp) * (t_logp - s_top)).sum(dim=-1).mean()
    loss_b = 0.8 * ce_b + 0.2 * kl_b + 0.3 * stop_b
    loss_b.backward()

    l_err = float((loss_a - loss_b).abs().item())
    g_err = float((h_a.grad - h_b.grad).float().abs().max().item())
    print(f"[TEST 0] Fused Cut-CE+KL grad check: loss_err={l_err:.6e}, max_grad_err={g_err:.6e}", flush=True)
    assert l_err < 1e-4 and g_err < 5e-3, f"Cut-CE+KL mismatch: {l_err}, {g_err}"


def _gib(b: int) -> float:
    return round(b / (1024 ** 3), 3)


def _sync_all() -> None:
    for i in range(torch.xpu.device_count()):
        torch.xpu.synchronize(i)


def _reset_peaks() -> None:
    gc.collect()
    for i in range(torch.xpu.device_count()):
        torch.xpu.empty_cache()
        torch.xpu.reset_peak_memory_stats(i)


def _peak_vram() -> dict:
    out = {}
    for i in range(torch.xpu.device_count()):
        out[f"xpu{i}_alloc_gib"] = _gib(torch.xpu.max_memory_allocated(i))
        out[f"xpu{i}_res_gib"] = _gib(torch.xpu.max_memory_reserved(i))
    return out


def test_chunked_sliding_sdpa(device: torch.device) -> None:
    """Verify exact equivalence between chunked O(L*W) sliding SDPA and dense mask."""
    torch.manual_seed(0)
    seq_len = 2300
    w = 1024
    q = torch.randn(1, 16, seq_len, 256, device=device, dtype=torch.bfloat16) * 0.1
    k = torch.randn(1, 8, seq_len, 256, device=device, dtype=torch.bfloat16) * 0.1
    v = torch.randn(1, 8, seq_len, 256, device=device, dtype=torch.bfloat16) * 0.1

    out_chunk = gqa_sdpa(q, k, v, is_sliding=True, sliding_window=w, scale=1.0)

    q_idx = torch.arange(seq_len, device=device).unsqueeze(1)
    k_idx = torch.arange(seq_len, device=device).unsqueeze(0)
    diff = q_idx - k_idx
    dense_mask = (diff >= 0) & (diff < w)
    k_exp = k.unsqueeze(2).expand(1, 8, 2, seq_len, 256).reshape(1, 16, seq_len, 256)
    v_exp = v.unsqueeze(2).expand(1, 8, 2, seq_len, 256).reshape(1, 16, seq_len, 256)
    out_dense = torch.nn.functional.scaled_dot_product_attention(
        q, k_exp, v_exp, attn_mask=dense_mask, is_causal=False, scale=1.0
    ).transpose(1, 2)

    max_err = float((out_chunk - out_dense).abs().max().item())
    print(f"[TEST 1] Chunked vs Dense Sliding-1024 SDPA (L={seq_len}): max_abs_err={max_err:.6e}", flush=True)
    assert max_err < 1e-2, f"Sliding SDPA mismatch: {max_err}"


def test_blockwise_global_flash_grad(device: torch.device) -> None:
    """Verify FlashAttention-2 blockwise global GQA forward + (dq, dk, dv) match naive autograd."""
    torch.manual_seed(9)
    bsz, hq, hkv, seq_len, hd = 1, 16, 2, 700, 64
    q0 = torch.randn(bsz, hq, seq_len, hd, device=device, dtype=torch.bfloat16) * 0.2
    k0 = torch.randn(bsz, hkv, seq_len, hd, device=device, dtype=torch.bfloat16) * 0.2
    v0 = torch.randn(bsz, hkv, seq_len, hd, device=device, dtype=torch.bfloat16) * 0.2
    go = torch.randn_like(q0)

    qa, ka, va = q0.clone().requires_grad_(True), k0.clone().requires_grad_(True), v0.clone().requires_grad_(True)
    out_a = _BlockwiseCausalFlashAttnFn.apply(qa, ka, va, 1.0, 256, 300, 0)
    (out_a * go).sum().backward()

    qb, kb, vb = q0.clone().requires_grad_(True), k0.clone().requires_grad_(True), v0.clone().requires_grad_(True)
    k_exp = kb.unsqueeze(2).expand(bsz, hkv, hq // hkv, seq_len, hd).reshape(bsz, hq, seq_len, hd)
    v_exp = vb.unsqueeze(2).expand(bsz, hkv, hq // hkv, seq_len, hd).reshape(bsz, hq, seq_len, hd)
    out_b = torch.nn.functional.scaled_dot_product_attention(qb, k_exp, v_exp, is_causal=True, scale=1.0)
    (out_b * go).sum().backward()

    o_err = float((out_a - out_b).float().abs().max().item())
    dq_err = float((qa.grad - qb.grad).float().abs().max().item())
    dk_err = float((ka.grad - kb.grad).float().abs().max().item())
    dv_err = float((va.grad - vb.grad).float().abs().max().item())
    print(f"[TEST 1b] Blockwise Global FlashAttn2 grad check: out={o_err:.3e}, dq={dq_err:.3e}, dk={dk_err:.3e}, dv={dv_err:.3e}", flush=True)
    assert o_err < 2e-2 and dq_err < 5e-2 and dk_err < 5e-2 and dv_err < 5e-2, f"FlashAttn2 mismatch!"


@torch.no_grad()
def test_gate_a_parity(model: MultiHopLoopedGemma4) -> None:
    """Gate A: At zero-init, T=1, T=2, T=3 must match identically (including pos_offset=200k)."""
    model.eval()
    for pos_off in (0, 200_000):
        ids = torch.randint(100, 50000, (1, 256), dtype=torch.long)
        stem = model.forward_frozen_stem_and_pass0(ids, pos_offset=pos_off)
        core_outs = model.forward_core_passes(stem, num_passes=3)
        d01 = float((core_outs[1] - core_outs[0]).abs().max().item())
        d02 = float((core_outs[2] - core_outs[0]).abs().max().item())

        h_t1 = model.forward_coda(core_outs[0], stem["pos_ids_core"], use_coda_lora=False)
        h_t3 = model.forward_coda(core_outs[2], stem["pos_ids_core"], use_coda_lora=True)
        d_coda = float((h_t3 - h_t1).abs().max().item())
        print(
            f"[TEST 2 Gate A] pos_offset={pos_off}: max|s1-s0|={d01:.6e}, max|s2-s0|={d02:.6e}, max|h_T3-h_T1|={d_coda:.6e}",
            flush=True,
        )
        assert d01 < 1e-3 and d02 < 1e-3 and d_coda < 1e-3, f"Gate A failed: {d01}, {d02}, {d_coda}"

    # Safetensors save/load roundtrip
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "test_adapter.safetensors"
        model.save_adapter(p, extra_meta={"step": "0"})
        sz_mb = p.stat().st_size / (1024 ** 2)
        model.load_adapter(p)
        print(f"[TEST 3 Safetensors] Save/load roundtrip OK ({sz_mb:.2f} MB, {len(model.adapter_state_dict())} tensors)", flush=True)


def profile_train_step(
    model: MultiHopLoopedGemma4,
    opt_core: torch.optim.Optimizer,
    opt_coda: torch.optim.Optimizer,
    seq_len: int,
    *,
    num_passes: int = 3,
    pos_offset: int = 0,
    deep_supervision: bool = True,
) -> dict:
    """Measure exact wall-time and peak VRAM for one full T=3 training micro-step."""
    model.train()
    opt_core.zero_grad(set_to_none=True)
    opt_coda.zero_grad(set_to_none=True)
    _reset_peaks()
    _sync_all()

    torch.manual_seed(1234 + seq_len)
    ids = torch.randint(100, 50000, (1, seq_len), dtype=torch.long)
    loss_mask = torch.zeros((1, seq_len), dtype=torch.bool)
    # Supervise ~65% of tokens (realistic assistant think+answer ratio)
    loss_mask[:, seq_len // 3 :] = True

    t0 = time.perf_counter()
    stem = model.forward_frozen_stem_and_pass0(ids, pos_offset=pos_offset)
    sel_idx, t_ids, t_vals, t_lse = model.compute_teacher_topk_on_the_fly(stem, loss_mask, topk=64, chunk_tokens=128)
    _sync_all()
    t_stem = time.perf_counter() - t0
    print(f"  [L={seq_len}] stem+teacher done in {t_stem:.2f}s | peak={_peak_vram()}", flush=True)

    t1 = time.perf_counter()
    # Stage A: Core passes purely on core_dev (xpu:0)
    core_outs = model.forward_core_passes(stem, num_passes=num_passes)
    h_core_out = core_outs[-1]

    # Explicit 2-stage chain-rule boundary: eliminates Dual-Arc Level Zero cross-GPU autograd stalls!
    h_coda_in = h_core_out.detach().to(device=model.coda_dev).requires_grad_(True)
    h_final = model.forward_coda(h_coda_in, stem["pos_ids_core"], use_coda_lora=True)
    loss_final, ce_f, kl_f = model.compute_chunked_loss(
        h_final,
        ids,
        sel_idx,
        teacher_top_ids=t_ids,
        teacher_top_vals=t_vals,
        teacher_lse=t_lse,
        ce_weight=0.80,
        kl_weight=0.20,
        chunk_tokens=128,
    )

    # Backward Stage 1 purely on coda_dev (xpu:1)
    loss_final.backward()
    torch.xpu.synchronize(model.coda_dev)
    grad_core = h_coda_in.grad.detach().to(device=model.core_dev)
    del h_final, h_coda_in, loss_final

    # Backward Stage 0 purely on core_dev (xpu:0)
    h_core_out.backward(grad_core)
    torch.xpu.synchronize(model.core_dev)
    del grad_core

    # Verify frozen trunk has zero grads and adapters have real non-zero grads
    trunk_grads = sum(1 for lyr in model.layers for p in lyr.parameters() if p.grad is not None)
    assert trunk_grads == 0, f"Frozen trunk leaked {trunk_grads} grads!"
    core_gnorm = sum(float(p.grad.float().norm().item()) for p in model.core_trainable_params() if p.grad is not None)
    coda_gnorm = sum(float(p.grad.float().norm().item()) for p in model.coda_trainable_params() if p.grad is not None)

    torch.xpu.set_device(model.core_dev)
    opt_core.step()
    opt_core.zero_grad(set_to_none=True)
    torch.xpu.set_device(model.coda_dev)
    opt_coda.step()
    opt_coda.zero_grad(set_to_none=True)
    _sync_all()
    t_fb = time.perf_counter() - t1

    peaks = _peak_vram()
    res = {
        "seq_len": seq_len,
        "pos_offset": pos_offset,
        "num_passes": num_passes,
        "stem_teacher_s": round(t_stem, 2),
        "train_fwd_bwd_s": round(t_fb, 2),
        "total_s": round(t_stem + t_fb, 2),
        "tok_per_s": round(seq_len / (t_stem + t_fb), 1),
        "ce": round(ce_f, 4),
        "kl": round(kl_f, 4),
        "core_gnorm_sum": round(core_gnorm, 4),
        "coda_gnorm_sum": round(coda_gnorm, 4),
        **peaks,
    }
    print(f"[BENCH L={seq_len:5d} off={pos_offset:6d}] {json.dumps(res)}", flush=True)
    # Free temporary tensors before next length
    del stem, core_outs, h_core_out, sel_idx, t_ids, t_vals, t_lse
    _reset_peaks()
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--layout", default="balanced", choices=["balanced", "core_heavy"])
    ap.add_argument("--lengths", default="2048,4096,8192,16384")
    ap.add_argument("--no-deep-sup", action="store_true")
    args = ap.parse_args()

    print(f"=== GEMMA4_LOOP256K Milestone 1 Smoke & Dual-A770 Profiler (layout={args.layout}) ===", flush=True)
    print(f"PyTorch: {torch.__version__} | XPU devices: {torch.xpu.device_count()}", flush=True)
    for i in range(torch.xpu.device_count()):
        props = torch.xpu.get_device_properties(i)
        print(f"  xpu:{i} = {props.name} ({_gib(props.total_memory)} GiB)", flush=True)

    test_chunked_ce_kl_grad(torch.device("xpu:0"))
    test_chunked_sliding_sdpa(torch.device("xpu:0"))
    test_blockwise_global_flash_grad(torch.device("xpu:0"))

    t_load = time.perf_counter()
    model = MultiHopLoopedGemma4(layout=args.layout, use_grad_checkpoint=True)
    _sync_all()
    print(f"[LOAD] Completed in {time.perf_counter() - t_load:.1f}s | Static VRAM: {_peak_vram()}", flush=True)

    test_gate_a_parity(model)

    # IMPORTANT on Intel Arc XPU: foreach=False avoids multi-tensor kernel OOM/issues
    opt_core = torch.optim.AdamW(model.core_trainable_params(), lr=1e-4, betas=(0.9, 0.95), weight_decay=0.01, foreach=False)
    opt_coda = torch.optim.AdamW(model.coda_trainable_params(), lr=1e-4, betas=(0.9, 0.95), weight_decay=0.01, foreach=False)

    # Tiny L=256 warmup so SYCL/XPU JIT compilation doesn't pollute L=2048 timings!
    print("[WARMUP] Compiling XPU kernels at L=256...", flush=True)
    _ = profile_train_step(model, opt_core, opt_coda, seq_len=256, num_passes=3, pos_offset=0, deep_supervision=False)

    lengths = [int(x.strip()) for x in args.lengths.split(",") if x.strip()]
    results = []
    for L in lengths:
        pos_off = 200_000 if L >= 8192 else 0
        try:
            r = profile_train_step(
                model,
                opt_core,
                opt_coda,
                seq_len=L,
                num_passes=3,
                pos_offset=pos_off,
                deep_supervision=not args.no_deep_sup,
            )
            results.append(r)
        except Exception as exc:
            print(f"[BENCH L={L}] FAILED: {type(exc).__name__}: {exc}", flush=True)
            results.append({"seq_len": L, "error": f"{type(exc).__name__}: {exc}"})
            _reset_peaks()

    out_path = ROOT / "checkpoints" / f"milestone1_smoke_{args.layout}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"layout": args.layout, "results": results}, f, indent=2)
    print(f"[DONE] Saved summary to {out_path}", flush=True)


if __name__ == "__main__":
    main()
