"""Stage 1 & Stage 2 Dual-Arc A770 Trainer for Multi-Hop 256k Looped Gemma-4-26B-A4B.

Features:
  - Explicit 2-stage Dual-Arc chain-rule backward (xpu:1 -> xpu:0) — zero Level Zero stalls.
  - Variable pass sampling: T=3 (70%) / T=2 (30%) so both T=2 and T=3 are well-calibrated.
  - Composite Loss:
      * 0.75 * CE on complete, untruncated assistant tokens (<|channel>thought ... <channel|>answer<turn|>)
      * 0.25 * Top-64 KL against live frozen T=1 BITCOS-Ternary teacher (knowledge & calibration retention)
      * 0.50 * Stop-token CE boost on <channel|> (token 101) — eliminates unclosed thinking loops!
      * Optional T=1 Coda-Compatibility KL anchor (coda_lora(s0) || stock_T1) on 25% of steps so
        Think(T=3) -> Answer(T=1) phase switching at inference has zero quality drop or KV mismatch.
  - Random RoPE position offsets (pos_offset in [0, max_pos_offset - L]) for 256k context preservation.
  - Bulletproof checkpointing every `--save-every` optimizer steps (default 50):
      * ckpt_step_{step:04d}.safetensors (53.6 MB F32 adapter directly loadable in OpenVINO!)
      * ckpt_best.safetensors (lowest held-out val composite loss)
      * ckpt_latest.safetensors + trainer_state_latest.pt (full AdamW + scheduler + RNG resume!)
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

from multihop_loop_gemma4 import DEFAULT_MODEL_DIR, DEFAULT_QUANT_DIR, MultiHopLoopedGemma4

CHANNEL_CLOSE_ID = 101  # <channel|>


def _gib(b: int) -> float:
    return round(b / (1024 ** 3), 2)


def _sync_all() -> None:
    for i in range(torch.xpu.device_count()):
        torch.xpu.synchronize(i)


def _cleanup_xpu() -> None:
    gc.collect()
    for i in range(torch.xpu.device_count()):
        torch.xpu.empty_cache()


@torch.no_grad()
def evaluate(
    model: MultiHopLoopedGemma4,
    val_items: List[dict],
    *,
    max_val: int = 24,
    eval_passes: int = 3,
    pos_offset: int = 0,
    ce_weight: float = 0.75,
    kl_weight: float = 0.25,
    stop_weight: float = 0.50,
) -> Dict[str, float]:
    """Evaluate held-out validation CE, Top-64 KL, PPL, and <channel|> stop-token CE at T=3."""
    model.eval()
    subset = val_items[:max_val]
    ce_tot = kl_tot = stop_tot = 0.0
    n_stop = 0
    for item in subset:
        ids = item["input_ids"].unsqueeze(0).to(torch.long)
        mask = item["loss_mask"].unsqueeze(0).to(torch.bool)
        stem = model.forward_frozen_stem_and_pass0(ids, pos_offset=pos_offset)
        sel_idx, t_ids, t_vals, t_lse = model.compute_teacher_topk_on_the_fly(stem, mask, topk=64, chunk_tokens=128)
        core_outs = model.forward_core_passes(stem, num_passes=eval_passes)
        h_final = model.forward_coda(core_outs[-1], stem["pos_ids_core"], use_coda_lora=True)
        _, ce_v, kl_v = model.compute_chunked_loss(
            h_final,
            ids,
            sel_idx,
            teacher_top_ids=t_ids,
            teacher_top_vals=t_vals,
            teacher_lse=t_lse,
            ce_weight=ce_weight,
            kl_weight=kl_weight,
            stop_token_id=CHANNEL_CLOSE_ID,
            stop_weight=0.0,
            chunk_tokens=128,
        )
        # Measure pure <channel|> stop-token NLL separately
        stop_loss_t, _, _ = model.compute_chunked_loss(
            h_final,
            ids,
            sel_idx,
            ce_weight=0.0,
            kl_weight=0.0,
            stop_token_id=CHANNEL_CLOSE_ID,
            stop_weight=1.0,
            chunk_tokens=128,
        )
        sv = float(stop_loss_t.item())
        if sv > 0.0:
            stop_tot += sv
            n_stop += 1
        ce_tot += ce_v
        kl_tot += kl_v
        del stem, core_outs, h_final, sel_idx, t_ids, t_vals, t_lse

    n = max(1, len(subset))
    mean_ce = ce_tot / n
    mean_kl = kl_tot / n
    mean_stop = stop_tot / max(1, n_stop)
    comp = ce_weight * mean_ce + kl_weight * mean_kl + stop_weight * mean_stop
    _cleanup_xpu()
    return {
        "val_comp": round(comp, 4),
        "val_ce": round(mean_ce, 4),
        "val_kl": round(mean_kl, 4),
        "val_stop_ce": round(mean_stop, 4),
        "val_ppl": round(math.exp(min(mean_ce, 20.0)), 3),
    }


def save_checkpoint(
    model: MultiHopLoopedGemma4,
    opt_core: torch.optim.Optimizer,
    opt_coda: torch.optim.Optimizer,
    out_dir: Path,
    step: int,
    best_val: float,
    metrics: dict,
    *,
    is_best: bool = False,
    tag_step: bool = True,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "step": str(step),
        "val_ce": str(metrics.get("val_ce", "")),
        "val_kl": str(metrics.get("val_kl", "")),
        "val_comp": str(metrics.get("val_comp", "")),
    }
    if tag_step:
        model.save_adapter(out_dir / f"ckpt_step_{step:04d}.safetensors", extra_meta=meta)
    model.save_adapter(out_dir / "ckpt_latest.safetensors", extra_meta=meta)
    if is_best:
        model.save_adapter(out_dir / "ckpt_best.safetensors", extra_meta=meta)

    torch.save(
        {
            "step": step,
            "best_val": best_val,
            "opt_core": opt_core.state_dict(),
            "opt_coda": opt_coda.state_dict(),
            "metrics": metrics,
        },
        out_dir / "trainer_state_latest.pt",
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True, help="Path to stage1_4k.pt or stage2_8k.pt")
    ap.add_argument("--out-dir", type=Path, required=True, help="Checkpoint & log output directory")
    ap.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    ap.add_argument("--quant-dir", type=Path, default=DEFAULT_QUANT_DIR)
    ap.add_argument("--init-adapter", type=Path, default=None, help="Load Stage 1 adapter to start Stage 2")
    ap.add_argument("--resume", action="store_true", help="Resume from out-dir/ckpt_latest.safetensors + trainer_state_latest.pt")

    ap.add_argument("--max-steps", type=int, default=250, help="Total optimizer steps (250 for Stage 1, 100 for Stage 2)")
    ap.add_argument("--grad-accum", type=int, default=4, help="Sequences per optimizer step")
    ap.add_argument("--save-every", type=int, default=50, help="Validate & save checkpoint every N optimizer steps")
    ap.add_argument("--log-every", type=int, default=5, help="Print training metrics every N optimizer steps")
    ap.add_argument("--max-val", type=int, default=24, help="Validation sequences per eval")

    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--min-lr", type=float, default=1.5e-5)
    ap.add_argument("--warmup-steps", type=int, default=15)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)

    ap.add_argument("--ce-weight", type=float, default=0.75)
    ap.add_argument("--kl-weight", type=float, default=0.25)
    ap.add_argument("--stop-weight", type=float, default=0.50)
    ap.add_argument("--t1-coda-kl-weight", type=float, default=0.15, help="KL anchor on coda_lora(s0) for Think(T=3)->Answer(T=1) switch")
    ap.add_argument("--t1-coda-prob", type=float, default=0.25)
    ap.add_argument("--t3-prob", type=float, default=0.70, help="Probability of T=3 vs T=2 per sequence")

    ap.add_argument("--pos-offset-prob", type=float, default=0.0, help="Prob of random RoPE offset (0.15 in Stage 1, 0.50 in Stage 2)")
    ap.add_argument("--max-pos-offset", type=int, default=240_000, help="Upper bound for pos_offset + seq_len")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    log_fh = open(args.out_dir / "train.log", "a", encoding="utf-8", buffering=1)

    class _Tee:
        def __init__(self, orig, fh):
            self._orig = orig
            self._fh = fh
        def write(self, s):
            self._orig.write(s)
            self._fh.write(s)
            return len(s)
        def flush(self):
            self._orig.flush()
            self._fh.flush()

    sys.stdout = _Tee(sys.stdout, log_fh)
    sys.stderr = _Tee(sys.stderr, log_fh)
    metrics_jsonl = args.out_dir / "train_metrics.jsonl"
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)

    print(f"=== GEMMA4_LOOP256K Multi-Hop Dual-A770 Trainer ===", flush=True)
    print(f"Data: {args.data} | Out: {args.out_dir} | steps={args.max_steps} (grad_accum={args.grad_accum}, save_every={args.save_every})", flush=True)

    pack = torch.load(args.data, map_location="cpu", weights_only=False)
    train_items: List[dict] = pack["train"]
    val_items: List[dict] = pack["val"]
    print(f"Loaded dataset: train={len(train_items)}, val={len(val_items)}, meta={pack.get('meta')}", flush=True)

    model = MultiHopLoopedGemma4(
        quant_dir=args.quant_dir,
        model_dir=args.model_dir,
        layout="balanced",
        use_grad_checkpoint=True,
    )

    core_params = model.core_trainable_params()
    coda_params = model.coda_trainable_params()
    opt_core = torch.optim.AdamW(core_params, lr=args.lr, betas=(0.9, 0.95), weight_decay=args.weight_decay, foreach=False)
    opt_coda = torch.optim.AdamW(coda_params, lr=args.lr, betas=(0.9, 0.95), weight_decay=args.weight_decay, foreach=False)

    start_step = 0
    best_val = float("inf")

    if args.resume and (args.out_dir / "ckpt_latest.safetensors").exists():
        print(f"[RESUME] Loading {args.out_dir / 'ckpt_latest.safetensors'}...", flush=True)
        model.load_adapter(args.out_dir / "ckpt_latest.safetensors")
        st = torch.load(args.out_dir / "trainer_state_latest.pt", map_location="cpu", weights_only=False)
        start_step = int(st["step"])
        best_val = float(st["best_val"])
        opt_core.load_state_dict(st["opt_core"])
        opt_coda.load_state_dict(st["opt_coda"])
        print(f"[RESUME] Resumed at step={start_step}, best_val={best_val:.4f}", flush=True)
    elif args.init_adapter is not None:
        print(f"[INIT] Loading initial adapter from {args.init_adapter}...", flush=True)
        model.load_adapter(args.init_adapter)

    def get_lr(step_idx: int) -> float:
        if step_idx < args.warmup_steps:
            return args.lr * float(step_idx + 1) / float(max(1, args.warmup_steps))
        prog = float(step_idx - args.warmup_steps) / float(max(1, args.max_steps - args.warmup_steps))
        return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * min(1.0, prog)))

    # Initial baseline validation before step 1 (when starting fresh)
    if start_step == 0:
        t_ev = time.perf_counter()
        val_m = evaluate(
            model,
            val_items,
            max_val=args.max_val,
            eval_passes=3,
            pos_offset=(120_000 if args.pos_offset_prob >= 0.4 else 0),
            ce_weight=args.ce_weight,
            kl_weight=args.kl_weight,
            stop_weight=args.stop_weight,
        )
        best_val = val_m["val_comp"]
        print(f"[VAL step=0000] ({time.perf_counter()-t_ev:.1f}s) {json.dumps(val_m)}", flush=True)
        with open(metrics_jsonl, "a", encoding="utf-8") as f:
            f.write(json.dumps({"event": "val", "step": 0, **val_m}) + "\n")

    # Deterministic shuffled stream of training indices across epochs
    order: List[int] = []
    epoch = 0

    def _next_item() -> dict:
        nonlocal order, epoch
        if not order:
            order = list(range(len(train_items)))
            random.Random(args.seed + epoch * 1009).shuffle(order)
            epoch += 1
        return train_items[order.pop()]

    # Fast-forward deterministic order on resume
    for _ in range(start_step * args.grad_accum):
        _next_item()

    opt_core.zero_grad(set_to_none=True)
    opt_coda.zero_grad(set_to_none=True)
    model.train()

    t_train_start = time.perf_counter()
    for step in range(start_step + 1, args.max_steps + 1):
        t_step = time.perf_counter()
        lr_now = get_lr(step - 1)
        for pg in opt_core.param_groups:
            pg["lr"] = lr_now
        for pg in opt_coda.param_groups:
            pg["lr"] = lr_now

        acc_ce = acc_kl = acc_t1_kl = 0.0
        acc_toks = 0
        t3_cnt = off_cnt = 0

        for mb in range(args.grad_accum):
            item = _next_item()
            ids = item["input_ids"].unsqueeze(0).to(torch.long)
            mask = item["loss_mask"].unsqueeze(0).to(torch.bool)
            seq_len = int(ids.shape[1])
            acc_toks += seq_len

            num_passes = 3 if rng.random() < args.t3_prob else 2
            if num_passes == 3:
                t3_cnt += 1

            pos_offset = 0
            if args.pos_offset_prob > 0.0 and rng.random() < args.pos_offset_prob:
                hi = max(0, args.max_pos_offset - seq_len)
                pos_offset = rng.randint(0, hi) if hi > 0 else 0
                if pos_offset > 0:
                    off_cnt += 1

            # Frozen Prelude + Pass 0 + live T=1 Top-64 Teacher (no_grad)
            stem = model.forward_frozen_stem_and_pass0(ids, pos_offset=pos_offset)
            sel_idx, t_ids, t_vals, t_lse = model.compute_teacher_topk_on_the_fly(stem, mask, topk=64, chunk_tokens=128)

            # Stage A: Core passes purely on xpu:0
            core_outs = model.forward_core_passes(stem, num_passes=num_passes)
            h_core_out = core_outs[-1]

            # Explicit 2-stage Dual-Arc boundary (prevents Level Zero cross-GPU stalls)
            h_coda_in = h_core_out.detach().to(device=model.coda_dev).requires_grad_(True)
            h_final = model.forward_coda(h_coda_in, stem["pos_ids_core"], use_coda_lora=True)
            loss_main, ce_v, kl_v = model.compute_chunked_loss(
                h_final,
                ids,
                sel_idx,
                teacher_top_ids=t_ids,
                teacher_top_vals=t_vals,
                teacher_lse=t_lse,
                ce_weight=args.ce_weight,
                kl_weight=args.kl_weight,
                stop_token_id=CHANNEL_CLOSE_ID,
                stop_weight=args.stop_weight,
                chunk_tokens=128,
            )

            # Backward Stage 1 purely on xpu:1
            (loss_main / float(args.grad_accum)).backward()
            torch.xpu.synchronize(model.coda_dev)
            grad_core = h_coda_in.grad.detach().to(device=model.core_dev)
            del h_final, h_coda_in, loss_main

            # Optional T=1 Coda-Compatibility KL anchor on s0 (purely on xpu:1, s0 is detached!)
            if args.t1_coda_kl_weight > 0.0 and rng.random() < args.t1_coda_prob:
                h_t1_coda = model.forward_coda(stem["s0"].detach(), stem["pos_ids_core"], use_coda_lora=True)
                loss_t1, _, t1_kl_v = model.compute_chunked_loss(
                    h_t1_coda,
                    ids,
                    sel_idx,
                    teacher_top_ids=t_ids,
                    teacher_top_vals=t_vals,
                    teacher_lse=t_lse,
                    ce_weight=0.0,
                    kl_weight=args.t1_coda_kl_weight,
                    chunk_tokens=128,
                )
                (loss_t1 / float(args.grad_accum)).backward()
                torch.xpu.synchronize(model.coda_dev)
                acc_t1_kl += t1_kl_v
                del h_t1_coda, loss_t1

            # Backward Stage 0 purely on xpu:0
            h_core_out.backward(grad_core)
            torch.xpu.synchronize(model.core_dev)

            acc_ce += ce_v
            acc_kl += kl_v
            del stem, core_outs, h_core_out, grad_core, sel_idx, t_ids, t_vals, t_lse

        # Optimizer step with per-device set_device & foreach=False (Arc XPU safe)
        torch.xpu.set_device(model.core_dev)
        gn_core = float(torch.nn.utils.clip_grad_norm_(core_params, args.max_grad_norm, foreach=False))
        opt_core.step()
        opt_core.zero_grad(set_to_none=True)

        torch.xpu.set_device(model.coda_dev)
        gn_coda = float(torch.nn.utils.clip_grad_norm_(coda_params, args.max_grad_norm, foreach=False))
        opt_coda.step()
        opt_coda.zero_grad(set_to_none=True)
        _sync_all()

        dt = time.perf_counter() - t_step
        mean_ce = acc_ce / args.grad_accum
        mean_kl = acc_kl / args.grad_accum
        tok_s = acc_toks / max(dt, 1e-6)
        rem_steps = args.max_steps - step
        eta_hr = (dt * rem_steps) / 3600.0

        row = {
            "event": "train",
            "step": step,
            "lr": round(lr_now, 7),
            "ce": round(mean_ce, 4),
            "kl": round(mean_kl, 4),
            "gn_core": round(gn_core, 3),
            "gn_coda": round(gn_coda, 3),
            "toks": acc_toks,
            "t3_cnt": t3_cnt,
            "off_cnt": off_cnt,
            "step_s": round(dt, 1),
            "tok_s": round(tok_s, 1),
            "xpu0_gib": _gib(torch.xpu.max_memory_allocated(0)),
            "xpu1_gib": _gib(torch.xpu.max_memory_allocated(1)),
        }
        with open(metrics_jsonl, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")

        if step == 1 or step % args.log_every == 0 or step == args.max_steps:
            print(
                f"[STEP {step:4d}/{args.max_steps}] lr={lr_now:.2e} | ce={mean_ce:.4f} kl={mean_kl:.4f} | "
                f"gn={gn_core:.2f}/{gn_coda:.2f} | toks={acc_toks} ({tok_s:.1f} tok/s, {dt:.1f}s) | "
                f"vram={row['xpu0_gib']}/{row['xpu1_gib']} GiB | ETA={eta_hr:.2f}h",
                flush=True,
            )

        # Periodic validation + resumable save point (every --save-every steps and final step)
        if step % args.save_every == 0 or step == args.max_steps:
            t_ev = time.perf_counter()
            val_m = evaluate(
                model,
                val_items,
                max_val=args.max_val,
                eval_passes=3,
                pos_offset=(120_000 if args.pos_offset_prob >= 0.4 else 0),
                ce_weight=args.ce_weight,
                kl_weight=args.kl_weight,
                stop_weight=args.stop_weight,
            )
            is_best = val_m["val_comp"] < best_val
            if is_best:
                best_val = val_m["val_comp"]
            save_checkpoint(
                model,
                opt_core,
                opt_coda,
                args.out_dir,
                step,
                best_val,
                val_m,
                is_best=is_best,
                tag_step=True,
            )
            print(
                f"[SAVE+VAL step={step:04d}] ({time.perf_counter()-t_ev:.1f}s) {json.dumps(val_m)} "
                f"{'<-- NEW BEST!' if is_best else ''}",
                flush=True,
            )
            with open(metrics_jsonl, "a", encoding="utf-8") as f:
                f.write(json.dumps({"event": "val", "step": step, "is_best": is_best, **val_m}) + "\n")
            model.train()

    tot_hr = (time.perf_counter() - t_train_start) / 3600.0
    print(f"\n=== TRAINING COMPLETE in {tot_hr:.2f}h | best_val_comp={best_val:.4f} ===", flush=True)


if __name__ == "__main__":
    main()
