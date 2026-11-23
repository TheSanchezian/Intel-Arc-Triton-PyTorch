"""Verification & benchmark suite for flint_server_paged_kv.py (run on an idle GPU).

Checks:
1. Reference baseline on FlintRTLoraFastB4 (5 fixed prompts x 256 tokens + full batch-4 timing).
2. Teacher-forced check on fp16 / u8 / u4 paged KV: feeds the exact reference token sequence
   to each runtime, reports per-step max logit diff, first step exceeding 1.0, teacher-forced
   argmax agreement, and per-layer K/V dequantization error vs fp16 across prefill / page-0 /
   page-1+ tokens. Also runs autoregressive greedy check and 0-byte VRAM growth check.
3. Peak allocated OpenCL VRAM + decode tok/s at batch 2, 4, and 6 (plus a 512 MiB pool batch-4
   check to isolate WDDM VRAM residency vs kernel speed).
"""
import argparse
import gc
import sys
import time
import numpy as np

sys.path.insert(0, r"E:\bench_data")
sys.path.insert(0, r"E:\flint_train")
sys.path.insert(0, r"E:\flint_ov\server")

import flint_rt as F
import flint_server as FS
from flint_server_lora_fast_b4_budget import FlintRTLoraFastB4, LORA_NPZ
from flint_server_paged_kv import FlintRTPagedKV, PAGE_SIZE

GGUF = r"E:\flint_train\export\Flint-40B-PQ2_0-trained-p2-s14571.gguf"
TOK = r"D:\hf_release\tok_check\tokenizer.json"
CACHE = r"E:\bench_data\flint_cache_p2"

FIXED_PROMPTS = [
    "Write a Python function to compute the nth Fibonacci number using dynamic programming, and explain its time complexity.",
    "List five key differences between TCP and UDP in computer networking, with a concrete use case for each.",
    "Explain how a B-tree index works in a relational database and why it is preferred over a hash index for range queries.",
    "Given a list of integers, write a concise algorithm to find the longest strictly increasing subsequence in O(n log n) time.",
    "Summarize the main causes and consequences of the 1929 stock market crash in three structured paragraphs.",
]


def calc_vram_mib(rt):
    """Sum unique OpenCL buffer sizes in rt.keep."""
    seen = set()
    total = 0
    for b in rt.keep:
        bid = id(b)
        if bid not in seen and hasattr(b, "size"):
            seen.add(bid)
            total += b.size
    return total / (1024 ** 2)


def run_prompts_b4(rt, eng, ids_list, n_gen):
    """Run all prompts on FlintRTLoraFastB4 (4 in batch + remaining), returning
    (toks_list, logits_f16_list, full_b4_per_stream_tps, full_b4_agg_tps, full_b4_ms_per_step)."""
    all_toks = []
    all_logits = []
    b4_steps = 0
    b4_s = 0.0
    for start in range(0, len(ids_list), 4):
        chunk = ids_list[start:start + 4]
        k = len(chunk)
        b_lg = []
        for b in range(k):
            lg = eng.prefill(chunk[b])
            rt.copy_kv_to_slot(b, len(chunk[b]))
            b_lg.append(lg)
        toks = [[] for _ in range(k)]
        lgs = [[] for _ in range(k)]
        poss = [len(chunk[b]) for b in range(k)]
        t0 = time.perf_counter()
        for step_idx in range(n_gen):
            cur_toks = [0, 0, 0, 0]
            cur_poss = [0, 0, 0, 0]
            for b in range(k):
                lgs[b].append(b_lg[b].astype(np.float16))
                t = int(np.argmax(b_lg[b]))
                toks[b].append(t)
                cur_toks[b] = t
                cur_poss[b] = poss[b]
            if step_idx + 1 < n_gen:
                lg_all = rt.step_batch(cur_toks, cur_poss)
                for b in range(k):
                    b_lg[b] = lg_all[b]
                    poss[b] += 1
        rt.q.finish()
        dt = time.perf_counter() - t0
        if k == 4:
            b4_steps += (n_gen - 1)
            b4_s += dt
        all_toks.extend(toks)
        all_logits.extend(lgs)
    denom = max(b4_s, 1e-6)
    per_stream = b4_steps / denom if b4_steps else 0.0
    ms_step = 1000.0 * b4_s / max(b4_steps, 1)
    return all_toks, all_logits, per_stream, per_stream * 4.0, ms_step


def run_prompts_paged(rt, eng, ids_list, n_gen):
    """Autoregressive greedy rollout on FlintRTPagedKV.
    Returns (toks_list, logits_f16_list, per_stream_tps, agg_tps, ms_per_step)."""
    B = rt.batch_size
    all_toks = []
    all_logits = []
    total_step_toks = 0
    total_steps = 0
    total_step_s = 0.0
    free_pages = list(range(rt.n_pages))

    for start in range(0, len(ids_list), B):
        chunk = ids_list[start:start + B]
        k = len(chunk)
        b_lg = []
        req_pages = []
        for b in range(k):
            need = (len(chunk[b]) + PAGE_SIZE - 1) // PAGE_SIZE
            pages = [free_pages.pop(0) for _ in range(need)]
            req_pages.append(pages)
            lg = eng.prefill(chunk[b])
            rt.copy_kv_to_slot(b, len(chunk[b]), pages)
            b_lg.append(lg)

        toks = [[] for _ in range(k)]
        lgs = [[] for _ in range(k)]
        poss = [len(chunk[b]) for b in range(k)]

        t0 = time.perf_counter()
        for step_idx in range(n_gen):
            cur_toks = [0] * B
            cur_poss = [-1] * B
            for b in range(k):
                lgs[b].append(b_lg[b].astype(np.float16))
                t = int(np.argmax(b_lg[b]))
                toks[b].append(t)
                if step_idx + 1 < n_gen:
                    lp = poss[b] // PAGE_SIZE
                    if lp >= len(req_pages[b]):
                        p = free_pages.pop(0)
                        req_pages[b].append(p)
                        rt.set_page_table_entry(b, lp, p)
                    cur_toks[b] = t
                    cur_poss[b] = poss[b]
            if step_idx + 1 < n_gen:
                lg_all = rt.step_batch(cur_toks, cur_poss)
                for b in range(k):
                    b_lg[b] = lg_all[b]
                    poss[b] += 1
                total_step_toks += k
                total_steps += 1
        rt.q.finish()
        total_step_s += time.perf_counter() - t0
        for pages in req_pages:
            free_pages.extend(pages)
        all_toks.extend(toks)
        all_logits.extend(lgs)
    denom = max(total_step_s, 1e-6)
    ms_step = 1000.0 * total_step_s / max(total_steps, 1)
    return all_toks, all_logits, total_steps / denom, total_step_toks / denom, ms_step


def run_teacher_forced_paged(rt, eng, ids_list, ref_toks, n_gen, capture_kv_prompt=0):
    """Feed the exact reference token sequence `ref_toks` to FlintRTPagedKV.
    Returns (tf_pred_toks, tf_logits_f16, kv_snapshot) where kv_snapshot is
    (k_f32, v_f32, prompt_len, n_stored) for `capture_kv_prompt`."""
    B = rt.batch_size
    all_pred_toks = []
    all_logits = []
    kv_snapshot = None
    free_pages = list(range(rt.n_pages))

    for start in range(0, len(ids_list), B):
        chunk = ids_list[start:start + B]
        ref_chunk = ref_toks[start:start + B]
        k = len(chunk)
        b_lg = []
        req_pages = []
        for b in range(k):
            need = (len(chunk[b]) + PAGE_SIZE - 1) // PAGE_SIZE
            pages = [free_pages.pop(0) for _ in range(need)]
            req_pages.append(pages)
            lg = eng.prefill(chunk[b])
            rt.copy_kv_to_slot(b, len(chunk[b]), pages)
            b_lg.append(lg)

        pred_toks = [[] for _ in range(k)]
        lgs = [[] for _ in range(k)]
        poss = [len(chunk[b]) for b in range(k)]

        for step_idx in range(n_gen):
            cur_toks = [0] * B
            cur_poss = [-1] * B
            for b in range(k):
                lgs[b].append(b_lg[b].astype(np.float16))
                pred_toks[b].append(int(np.argmax(b_lg[b])))
                if step_idx + 1 < n_gen:
                    lp = poss[b] // PAGE_SIZE
                    if lp >= len(req_pages[b]):
                        p = free_pages.pop(0)
                        req_pages[b].append(p)
                        rt.set_page_table_entry(b, lp, p)
                    # Teacher forcing: always feed the reference token!
                    cur_toks[b] = ref_chunk[b][step_idx]
                    cur_poss[b] = poss[b]
            if step_idx + 1 < n_gen:
                lg_all = rt.step_batch(cur_toks, cur_poss)
                for b in range(k):
                    b_lg[b] = lg_all[b]
                    poss[b] += 1
        rt.q.finish()

        if capture_kv_prompt is not None and start <= capture_kv_prompt < start + k:
            b_cap = capture_kv_prompt - start
            n_stored = poss[b_cap]  # positions 0..n_stored-1 are now stored in the paged pool
            k_arr, v_arr = rt.read_paged_kv_dequant(req_pages[b_cap], n_stored, slot=b_cap)
            kv_snapshot = (k_arr, v_arr, len(chunk[b_cap]), n_stored)

        for pages in req_pages:
            free_pages.extend(pages)
        all_pred_toks.extend(pred_toks)
        all_logits.extend(lgs)

    return all_pred_toks, all_logits, kv_snapshot


def report_teacher_forced(name, ids_list, ref_toks, ref_lgs, tf_toks, tf_lgs):
    """Report per-step teacher-forced max logit diff, first step > 1.0, and argmax match rate."""
    total_steps = sum(len(x) for x in ref_toks)
    total_match = 0
    all_step_diffs = []
    worst_records = []
    global_first_gt1 = None

    print(f"  [{name} TEACHER-FORCED] per-prompt summary:")
    for i, (ids, rtok, ttok, rlg, tlg) in enumerate(zip(ids_list, ref_toks, tf_toks, ref_lgs, tf_lgs)):
        plen = len(ids)
        step_diffs = [
            float(np.max(np.abs(rl.astype(np.float32) - tl.astype(np.float32))))
            for rl, tl in zip(rlg, tlg)
        ]
        m = sum(1 for a, b in zip(rtok, ttok) if a == b)
        total_match += m
        all_step_diffs.extend(step_diffs)
        for s_idx, d in enumerate(step_diffs):
            worst_records.append((d, i, s_idx, plen + s_idx))
        first_gt1 = next((s_idx for s_idx, d in enumerate(step_diffs) if d > 1.0), None)
        if first_gt1 is not None and (global_first_gt1 is None or first_gt1 < global_first_gt1[1]):
            global_first_gt1 = (i, first_gt1, plen + first_gt1, step_diffs[first_gt1])
        first_flip = next((s_idx for s_idx, (a, b) in enumerate(zip(rtok, ttok)) if a != b), None)
        gt1_str = f"first>1.0 @{first_gt1} (pos={plen + first_gt1}, diff={step_diffs[first_gt1]:.4f})" if first_gt1 is not None else "never>1.0"
        flip_str = f"first_flip @{first_flip}" if first_flip is not None else "0 flips"
        print(f"    prompt {i} (len={plen}): argmax={m}/{len(rtok)} ({100.0 * m / len(rtok):.2f}%) | "
              f"max_diff={max(step_diffs):.4f}, mean={np.mean(step_diffs):.4f} | {gt1_str} | {flip_str}")

        if i == 0:
            # Show milestone steps including around the 128-token page boundary
            pb_step = max(0, PAGE_SIZE - plen)
            milestones = sorted(set(
                [0, 1, 2, 5, 10, 25, 50, 100, pb_step - 1, pb_step, pb_step + 1, pb_step + 2, 150, 200, len(step_diffs) - 1]
                + ([first_gt1] if first_gt1 is not None else [])
            ))
            milestones = [s for s in milestones if 0 <= s < len(step_diffs)]
            trace = ", ".join(f"@{s}(p{plen + s})={step_diffs[s]:.3f}" for s in milestones)
            print(f"    prompt 0 per-step max_logit_diff: {trace}")

    overall_max = max(all_step_diffs) if all_step_diffs else 0.0
    overall_mean = float(np.mean(all_step_diffs)) if all_step_diffs else 0.0
    overall_p95 = float(np.percentile(all_step_diffs, 95)) if all_step_diffs else 0.0
    pct = 100.0 * total_match / max(total_steps, 1)
    worst_records.sort(reverse=True)
    top5 = ", ".join(f"p{pi}@{si}(pos={pos}):{d:.4f}" for d, pi, si, pos in worst_records[:5])
    gt1_summary = (f"prompt {global_first_gt1[0]} step @{global_first_gt1[1]} (pos={global_first_gt1[2]}, diff={global_first_gt1[3]:.4f})"
                   if global_first_gt1 is not None else "NONE")
    print(f"  [{name} TEACHER-FORCED] OVERALL: argmax={total_match}/{total_steps} ({pct:.2f}%) | "
          f"max={overall_max:.4f}, mean={overall_mean:.4f}, p95={overall_p95:.4f} | first>1.0: {gt1_summary}")
    print(f"  [{name} TEACHER-FORCED] top-5 worst steps: {top5}")
    return total_match, total_steps, overall_max, overall_mean, overall_p95, global_first_gt1


def report_kv_dequant_error(name, global_layer_ids, ref_kv, test_kv):
    """Compare dequantized K/V against fp16-paged K/V per global layer, split by prefill / page0 / page1+."""
    k_ref, v_ref, plen, n_stored = ref_kv
    k_tst, v_tst, plen_t, n_stored_t = test_kv
    assert plen == plen_t and n_stored == n_stored_t
    ek = np.abs(k_ref - k_tst)
    ev = np.abs(v_ref - v_tst)

    def stats(arr):
        if arr.size == 0:
            return 0.0, 0.0
        return float(np.max(arr)), float(np.sqrt(np.mean(arr * arr)))

    print(f"  [{name} KV DEQUANT vs FP16] prompt 0 (n_stored={n_stored}: prefill 0..{plen - 1}, "
          f"decode_p0 {plen}..{min(PAGE_SIZE, n_stored) - 1}, decode_p1+ {PAGE_SIZE}..{n_stored - 1}):")
    print("    layer |   K_max  K_rmse |   V_max  V_rmse | K_pre_max K_dp0_max K_dp1_max | V_pre_max V_dp0_max V_dp1_max")
    for gl, L in enumerate(global_layer_ids):
        k_max, k_rmse = stats(ek[gl])
        v_max, v_rmse = stats(ev[gl])
        kp_max, _ = stats(ek[gl, :, :plen, :])
        kd0_max, _ = stats(ek[gl, :, plen:min(PAGE_SIZE, n_stored), :])
        kd1_max, _ = stats(ek[gl, :, PAGE_SIZE:n_stored, :])
        vp_max, _ = stats(ev[gl, :, :plen, :])
        vd0_max, _ = stats(ev[gl, :, plen:min(PAGE_SIZE, n_stored), :])
        vd1_max, _ = stats(ev[gl, :, PAGE_SIZE:n_stored, :])
        print(f"      L{L:2d} | {k_max:7.4f} {k_rmse:7.4f} | {v_max:7.4f} {v_rmse:7.4f} | "
              f"{kp_max:9.4f} {kd0_max:9.4f} {kd1_max:9.4f} | {vp_max:9.4f} {vd0_max:9.4f} {vd1_max:9.4f}")
    tk_max, tk_rmse = stats(ek)
    tv_max, tv_rmse = stats(ev)
    print(f"    TOTAL | K_max={tk_max:.4f} K_rmse={tk_rmse:.4f} | V_max={tv_max:.4f} V_rmse={tv_rmse:.4f}")


def compare_against_ref(name, ref_toks, ref_lgs, test_toks, test_lgs):
    total = sum(len(x) for x in ref_toks)
    matches = 0
    max_diff = 0.0
    for i, (rtok, ttok, rlg, tlg) in enumerate(zip(ref_toks, test_toks, ref_lgs, test_lgs)):
        m = sum(1 for a, b in zip(rtok, ttok) if a == b)
        matches += m
        for rl, tl in zip(rlg, tlg):
            d = float(np.max(np.abs(rl.astype(np.float32) - tl.astype(np.float32))))
            if d > max_diff:
                max_diff = d
        first_diff = next((k for k, (a, b) in enumerate(zip(rtok, ttok)) if a != b), None)
        print(f"  [{name} GREEDY] prompt {i}: {m}/{len(rtok)} match" +
              (f" (first diff @{first_diff}: ref={rtok[first_diff]} vs {name}={ttok[first_diff]})" if first_diff is not None else ""))
    pct = 100.0 * matches / total
    print(f"  [{name} GREEDY] OVERALL: {matches}/{total} ({pct:.2f}%) | auto_max_logit_diff={max_diff:.5f}")
    return matches, total, max_diff


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", default=GGUF)
    ap.add_argument("--tokenizer", default=TOK)
    ap.add_argument("--cache", default=CACHE)
    ap.add_argument("--lora", default=LORA_NPZ)
    ap.add_argument("--dev", type=int, default=0)
    ap.add_argument("--ctx", type=int, default=2048)
    ap.add_argument("--kv-pool-mb", type=int, default=2048)
    ap.add_argument("--n-gen", type=int, default=256)
    args = ap.parse_args()

    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(args.tokenizer)
    F.CFG.update(tokenizer=args.tokenizer, cache=args.cache)

    prompts = [FS.chat_prompt([{"role": "user", "content": p}]) + "<think></think>" for p in FIXED_PROMPTS]
    ids_list = [tok.encode(p, add_special_tokens=False).ids for p in prompts]
    print(f"5 fixed prompts encoded: lengths = {[len(x) for x in ids_list]}, n_gen = {args.n_gen}")

    # 1. Reference: current FlintRTLoraFastB4
    print("\n=== 1. Reference (FlintRTLoraFastB4) ===")
    rt_ref = FlintRTLoraFastB4(args.lora, scaling=2.0, dev=args.dev, max_ctx=args.ctx, batch_ctx=args.ctx,
                               gguf=args.gguf, log=print)
    eng_ref = FS.FlintEngine(rt_ref, every=1024)
    ref_vram = calc_vram_mib(rt_ref)
    ref_toks, ref_lgs, ref_ps_tps, ref_agg_tps, ref_ms = run_prompts_b4(rt_ref, eng_ref, ids_list, args.n_gen)
    print(f"  [ref B4] VRAM={ref_vram:.1f} MiB | full-batch4: {ref_ms:.1f} ms/step, "
          f"{ref_ps_tps:.1f}/stream ({ref_agg_tps:.1f} agg)")
    del eng_ref, rt_ref
    gc.collect()

    failures = []
    fp16_kv_snapshot = None
    global_layer_ids = [L for L in range(F.NL) if not F.SLIDING[L]]

    # 2. Paged KV: fp16 + u8 variants (kivi, kivi_r128, pertok_r128) + u4 variants (kivi, kivi_r128)
    tf_max_limit = {"fp16": 1e-3, "u8": 1.0, "u4": 3.0}
    tf_match_min = {"fp16": 100.0, "u8": 98.0, "u4": 90.0}

    test_configs = [
        ("fp16", "fp16"),
        ("u8", "kivi"),
        ("u8", "kivi_r128"),
        ("u8", "pertok_r128"),
        ("u4", "kivi"),
        ("u4", "kivi_r128"),
    ]
    variant_results = []

    for dtype, qmode in test_configs:
        tag = "fp16" if dtype == "fp16" else f"{dtype}/{qmode}"
        print(f"\n=== 2. Paged KV ({tag}) vs Reference ===")
        rt = FlintRTPagedKV(args.lora, scaling=2.0, dev=args.dev, max_ctx=args.ctx, batch_ctx=args.ctx,
                            batch_size=4, kv_pool_mb=args.kv_pool_mb, kv_dtype=dtype, kv_quant_mode=qmode,
                            gguf=args.gguf, log=print)
        eng = FS.FlintEngine(rt, every=1024)
        vram_before = calc_vram_mib(rt)
        n_pages = rt.n_pages

        # 2a. Teacher-forced rollout + KV snapshot on prompt 0
        tf_toks, tf_lgs, kv_snap = run_teacher_forced_paged(
            rt, eng, ids_list, ref_toks, args.n_gen, capture_kv_prompt=0
        )
        tf_m, tf_tot, tf_max_diff, tf_mean_diff, tf_p95_diff, first_gt1 = report_teacher_forced(
            tag, ids_list, ref_toks, ref_lgs, tf_toks, tf_lgs
        )
        tf_pct = 100.0 * tf_m / max(tf_tot, 1)

        if dtype == "fp16":
            fp16_kv_snapshot = kv_snap
        elif fp16_kv_snapshot is not None and kv_snap is not None:
            report_kv_dequant_error(tag, global_layer_ids, fp16_kv_snapshot, kv_snap)

        # 2b. Autoregressive greedy rollout
        toks, lgs, per_stream_tps, agg_tps, ms_step = run_prompts_paged(rt, eng, ids_list, args.n_gen)
        vram_after = calc_vram_mib(rt)
        matches, total, max_diff = compare_against_ref(tag, ref_toks, ref_lgs, toks, lgs)
        greedy_pct = 100.0 * matches / max(total, 1)
        print(f"  [{tag}] VRAM before={vram_before:.1f} MiB, after={vram_after:.1f} MiB | "
              f"5-prompt run: {ms_step:.1f} ms/step, {per_stream_tps:.1f}/stream ({agg_tps:.1f} agg)")

        variant_results.append({
            "dtype": dtype,
            "qmode": qmode,
            "tag": tag,
            "tf_m": tf_m,
            "tf_tot": tf_tot,
            "tf_pct": tf_pct,
            "tf_max": tf_max_diff,
            "tf_p95": tf_p95_diff,
            "tf_mean": tf_mean_diff,
            "first_gt1": first_gt1,
            "greedy_pct": greedy_pct,
            "ms_step": ms_step,
            "n_pages": n_pages,
            "vram": vram_after,
        })

        if dtype == "fp16":
            if matches != total:
                failures.append(f"fp16 paged KV greedy did not match token-for-token ({matches}/{total}, auto_max_diff={max_diff:.5f})")
            if tf_max_diff > tf_max_limit["fp16"]:
                failures.append(f"fp16 teacher-forced max_logit_diff={tf_max_diff:.5f} > {tf_max_limit['fp16']}")

        if vram_before != vram_after:
            failures.append(f"{tag} VRAM grew during generation: {vram_before:.1f} -> {vram_after:.1f} MiB")
        del eng, rt
        gc.collect()

    # Variant comparison summary & best-variant selection (by teacher-forced max, then p95)
    print("\n=== 2c. Quantization Variant Summary (Teacher-Forced) ===")
    print(f"  {'variant':<16s} | {'tf_argmax':>9s} | {'tf_max':>8s} | {'tf_p95':>8s} | {'tf_mean':>8s} | {'first>1.0':<18s} | {'greedy':>7s} | {'pages':>5s} | {'VRAM MiB':>8s}")
    for r in variant_results:
        gt1 = f"p{r['first_gt1'][0]}@{r['first_gt1'][1]}(p{r['first_gt1'][2]})" if r["first_gt1"] is not None else "NONE"
        print(f"  {r['tag']:<16s} | {r['tf_pct']:8.2f}% | {r['tf_max']:8.4f} | {r['tf_p95']:8.4f} | "
              f"{r['tf_mean']:8.4f} | {gt1:<18s} | {r['greedy_pct']:6.2f}% | {r['n_pages']:5d} | {r['vram']:8.1f}")

    best_u8 = None
    for q_dtype in ("u8", "u4"):
        cands = [r for r in variant_results if r["dtype"] == q_dtype]
        if not cands:
            continue
        best = min(cands, key=lambda r: (r["tf_max"], r["tf_p95"], -r["tf_pct"]))
        if q_dtype == "u8":
            best_u8 = best
        print(f"  BEST {q_dtype} variant (by tf max/p95): {best['tag']} "
              f"(max={best['tf_max']:.4f}, p95={best['tf_p95']:.4f}, mean={best['tf_mean']:.4f}, "
              f"argmax={best['tf_pct']:.2f}%, greedy={best['greedy_pct']:.2f}%)")
        if best["tf_max"] > tf_max_limit[q_dtype]:
            failures.append(f"best {q_dtype} ({best['tag']}) teacher-forced max_logit_diff={best['tf_max']:.4f} > {tf_max_limit[q_dtype]}")
        if best["tf_pct"] < tf_match_min[q_dtype]:
            failures.append(f"best {q_dtype} ({best['tag']}) teacher-forced argmax match {best['tf_pct']:.2f}% < {tf_match_min[q_dtype]:.1f}%")

    # 3. Batch 2 / 4 / 6 throughput & peak VRAM (+ best u8 variant at batch 4 & 512 MiB pool check)
    print("\n=== 3. Batch 2 / 4 / 6 Throughput & Peak VRAM (fp16 + best u8) ===")
    bench_configs = [
        (2, args.kv_pool_mb, "fp16", "fp16"),
        (4, args.kv_pool_mb, "fp16", "fp16"),
        (6, args.kv_pool_mb, "fp16", "fp16"),
    ]
    if best_u8 is not None:
        bench_configs.append((4, args.kv_pool_mb, "u8", best_u8["qmode"]))
    if args.kv_pool_mb > 512:
        bench_configs.append((4, 512, "fp16", "fp16"))
    for B, pool_mb, b_dtype, b_qmode in bench_configs:
        b_tag = b_dtype if b_dtype == "fp16" else f"{b_dtype}/{b_qmode}"
        rt = FlintRTPagedKV(args.lora, scaling=2.0, dev=args.dev, max_ctx=args.ctx, batch_ctx=args.ctx,
                            batch_size=B, kv_pool_mb=pool_mb, kv_dtype=b_dtype, kv_quant_mode=b_qmode,
                            gguf=args.gguf, log=print)
        eng = FS.FlintEngine(rt, every=1024)
        batch_ids = (ids_list * 2)[:B]
        vram_before = calc_vram_mib(rt)
        _, _, per_stream_tps, agg_tps, ms_step = run_prompts_paged(rt, eng, batch_ids, args.n_gen)
        vram_after = calc_vram_mib(rt)
        print(f"  [batch={B}, pool={pool_mb}MiB, kv={b_tag}] peak_vram={vram_after:.1f} MiB (delta={vram_after - vram_before:.2f} MiB), "
              f"{ms_step:.1f} ms/step, tok/s={per_stream_tps:.1f}/stream ({agg_tps:.1f} agg)")
        if vram_before != vram_after:
            failures.append(f"batch={B} pool={pool_mb} kv={b_tag} VRAM grew during generation: {vram_before:.1f} -> {vram_after:.1f} MiB")
        del eng, rt
        gc.collect()

    if failures:
        print("\nPAGED KV CHECKS FAILED:")
        for msg in failures:
            print(f"  - {msg}")
        sys.exit(1)

    print("\nALL PAGED KV CHECKS PASSED.")


if __name__ == "__main__":
    main()
