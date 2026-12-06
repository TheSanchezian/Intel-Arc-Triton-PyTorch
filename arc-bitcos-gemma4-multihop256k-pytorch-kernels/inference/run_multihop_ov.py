"""CLI runner for Frozen-Memory Multi-Hop 256k Looped Gemma-4-26B-A4B on Intel Arc (OpenVINO GPU + MTP)."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gemma4_multihop_ov import OpenVINOMultiHopBackend


def main() -> None:
    ap = argparse.ArgumentParser(description="Run Multi-Hop 256k Looped Gemma-4-26B-A4B on Intel Arc (OpenVINO + MTP)")
    ap.add_argument("--release-dir", type=Path, required=True, help="Path to BITCOS-Ternary OpenVINO release dir")
    ap.add_argument("--adapter", type=Path, required=True, help="Path to Multi-Hop F32 .safetensors adapter")
    ap.add_argument("--device", default="GPU.0", help="OpenVINO device (e.g. GPU.0)")
    ap.add_argument("--cache", type=Path, default=None, help="Optional OpenVINO GPU cache directory")
    ap.add_argument("--num-passes", type=int, default=3)
    ap.add_argument("--omega", type=float, default=0.0, help="LoopCD extrapolation weight (0.0 = standard)")
    ap.add_argument("--zero-ablate", action="store_true", help="Gate A parity check (zero all adapter weights)")
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=64)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-thinking", action="store_true")
    ap.add_argument("--show-thinking", action="store_true")
    ap.add_argument("--prompt", type=str, default="Explain how multi-hop attention works in 3 concise bullet points.")
    args = ap.parse_args()

    import openvino as ov
    from tokenizers import Tokenizer

    rel_dir = args.release_dir.resolve()
    ops_dir = rel_dir / "ops"
    model_xml = rel_dir / "model" / "gemma4_26b_mixed_ternary.xml"
    mtp_xml = rel_dir / "mtp" / "mtp_assistant.xml"
    tok_json = rel_dir / "tokenizer.json"

    if str(rel_dir) not in sys.path:
        sys.path.insert(0, str(rel_dir))
    import gemma4_server as gs

    cache_dir = args.cache if args.cache else (Path(__file__).resolve().parent.parent / "cache" / f"ov_multihop_t{args.num_passes}_{args.device.replace('.', '_')}")
    cache_dir.mkdir(parents=True, exist_ok=True)
    kdir = cache_dir / "_kernels"
    kdir.mkdir(parents=True, exist_ok=True)

    backend = OpenVINOMultiHopBackend(ops_dir)
    t0 = time.perf_counter()
    core = backend.register(ov.Core(), gpu=True, out_dir=kdir)
    model = core.read_model(str(model_xml))
    model.reshape({"input_ids": [1, ov.Dimension(1, 128)], "position_ids": [1, ov.Dimension(1, 128)]})
    embed_q, embed_s = gs._extract_embed_table(model)
    backend.s9.pin_f32_ops(model, mtp_outputs=True, expose_shared_kv=True)
    backend.apply(model, args.adapter, num_passes=args.num_passes, zero_ablate=args.zero_ablate)

    props = {
        "CACHE_DIR": str(cache_dir),
        "PERFORMANCE_HINT": "LATENCY",
        "DYNAMIC_QUANTIZATION_GROUP_SIZE": "0",
        "INFERENCE_PRECISION_HINT": "f16",
    }
    cm = core.compile_model(model, args.device, props)
    del model
    req = cm.create_infer_request()

    ctx = core.get_default_context(args.device)
    shared_kv = {}
    in_names = {p.any_name for p in cm.inputs}
    for kv_name, shp in (
        ("kv_k_17", [1, 2, 262144, 128]),
        ("kv_v_17", [1, 2, 262144, 512]),
        ("kv_k_28", [1, 8, 1280, 256]),
        ("kv_v_28", [1, 8, 1280, 256]),
        ("kv_k_29", [1, 2, 262144, 128]),
        ("kv_v_29", [1, 2, 262144, 512]),
    ):
        if kv_name in in_names:
            rt = ctx.create_tensor(ov.Type.f16, ov.Shape(shp), {})
            shared_kv[kv_name] = rt
            req.set_tensor(kv_name, rt)

    mtp_kv = {k: v for k, v in shared_kv.items() if k.endswith(("28", "29"))}
    mtp = gs.OfficialMtpDrafterOV(core, str(mtp_xml), args.device, str(cache_dir), embed_q, embed_s, mtp_kv)
    cfg_file = kdir / "gemma4_moe_ops.xml"
    if cfg_file.exists():
        core.set_property("GPU", {"CONFIG_FILE": str(cfg_file)})

    out_t0, out_t1, out_t2 = req.get_output_tensor(0), req.get_output_tensor(1), req.get_output_tensor(2)
    omega_arr = np.array([0.0 if args.no_thinking else args.omega], dtype=np.float32)

    def infer(ids: np.ndarray, pos: np.ndarray):
        req.infer({"input_ids": ids, "position_ids": pos, "loop_omega": omega_arr})
        return out_t0.data[0].copy(), out_t1.data[0].copy(), out_t2.data[0].copy()

    for wm in (4, 6, 1):
        print(f"  [warmup] M={wm}...", flush=True)
        infer(np.zeros((1, wm), np.int64), np.arange(wm, dtype=np.int64)[None, :])
    req.reset_state()
    print("  [warmup] mtp...", flush=True)
    mtp.req.get_tensor("position_ids").data[0, 0] = 1
    mtp.req.get_tensor("kv_len").data[0] = 1
    mtp.req.infer()
    print(f"[multihop-ov] ready on {args.device} in {time.perf_counter()-t0:.1f}s (T={args.num_passes}, omega={omega_arr[0]})", flush=True)

    tok = Tokenizer.from_file(str(tok_json))
    formatted = gs.format_gemma4_prompt([{"role": "user", "content": args.prompt}], enable_thinking=not args.no_thinking)
    if args.no_thinking and not formatted.endswith("<channel|>"):
        formatted += "<|channel>thought\n<channel|>"
    prompt_ids = tok.encode(formatted, add_special_tokens=False).ids

    tp0 = time.perf_counter()
    pos = s = 0
    n = len(prompt_ids)
    last_vals = last_idx = last_hn = None
    while s < n:
        rem = n - s
        ch = prompt_ids[s : s + 128] if rem >= 128 else (prompt_ids[s : s + 4] if rem >= 4 else prompt_ids[s : s + 1])
        vals, idx, hns = infer(np.array([ch], np.int64), np.arange(pos, pos + len(ch), dtype=np.int64)[None, :])
        last_vals, last_idx, last_hn = vals[-1], idx[-1], hns[-1]
        pos += len(ch)
        s += len(ch)
    tp1 = time.perf_counter()

    body = {"temperature": args.temperature, "top_p": args.top_p, "top_k": args.top_k}
    rng = np.random.default_rng(args.seed)
    cur_tok = gs.sample_token((last_vals, last_idx), prompt_ids, body, rng)
    hist = list(prompt_ids)
    gen: list[int] = []

    use_pld = args.temperature <= 0.2
    pld_streak = False
    mtp_drafted = mtp_acc = 0

    while len(gen) < args.max_tokens:
        if cur_tok in gs.EOS_IDS:
            break
        gen.append(cur_tok)
        hist.append(cur_tok)
        if len(gen) >= args.max_tokens:
            break

        if (args.max_tokens - len(gen)) >= 2 and (pos + 6 <= 262144):
            drafts: list[int] = []
            draft_dists = []
            used_pld = False
            if use_pld:
                k_pld = 5 if pld_streak else 3
                cand = gs.pld_find_draft(hist, k_pld, 5, min_ngram=5)
                if len(cand) == k_pld:
                    drafts = cand
                    draft_dists = [(np.array([dt], np.int64), np.array([1.0], np.float32)) for dt in drafts]
                    used_pld = True
            if not used_pld:
                pld_streak = False
                drafts, draft_dists = mtp.propose(cur_tok, last_hn, pos, 3, hist, body, rng)
                mtp_drafted += len(drafts)

            batch = [cur_tok] + drafts
            t_vals, t_idx, t_hns = infer(np.array([batch], np.int64), np.arange(pos, pos + len(batch), dtype=np.int64)[None, :])
            acc_toks, next_tok = gs.verify_mtp_top64(t_vals, t_idx, drafts, draft_dists, hist, body, rng)
            n_acc = len(acc_toks)
            if used_pld:
                pld_streak = n_acc >= 2
            else:
                mtp_acc += n_acc
            last_hn = t_hns[n_acc].copy()
            pos += 1 + n_acc

            hit_eos = False
            for t_a in acc_toks:
                if t_a in gs.EOS_IDS:
                    hit_eos = True
                    break
                gen.append(t_a)
                hist.append(t_a)
                if len(gen) >= args.max_tokens:
                    hit_eos = True
                    break
            if hit_eos:
                break
            cur_tok = next_tok
        else:
            vals, idx, hns = infer(np.array([[cur_tok]], np.int64), np.array([[pos]], np.int64))
            last_hn = hns[0].copy()
            pos += 1
            cur_tok = gs.sample_token((vals[0], idx[0]), hist, body, rng)

    tp2 = time.perf_counter()
    raw_txt = tok.decode(gen, skip_special_tokens=False)
    closed, reasoning, content = gs.split_gemma4_channels(raw_txt)
    if args.show_thinking and closed and reasoning.strip():
        print("\n--- THINKING ---\n" + reasoning.strip() + "\n--- ANSWER ---")
    print(content.strip())
    dec_s = max(tp2 - tp1, 1e-4)
    acc_pct = (100.0 * mtp_acc / mtp_drafted) if mtp_drafted else 0.0
    print(
        f"\n[stats] T={args.num_passes} omega={omega_arr[0]} prompt={len(prompt_ids)} ({(tp1-tp0)*1e3:.0f}ms) "
        f"gen={len(gen)} ({len(gen)/dec_s:.2f} tok/s) mtp_acc={acc_pct:.1f}% think_closed={closed}",
        flush=True,
    )


if __name__ == "__main__":
    main()
