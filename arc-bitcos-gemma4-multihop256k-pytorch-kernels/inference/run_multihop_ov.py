"""CLI runner for Frozen-Memory Multi-Hop 256k Looped Gemma-4-26B-A4B on Intel Arc (OpenVINO GPU)."""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gemma4_multihop_ov import OpenVINOMultiHopBackend


def main() -> None:
    ap = argparse.ArgumentParser(description="Run Multi-Hop 256k Looped Gemma-4-26B-A4B on Intel Arc (OpenVINO)")
    ap.add_argument("--release-dir", type=Path, required=True, help="Path to BITCOS-Ternary OpenVINO release dir")
    ap.add_argument("--adapter", type=Path, required=True, help="Path to Multi-Hop F32 .safetensors adapter")
    ap.add_argument("--device", default="GPU.0", help="OpenVINO device (e.g. GPU.0)")
    ap.add_argument("--num-passes", type=int, default=3)
    ap.add_argument("--omega", type=float, default=0.0, help="LoopCD extrapolation weight (0.0 = standard)")
    ap.add_argument("--zero-ablate", action="store_true", help="Gate A parity check (zero all adapter weights)")
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--temp", type=float, default=0.0, help="0.0 = greedy")
    ap.add_argument("--show-thinking", action="store_true")
    ap.add_argument("--prompt", type=str, default="Explain how multi-hop attention works in 3 concise bullet points.")
    args = ap.parse_args()

    release_dir = args.release_dir.resolve()
    ops_dir = release_dir / "ops"
    sys.path.insert(0, str(release_dir))
    sys.path.insert(0, str(ops_dir))

    import openvino as ov
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(release_dir / "tokenizer.json"))
    core = ov.Core()
    backend = OpenVINOMultiHopBackend(ops_dir)
    backend.register(core, gpu=True)

    xml_path = release_dir / "model" / "gemma4_26b_mixed_ternary.xml"
    if not xml_path.exists():
        xml_path = release_dir / "gemma4_26b_mixed_ternary.xml"
    print(f"Loading IR {xml_path.name}...", flush=True)
    model = core.read_model(str(xml_path))
    backend.s9.pin_f32_ops(model, mtp_outputs=True, expose_shared_kv=True)
    backend.apply(model, args.adapter, num_passes=args.num_passes, zero_ablate=args.zero_ablate)

    t0 = time.perf_counter()
    print(f"Compiling on {args.device}...", flush=True)
    compiled = core.compile_model(model, args.device, {"INFERENCE_PRECISION_HINT": "f16", "NUM_STREAMS": "1"})
    req = compiled.create_infer_request()
    print(f"Compiled in {time.perf_counter() - t0:.1f}s!", flush=True)

    prompt_str = f"<bos><|turn>system\n<|think|>\n<turn|>\n<|turn>user\n{args.prompt}<turn|>\n<|turn>model\n"
    ids = tok.encode(prompt_str, add_special_tokens=False).ids
    omega_arr = np.array([args.omega], dtype=np.float32)

    # Prefill in chunks of 256
    t_pre = time.perf_counter()
    pos = 0
    for c0 in range(0, len(ids), 256):
        chunk = ids[c0 : c0 + 256]
        inp = np.array([chunk], dtype=np.int64)
        p_ids = np.arange(pos, pos + len(chunk), dtype=np.int64)
        req.infer({"input_ids": inp, "position_ids": p_ids, "loop_omega": omega_arr})
        pos += len(chunk)
    pre_s = time.perf_counter() - t_pre

    logits = np.asarray(req.get_output_tensor(0).data)[0, -1]
    next_id = int(np.argmax(logits))
    gen_ids = []
    t_dec = time.perf_counter()
    for _ in range(args.max_tokens):
        if next_id in (1, 106):
            break
        gen_ids.append(next_id)
        req.infer({
            "input_ids": np.array([[next_id]], dtype=np.int64),
            "position_ids": np.array([pos], dtype=np.int64),
            "loop_omega": omega_arr,
        })
        pos += 1
        logits = np.asarray(req.get_output_tensor(0).data)[0, -1]
        next_id = int(np.argmax(logits))
    dec_s = time.perf_counter() - t_dec

    text = tok.decode(gen_ids, skip_special_tokens=False)
    if (not args.show_thinking) and "<channel|>" in text:
        text = text.split("<channel|>", 1)[1]
    print(f"\n--- OUTPUT ({len(gen_ids)} tok | prefill {len(ids)/max(pre_s,1e-6):.1f} tok/s | decode {len(gen_ids)/max(dec_s,1e-6):.1f} tok/s) ---")
    print(text)


if __name__ == "__main__":
    main()
