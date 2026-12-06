"""3-Submodel Dynamic T=1 <-> T=3 OpenVINO GPU Backend for Frozen-Memory Multi-Hop 256k Looped Gemma-4.

Enables true zero-rebuild runtime switching between T=1 (stock 30-layer speed) and T=3 (42-layer multi-hop)
on a SINGLE Intel Arc A770 16 GB at full 256k context:
  - Submodel 1 (`prelude_p0`, L0..L17 Pass 0): writes L0..L17 KV (incl. zero-copy USM kv_k_17/kv_v_17)
    and outputs `(anchor=L11.post_ffn, s0=L17.post_ffn)`.
  - Submodel 3 (`loop_core`, L12..L17 Passes 1..T-1, ~1.5 GiB weights + ~50 MB sliding KV):
    takes `(anchor, s0, position_ids, loop_omega)` + strictly READ-ONLY USM `(kv_k_17, kv_v_17)`
    and outputs `h_cd`. Completely SKIPPED during T=1 prefill and T=1 answer writing!
  - Submodel 2 (`coda`, L18..L29 + lm_head): takes `h_in` (`s0` for T=1, `h_cd` for T=3), shares
    zero-copy USM `(kv_k_28, kv_v_28, kv_k_29, kv_v_29)` with OfficialMtpDrafterOV, outputs `(top64_vals, top64_idx, last_hn)`.

Profiles supported from the exact same loaded submodels:
  - `T=1 prefill (with last <=1024 tok warm-up into Submodel 3) -> T=3 think -> T=1 + Official MTP answer`
  - `Pure T=3` (for `--no-thinking` smart worker)
  - `T=3 prefill -> T=1 + Official MTP decode`
  - `Pure T=1` (100% stock fallback)
"""
from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gemma4_multihop_ov import OpenVINOMultiHopBackend, load_safetensors_f32


def _collect_sinks_for_outputs(ov, model: Any, roots: list[Any]) -> tuple[list[Any], list[Any]]:
    """Return (sinks, params) reachable or needed by a subgraph rooted at `roots`.

    Note: In OpenVINO, KV-cache `Assign` sinks hang off nodes inside the subgraph (they are NOT ancestors
    of `roots`!). So we collect all ancestor ops of `roots`, then include every `Assign` sink in `model`
    whose input node is inside that ancestor set, and finally collect all `Parameter` inputs of both
    `roots` and those `Assign` sinks.
    """
    visited = set()
    stack = [r.get_node() for r in roots]
    while stack:
        nd = stack.pop()
        if nd in visited:
            continue
        visited.add(nd)
        for i in range(nd.get_input_size()):
            src = nd.input_value(i).get_node()
            if src not in visited:
                stack.append(src)

    # Include Assign sinks whose data producer lives in `visited`
    sub_sinks = []
    for sk in model.get_sinks():
        src = sk.input_value(0).get_node()
        if src in visited:
            sub_sinks.append(sk)
            # Also pull any extra ancestors of the sink (should already be in visited)
            s_stack = [src]
            while s_stack:
                nd = s_stack.pop()
                if nd not in visited:
                    visited.add(nd)
                    for i in range(nd.get_input_size()):
                        st = nd.input_value(i).get_node()
                        if st not in visited:
                            s_stack.append(st)

    # Preserve deterministic parameter order from original model
    sub_params = [p for p in model.get_parameters() if p in visited]
    return sub_sinks, sub_params


def build_split_multihop_models(
    core: Any,
    model_xml: str | Path,
    ops_dir: str | Path,
    ckpt_path: str | Path,
    *,
    num_passes: int = 3,
    core_start: int = 12,
    core_end: int = 18,
    lora_alpha: float = 32.0,
    coda_lora_layers: int = 6,
    prefill_chunk: int = 128,
    zero_ablate: bool = False,
    coda_lora_enabled: bool = True,
    release_dir: str | Path | None = None,
) -> tuple[Any, Any, Any, np.ndarray, np.ndarray]:
    """Build (m_prelude_p0, m_loop_core, m_coda, embed_q, embed_s) in-memory."""
    import openvino as ov

    backend = OpenVINOMultiHopBackend(ops_dir)
    if release_dir is not None and str(release_dir) not in sys.path:
        sys.path.insert(0, str(release_dir))
    import gemma4_server as gs

    # --- 1. Build Submodel 1 (Prelude + Pass 0, L0..L17) + extract embed_q/embed_s ---
    m1_base = core.read_model(str(model_xml))
    m1_base.reshape(
        {
            "input_ids": [1, ov.Dimension(1, prefill_chunk)],
            "position_ids": [1, ov.Dimension(1, prefill_chunk)],
        }
    )
    embed_q, embed_s = gs._extract_embed_table(m1_base)
    backend.s9.pin_f32_ops(m1_base, mtp_outputs=True, expose_shared_kv=True)

    # Expose L17 K/V as zero-copy USM Parameters on m1_base
    l17_idx = core_end - 1
    by1 = {op.get_friendly_name(): op for op in m1_base.get_ordered_ops()}
    op_sk17 = by1[f"L{l17_idx}.gqa8_splitk_ukv"]
    sinks_by_vid = {sk.get_variable_id(): sk for sk in m1_base.get_sinks() if sk.get_type_name() == "Assign"}
    vars_by_vid = {v.get_info().variable_id: v for v in m1_base.get_variables()}
    for port_i, pname in ((2, f"kv_k_{l17_idx}"), (3, f"kv_v_{l17_idx}")):
        rv = op_sk17.input_value(port_i).get_node()
        if rv.get_type_name() == "ReadValue":
            vid = rv.get_variable_id()
            p_kv = ov.opset13.parameter(rv.get_output_partial_shape(0), rv.get_output_element_type(0), name=pname)
            p_kv.output(0).set_names({pname})
            m1_base.add_parameters([p_kv])
            op_sk17.input(port_i).replace_source_output(p_kv.output(0))
            if vid in sinks_by_vid:
                m1_base.remove_sink(sinks_by_vid[vid])
            if vid in vars_by_vid:
                m1_base.remove_variable(vars_by_vid[vid])

    by1 = {op.get_friendly_name(): op for op in m1_base.get_ordered_ops()}
    out_anchor = by1[f"L{core_start - 1}.post_ffn"].output(0)
    out_s0 = by1[f"L{core_end - 1}.post_ffn"].output(0)
    res_anchor = ov.opset13.result(out_anchor, name="anchor")
    res_anchor.output(0).set_names({"anchor"})
    res_s0 = ov.opset13.result(out_s0, name="s0")
    res_s0.output(0).set_names({"s0"})
    s1_sinks, s1_params = _collect_sinks_for_outputs(ov, m1_base, [out_anchor, out_s0])
    m_prelude = ov.Model([res_anchor, res_s0], s1_sinks, s1_params, "gemma4_prelude_p0")
    m_prelude.validate_nodes_and_infer_types()
    del m1_base

    # --- 2. Build Submodel 2 (Coda L18..L29 + lm_head) ---
    m2_base = core.read_model(str(model_xml))
    m2_base.reshape(
        {
            "input_ids": [1, ov.Dimension(1, prefill_chunk)],
            "position_ids": [1, ov.Dimension(1, prefill_chunk)],
        }
    )
    backend.s9.pin_f32_ops(m2_base, mtp_outputs=True, expose_shared_kv=True)
    weights, _ = load_safetensors_f32(ckpt_path)
    if zero_ablate:
        weights = {k: (np.ones_like(v) if k.endswith(".weight") else np.zeros_like(v)) for k, v in weights.items()}

    by2 = {op.get_friendly_name(): op for op in m2_base.get_ordered_ops()}
    s0_node2 = by2[f"L{core_end - 1}.post_ffn"].output(0)
    h_in_param = ov.opset13.parameter(
        ov.PartialShape([1, ov.Dimension(1, prefill_chunk), 2816]),
        s0_node2.get_element_type(),
        name="h_in",
    )
    h_in_param.output(0).set_names({"h_in"})
    m2_base.add_parameters([h_in_param])
    for ti in list(s0_node2.get_target_inputs()):
        ti.replace_source_output(h_in_param.output(0))

    if coda_lora_enabled and coda_lora_layers > 0:
        p_cscale = ov.opset13.parameter(ov.PartialShape([1]), ov.Type.f32, name="coda_scale")
        p_cscale.output(0).set_names({"coda_scale"})
        m2_base.add_parameters([p_cscale])
        cscale_f16 = backend._to_f16(ov, p_cscale.output(0))
        coda_start = 30 - coda_lora_layers
        for ci, li in enumerate(range(coda_start, 30)):
            backend._attach_coda_lora(ov, by2, li, weights, ci, lora_alpha, coda_scale_f16=cscale_f16)

    orig_results2 = list(m2_base.get_results())
    s2_sinks, s2_params = _collect_sinks_for_outputs(ov, m2_base, [r.input_value(0) for r in orig_results2])
    m_coda = ov.Model(orig_results2, s2_sinks, s2_params, "gemma4_coda")
    m_coda.validate_nodes_and_infer_types()
    del m2_base

    # --- 3. Build Submodel 3 (Loop Core L12..L17 Passes 1..T-1 ONLY, ~1.5 GiB weights!) ---
    m3_base = core.read_model(str(model_xml))
    m3_base.reshape(
        {
            "input_ids": [1, ov.Dimension(1, prefill_chunk)],
            "position_ids": [1, ov.Dimension(1, prefill_chunk)],
        }
    )
    backend.s9.pin_f32_ops(m3_base, mtp_outputs=True, expose_shared_kv=True)
    # Apply full loop graph on m3_base (uses zero-copy USM kv_k_17/kv_v_17)
    backend.apply(
        m3_base,
        ckpt_path,
        num_passes=num_passes,
        core_start=core_start,
        core_end=core_end,
        lora_alpha=lora_alpha,
        coda_lora_layers=0,
        zero_ablate=zero_ablate,
        l17_frozen_kv=True,
    )
    by3 = {op.get_friendly_name(): op for op in m3_base.get_ordered_ops()}
    anchor_out3 = by3[f"L{core_start - 1}.post_ffn"].output(0)
    s0_out3 = by3[f"L{core_end - 1}.post_ffn"].output(0)

    p_anchor = ov.opset13.parameter(
        ov.PartialShape([1, ov.Dimension(1, prefill_chunk), 2816]),
        anchor_out3.get_element_type(),
        name="anchor",
    )
    p_anchor.output(0).set_names({"anchor"})
    p_s0 = ov.opset13.parameter(
        ov.PartialShape([1, ov.Dimension(1, prefill_chunk), 2816]),
        s0_out3.get_element_type(),
        name="s0",
    )
    p_s0.output(0).set_names({"s0"})
    m3_base.add_parameters([p_anchor, p_s0])

    # Cut Submodel 3's Pass 1..T-1 subgraph cleanly away from Pass 0 (L0..L17 Pass 0)!
    # Keep ONLY Pass-0 L12.* attached to anchor_out3; redirect all ws_p* / Convert consumers to p_anchor!
    for ti in list(anchor_out3.get_target_inputs()):
        nd_name = ti.get_node().get_friendly_name()
        if not nd_name.startswith(f"L{core_start}."):
            ti.replace_source_output(p_anchor.output(0))
    # Keep ONLY L18.* attached to s0_out3; redirect all ws_p* / mix_* / loop_cd / Convert consumers to p_s0!
    for ti in list(s0_out3.get_target_inputs()):
        nd_name = ti.get_node().get_friendly_name()
        if not nd_name.startswith(f"L{core_end}."):
            ti.replace_source_output(p_s0.output(0))

    h_cd_out = by3["loop_cd.rms_match"].output(0)
    if h_cd_out.get_element_type() != s0_out3.get_element_type():
        h_cd_cast = ov.opset13.convert(h_cd_out, s0_out3.get_element_type())
        h_cd_cast.set_friendly_name("loop_cd.to_coda_dtype")
        h_cd_out = h_cd_cast.output(0)
    res_hcd = ov.opset13.result(h_cd_out, name="h_cd")
    res_hcd.output(0).set_names({"h_cd"})
    s3_sinks, s3_params = _collect_sinks_for_outputs(ov, m3_base, [h_cd_out])
    m_loop = ov.Model([res_hcd], s3_sinks, s3_params, "gemma4_loop_core")
    m_loop.validate_nodes_and_infer_types()
    del m3_base

    print(
        f"[split-ov] built 3 submodels (T={num_passes}): "
        f"prelude_p0(ops={len(m_prelude.get_ordered_ops())}, vars={len(m_prelude.get_variables())}, params={[p.get_friendly_name() for p in m_prelude.get_parameters()]}) | "
        f"loop_core(ops={len(m_loop.get_ordered_ops())}, vars={len(m_loop.get_variables())}, params={[p.get_friendly_name() for p in m_loop.get_parameters()]}) | "
        f"coda(ops={len(m_coda.get_ordered_ops())}, vars={len(m_coda.get_variables())}, params={[p.get_friendly_name() for p in m_coda.get_parameters()]})",
        flush=True,
    )
    return m_prelude, m_loop, m_coda, embed_q, embed_s


class SplitMultiHopOVEngine:
    """Dynamic T=1 <-> T=3 Multi-Hop 256k Engine on a single Intel Arc A770 (OpenVINO + Official MTP)."""

    def __init__(
        self,
        release_dir: str | Path,
        adapter_path: str | Path,
        *,
        device: str = "GPU.0",
        num_passes: int = 3,
        cache_dir: str | Path | None = None,
        prefill_chunk: int = 128,
        use_mtp: bool = True,
        coda_lora_enabled: bool = True,
        warmup_prefill: bool = True,
    ) -> None:
        import openvino as ov
        from tokenizers import Tokenizer

        self.release_dir = Path(release_dir).resolve()
        self.adapter_path = Path(adapter_path).resolve()
        self.device = device
        self.num_passes = int(num_passes)
        self.prefill_chunk = int(prefill_chunk)
        self.use_mtp = bool(use_mtp)

        ops_dir = self.release_dir / "ops"
        model_xml = self.release_dir / "model" / "gemma4_26b_mixed_ternary.xml"
        mtp_xml = self.release_dir / "mtp" / "mtp_assistant.xml"
        tok_json = self.release_dir / "tokenizer.json"

        if str(self.release_dir) not in sys.path:
            sys.path.insert(0, str(self.release_dir))
        import gemma4_server as gs

        self.gs = gs
        self.tok = Tokenizer.from_file(str(tok_json))

        if cache_dir is None:
            ctag = "cscale" if coda_lora_enabled else "nocoda"
            tag = f"ov_split_t{self.num_passes}_{ctag}_{self.adapter_path.stem}_{device.replace('.', '_')}"
            self.cache_dir = Path(__file__).resolve().parent.parent / "cache" / tag
        else:
            self.cache_dir = Path(cache_dir).resolve()
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        kdir = self.cache_dir / "_kernels"
        kdir.mkdir(parents=True, exist_ok=True)

        t0 = time.perf_counter()
        backend = OpenVINOMultiHopBackend(ops_dir)
        core = backend.register(ov.Core(), gpu=True, out_dir=kdir)
        self.core = core

        m_pre, m_loop, m_coda, embed_q, embed_s = build_split_multihop_models(
            core,
            model_xml,
            ops_dir,
            self.adapter_path,
            num_passes=self.num_passes,
            prefill_chunk=self.prefill_chunk,
            coda_lora_enabled=coda_lora_enabled,
            release_dir=self.release_dir,
        )

        def _compile(m, sub_name):
            sc = self.cache_dir / sub_name
            sc.mkdir(parents=True, exist_ok=True)
            props = {
                "CACHE_DIR": str(sc),
                "PERFORMANCE_HINT": "LATENCY",
                "DYNAMIC_QUANTIZATION_GROUP_SIZE": "0",
                "INFERENCE_PRECISION_HINT": "f16",
            }
            cm = core.compile_model(m, device, props)
            return cm, cm.create_infer_request()

        self.cm_pre, self.req_pre = _compile(m_pre, "prelude_p0")
        del m_pre
        self.cm_loop, self.req_loop = _compile(m_loop, "loop_core")
        del m_loop
        self.cm_coda, self.req_coda = _compile(m_coda, "coda")
        del m_coda

        # Allocate shared zero-copy USM KV tensors across Prelude <-> LoopCore and Coda <-> OfficialMTP
        ctx = core.get_default_context(device)
        self.shared_kv: dict[str, Any] = {}
        for kv_name, shp in (
            ("kv_k_17", [1, 2, 262144, 128]),
            ("kv_v_17", [1, 2, 262144, 512]),
            ("kv_k_28", [1, 8, 1280, 256]),
            ("kv_v_28", [1, 8, 1280, 256]),
            ("kv_k_29", [1, 2, 262144, 128]),
            ("kv_v_29", [1, 2, 262144, 512]),
        ):
            self.shared_kv[kv_name] = ctx.create_tensor(ov.Type.f16, ov.Shape(shp), {})

        for req, cm in ((self.req_pre, self.cm_pre), (self.req_loop, self.cm_loop), (self.req_coda, self.cm_coda)):
            in_names = {p.any_name for p in cm.inputs}
            for k, rt in self.shared_kv.items():
                if k in in_names:
                    req.set_tensor(k, rt)

        self.mtp = None
        if self.use_mtp and mtp_xml.exists():
            mtp_kv = {k: v for k, v in self.shared_kv.items() if k.endswith(("28", "29"))}
            self.mtp = gs.OfficialMtpDrafterOV(
                core, str(mtp_xml), device, str(self.cache_dir), embed_q, embed_s, mtp_kv
            )
            cfg_file = kdir / "gemma4_moe_ops.xml"
            if cfg_file.exists():
                core.set_property("GPU", {"CONFIG_FILE": str(cfg_file)})

        self.coda_has_scale = "coda_scale" in {p.any_name for p in self.cm_coda.inputs}
        self._cscale_on = np.array([1.0], dtype=np.float32)
        self._cscale_off = np.array([0.0], dtype=np.float32)
        self.out_anchor = self.req_pre.get_tensor("anchor")
        self.out_s0 = self.req_pre.get_tensor("s0")
        self.out_hcd = self.req_loop.get_tensor("h_cd")
        self.out_t0 = self.req_coda.get_output_tensor(0)
        self.out_t1 = self.req_coda.get_output_tensor(1)
        self.out_t2 = self.req_coda.get_output_tensor(2)

        # Warm up both T=1 (skip loop_core) and T=3 (with loop_core)
        wm_list = [4, 6, 1]
        if warmup_prefill and self.prefill_chunk > 6:
            wm_list = [self.prefill_chunk] + wm_list
        zero_omega = np.array([0.0], dtype=np.float32)
        for wm in wm_list:
            ids = np.zeros((1, wm), np.int64)
            pos = np.arange(wm, dtype=np.int64)[None, :]
            self._step(ids, pos, use_loop=True, omega_arr=zero_omega)
            self._step(ids, pos, use_loop=False, omega_arr=zero_omega)
        self.reset_state()
        if self.mtp is not None:
            self.mtp.req.get_tensor("position_ids").data[0, 0] = 1
            self.mtp.req.get_tensor("kv_len").data[0] = 1
            self.mtp.req.infer()

        self.load_seconds = time.perf_counter() - t0
        print(
            f"[SplitMultiHopOVEngine] ready on {device} in {self.load_seconds:.1f}s "
            f"(T={self.num_passes}, coda_lora={coda_lora_enabled}, mtp={self.mtp is not None})",
            flush=True,
        )

    def reset_state(self) -> None:
        self.req_pre.reset_state()
        self.req_loop.reset_state()
        self.req_coda.reset_state()

    def _step(self, ids: np.ndarray, pos: np.ndarray, *, use_loop: bool, omega_arr: np.ndarray):
        self.req_pre.infer({"input_ids": ids, "position_ids": pos})
        if use_loop:
            self.req_loop.set_tensor("anchor", self.out_anchor)
            self.req_loop.set_tensor("s0", self.out_s0)
            self.req_loop.infer({"position_ids": pos, "loop_omega": omega_arr})
            self.req_coda.set_tensor("h_in", self.out_hcd)
        else:
            self.req_coda.set_tensor("h_in", self.out_s0)
        coda_in = {"position_ids": pos}
        if self.coda_has_scale:
            coda_in["coda_scale"] = self._cscale_on if use_loop else self._cscale_off
        self.req_coda.infer(coda_in)
        return self.out_t0.data[0].copy(), self.out_t1.data[0].copy(), self.out_t2.data[0].copy()

    def generate(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens: int = 1024,
        temperature: float = 1.0,
        top_p: float = 0.95,
        top_k: int = 64,
        enable_thinking: bool = True,
        prefill_t1: bool = True,
        answer_t1: bool = True,
        no_think_t3: bool = True,
        omega: float = 0.0,
        seed: int | None = None,
    ) -> dict[str, Any]:
        """Generate with dynamic T=1 <-> T=3 phase switching:
        - When `enable_thinking=True`:
            * Prefill: T=1 for early tokens, T=3 on last <=1024 tokens (warms L12..16 sliding KV) if `prefill_t1=True`, else T=3 all.
            * Inside <|channel>thought: T=3!
            * After <channel|> (token 101): flips immediately to T=1 + Official MTP if `answer_t1=True`!
        - When `enable_thinking=False`:
            * Prefill: T=1 (or T=3 on last <=1024 if `no_think_t3=True`).
            * Decode: T=3 if `no_think_t3=True`, else T=1 + Official MTP!
        """
        gs = self.gs
        CHANNEL_CLOSE_ID = 101
        self.reset_state()

        formatted = gs.format_gemma4_prompt(messages, enable_thinking=enable_thinking)
        if (not enable_thinking) and not formatted.endswith("<channel|>"):
            formatted += "<|channel>thought\n<channel|>"
        prompt_ids = self.tok.encode(formatted, add_special_tokens=False).ids
        n_prompt = len(prompt_ids)
        omega_arr = np.array([0.0 if (not enable_thinking) else float(omega)], dtype=np.float32)

        # Warm the final <=1024 prompt tokens through Submodel 3 whenever decode starts in T=3
        decode_starts_t3 = enable_thinking or no_think_t3
        warm_start = max(0, n_prompt - 1024) if (prefill_t1 and decode_starts_t3) else (0 if not prefill_t1 else n_prompt)

        tp0 = time.perf_counter()
        pos = s = 0
        last_vals = last_idx = last_hn = None
        cmax = self.prefill_chunk
        while s < n_prompt:
            rem = n_prompt - s
            step = cmax if rem >= cmax else (6 if rem >= 6 else (4 if rem >= 4 else 1))
            ch = prompt_ids[s : s + step]
            use_loop_pf = (s + step > warm_start) if decode_starts_t3 else False
            vals, idx, hns = self._step(
                np.array([ch], np.int64),
                np.arange(pos, pos + step, dtype=np.int64)[None, :],
                use_loop=use_loop_pf,
                omega_arr=omega_arr,
            )
            last_vals, last_idx, last_hn = vals[-1], idx[-1], hns[-1]
            pos += step
            s += step
        tp1 = time.perf_counter()

        body = {"temperature": float(temperature), "top_p": float(top_p), "top_k": int(top_k)}
        rng = np.random.default_rng(seed)
        CHANNEL_OPEN_ID = 100   # <|channel>

        def _mask_no_think(vals_arr: np.ndarray, idx_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            if enable_thinking:
                return vals_arr, idx_arr
            mask = (idx_arr == CHANNEL_OPEN_ID) | (idx_arr == CHANNEL_CLOSE_ID)
            if not np.any(mask):
                return vals_arr, idx_arr
            out_v = vals_arr.copy()
            out_i = idx_arr.copy()
            out_v[mask] = -1e9
            if out_v.ndim == 1:
                order = np.argsort(-out_v)
                return out_v[order], out_i[order]
            order = np.argsort(-out_v, axis=-1)
            return np.take_along_axis(out_v, order, axis=-1), np.take_along_axis(out_i, order, axis=-1)

        cur_tok = gs.sample_token(_mask_no_think(last_vals, last_idx), prompt_ids, body, rng)
        hist = list(prompt_ids)
        gen: list[int] = []

        use_pld = float(temperature) <= 0.2
        pld_streak = False
        mtp_drafted_t3 = mtp_acc_t3 = 0
        mtp_drafted_t1 = mtp_acc_t1 = 0
        t3_toks = t1_toks = 0
        t3_sec = t1_sec = 0.0
        in_answer = not enable_thinking
        finish_reason = "length"
        max_ctx = 262144

        while len(gen) < max_tokens and pos < max_ctx - 1:
            if cur_tok in gs.EOS_IDS:
                finish_reason = "stop"
                break
            gen.append(cur_tok)
            hist.append(cur_tok)
            if cur_tok == CHANNEL_CLOSE_ID:
                in_answer = True
            if len(gen) >= max_tokens or pos >= max_ctx - 1:
                finish_reason = "length"
                break

            use_loop_now = (not in_answer) if enable_thinking else no_think_t3
            if in_answer and enable_thinking and not answer_t1:
                use_loop_now = True

            ts_step = time.perf_counter()
            if self.mtp is not None and (max_tokens - len(gen)) >= 2 and (pos + 6 <= max_ctx):
                drafts: list[int] = []
                draft_dists = []
                used_pld = False
                if use_pld:
                    k_pld = 5 if pld_streak else 3
                    cand = gs.pld_find_draft(hist, k_pld, 5, min_ngram=5)
                    if len(cand) == k_pld:
                        drafts = cand
                        draft_dists = [
                            (np.array([dt], np.int64), np.array([1.0], np.float32)) for dt in drafts
                        ]
                        used_pld = True
                if not used_pld:
                    pld_streak = False
                    drafts, draft_dists = self.mtp.propose(cur_tok, last_hn, pos, 3, hist, body, rng)
                    if use_loop_now:
                        mtp_drafted_t3 += len(drafts)
                    else:
                        mtp_drafted_t1 += len(drafts)

                batch = [cur_tok] + drafts
                t_vals, t_idx, t_hns = self._step(
                    np.array([batch], np.int64),
                    np.arange(pos, pos + len(batch), dtype=np.int64)[None, :],
                    use_loop=use_loop_now,
                    omega_arr=omega_arr,
                )
                mv, mi = _mask_no_think(t_vals, t_idx)
                acc_toks, next_tok = gs.verify_mtp_top64(
                    mv, mi, drafts, draft_dists, hist, body, rng
                )
                n_acc = len(acc_toks)
                if used_pld:
                    pld_streak = n_acc >= 2
                else:
                    if use_loop_now:
                        mtp_acc_t3 += n_acc
                    else:
                        mtp_acc_t1 += n_acc
                last_hn = t_hns[n_acc].copy()
                pos += 1 + n_acc

                dt_step = time.perf_counter() - ts_step
                if use_loop_now:
                    t3_toks += 1 + n_acc
                    t3_sec += dt_step
                else:
                    t1_toks += 1 + n_acc
                    t1_sec += dt_step

                hit_eos = False
                for t_a in acc_toks:
                    if t_a in gs.EOS_IDS:
                        finish_reason = "stop"
                        hit_eos = True
                        break
                    gen.append(t_a)
                    hist.append(t_a)
                    if t_a == CHANNEL_CLOSE_ID:
                        in_answer = True
                    if len(gen) >= max_tokens:
                        finish_reason = "length"
                        hit_eos = True
                        break
                if hit_eos:
                    break
                cur_tok = next_tok
            else:
                vals, idx, hns = self._step(
                    np.array([[cur_tok]], np.int64),
                    np.array([[pos]], np.int64),
                    use_loop=use_loop_now,
                    omega_arr=omega_arr,
                )
                last_hn = hns[0].copy()
                pos += 1
                dt_step = time.perf_counter() - ts_step
                if use_loop_now:
                    t3_toks += 1
                    t3_sec += dt_step
                else:
                    t1_toks += 1
                    t1_sec += dt_step
                cur_tok = gs.sample_token(_mask_no_think(vals[0], idx[0]), hist, body, rng)

        tp2 = time.perf_counter()
        raw_txt = self.tok.decode(gen, skip_special_tokens=False)
        closed, reasoning, content = gs.split_gemma4_channels(raw_txt)
        prefill_s = max(tp1 - tp0, 1e-6)
        decode_s = max(tp2 - tp1, 1e-6)
        n_gen = len(gen)
        n_think = len(self.tok.encode(reasoning, add_special_tokens=False).ids) if reasoning else 0
        n_ans = len(self.tok.encode(content, add_special_tokens=False).ids) if content else 0

        return {
            "content": content,
            "reasoning": reasoning,
            "raw_text": raw_txt,
            "think_closed": bool(closed),
            "finish_reason": finish_reason,
            "prompt_tokens": n_prompt,
            "completion_tokens": n_gen,
            "think_tokens": n_think,
            "answer_tokens": n_ans,
            "prefill_s": round(prefill_s, 3),
            "prefill_tok_s": round(n_prompt / prefill_s, 1),
            "decode_s": round(decode_s, 3),
            "tok_per_s": round(n_gen / decode_s, 2),
            "t3_toks": t3_toks,
            "t3_tok_s": round(t3_toks / t3_sec, 2) if t3_sec > 0 else 0.0,
            "t1_toks": t1_toks,
            "t1_tok_s": round(t1_toks / t1_sec, 2) if t1_sec > 0 else 0.0,
            "mtp_acc_pct": round((100.0 * (mtp_acc_t3 + mtp_acc_t1) / (mtp_drafted_t3 + mtp_drafted_t1)) if (mtp_drafted_t3 + mtp_drafted_t1) else 0.0, 1),
            "mtp_acc_t3_pct": round((100.0 * mtp_acc_t3 / mtp_drafted_t3) if mtp_drafted_t3 else 0.0, 1),
            "mtp_acc_t1_pct": round((100.0 * mtp_acc_t1 / mtp_drafted_t1) if mtp_drafted_t1 else 0.0, 1),
        }
