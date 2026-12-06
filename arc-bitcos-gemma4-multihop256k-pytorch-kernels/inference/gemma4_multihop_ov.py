"""Intel Arc / OpenVINO GPU Backend for Frozen-Memory Multi-Hop 256k Looped Gemma-4-26B-A4B.

Key Upgrade Over Standard Unrolled LoopedGemma4:
  - Frozen-Memory Multi-Hop L17 (`Gemma4GlobalGQA8SplitK128RO`):
      * Pass 0 of L17 (the ONLY global 256k layer in core L12..L17) runs 100% frozen Google
        attention and writes the single authoritative 256k K/V memory bank (`kv_k_17`, `kv_v_17`).
      * Passes p = 1..T-1 compute pass-conditioned refined Queries (Q_p via q_proj LoRA + RoPE)
        and re-read Pass 0's frozen `kv_k_17` / `kv_v_17` strictly READ-ONLY (zero KV writes,
        `cache_end = total_len`, valid for M=1 decode, M=5 MTP verify, and M=256+ prefill!).
      * Eliminates 2x(T-1) extra 256k global KV caches: 76 KV variables instead of 80 at T=3
        (saves ~1.15 GiB dedicated VRAM on a single 16 GB Arc A770 -> ~13.17 GiB peak at 256k,
        and unlocks T=4 at full 256k!).
      * Zero 256k K/V RoPE drift by construction.
  - Auto-detects checkpoint type:
      * Frozen-Memory Multi-Hop (`l17_frozen_kv=true` or absent `core_steps.5.layer.self_attn.k_proj.lora_a`)
        -> uses read-only shared L17 KV (`Gemma4GlobalGQA8SplitK128RO`, 76 KV vars at T=3).
      * Standard `gemmaloop` checkpoint (e.g. `ckpt_400.safetensors` with L17 k_proj LoRA)
        -> falls back cleanly to isolated per-pass L17 KV (80 KV vars at T=3).
  - Pure-stdlib F32 safetensors loader (no PyTorch/pickle dependency).
  - Zero trunk weight duplication (reuses Pass-0 BITCOS-Ternary/INT4 Constant buffers).
  - Dynamic `loop_omega` scalar Parameter ([1], f32) for LoopCD-Hidden without recompilation.
"""
from __future__ import annotations

import json
import os
import struct
import sys
from pathlib import Path
from typing import Any

import numpy as np


def _sub(src: str, old: str, new: str) -> str:
    cnt = src.count(old)
    assert cnt == 1, f"Expected 1 occurrence of {old[:80]!r}, found {cnt}"
    return src.replace(old, new)


def load_safetensors_f32(path: str | Path) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    """Pure-stdlib F32 safetensors loader returning (tensors, metadata)."""
    p = Path(path)
    sz = p.stat().st_size
    tensors: dict[str, np.ndarray] = {}
    with open(p, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        if not (0 < hdr_len < 64_000_000) or (8 + hdr_len) > sz:
            raise ValueError(f"Invalid safetensors header length: {hdr_len} (file size {sz})")
        hdr = json.loads(f.read(hdr_len).decode("utf-8"))
        metadata = hdr.pop("__metadata__", {}) or {}
        base = 8 + hdr_len
        payload_sz = sz - base
        for k, meta in hdr.items():
            if meta["dtype"] != "F32":
                raise ValueError(f"Expected F32 tensor for {k}, got {meta['dtype']}")
            lo, hi = meta["data_offsets"]
            if not (0 <= lo <= hi <= payload_sz):
                raise ValueError(f"Out-of-bounds offset [{lo}, {hi}] for tensor {k}")
            f.seek(base + lo)
            arr = np.frombuffer(f.read(hi - lo), dtype=np.float32).reshape(meta["shape"]).copy()
            tensors[k] = arr
    return tensors, metadata


def fold_lora_ab_eff(
    weights: dict[str, np.ndarray],
    key_prefix: str,
    lora_alpha: float,
    p_idx: int | None,
    rem_idx: int | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (lora_a [r, in], lora_b_eff [out, r]) with alpha/rank and (p_idx, rem_idx) gate pre-folded."""
    la = weights[f"{key_prefix}.lora_a"]
    lb = weights[f"{key_prefix}.lora_b"]
    r = la.shape[0]
    scale = (lora_alpha / float(r)) if (r > 0 and lora_alpha > 0.0) else 1.0
    if p_idx is not None and rem_idx is not None and f"{key_prefix}.pass_delta" in weights:
        pd = weights[f"{key_prefix}.pass_delta"]
        rd = weights[f"{key_prefix}.rem_delta"]
        cap = pd.shape[0] - 1
        pi = max(0, min(int(p_idx), cap))
        ri = max(0, min(int(rem_idx), cap))
        gate = 1.0 + pd[pi] + rd[ri]
        lb_eff = lb * (scale * gate[None, :])
    else:
        lb_eff = lb * scale
    return la.astype(np.float32), lb_eff.astype(np.float32)


def _import_release_ops(ops_dir: str | Path):
    ops_path = str(Path(ops_dir).resolve())
    if ops_path not in sys.path:
        sys.path.insert(0, ops_path)
    import gemma4_moe_ops_p1 as p1
    import gemma4_moe_ops_s9 as s9
    import gemma4_moe_ops_sprint3 as s3
    import gemma4_moe_ops_sprint7 as s7

    return s3, s7, p1, s9


def _build_multihop_op_types(s3, s7, p1):
    """Build the 4 additive LoRA kernels + 1 Read-Only Shared-KV Global SplitK kernel."""
    cl_qkv_sl_add = _sub(
        _sub(
            _sub(
                p1.CL_QKV_SL_R,
                "gemma4_rms_i8_qkv_nr_sliding_osv32_r",
                "gemma4_rms_i8_qkv_nr_sliding_osv32_r_add",
            ),
            "    const __global INPUT8_TYPE* pos_ids,\n    __global OUTPUT0_TYPE* qkv_p",
            "    const __global INPUT8_TYPE* pos_ids,\n    const __global INPUT9_TYPE* qkv_delta,\n    __global OUTPUT0_TYPE* qkv_p",
        ),
        "        const float v = (float)(half)(sum4 * (float)w_s[h * 256 + tid]);",
        "        const float v = (float)(half)(sum4 * (float)w_s[h * 256 + tid] + (float)qkv_delta[(size_t)m * 8192 + h * 256 + tid]);",
    )

    cl_qkv_gl_add = _sub(
        _sub(
            _sub(
                p1.CL_QKV_GL_R,
                "gemma4_rms_i8_qkv_nr_global_osv32_r",
                "gemma4_rms_i8_qkv_nr_global_osv32_r_add",
            ),
            "    const __global INPUT8_TYPE* pos_ids,\n    __global OUTPUT0_TYPE* qkv_p",
            "    const __global INPUT8_TYPE* pos_ids,\n    const __global INPUT9_TYPE* qkv_delta,\n    __global OUTPUT0_TYPE* qkv_p",
        ),
        "    const float v_me = (float)(half)((part_k[0][tid] + part_k[1][tid]) * (float)w_s[h * 512 + tid]);",
        "    const float v_me = (float)(half)((part_k[0][tid] + part_k[1][tid]) * (float)w_s[h * 512 + tid] + (float)qkv_delta[(size_t)m * 9216 + h * 512 + tid]);",
    )

    cl_mgu_add = _sub(
        _sub(
            _sub(
                p1.CL_MGU_R,
                "gemma4_mgu_geglu_osv32_f32_r",
                "gemma4_mgu_geglu_osv32_f32_r_add",
            ),
            "    const __global INPUT3_TYPE* zp_osv32,\n    __global OUTPUT0_TYPE* y",
            "    const __global INPUT3_TYPE* zp_osv32,\n    const __global INPUT4_TYPE* gu_delta,\n    __global OUTPUT0_TYPE* y",
        ),
        "    if (lane == 0) {\n        y[(size_t)m * FF + nb * 16 + thr_id] = (OUTPUT0_TYPE)geglu_exact(gv, uv);\n    }",
        "    if (lane == 0) {\n        const int col = nb * 16 + thr_id;\n        const float dg = (float)gu_delta[(size_t)m * (2 * FF) + col];\n        const float du = (float)gu_delta[(size_t)m * (2 * FF) + FF + col];\n        y[(size_t)m * FF + col] = (OUTPUT0_TYPE)geglu_exact(gv + dg, uv + du);\n    }",
    )

    cl_router_add = _sub(
        _sub(
            _sub(
                _sub(
                    s3.CL_ROUTER_MV_F16_P3,
                    "gemma4_router_mv_f16_p3",
                    "gemma4_router_mv_f16_p3_add",
                ),
                "    const __global INPUT2_TYPE* r_scale,\n    __global OUTPUT0_TYPE* logits",
                "    const __global INPUT2_TYPE* r_scale,\n    const __global INPUT3_TYPE* lora_a,\n    const __global INPUT4_TYPE* lora_b_eff,\n    __global OUTPUT0_TYPE* logits",
            ),
            "    __local float part_sq[8];",
            "    __local float part_sq[8];\n    __local float lora_h[16];",
        ),
        "    acc = sub_group_reduce_add(acc);\n    if (lane == 0) {\n        logits[(size_t)m * 128 + e] = (OUTPUT0_TYPE)acc;\n    }",
        """    acc = sub_group_reduce_add(acc);
    for (int rr = 0; rr < 2; ++rr) {
        const int r = sg + rr * 8;
        const __global INPUT3_TYPE* la = lora_a + (size_t)r * 2816;
        float ha = 0.0f;
        for (int k = lane; k < 704; k += 16) {
            const float4 xv = vload4(k, x_norm);
            const float4 av = convert_float4(vload4(k, la));
            ha += dot(xv, av);
        }
        ha = sub_group_reduce_add(ha);
        if (lane == 0) lora_h[r] = ha;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float ld = sub_group_reduce_add(lora_h[lane] * (float)lora_b_eff[(size_t)e * 16 + lane]);
    if (lane == 0) {
        logits[(size_t)m * 128 + e] = (OUTPUT0_TYPE)(acc + ld);
    }""",
    )

    # Frozen-Memory Multi-Hop L17 kernel: strictly READ-ONLY over Pass-0's frozen 256k K/V cache!
    # Removes the sid==0 KV write block and sets cache_end = total_len (since Pass 0 already wrote
    # all tokens 0..pos_m into kv_k_17 / kv_v_17 before Pass p >= 1 executes).
    kv_write_block = """    if (sid == 0) {
        const __global half4* kn_m = (const __global half4*)(qkv_p + ((size_t)m * 20 + (16 + hkv)) * 512);
        const __global half4* vn_m = (const __global half4*)(qkv_p + ((size_t)m * 20 + (18 + hkv)) * 512);
        vc_head[(size_t)pos_m * 128 + tid] = vn_m[tid];
        if (tid < 32) {
            const int src_idx = (tid < 16) ? tid : (64 + (tid - 16));
            krc_head[(size_t)pos_m * 32 + tid] = kn_m[src_idx];
        }
    }"""
    cl_gl_attn_ro = _sub(
        _sub(
            _sub(
                p1.CL_GL_ATTN_R,
                "gemma4_global_gqa8_splitk128_ukv_s7_r",
                "gemma4_global_gqa8_splitk128_ro_r",
            ),
            kv_write_block,
            "    /* Frozen-Memory Multi-Hop L17: strictly read-only over Pass-0 KV bank */",
        ),
        "const int cache_end = (pos_0 <= pos_m + 1) ? pos_0 : (pos_m + 1);",
        "const int cache_end = total_len;",
    )

    cls_qkv_sl = p1._variant(s3.Gemma4RMSInt8QKVNRSlidingOSV32, "Gemma4RMSInt8QKVNRSlidingOSV32RAdd")
    cls_qkv_gl = p1._variant(s3.Gemma4RMSInt8QKVNRGlobalOSV32, "Gemma4RMSInt8QKVNRGlobalOSV32RAdd")
    cls_mgu = p1._variant(s3.Gemma4MGUGeGLUOSV32F32, "Gemma4MGUGeGLUOSV32F32RAdd")
    cls_router = p1._variant(s3.Gemma4RouterMatVecF16P3, "Gemma4RouterMatVecF16P3Add")
    cls_gl_ro = p1._variant(s7.Gemma4GlobalGQA8SplitK128UKVS7, "Gemma4GlobalGQA8SplitK128ROR")

    return {
        "sources": {
            "gemma4_rms_i8_qkv_nr_sliding_osv32_r_add.cl": cl_qkv_sl_add,
            "gemma4_rms_i8_qkv_nr_global_osv32_r_add.cl": cl_qkv_gl_add,
            "gemma4_mgu_geglu_osv32_f32_r_add.cl": cl_mgu_add,
            "gemma4_router_mv_f16_p3_add.cl": cl_router_add,
            "gemma4_global_gqa8_splitk128_ro_r.cl": cl_gl_attn_ro,
        },
        "classes": {
            "qkv_sl": cls_qkv_sl,
            "qkv_gl": cls_qkv_gl,
            "mgu": cls_mgu,
            "router": cls_router,
            "gl_ro": cls_gl_ro,
        },
    }


class OpenVINOMultiHopBackend:
    """OpenVINO GPU backend supporting Frozen-Memory Multi-Hop 256k L17 + standard LoopedGemma4."""

    RMS_PRESCALE = 1.0 / 8.0
    RMS_EPS_SCALED = 1e-6

    def __init__(self, ops_dir: str | Path):
        self.ops_dir = Path(ops_dir).resolve()
        self.s3, self.s7, self.p1, self.s9 = _import_release_ops(self.ops_dir)
        self._bundle = _build_multihop_op_types(self.s3, self.s7, self.p1)

    def register(self, core: Any, *, gpu: bool = True, out_dir: str | Path | None = None):
        out_dir = str(out_dir) if out_dir is not None else os.path.join(os.environ.get("TEMP", "."), "gemma4_multihop_ops")
        os.makedirs(out_dir, exist_ok=True)
        self.s9.register(core, gpu=gpu, out_dir=out_dir)
        for cls in self._bundle["classes"].values():
            core.add_extension(cls)
        if gpu:
            for fn, src in self._bundle["sources"].items():
                with open(os.path.join(out_dir, fn), "w", encoding="utf-8") as f:
                    f.write(src)
            cfg = os.path.join(out_dir, "gemma4_moe_ops.xml")
            xml = open(cfg, "r", encoding="utf-8").read()
            o256 = "-cl-mad-enable -cl-intel-256-GRF-per-thread"
            xml += (
                self.s3._layer_xml("Gemma4RMSInt8QKVNRSlidingOSV32RAdd", "gemma4_rms_i8_qkv_nr_sliding_osv32_r_add", 10, "F*1024", 32, "gemma4_rms_i8_qkv_nr_sliding_osv32_r_add.cl")
                + self.s3._layer_xml("Gemma4RMSInt8QKVNRGlobalOSV32RAdd", "gemma4_rms_i8_qkv_nr_global_osv32_r_add", 10, "F*576", 32, "gemma4_rms_i8_qkv_nr_global_osv32_r_add.cl")
                + self.s3._layer_xml("Gemma4MGUGeGLUOSV32F32RAdd", "gemma4_mgu_geglu_osv32_f32_r_add", 5, "F*Y", 16, "gemma4_mgu_geglu_osv32_f32_r_add.cl")
                + self.s3._layer_xml("Gemma4RouterMatVecF16P3Add", "gemma4_router_mv_f16_p3_add", 5, "F*128", 8, "gemma4_router_mv_f16_p3_add.cl")
                + self.s7._layer_xml_opts("Gemma4GlobalGQA8SplitK128ROR", "gemma4_global_gqa8_splitk128_ro_r", 5, "F*2048", 8, "gemma4_global_gqa8_splitk128_ro_r.cl", o256)
            )
            open(cfg, "w", encoding="utf-8").write(xml)
            core.set_property("GPU", {"CONFIG_FILE": cfg})
        return core

    @staticmethod
    def _const_f16(ov, arr: np.ndarray, name: str):
        c = ov.opset13.constant(np.ascontiguousarray(arr, dtype=np.float16), ov.Type.f16)
        c.set_friendly_name(name)
        return c.output(0)

    @staticmethod
    def _to_f16(ov, out):
        return out if out.get_element_type() == ov.Type.f16 else ov.opset13.convert(out, ov.Type.f16).output(0)

    def _rms_norm_f16(self, ov, x, w_f16, name: str):
        x = self._to_f16(ov, x)
        inv_s = self._const_f16(ov, np.array([self.RMS_PRESCALE], dtype=np.float16), f"{name}.inv_s")
        xs = ov.opset13.multiply(x, inv_s)
        sq = ov.opset13.multiply(xs, xs)
        ax = ov.opset13.constant(np.array([-1], dtype=np.int64))
        mean_sq = ov.opset13.reduce_mean(sq, ax, keep_dims=True)
        eps_c = self._const_f16(ov, np.array([self.RMS_EPS_SCALED], dtype=np.float16), f"{name}.eps")
        rms = ov.opset13.sqrt(ov.opset13.add(mean_sq, eps_c))
        out = ov.opset13.multiply(ov.opset13.divide(xs, rms), w_f16)
        out.set_friendly_name(name)
        return out.output(0)

    def _rms_match_f16(self, ov, src, ref, name: str):
        src = self._to_f16(ov, src)
        ref = self._to_f16(ov, ref)
        inv_s = self._const_f16(ov, np.array([self.RMS_PRESCALE], dtype=np.float16), f"{name}.inv_s")
        ax = ov.opset13.constant(np.array([-1], dtype=np.int64))
        eps_c = self._const_f16(ov, np.array([self.RMS_EPS_SCALED], dtype=np.float16), f"{name}.eps")
        ss = ov.opset13.multiply(src, inv_s)
        rs = ov.opset13.multiply(ref, inv_s)
        s_rms = ov.opset13.sqrt(ov.opset13.add(ov.opset13.reduce_mean(ov.opset13.multiply(ss, ss), ax, keep_dims=True), eps_c))
        r_rms = ov.opset13.sqrt(ov.opset13.add(ov.opset13.reduce_mean(ov.opset13.multiply(rs, rs), ax, keep_dims=True), eps_c))
        out = ov.opset13.multiply(src, ov.opset13.divide(r_rms, s_rms))
        out.set_friendly_name(name)
        return out.output(0)

    def _build_workspace_entry(self, ov, anchor, s_prev, weights: dict[str, np.ndarray], p_idx: int, rem_idx: int, tag: str):
        af = self._to_f16(ov, anchor)
        sf = self._to_f16(ov, s_prev)
        ns = self._rms_norm_f16(ov, sf, self._const_f16(ov, weights["workspace_entry.norm_s.weight"].reshape(1, 1, -1), f"{tag}.ns_w"), f"{tag}.ns")
        na = self._rms_norm_f16(ov, af, self._const_f16(ov, weights["workspace_entry.norm_a.weight"].reshape(1, 1, -1), f"{tag}.na_w"), f"{tag}.na")
        s_hat = self._rms_match_f16(ov, ns, af, f"{tag}.s_hat")

        cat = ov.opset13.concat([ns, na], axis=-1)
        cap = weights["workspace_entry.g_state_pass"].shape[0] - 1
        pi, ri = max(0, min(p_idx, cap)), max(0, min(rem_idx, cap))
        gs = weights["workspace_entry.g_state_base"] + weights["workspace_entry.g_state_pass"][pi] + weights["workspace_entry.g_state_rem"][ri]
        gm = weights["workspace_entry.g_mix_base"] + weights["workspace_entry.g_mix_pass"][pi] + weights["workspace_entry.g_mix_rem"][ri]

        ea = self._const_f16(ov, weights["workspace_entry.entry_a"], f"{tag}.entry_a")
        eb = self._const_f16(ov, weights["workspace_entry.entry_b"] * gm[:, None], f"{tag}.entry_b_eff")
        delta = ov.opset13.matmul(ov.opset13.matmul(cat, ea, False, True), eb, False, True)
        term1 = ov.opset13.multiply(self._const_f16(ov, np.tanh(gs).reshape(1, 1, -1), f"{tag}.gs_eff"), ov.opset13.subtract(s_hat, af))
        out = ov.opset13.add(ov.opset13.add(af, term1), delta)
        out.set_friendly_name(f"{tag}.out")
        return out.output(0)

    def _build_cross_pass_mixer(self, ov, x, m_prev, weights: dict[str, np.ndarray], step_i: int, p_idx: int, rem_idx: int, tag: str):
        xf = self._to_f16(ov, x)
        mp = self._to_f16(ov, m_prev)
        pref = f"core_steps.{step_i}.mixer."
        cap = weights[pref + "gamma_pass"].shape[0] - 1
        pi, ri = max(0, min(p_idx, cap)), max(0, min(rem_idx, cap))
        g = weights[pref + "gamma"] + weights[pref + "gamma_pass"][pi] + weights[pref + "gamma_rem"][ri]
        dk = weights[pref + "delta_kappa"] + weights[pref + "dkappa_pass"][pi] + weights[pref + "dkappa_rem"][ri]

        u = self._rms_norm_f16(ov, mp, self._const_f16(ov, weights[pref + "norm.weight"].reshape(1, 1, -1), f"{tag}.nw"), f"{tag}.u")
        ma = self._const_f16(ov, weights[pref + "mix_a"], f"{tag}.mix_a")
        mb = self._const_f16(ov, weights[pref + "mix_b"] * g[:, None], f"{tag}.mix_b_eff")
        delta = ov.opset13.matmul(ov.opset13.matmul(u, ma, False, True), mb, False, True)
        out = ov.opset13.add(ov.opset13.multiply(xf, self._const_f16(ov, (1.0 + dk).reshape(1, 1, -1), f"{tag}.one_plus_dk")), delta)
        out.set_friendly_name(f"{tag}.out")
        return out.output(0)

    def _build_lora_f16(self, ov, x_f16, la: np.ndarray, lb_eff: np.ndarray, tag: str):
        h = ov.opset13.matmul(x_f16, self._const_f16(ov, la, f"{tag}.A"), False, True)
        out = ov.opset13.matmul(h, self._const_f16(ov, lb_eff, f"{tag}.B"), False, True)
        out.set_friendly_name(f"{tag}.delta")
        return out.output(0)

    def _build_qkv_delta_f16(self, ov, h_in, ln_w_out, weights, layer_prefix, is_global, lora_alpha, p_idx, rem_idx, tag):
        ln_w_3d = ov.opset13.reshape(self._to_f16(ov, ln_w_out), ov.opset13.constant(np.array([1, 1, 2816], dtype=np.int64)), False)
        x_f16 = self._rms_norm_f16(ov, h_in, ln_w_3d.output(0), f"{tag}.x_norm")
        dq = self._build_lora_f16(ov, x_f16, *fold_lora_ab_eff(weights, f"{layer_prefix}.self_attn.q_proj", lora_alpha, p_idx, rem_idx), f"{tag}.q")
        has_k = f"{layer_prefix}.self_attn.k_proj.lora_a" in weights
        if has_k:
            dk = self._build_lora_f16(ov, x_f16, *fold_lora_ab_eff(weights, f"{layer_prefix}.self_attn.k_proj", lora_alpha, p_idx, rem_idx), f"{tag}.k")
        else:
            # Frozen-Memory Multi-Hop L17: zero K delta (shape [B, M, 1024]) via slice+zero_mul (dynamic M!)
            k_slice = ov.opset13.slice(
                dq,
                ov.opset13.constant(np.array([0], dtype=np.int64)),
                ov.opset13.constant(np.array([1024], dtype=np.int64)),
                ov.opset13.constant(np.array([1], dtype=np.int64)),
                ov.opset13.constant(np.array([2], dtype=np.int64)),
            ).output(0)
            dk = ov.opset13.multiply(k_slice, self._const_f16(ov, np.array([0.0], dtype=np.float16), f"{tag}.k_zero")).output(0)
        if is_global:
            cat = ov.opset13.concat([dq, dk], axis=-1)
        else:
            dv = self._build_lora_f16(ov, x_f16, *fold_lora_ab_eff(weights, f"{layer_prefix}.self_attn.v_proj", lora_alpha, p_idx, rem_idx), f"{tag}.v")
            cat = ov.opset13.concat([dq, dk, dv], axis=-1)
        cat.set_friendly_name(f"{tag}.qkv_delta")
        return cat.output(0)

    def _build_gu_delta_f16(self, ov, packed_out, weights, layer_prefix, lora_alpha, p_idx, rem_idx, tag):
        x_mlp = ov.opset13.slice(
            packed_out,
            ov.opset13.constant(np.array([5632], dtype=np.int64)),
            ov.opset13.constant(np.array([8448], dtype=np.int64)),
            ov.opset13.constant(np.array([1], dtype=np.int64)),
            ov.opset13.constant(np.array([2], dtype=np.int64)),
        ).output(0)
        dg = self._build_lora_f16(ov, x_mlp, *fold_lora_ab_eff(weights, f"{layer_prefix}.mlp.gate_proj", lora_alpha, p_idx, rem_idx), f"{tag}.gate")
        du = self._build_lora_f16(ov, x_mlp, *fold_lora_ab_eff(weights, f"{layer_prefix}.mlp.up_proj", lora_alpha, p_idx, rem_idx), f"{tag}.up")
        cat = ov.opset13.concat([dg, du], axis=-1)
        cat.set_friendly_name(f"{tag}.gu_delta")
        return cat.output(0)

    @staticmethod
    def _copy_rt_precise(src_op, dst_op) -> None:
        srt = src_op.get_rt_info()
        drt = dst_op.get_rt_info()
        if "DisablePrecisionConversion_0" in drt:
            del drt["DisablePrecisionConversion_0"]
        for k in ("precise", "precise_0"):
            if k in srt:
                drt[k] = True

    @staticmethod
    def _make_kv_pair(ov, model, ref_rv_op, new_vid: str):
        vi = ov.op.util.VariableInfo()
        vi.data_shape = ref_rv_op.get_output_partial_shape(0)
        vi.data_type = ref_rv_op.get_output_element_type(0)
        vi.variable_id = new_vid
        var = ov.op.util.Variable(vi)
        rv = ov.opset13.read_value(var)
        rv.set_friendly_name(f"ReadValue_{new_vid}")
        asn = ov.opset13.assign(rv, var)
        asn.set_friendly_name(f"Assign_{new_vid}")
        model.add_variables([var])
        model.add_sinks([asn])
        return rv.output(0)

    def _clone_core_layer(
        self, ov, model, by_name, li, h_in, weights, step_i, p, p_idx, rem_idx, lora_alpha, *, l17_frozen_kv: bool
    ):
        tag = f"L{li}_p{p}"
        lp = f"core_steps.{step_i}.layer"
        cls_map = self._bundle["classes"]

        op_qkv = by_name[f"L{li}.rms_qkv_nr_osv32"]
        is_global = "Global" in op_qkv.get_type_name()
        qkv_ins = [op_qkv.input_value(i) for i in range(9)]
        qkv_delta = self._build_qkv_delta_f16(ov, h_in, qkv_ins[1], weights, lp, is_global, lora_alpha, p_idx, rem_idx, tag)
        new_qkv = (cls_map["qkv_gl"] if is_global else cls_map["qkv_sl"])([h_in] + qkv_ins[1:] + [qkv_delta])
        new_qkv.set_friendly_name(f"{tag}.rms_qkv_add")
        self._copy_rt_precise(op_qkv, new_qkv)

        if is_global:
            op_sk = by_name[f"L{li}.gqa8_splitk_ukv"]
            op_red = by_name[f"L{li}.gqa8_reduce"]
            if l17_frozen_kv:
                # Frozen-Memory Multi-Hop L17: share ONE zero-copy USM Parameter (kv_k_17, kv_v_17)
                # across Pass 0 (write) and Passes p >= 1 (read-only) — prevents OpenVINO ReadValue
                # multi-consumer buffer copies (which caused stale reads & 18 tok/s copy overhead!).
                rv_k = op_sk.input_value(2)
                rv_v = op_sk.input_value(3)
                new_sk = cls_map["gl_ro"]([new_qkv.output(0), op_sk.input_value(1), rv_k, rv_v, op_sk.input_value(4)])
                new_sk.set_friendly_name(f"{tag}.gqa8_splitk_ro")
            else:
                rv_k = self._make_kv_pair(ov, model, op_sk.input_value(2).get_node(), f"kv_k_{li}_p{p}")
                rv_v = self._make_kv_pair(ov, model, op_sk.input_value(3).get_node(), f"kv_v_{li}_p{p}")
                new_sk = op_sk.clone_with_new_inputs([new_qkv.output(0), op_sk.input_value(1), rv_k, rv_v, op_sk.input_value(4)])
                new_sk.set_friendly_name(f"{tag}.gqa8_splitk")
            self._copy_rt_precise(op_sk, new_sk)
            new_attn = op_red.clone_with_new_inputs([new_sk.output(0)])
            new_attn.set_friendly_name(f"{tag}.gqa8_reduce")
            self._copy_rt_precise(op_red, new_attn)
        else:
            op_att = by_name[f"L{li}.attn_v2_ip"]
            rv_k = self._make_kv_pair(ov, model, op_att.input_value(2).get_node(), f"kv_k_{li}_p{p}")
            rv_v = self._make_kv_pair(ov, model, op_att.input_value(3).get_node(), f"kv_v_{li}_p{p}")
            new_attn = op_att.clone_with_new_inputs([new_qkv.output(0), op_att.input_value(1), rv_k, rv_v])
            new_attn.set_friendly_name(f"{tag}.attn_v2_ip")
            self._copy_rt_precise(op_att, new_attn)

        op_o = by_name[f"L{li}.o_i8_osv32"]
        new_o_base = op_o.clone_with_new_inputs([new_attn.output(0), op_o.input_value(1), op_o.input_value(2)])
        new_o_base.set_friendly_name(f"{tag}.o_base")
        self._copy_rt_precise(op_o, new_o_base)
        new_o = ov.opset13.add(new_o_base.output(0), self._build_lora_f16(ov, new_attn.output(0), *fold_lora_ab_eff(weights, f"{lp}.self_attn.o_proj", lora_alpha, p_idx, rem_idx), f"{tag}.o_lora"))
        new_o.set_friendly_name(f"{tag}.o_add")

        op_p3 = by_name[f"L{li}.post_attn_pack3"]
        new_p3 = op_p3.clone_with_new_inputs([new_o.output(0), h_in, op_p3.input_value(2), op_p3.input_value(3), op_p3.input_value(4)])
        new_p3.set_friendly_name(f"{tag}.post_attn_pack3")
        self._copy_rt_precise(op_p3, new_p3)

        op_mgu = by_name[f"L{li}.mgu_geglu"]
        gu_delta = self._build_gu_delta_f16(ov, new_p3.output(0), weights, lp, lora_alpha, p_idx, rem_idx, tag)
        new_mgu = cls_map["mgu"]([new_p3.output(0), op_mgu.input_value(1), op_mgu.input_value(2), op_mgu.input_value(3), gu_delta])
        new_mgu.set_friendly_name(f"{tag}.mgu_geglu_add")
        self._copy_rt_precise(op_mgu, new_mgu)

        op_pf = by_name[f"L{li}.post_ffn"]
        op_md = op_pf.input_value(0).get_node()
        new_md_base = op_md.clone_with_new_inputs([new_mgu.output(0)] + [op_md.input_value(i) for i in range(1, op_md.get_input_size())])
        new_md_base.set_friendly_name(f"{tag}.md_base")
        self._copy_rt_precise(op_md, new_md_base)
        new_md = ov.opset13.add(new_md_base.output(0), self._build_lora_f16(ov, new_mgu.output(0), *fold_lora_ab_eff(weights, f"{lp}.mlp.down_proj", lora_alpha, p_idx, rem_idx), f"{tag}.md_lora"))
        new_md.set_friendly_name(f"{tag}.md_add")

        op_rmv = by_name[f"L{li}.router_mv"]
        r_la, r_lb = fold_lora_ab_eff(weights, f"{lp}.router.proj", lora_alpha, p_idx, rem_idx)
        new_rmv = cls_map["router"]([new_p3.output(0), op_rmv.input_value(1), op_rmv.input_value(2), self._const_f16(ov, r_la, f"{tag}.router_la"), self._const_f16(ov, r_lb, f"{tag}.router_lb")])
        new_rmv.set_friendly_name(f"{tag}.router_mv_add")
        self._copy_rt_precise(op_rmv, new_rmv)

        op_top8 = by_name[f"L{li}.router_top8"]
        new_top8 = op_top8.clone_with_new_inputs([new_rmv.output(0), op_top8.input_value(1)])
        new_top8.set_friendly_name(f"{tag}.router_top8")
        self._copy_rt_precise(op_top8, new_top8)

        op_moe_down = op_pf.input_value(1).get_node()
        op_moe_gu = op_moe_down.input_value(0).get_node()
        op_tb = op_moe_gu.input_value(op_moe_gu.get_input_size() - 1).get_node()
        new_tb = op_tb.clone_with_new_inputs([new_top8.output(0)])
        new_tb.set_friendly_name(f"{tag}.moe_tilebuild")
        self._copy_rt_precise(op_tb, new_tb)

        gu_ins = [new_p3.output(0), new_top8.output(0)] + [op_moe_gu.input_value(i) for i in range(2, op_moe_gu.get_input_size() - 1)] + [new_tb.output(0)]
        new_moe_gu = op_moe_gu.clone_with_new_inputs(gu_ins)
        new_moe_gu.set_friendly_name(f"{tag}.moe_gu")
        self._copy_rt_precise(op_moe_gu, new_moe_gu)

        mdown_ins = [new_moe_gu.output(0), new_top8.output(0)] + [op_moe_down.input_value(i) for i in range(2, op_moe_down.get_input_size())]
        new_moe_down = op_moe_down.clone_with_new_inputs(mdown_ins)
        new_moe_down.set_friendly_name(f"{tag}.moe_down")
        self._copy_rt_precise(op_moe_down, new_moe_down)

        pf_ins = [new_md.output(0), new_moe_down.output(0), new_p3.output(0)] + [op_pf.input_value(i) for i in range(3, op_pf.get_input_size())]
        new_pf = op_pf.clone_with_new_inputs(pf_ins)
        new_pf.set_friendly_name(f"{tag}.post_ffn")
        self._copy_rt_precise(op_pf, new_pf)
        return new_pf.output(0)

    def _attach_coda_lora(self, ov, by_name, li, weights, coda_i, lora_alpha, coda_scale_f16=None) -> None:
        tag = f"L{li}_coda"
        lp = f"coda.{coda_i}"
        cls_map = self._bundle["classes"]

        def _scale3d(out_val, name_s):
            if coda_scale_f16 is None:
                return out_val
            s3 = ov.opset13.reshape(coda_scale_f16, ov.opset13.constant(np.array([1, 1, 1], dtype=np.int64)), False)
            m = ov.opset13.multiply(out_val, s3.output(0))
            m.set_friendly_name(name_s)
            return m.output(0)

        def _scale2d(out_val, name_s):
            if coda_scale_f16 is None:
                return out_val
            s2 = ov.opset13.reshape(coda_scale_f16, ov.opset13.constant(np.array([1, 1], dtype=np.int64)), False)
            m = ov.opset13.multiply(out_val, s2.output(0))
            m.set_friendly_name(name_s)
            return m.output(0)

        op_qkv = by_name[f"L{li}.rms_qkv_nr_osv32"]
        is_global = "Global" in op_qkv.get_type_name()
        qkv_ins = [op_qkv.input_value(i) for i in range(9)]
        qkv_delta = _scale3d(
            self._build_qkv_delta_f16(ov, qkv_ins[0], qkv_ins[1], weights, lp, is_global, lora_alpha, None, None, tag),
            f"{tag}.qkv_scale",
        )
        new_qkv = (cls_map["qkv_gl"] if is_global else cls_map["qkv_sl"])(qkv_ins + [qkv_delta])
        new_qkv.set_friendly_name(f"{tag}.rms_qkv_add")
        self._copy_rt_precise(op_qkv, new_qkv)
        op_qkv.output(0).replace(new_qkv.output(0))

        op_o = by_name[f"L{li}.o_i8_osv32"]
        o_targets = list(op_o.output(0).get_target_inputs())
        o_delta = _scale3d(
            self._build_lora_f16(ov, op_o.input_value(0), *fold_lora_ab_eff(weights, f"{lp}.self_attn.o_proj", lora_alpha, None, None), f"{tag}.o_lora"),
            f"{tag}.o_scale",
        )
        new_o = ov.opset13.add(op_o.output(0), o_delta)
        new_o.set_friendly_name(f"{tag}.o_add")
        for ti in o_targets:
            ti.replace_source_output(new_o.output(0))

        op_mgu = by_name[f"L{li}.mgu_geglu"]
        gu_delta = _scale3d(
            self._build_gu_delta_f16(ov, op_mgu.input_value(0), weights, lp, lora_alpha, None, None, tag),
            f"{tag}.gu_scale",
        )
        new_mgu = cls_map["mgu"]([op_mgu.input_value(0), op_mgu.input_value(1), op_mgu.input_value(2), op_mgu.input_value(3), gu_delta])
        new_mgu.set_friendly_name(f"{tag}.mgu_geglu_add")
        self._copy_rt_precise(op_mgu, new_mgu)
        op_mgu.output(0).replace(new_mgu.output(0))

        op_pf = by_name[f"L{li}.post_ffn"]
        op_md = op_pf.input_value(0).get_node()
        md_targets = list(op_md.output(0).get_target_inputs())
        md_delta = _scale3d(
            self._build_lora_f16(ov, op_md.input_value(0), *fold_lora_ab_eff(weights, f"{lp}.mlp.down_proj", lora_alpha, None, None), f"{tag}.md_lora"),
            f"{tag}.md_scale",
        )
        new_md = ov.opset13.add(op_md.output(0), md_delta)
        new_md.set_friendly_name(f"{tag}.md_add")
        for ti in md_targets:
            ti.replace_source_output(new_md.output(0))

        op_rmv = by_name[f"L{li}.router_mv"]
        r_la, r_lb = fold_lora_ab_eff(weights, f"{lp}.router.proj", lora_alpha, None, None)
        r_lb_node = _scale2d(self._const_f16(ov, r_lb, f"{tag}.router_lb"), f"{tag}.router_scale")
        new_rmv = cls_map["router"]([op_rmv.input_value(0), op_rmv.input_value(1), op_rmv.input_value(2), self._const_f16(ov, r_la, f"{tag}.router_la"), r_lb_node])
        new_rmv.set_friendly_name(f"{tag}.router_mv_add")
        self._copy_rt_precise(op_rmv, new_rmv)
        op_rmv.output(0).replace(new_rmv.output(0))

    def apply(
        self,
        model: Any,
        ckpt_path: str | Path,
        *,
        num_passes: int = 3,
        core_start: int = 12,
        core_end: int = 18,
        lora_alpha: float = 32.0,
        coda_lora_layers: int = 6,
        zero_ablate: bool = False,
        l17_frozen_kv: bool | None = None,
    ):
        """Rewrite an OpenVINO ov.Model in-memory (call AFTER s9.pin_f32_ops)."""
        import openvino as ov

        if num_passes < 2:
            raise ValueError("num_passes must be >= 2 (use stock model directly for T=1)")

        weights, meta = load_safetensors_f32(ckpt_path)
        if l17_frozen_kv is None:
            l17_step = core_end - 1 - core_start
            l17_frozen_kv = (
                meta.get("l17_frozen_kv", "").lower() == "true"
                or f"core_steps.{l17_step}.layer.self_attn.k_proj.lora_a" not in weights
            )

        if zero_ablate:
            weights = {k: (np.ones_like(v) if k.endswith(".weight") else np.zeros_like(v)) for k, v in weights.items()}

        by_name = {op.get_friendly_name(): op for op in model.get_ordered_ops()}
        if l17_frozen_kv:
            # Expose L17 (core_end - 1) K/V as explicit zero-copy USM Parameters (identical to Sprint 9 L28/L29
            # expose_shared_kv) so Pass 0 writes and Passes p >= 1 read the exact same GPU USM buffer with
            # zero OpenVINO ReadValue copy/aliasing hazard!
            l17_idx = core_end - 1
            op_sk17 = by_name[f"L{l17_idx}.gqa8_splitk_ukv"]
            sinks_by_vid = {}
            for sink in list(model.get_sinks()):
                if sink.get_type_name() == "Assign":
                    sinks_by_vid[sink.get_variable_id()] = sink
            vars_by_vid = {v.get_info().variable_id: v for v in model.get_variables()}
            for port_i, pname in ((2, f"kv_k_{l17_idx}"), (3, f"kv_v_{l17_idx}")):
                rv_node = op_sk17.input_value(port_i).get_node()
                if rv_node.get_type_name() == "ReadValue":
                    vid = rv_node.get_variable_id()
                    p_kv = ov.opset13.parameter(rv_node.get_output_partial_shape(0), rv_node.get_output_element_type(0), name=pname)
                    p_kv.output(0).set_names({pname})
                    model.add_parameters([p_kv])
                    op_sk17.input(port_i).replace_source_output(p_kv.output(0))
                    if vid in sinks_by_vid:
                        model.remove_sink(sinks_by_vid[vid])
                    if vid in vars_by_vid:
                        model.remove_variable(vars_by_vid[vid])
            by_name = {op.get_friendly_name(): op for op in model.get_ordered_ops()}

        anchor = by_name[f"L{core_start - 1}.post_ffn"].output(0)
        s0 = by_name[f"L{core_end - 1}.post_ffn"].output(0)
        coda_entry_targets = list(s0.get_target_inputs())

        core_outs = [s0]
        m_prev = s0
        for p in range(1, num_passes):
            p_idx = p - 1
            rem_idx = num_passes - 1 - p
            x = self._build_workspace_entry(ov, anchor, m_prev, weights, p_idx, rem_idx, tag=f"ws_p{p}")
            for step_i, li in enumerate(range(core_start, core_end)):
                mixed = self._build_cross_pass_mixer(ov, x, m_prev, weights, step_i, p_idx, rem_idx, tag=f"mix_L{li}_p{p}")
                x = self._clone_core_layer(
                    ov, model, by_name, li, mixed, weights, step_i, p, p_idx, rem_idx, lora_alpha, l17_frozen_kv=l17_frozen_kv
                )
            core_outs.append(x)
            m_prev = x

        p_omega = ov.opset13.parameter(ov.PartialShape([1]), ov.Type.f32, name="loop_omega")
        p_omega.output(0).set_names({"loop_omega"})
        model.add_parameters([p_omega])

        mf = self._to_f16(ov, core_outs[-1])
        rf = self._to_f16(ov, core_outs[-2])
        omega_3d = ov.opset13.reshape(self._to_f16(ov, p_omega.output(0)), ov.opset13.constant(np.array([1, 1, 1], dtype=np.int64)), False)
        extrap = ov.opset13.add(mf, ov.opset13.multiply(omega_3d.output(0), ov.opset13.subtract(mf, rf)))
        h_cd = self._rms_match_f16(ov, extrap.output(0), mf, "loop_cd.rms_match")

        for ti in coda_entry_targets:
            ti.replace_source_output(h_cd)

        coda_start = 30 - coda_lora_layers
        for ci, li in enumerate(range(coda_start, 30)):
            self._attach_coda_lora(ov, by_name, li, weights, ci, lora_alpha)

        model.validate_nodes_and_infer_types()
        print(
            f"[multihop-ov] applied T={num_passes} (core L{core_start}..L{core_end - 1}, coda L{coda_start}..L29, "
            f"l17_frozen_kv={l17_frozen_kv}, zero_ablate={zero_ablate}, kv_vars={len(model.get_variables())}, "
            f"total_ops={len(model.get_ordered_ops())})",
            flush=True,
        )
        return model
