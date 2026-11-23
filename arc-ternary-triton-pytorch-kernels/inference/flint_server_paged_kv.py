"""Memory-stable paged-KV batch server for FlintRTLoraFast (run3 LoRA adapters on phase-2 GGUF).

Features:
1. Fixed-size paged KV pool (--kv-pool-mb, e.g. 1024/2048) with 128-token pages for the 14 global
   layers; 35 sliding-window layers use fixed 513-token ring buffers per batch slot.
   Zero dynamic cl.Buffer allocations during serving; queued requests wait if pool is full.
2. Quantized KV cache (--kv-dtype {fp16,u8,u4}, --kv-quant-mode {kivi,kivi_r128,pertok_r128,pertok}):
   - kivi (default): KIVI-style per-channel per-page asymmetric float2 (scale, min) for NoPE K
     (partially-filled current page kept in fp16 until completion, then sealed per-channel into
     the paged pool), V per-token per-16-dim asymmetric half2 (scale, min).
   - kivi_r128: KIVI per-channel K + per-token per-16-dim V, plus a fixed 128-token fp16 residual
     ring window per batch slot for both K and V (last 128 tokens stay exact fp16).
   - pertok_r128: per-token per-16-dim K & V plus last-128-token fp16 residual ring window.
   - pertok: per-token per-16-dim K & V without fp16 residual window.
3. Configurable batch size (--batch, default 4; e.g. 2/4/6) with register-scalarized batch GEMV
   kernels and wedge fixes (per-slot & step_batch exception isolation, worker-liveness wait loop,
   GET /health).
"""
import argparse
import collections
import sys
import threading
import time
from http.server import ThreadingHTTPServer

import numpy as np

sys.path.insert(0, r"E:\bench_data")
sys.path.insert(0, r"E:\flint_train")
sys.path.insert(0, r"E:\flint_ov\server")

import flint_rt as F
import flint_server as FS
from flint_rt_lora_fast import FlintRTLoraFast

LORA_NPZ = r"E:\bench_data\run3_lora.npz"
END_THINK_ID = 150007
PAGE_SIZE = 128
N_GLOBAL_LAYERS = 14


def _make_gemv_bn_src(B: int) -> str:
    """Generate batch-B GEMV kernels with explicit scalar registers (acc0..acc{B-1}, x0..x{B-1}, inv0..inv{B-1})
    matching GEMV_B4_SRC codegen so Intel IGC never spills private arrays acc[B]/xv[B] to scratch memory."""
    bs = range(B)
    acc_decl = ", ".join(f"acc{b} = 0.0f" for b in bs)
    norm_s0 = "\n".join(
        f"    {{ float s0 = 0.0f; for (int i = tid; i < 2048; i += 16 * KS) {{ const float v = xr[{b} * 2048 + i]; s0 += v * v; }} "
        f"s0 = sub_group_reduce_add(s0); if (lane == 0) rs[{b}][ks] = s0; }}"
        for b in bs
    )
    norm_inv = "\n".join(
        f"    float inv{b}; {{\n"
        f"        float tot = 0.0f;\n"
        f"        #pragma unroll\n"
        f"        for (int k = 0; k < KS; ++k) tot += rs[{b}][k];\n"
        f"        inv{b} = rsqrt(tot / 2048.0f + 1e-6f);\n"
        f"    }}"
        for b in bs
    )
    x_norm_loads = "\n".join(
        f"        const float x{b} = xr[{b} * 2048 + idx] * inv{b} * nwv;" for b in bs
    )
    x_half_loads = "\n".join(
        f"        const float x{b} = (float)x[{b} * K + idx];" for b in bs
    )
    x_glu_loads = "\n".join(
        f"        const float g{b} = (float)gu[{b} * gu_stride + idx]; "
        f"const float x{b} = g{b} / (1.0f + exp(-g{b})) * (float)gu[{b} * gu_stride + n + idx];"
        for b in bs
    )
    f16_fmas = "\n".join(
        f"            acc{b} += w0 * intel_sub_group_shuffle(x{b}, 2 * i) + w1 * intel_sub_group_shuffle(x{b}, 2 * i + 1);"
        for b in bs
    )
    red_stores = " ".join(f"red[{b}][ks][lane] = acc{b};" for b in bs)
    epilogue_half = "\n".join(
        f"        {{\n"
        f"            float t = 0.0f;\n"
        f"            #pragma unroll\n"
        f"            for (int k = 0; k < KS; ++k) t += red[{b}][k][lane];\n"
        f"            y[{b} * N + row] = (half)t;\n"
        f"        }}"
        for b in bs
    )
    epilogue_acc = "\n".join(
        f"        {{\n"
        f"            float t = 0.0f;\n"
        f"            #pragma unroll\n"
        f"            for (int k = 0; k < KS; ++k) t += red[{b}][k][lane];\n"
        f"            y[{b} * N + row] += t;\n"
        f"        }}"
        for b in bs
    )
    epilogue_glu_add = "\n".join(
        f"        {{\n"
        f"            float t = 0.0f;\n"
        f"            #pragma unroll\n"
        f"            for (int k = 0; k < KS; ++k) t += red[{b}][k][lane];\n"
        f"            y[{b} * 2048 + row] += t + (do_add ? add[{b} * 2048 + row] : 0.0f);\n"
        f"        }}"
        for b in bs
    )
    q41_body = "\n".join(
        f"        {{\n"
        f"            const float x0 = xr[{b} * 2048 + i0] * inv{b} * nw0;\n"
        f"            const float x1 = xr[{b} * 2048 + i1] * inv{b} * nw1;\n"
        f"            const float sx = sub_group_reduce_add(x0 + x1);\n"
        f"            float s = 0.0f;\n"
        f"            #pragma unroll\n"
        f"            for (int k = 0; k < 4; ++k) {{\n"
        f"                #pragma unroll\n"
        f"                for (int bb = 0; bb < 4; ++bb) {{\n"
        f"                    const int j = k * 4 + bb;\n"
        f"                    s += (float)((u[k] >> (8 * bb)) & 15u) * intel_sub_group_shuffle(x0, j)\n"
        f"                       + (float)((u[k] >> (8 * bb + 4)) & 15u) * intel_sub_group_shuffle(x1, j);\n"
        f"                }}\n"
        f"            }}\n"
        f"            acc{b} += dv * s + mv * sx;\n"
        f"        }}"
        for b in bs
    )

    return f"""
#pragma OPENCL EXTENSION cl_khr_fp16 : enable

__attribute__((reqd_work_group_size(16, KS, 1))) __attribute__((intel_reqd_sub_group_size(16)))
__kernel void gemv_f16_norm_bn(const __global uint* restrict w, const __global float* restrict xr,
                               const __global float* restrict nw, __global half* restrict y,
                               const int K16, const int N) {{
    __local float rs[{B}][KS];
    __local float red[{B}][KS][16];
    const int lane = get_local_id(0), ks = get_local_id(1), nb = get_group_id(0), tid = ks * 16 + lane;
{norm_s0}
    barrier(CLK_LOCAL_MEM_FENCE);
{norm_inv}
    const int k0 = (K16 * ks) / KS, k1 = (K16 * (ks + 1)) / KS;
    float {acc_decl};
    for (int k16 = k0; k16 < k1; ++k16) {{
        const int idx = k16 * 16 + lane;
        const float nwv = nw[idx];
{x_norm_loads}
        const size_t blk16 = (size_t)nb * K16 + k16;
        const uint4 v0 = intel_sub_group_block_read4(w + (blk16 * 2) * 64);
        const uint4 v1 = intel_sub_group_block_read4(w + (blk16 * 2 + 1) * 64);
        const uint u[8] = {{v0.s0, v0.s1, v0.s2, v0.s3, v1.s0, v1.s1, v1.s2, v1.s3}};
        #pragma unroll
        for (int i = 0; i < 8; ++i) {{
            const half2 h2 = as_half2(u[i]);
            const float w0 = (float)h2.x, w1 = (float)h2.y;
{f16_fmas}
        }}
    }}
    {red_stores}
    barrier(CLK_LOCAL_MEM_FENCE);
    if (ks == 0) {{
        const int row = nb * 16 + lane;
{epilogue_half}
    }}
}}

__attribute__((reqd_work_group_size(16, KS, 1))) __attribute__((intel_reqd_sub_group_size(16)))
__kernel void gemv_f16_bn(const __global uint* restrict w, const __global half* restrict x,
                          __global half* restrict y, const int K16, const int N) {{
    const int lane = get_local_id(0), ks = get_local_id(1), nb = get_group_id(0);
    const int K = K16 * 16;
    const int k0 = (K16 * ks) / KS, k1 = (K16 * (ks + 1)) / KS;
    float {acc_decl};
    for (int k16 = k0; k16 < k1; ++k16) {{
        const int idx = k16 * 16 + lane;
{x_half_loads}
        const size_t blk16 = (size_t)nb * K16 + k16;
        const uint4 v0 = intel_sub_group_block_read4(w + (blk16 * 2) * 64);
        const uint4 v1 = intel_sub_group_block_read4(w + (blk16 * 2 + 1) * 64);
        const uint u[8] = {{v0.s0, v0.s1, v0.s2, v0.s3, v1.s0, v1.s1, v1.s2, v1.s3}};
        #pragma unroll
        for (int i = 0; i < 8; ++i) {{
            const half2 h2 = as_half2(u[i]);
            const float w0 = (float)h2.x, w1 = (float)h2.y;
{f16_fmas}
        }}
    }}
    __local float red[{B}][KS][16];
    {red_stores}
    barrier(CLK_LOCAL_MEM_FENCE);
    if (ks == 0) {{
        const int row = nb * 16 + lane;
{epilogue_half}
    }}
}}

__attribute__((reqd_work_group_size(16, KS, 1))) __attribute__((intel_reqd_sub_group_size(16)))
__kernel void gemv_f16_acc_bn(const __global uint* restrict w, const __global half* restrict x,
                              __global float* restrict y, const int K16, const int N) {{
    const int lane = get_local_id(0), ks = get_local_id(1), nb = get_group_id(0);
    const int K = K16 * 16;
    const int k0 = (K16 * ks) / KS, k1 = (K16 * (ks + 1)) / KS;
    float {acc_decl};
    for (int k16 = k0; k16 < k1; ++k16) {{
        const int idx = k16 * 16 + lane;
{x_half_loads}
        const size_t blk16 = (size_t)nb * K16 + k16;
        const uint4 v0 = intel_sub_group_block_read4(w + (blk16 * 2) * 64);
        const uint4 v1 = intel_sub_group_block_read4(w + (blk16 * 2 + 1) * 64);
        const uint u[8] = {{v0.s0, v0.s1, v0.s2, v0.s3, v1.s0, v1.s1, v1.s2, v1.s3}};
        #pragma unroll
        for (int i = 0; i < 8; ++i) {{
            const half2 h2 = as_half2(u[i]);
            const float w0 = (float)h2.x, w1 = (float)h2.y;
{f16_fmas}
        }}
    }}
    __local float red[{B}][KS][16];
    {red_stores}
    barrier(CLK_LOCAL_MEM_FENCE);
    if (ks == 0) {{
        const int row = nb * 16 + lane;
{epilogue_acc}
    }}
}}

__attribute__((reqd_work_group_size(16, KS, 1))) __attribute__((intel_reqd_sub_group_size(16)))
__kernel void gemv_f16_acc_glu_add_bn(const __global uint* restrict w, const __global half* restrict gu,
                                      __global float* restrict y, const int K16, const int n,
                                      const __global float* restrict add, const int do_add) {{
    const int lane = get_local_id(0), ks = get_local_id(1), nb = get_group_id(0);
    const int gu_stride = 2 * n;
    const int k0 = (K16 * ks) / KS, k1 = (K16 * (ks + 1)) / KS;
    float {acc_decl};
    for (int k16 = k0; k16 < k1; ++k16) {{
        const int idx = k16 * 16 + lane;
{x_glu_loads}
        const size_t blk16 = (size_t)nb * K16 + k16;
        const uint4 v0 = intel_sub_group_block_read4(w + (blk16 * 2) * 64);
        const uint4 v1 = intel_sub_group_block_read4(w + (blk16 * 2 + 1) * 64);
        const uint u[8] = {{v0.s0, v0.s1, v0.s2, v0.s3, v1.s0, v1.s1, v1.s2, v1.s3}};
        #pragma unroll
        for (int i = 0; i < 8; ++i) {{
            const half2 h2 = as_half2(u[i]);
            const float w0 = (float)h2.x, w1 = (float)h2.y;
{f16_fmas}
        }}
    }}
    __local float red[{B}][KS][16];
    {red_stores}
    barrier(CLK_LOCAL_MEM_FENCE);
    if (ks == 0) {{
        const int row = nb * 16 + lane;
{epilogue_glu_add}
    }}
}}

__attribute__((reqd_work_group_size(16, KS, 1))) __attribute__((intel_reqd_sub_group_size(16)))
__kernel void gemv_q41_norm_bn(const __global uint* restrict w, const __global half* restrict d,
                               const __global half* restrict m, const __global float* restrict xr,
                               const __global float* restrict nw, __global half* restrict y,
                               const int G, const int N) {{
    __local float rs[{B}][KS];
    __local float red[{B}][KS][16];
    const int lane = get_local_id(0), ks = get_local_id(1), nb = get_group_id(0), tid = ks * 16 + lane;
{norm_s0}
    barrier(CLK_LOCAL_MEM_FENCE);
{norm_inv}
    const int g0 = (G * ks) / KS, g1 = (G * (ks + 1)) / KS;
    float {acc_decl};
    for (int g = g0; g < g1; ++g) {{
        const size_t blk = (size_t)nb * G + g;
        const uint4 v = intel_sub_group_block_read4(w + blk * 64);
        const int i0 = g * 32 + lane, i1 = g * 32 + 16 + lane;
        const float nw0 = nw[i0], nw1 = nw[i1];
        const float dv = (float)d[blk * 16 + lane], mv = (float)m[blk * 16 + lane];
        const uint u[4] = {{v.s0, v.s1, v.s2, v.s3}};
{q41_body}
    }}
    {red_stores}
    barrier(CLK_LOCAL_MEM_FENCE);
    if (ks == 0) {{
        const int row = nb * 16 + lane;
{epilogue_half}
    }}
}}
"""


PAGED_KV_SRC = r"""
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#define CH 64
#define PAGE_SIZE 128
#define N_GLOBAL 14

inline float pkv_wg_sum(float v, __local float* tmp) {
    v = sub_group_reduce_add(v);
    if (get_sub_group_local_id() == 0) tmp[get_sub_group_id()] = v;
    barrier(CLK_LOCAL_MEM_FENCE);
    float t = 0.0f;
    for (uint i = 0; i < get_num_sub_groups(); ++i) t += tmp[i];
    barrier(CLK_LOCAL_MEM_FENCE);
    return t;
}

inline float pkv_wg_max(float v, __local float* tmp) {
    v = sub_group_reduce_max(v);
    if (get_sub_group_local_id() == 0) tmp[get_sub_group_id()] = v;
    barrier(CLK_LOCAL_MEM_FENCE);
    float t = -INFINITY;
    for (uint i = 0; i < get_num_sub_groups(); ++i) t = fmax(t, tmp[i]);
    barrier(CLK_LOCAL_MEM_FENCE);
    return t;
}

inline float pkv_wg_min(float v, __local float* tmp) {
    v = sub_group_reduce_min(v);
    if (get_sub_group_local_id() == 0) tmp[get_sub_group_id()] = v;
    barrier(CLK_LOCAL_MEM_FENCE);
    float t = INFINITY;
    for (uint i = 0; i < get_num_sub_groups(); ++i) t = fmin(t, tmp[i]);
    barrier(CLK_LOCAL_MEM_FENCE);
    return t;
}

/* Safe wrapper around attn_part_kv for sliding layers when pos < 0 (inactive batch slot) */
__kernel __attribute__((reqd_work_group_size(64, 1, 1)))
void attn_part_kv_safe(const __global half* qkv, const __global long* posp, __global half* kc, __global half* vc,
                       const __global float* qnw, const __global float* knw, const __global float* invf,
                       __global float* part, const int nslot, const int win, const int rope, const int nsplit) {
    __local float qs[128], kcur[128], vcur[128], red[64], pk[64];
    const int t = get_local_id(0), h = get_group_id(0), sp = get_group_id(1), g = h / 8;
    const long pos = posp[0];
    __global float* P = part + ((size_t)h * nsplit + sp) * 130;
    if (pos < 0) {
        if (t == 0) { P[0] = -INFINITY; P[1] = 0.0f; }
        P[2 + t] = 0.0f; P[66 + t] = 0.0f;
        return;
    }
    long start = win ? pos - (win - 1) : 0;
    if (start < 0) start = 0;
    const int nv = (int)(pos - start) + 1, s0 = sp * CH;
    if (s0 >= nv) {
        if (t == 0) { P[0] = -INFINITY; P[1] = 0.0f; }
        P[2 + t] = 0.0f; P[66 + t] = 0.0f;
    } else {
        const int is_cur = (nv - 1 < s0 + CH);
        float a = (float)qkv[h * 128 + t], b = (float)qkv[h * 128 + 64 + t];
        const float rq = rsqrt(pkv_wg_sum(a * a + b * b, red) / 128.0f + 1e-6f);
        a *= rq * qnw[t]; b *= rq * qnw[64 + t];
        float ang = 0.0f, c = 1.0f, sn = 0.0f;
        if (rope) { ang = (float)pos * invf[t]; c = cos(ang); sn = sin(ang); }
        qs[t] = a * c - b * sn; qs[64 + t] = b * c + a * sn;
        if (is_cur) {
            float ka = (float)qkv[4096 + g * 128 + t], kb = (float)qkv[4096 + g * 128 + 64 + t];
            const float rk = rsqrt(pkv_wg_sum(ka * ka + kb * kb, red) / 128.0f + 1e-6f);
            ka *= rk * knw[t]; kb *= rk * knw[64 + t];
            kcur[t] = ka * c - kb * sn; kcur[64 + t] = kb * c + ka * sn;
            vcur[t] = (float)qkv[4608 + g * 128 + t]; vcur[64 + t] = (float)qkv[4608 + g * 128 + 64 + t];
            if ((h & 7) == 0) {
                const int slot = win ? (int)(pos % win) : (int)pos;
                const size_t base = ((size_t)g * nslot + slot) * 128;
                kc[base + t] = (half)kcur[t]; kc[base + 64 + t] = (half)kcur[64 + t];
                vc[base + t] = (half)vcur[t]; vc[base + 64 + t] = (half)vcur[64 + t];
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        const int s = s0 + t;
        float sc = -INFINITY;
        if (s < nv - 1) {
            const int slot = win ? (int)((start + s) % win) : s;
            const __global half* kr = kc + ((size_t)g * nslot + slot) * 128;
            float acc = 0.0f;
            for (int d = 0; d < 128; d += 8) {
                const float8 k8 = convert_float8(vload8(0, kr + d));
                acc += k8.s0 * qs[d] + k8.s1 * qs[d + 1] + k8.s2 * qs[d + 2] + k8.s3 * qs[d + 3]
                     + k8.s4 * qs[d + 4] + k8.s5 * qs[d + 5] + k8.s6 * qs[d + 6] + k8.s7 * qs[d + 7];
            }
            sc = acc * 0.08838834764831845f;
        } else if (s == nv - 1) {
            float acc = 0.0f;
            for (int d = 0; d < 128; ++d) acc += qs[d] * kcur[d];
            sc = acc * 0.08838834764831845f;
        }
        const float m = pkv_wg_max(sc, red);
        const float e = (s < nv) ? exp(sc - m) : 0.0f;
        pk[t] = e;
        const float lsum = pkv_wg_sum(e, red);
        const int n = min(CH, nv - s0);
        float a0 = 0.0f, a1 = 0.0f;
        for (int kk = 0; kk < n; ++kk) {
            const int si = s0 + kk;
            if (si == nv - 1) { a0 += pk[kk] * vcur[t]; a1 += pk[kk] * vcur[64 + t]; }
            else {
                const int slot = win ? (int)((start + si) % win) : si;
                const __global half* vr = vc + ((size_t)g * nslot + slot) * 128;
                a0 += pk[kk] * (float)vr[t];
                a1 += pk[kk] * (float)vr[64 + t];
            }
        }
        if (t == 0) { P[0] = m; P[1] = lsum; }
        P[2 + t] = a0; P[66 + t] = a1;
    }
}

__kernel __attribute__((reqd_work_group_size(128, 1, 1)))
void attn_combine_safe(const __global float* part, const __global float* sinks, const __global long* posp,
                       __global half* out, const int win, const int nsplit) {
    const int d = get_local_id(0), h = get_group_id(0);
    const long pos = posp[0];
    if (pos < 0) {
        out[h * 128 + d] = (half)0.0f;
        return;
    }
    long start = win ? pos - (win - 1) : 0;
    if (start < 0) start = 0;
    const int nv = (int)(pos - start) + 1, ns = (nv + CH - 1) / CH;
    const __global float* P = part + (size_t)h * nsplit * 130;
    const float sink = sinks[h];
    float M = sink;
    for (int i = 0; i < ns; ++i) M = fmax(M, P[i * 130]);
    float L = exp(sink - M), acc = 0.0f;
    for (int i = 0; i < ns; ++i) {
        const float w = exp(P[i * 130] - M);
        L += P[i * 130 + 1] * w;
        acc += P[i * 130 + 2 + d] * w;
    }
    out[h * 128 + d] = (half)(acc / L);
}

/* ---------------- FP16 Paged Global Attention ---------------- */
__kernel __attribute__((reqd_work_group_size(64, 1, 1)))
void attn_part_kv_paged_f16(const __global half* qkv, const __global long* posp,
                            __global half* pool_k, __global half* pool_v,
                            const __global int* page_table,
                            const __global float* qnw, const __global float* knw, const __global float* invf,
                            __global float* part, const int g_layer, const int rope, const int nsplit) {
    __local float qs[128], kcur[128], vcur[128], red[64], pk[64];
    const int t = get_local_id(0), h = get_group_id(0), sp = get_group_id(1), g = h / 8;
    const long pos = posp[0];
    __global float* P = part + ((size_t)h * nsplit + sp) * 130;
    if (pos < 0) {
        if (t == 0) { P[0] = -INFINITY; P[1] = 0.0f; }
        P[2 + t] = 0.0f; P[66 + t] = 0.0f;
        return;
    }
    const int nv = (int)pos + 1, s0 = sp * CH;
    if (s0 >= nv) {
        if (t == 0) { P[0] = -INFINITY; P[1] = 0.0f; }
        P[2 + t] = 0.0f; P[66 + t] = 0.0f;
        return;
    }
    /* CH=64 divides PAGE_SIZE=128: every token in split sp shares one physical page */
    const int phys = page_table[sp >> 1];
    const int off0 = (sp & 1) * CH;
    const size_t kv_base0 = ((((size_t)phys * N_GLOBAL + (size_t)g_layer) * 4 + (size_t)g) * PAGE_SIZE + off0) * 128;
    const int is_cur = (nv - 1 < s0 + CH);
    float a = (float)qkv[h * 128 + t], b = (float)qkv[h * 128 + 64 + t];
    const float rq = rsqrt(pkv_wg_sum(a * a + b * b, red) / 128.0f + 1e-6f);
    a *= rq * qnw[t]; b *= rq * qnw[64 + t];
    float ang = 0.0f, c = 1.0f, sn = 0.0f;
    if (rope) { ang = (float)pos * invf[t]; c = cos(ang); sn = sin(ang); }
    qs[t] = a * c - b * sn; qs[64 + t] = b * c + a * sn;
    if (is_cur) {
        float ka = (float)qkv[4096 + g * 128 + t], kb = (float)qkv[4096 + g * 128 + 64 + t];
        const float rk = rsqrt(pkv_wg_sum(ka * ka + kb * kb, red) / 128.0f + 1e-6f);
        ka *= rk * knw[t]; kb *= rk * knw[64 + t];
        kcur[t] = ka * c - kb * sn; kcur[64 + t] = kb * c + ka * sn;
        vcur[t] = (float)qkv[4608 + g * 128 + t]; vcur[64 + t] = (float)qkv[4608 + g * 128 + 64 + t];
        if ((h & 7) == 0) {
            const size_t base = kv_base0 + (size_t)((int)pos - s0) * 128;
            pool_k[base + t] = (half)kcur[t]; pool_k[base + 64 + t] = (half)kcur[64 + t];
            pool_v[base + t] = (half)vcur[t]; pool_v[base + 64 + t] = (half)vcur[64 + t];
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const int s = s0 + t;
    float sc = -INFINITY;
    if (s < nv - 1) {
        const __global half* kr = pool_k + kv_base0 + (size_t)t * 128;
        float acc = 0.0f;
        for (int d = 0; d < 128; d += 8) {
            const float8 k8 = convert_float8(vload8(0, kr + d));
            acc += k8.s0 * qs[d] + k8.s1 * qs[d + 1] + k8.s2 * qs[d + 2] + k8.s3 * qs[d + 3]
                 + k8.s4 * qs[d + 4] + k8.s5 * qs[d + 5] + k8.s6 * qs[d + 6] + k8.s7 * qs[d + 7];
        }
        sc = acc * 0.08838834764831845f;
    } else if (s == nv - 1) {
        float acc = 0.0f;
        for (int d = 0; d < 128; ++d) acc += qs[d] * kcur[d];
        sc = acc * 0.08838834764831845f;
    }
    const float m = pkv_wg_max(sc, red);
    const float e = (s < nv) ? exp(sc - m) : 0.0f;
    pk[t] = e;
    const float lsum = pkv_wg_sum(e, red);
    const int n = min(CH, nv - s0);
    float a0 = 0.0f, a1 = 0.0f;
    for (int kk = 0; kk < n; ++kk) {
        const int si = s0 + kk;
        if (si == nv - 1) { a0 += pk[kk] * vcur[t]; a1 += pk[kk] * vcur[64 + t]; }
        else {
            const __global half* vr = pool_v + kv_base0 + (size_t)kk * 128;
            a0 += pk[kk] * (float)vr[t];
            a1 += pk[kk] * (float)vr[64 + t];
        }
    }
    if (t == 0) { P[0] = m; P[1] = lsum; }
    P[2 + t] = a0; P[66 + t] = a1;
}

__kernel __attribute__((reqd_work_group_size(64, 1, 1)))
void copy_prefill_to_paged_f16(const __global half* src_k, const __global half* src_v,
                               __global half* pool_k, __global half* pool_v,
                               const __global int* page_table, const int src_nslot,
                               const int n_tok, const int g_layer) {
    const int p_idx = get_group_id(0), g = get_group_id(1), t = get_local_id(0);
    const int phys = page_table[p_idx];
    const int tok0 = p_idx * PAGE_SIZE;
    const int count = min(PAGE_SIZE, n_tok - tok0);
    for (int i = 0; i < count; ++i) {
        const size_t so = ((size_t)g * src_nslot + (tok0 + i)) * 128;
        const size_t doff = ((((size_t)phys * N_GLOBAL + (size_t)g_layer) * 4 + (size_t)g) * PAGE_SIZE + i) * 128;
        pool_k[doff + t] = src_k[so + t];
        pool_k[doff + 64 + t] = src_k[so + 64 + t];
        pool_v[doff + t] = src_v[so + t];
        pool_v[doff + 64 + t] = src_v[so + 64 + t];
    }
}

/* ---------------- U8 Paged Global Attention (per-token per-16-dim asymmetric half2 + opt r128 fp16) ---------------- */
__kernel __attribute__((reqd_work_group_size(64, 1, 1)))
void attn_part_kv_paged_u8(const __global half* qkv, const __global long* posp,
                           const __global uchar* pool_k, const __global uchar* pool_v,
                           const __global half* scales,
                           const __global half* resid_k, const __global half* resid_v,
                           __global half* cur_kv,
                           const __global int* page_table,
                           const __global float* qnw, const __global float* knw, const __global float* invf,
                           __global float* part, const int g_layer, const int rope,
                           const int nsplit, const int resid_mode) {
    __local float qs[128], kcur[128], vcur[128], red[64], pk[64];
    const int t = get_local_id(0), h = get_group_id(0), sp = get_group_id(1), g = h / 8;
    const long pos = posp[0];
    __global float* P = part + ((size_t)h * nsplit + sp) * 130;
    if (pos < 0) {
        if (t == 0) { P[0] = -INFINITY; P[1] = 0.0f; }
        P[2 + t] = 0.0f; P[66 + t] = 0.0f;
        return;
    }
    const int nv = (int)pos + 1, s0 = sp * CH;
    if (s0 >= nv) {
        if (t == 0) { P[0] = -INFINITY; P[1] = 0.0f; }
        P[2 + t] = 0.0f; P[66 + t] = 0.0f;
        return;
    }
    const int phys = page_table[sp >> 1];
    const int off0 = (sp & 1) * CH;
    const size_t data_base0 = ((((size_t)phys * N_GLOBAL + (size_t)g_layer) * 4 + (size_t)g) * PAGE_SIZE + off0) * 128;
    const size_t km_base0 = (((((size_t)phys * N_GLOBAL + (size_t)g_layer) * 2) * 4 + (size_t)g) * PAGE_SIZE + off0) * 16;
    const size_t vm_base0 = (((((size_t)phys * N_GLOBAL + (size_t)g_layer) * 2 + 1) * 4 + (size_t)g) * PAGE_SIZE + off0) * 16;
    const size_t r_base0 = (((size_t)g_layer * 4 + (size_t)g) * PAGE_SIZE + off0) * 128;
    const int fp16_start = (resid_mode == 2) ? max(0, (int)pos - PAGE_SIZE) : nv;
    const int is_cur = (nv - 1 < s0 + CH);
    float a = (float)qkv[h * 128 + t], b = (float)qkv[h * 128 + 64 + t];
    const float rq = rsqrt(pkv_wg_sum(a * a + b * b, red) / 128.0f + 1e-6f);
    a *= rq * qnw[t]; b *= rq * qnw[64 + t];
    float ang = 0.0f, c = 1.0f, sn = 0.0f;
    if (rope) { ang = (float)pos * invf[t]; c = cos(ang); sn = sin(ang); }
    qs[t] = a * c - b * sn; qs[64 + t] = b * c + a * sn;
    if (is_cur) {
        float ka = (float)qkv[4096 + g * 128 + t], kb = (float)qkv[4096 + g * 128 + 64 + t];
        const float rk = rsqrt(pkv_wg_sum(ka * ka + kb * kb, red) / 128.0f + 1e-6f);
        ka *= rk * knw[t]; kb *= rk * knw[64 + t];
        kcur[t] = ka * c - kb * sn; kcur[64 + t] = kb * c + ka * sn;
        vcur[t] = (float)qkv[4608 + g * 128 + t]; vcur[64 + t] = (float)qkv[4608 + g * 128 + 64 + t];
        if ((h & 7) == 0) {
            cur_kv[g * 128 + t] = (half)kcur[t];
            cur_kv[g * 128 + 64 + t] = (half)kcur[64 + t];
            cur_kv[512 + g * 128 + t] = (half)vcur[t];
            cur_kv[512 + g * 128 + 64 + t] = (half)vcur[64 + t];
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const int s = s0 + t;
    float sc = -INFINITY;
    if (s < fp16_start && s < nv - 1) {
        const __global uchar* kr = pool_k + data_base0 + (size_t)t * 128;
        const __global half* ksc = scales + km_base0 + (size_t)t * 16;
        float acc = 0.0f;
        for (int grp = 0; grp < 8; ++grp) {
            const float ks = (float)ksc[grp * 2];
            const float km = (float)ksc[grp * 2 + 1];
            #pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const int d = grp * 16 + sub * 8;
                const float8 k8 = convert_float8(vload8(0, kr + d)) * ks + km;
                acc += k8.s0 * qs[d] + k8.s1 * qs[d + 1] + k8.s2 * qs[d + 2] + k8.s3 * qs[d + 3]
                     + k8.s4 * qs[d + 4] + k8.s5 * qs[d + 5] + k8.s6 * qs[d + 6] + k8.s7 * qs[d + 7];
            }
        }
        sc = acc * 0.08838834764831845f;
    } else if (s < nv - 1) {
        const __global half* kr = resid_k + r_base0 + (size_t)t * 128;
        float acc = 0.0f;
        for (int d = 0; d < 128; d += 8) {
            const float8 k8 = convert_float8(vload8(0, kr + d));
            acc += k8.s0 * qs[d] + k8.s1 * qs[d + 1] + k8.s2 * qs[d + 2] + k8.s3 * qs[d + 3]
                 + k8.s4 * qs[d + 4] + k8.s5 * qs[d + 5] + k8.s6 * qs[d + 6] + k8.s7 * qs[d + 7];
        }
        sc = acc * 0.08838834764831845f;
    } else if (s == nv - 1) {
        float acc = 0.0f;
        for (int d = 0; d < 128; ++d) acc += qs[d] * kcur[d];
        sc = acc * 0.08838834764831845f;
    }
    const float m = pkv_wg_max(sc, red);
    const float e = (s < nv) ? exp(sc - m) : 0.0f;
    pk[t] = e;
    const float lsum = pkv_wg_sum(e, red);
    const int n = min(CH, nv - s0);
    const int vgrp = t >> 4;
    float a0 = 0.0f, a1 = 0.0f;
    for (int kk = 0; kk < n; ++kk) {
        const int si = s0 + kk;
        if (si == nv - 1) { a0 += pk[kk] * vcur[t]; a1 += pk[kk] * vcur[64 + t]; }
        else if (si >= fp16_start) {
            const __global half* vr = resid_v + r_base0 + (size_t)kk * 128;
            a0 += pk[kk] * (float)vr[t];
            a1 += pk[kk] * (float)vr[64 + t];
        } else {
            const __global half* vsc = scales + vm_base0 + (size_t)kk * 16;
            const float vs_lo = (float)vsc[vgrp * 2];
            const float vm_lo = (float)vsc[vgrp * 2 + 1];
            const float vs_hi = (float)vsc[(vgrp + 4) * 2];
            const float vm_hi = (float)vsc[(vgrp + 4) * 2 + 1];
            const __global uchar* vr = pool_v + data_base0 + (size_t)kk * 128;
            a0 += pk[kk] * ((float)vr[t] * vs_lo + vm_lo);
            a1 += pk[kk] * ((float)vr[64 + t] * vs_hi + vm_hi);
        }
    }
    if (t == 0) { P[0] = m; P[1] = lsum; }
    P[2 + t] = a0; P[66 + t] = a1;
}

__kernel __attribute__((reqd_work_group_size(64, 1, 1))) __attribute__((intel_reqd_sub_group_size(16)))
void kv_store_paged_u8(const __global half* cur_kv, const __global long* posp,
                       __global uchar* pool_k, __global uchar* pool_v,
                       __global half* scales,
                       __global half* resid_k, __global half* resid_v,
                       const __global int* page_table, const int g_layer, const int resid_mode) {
    const int g = get_group_id(0), t = get_local_id(0);
    const long pos = posp[0];
    if (pos < 0) return;
    const int phys = page_table[(int)(pos >> 7)];
    const int off = (int)(pos & 127);
    const size_t koff = ((((size_t)phys * N_GLOBAL + (size_t)g_layer) * 4 + (size_t)g) * PAGE_SIZE + off) * 128;
    const size_t km_base = (((((size_t)phys * N_GLOBAL + (size_t)g_layer) * 2) * 4 + (size_t)g) * PAGE_SIZE + off) * 16;
    const size_t vm_base = (((((size_t)phys * N_GLOBAL + (size_t)g_layer) * 2 + 1) * 4 + (size_t)g) * PAGE_SIZE + off) * 16;
    const int sg = t >> 4, lane = t & 15;

    const half hk0 = cur_kv[g * 128 + t], hk1 = cur_kv[g * 128 + 64 + t];
    const half hv0 = cur_kv[512 + g * 128 + t], hv1 = cur_kv[512 + g * 128 + 64 + t];
    if (resid_mode == 2) {
        const size_t r_off = (((size_t)g_layer * 4 + (size_t)g) * PAGE_SIZE + off) * 128;
        resid_k[r_off + t] = hk0;
        resid_k[r_off + 64 + t] = hk1;
        resid_v[r_off + t] = hv0;
        resid_v[r_off + 64 + t] = hv1;
    }

    /* K: 4 SIMD16 subgroups -> groups 0..3 (dims 0..63) and groups 4..7 (dims 64..127) */
    const float k0 = (float)hk0, k1 = (float)hk1;
    const float k0_mn = sub_group_reduce_min(k0), k0_mx = sub_group_reduce_max(k0);
    const half  k0_mn_h = (half)k0_mn;
    const float k0_m = (float)k0_mn_h;
    const half  k0_sc_h = (k0_mx > k0_m) ? (half)((k0_mx - k0_m) / 255.0f) : (half)0.0f;
    const float k0_sc = (float)k0_sc_h;
    const int kq0 = (k0_sc > 0.0f) ? clamp((int)rint((k0 - k0_m) / k0_sc), 0, 255) : 0;

    const float k1_mn = sub_group_reduce_min(k1), k1_mx = sub_group_reduce_max(k1);
    const half  k1_mn_h = (half)k1_mn;
    const float k1_m = (float)k1_mn_h;
    const half  k1_sc_h = (k1_mx > k1_m) ? (half)((k1_mx - k1_m) / 255.0f) : (half)0.0f;
    const float k1_sc = (float)k1_sc_h;
    const int kq1 = (k1_sc > 0.0f) ? clamp((int)rint((k1 - k1_m) / k1_sc), 0, 255) : 0;

    if (lane == 0) {
        scales[km_base + sg * 2] = k0_sc_h;
        scales[km_base + sg * 2 + 1] = k0_mn_h;
        scales[km_base + (sg + 4) * 2] = k1_sc_h;
        scales[km_base + (sg + 4) * 2 + 1] = k1_mn_h;
    }
    pool_k[koff + t] = (uchar)kq0;
    pool_k[koff + 64 + t] = (uchar)kq1;

    /* V */
    const float v0 = (float)hv0, v1 = (float)hv1;
    const float v0_mn = sub_group_reduce_min(v0), v0_mx = sub_group_reduce_max(v0);
    const half  v0_mn_h = (half)v0_mn;
    const float v0_m = (float)v0_mn_h;
    const half  v0_sc_h = (v0_mx > v0_m) ? (half)((v0_mx - v0_m) / 255.0f) : (half)0.0f;
    const float v0_sc = (float)v0_sc_h;
    const int vq0 = (v0_sc > 0.0f) ? clamp((int)rint((v0 - v0_m) / v0_sc), 0, 255) : 0;

    const float v1_mn = sub_group_reduce_min(v1), v1_mx = sub_group_reduce_max(v1);
    const half  v1_mn_h = (half)v1_mn;
    const float v1_m = (float)v1_mn_h;
    const half  v1_sc_h = (v1_mx > v1_m) ? (half)((v1_mx - v1_m) / 255.0f) : (half)0.0f;
    const float v1_sc = (float)v1_sc_h;
    const int vq1 = (v1_sc > 0.0f) ? clamp((int)rint((v1 - v1_m) / v1_sc), 0, 255) : 0;

    if (lane == 0) {
        scales[vm_base + sg * 2] = v0_sc_h;
        scales[vm_base + sg * 2 + 1] = v0_mn_h;
        scales[vm_base + (sg + 4) * 2] = v1_sc_h;
        scales[vm_base + (sg + 4) * 2 + 1] = v1_mn_h;
    }
    pool_v[koff + t] = (uchar)vq0;
    pool_v[koff + 64 + t] = (uchar)vq1;
}

__kernel __attribute__((reqd_work_group_size(64, 1, 1))) __attribute__((intel_reqd_sub_group_size(16)))
void copy_prefill_to_paged_u8(const __global half* src_k, const __global half* src_v,
                              __global uchar* pool_k, __global uchar* pool_v, __global half* scales,
                              __global half* resid_k, __global half* resid_v,
                              const __global int* page_table, const int src_nslot,
                              const int n_tok, const int g_layer, const int resid_mode) {
    const int p_idx = get_group_id(0), g = get_group_id(1), t = get_local_id(0);
    const int phys = page_table[p_idx];
    const int tok0 = p_idx * PAGE_SIZE;
    const int count = min(PAGE_SIZE, n_tok - tok0);
    const size_t pbase = (((size_t)phys * N_GLOBAL + (size_t)g_layer) * 4 + (size_t)g) * PAGE_SIZE * 128;
    const size_t km_page = ((((size_t)phys * N_GLOBAL + (size_t)g_layer) * 2) * 4 + (size_t)g) * PAGE_SIZE * 16;
    const size_t vm_page = ((((size_t)phys * N_GLOBAL + (size_t)g_layer) * 2 + 1) * 4 + (size_t)g) * PAGE_SIZE * 16;
    const size_t r_head_base = ((size_t)g_layer * 4 + (size_t)g) * PAGE_SIZE * 128;
    const int r_start = (resid_mode == 2) ? max(0, n_tok - PAGE_SIZE) : n_tok;
    const int sg = t >> 4, lane = t & 15;
    for (int i = 0; i < count; ++i) {
        const size_t so = ((size_t)g * src_nslot + (tok0 + i)) * 128;
        const size_t doff = pbase + (size_t)i * 128;
        const size_t km_base = km_page + (size_t)i * 16;
        const size_t vm_base = vm_page + (size_t)i * 16;

        const half hk0 = src_k[so + t], hk1 = src_k[so + 64 + t];
        const half hv0 = src_v[so + t], hv1 = src_v[so + 64 + t];
        if (tok0 + i >= r_start) {
            const size_t ro = r_head_base + (size_t)i * 128;
            resid_k[ro + t] = hk0;
            resid_k[ro + 64 + t] = hk1;
            resid_v[ro + t] = hv0;
            resid_v[ro + 64 + t] = hv1;
        }

        const float k0 = (float)hk0, k1 = (float)hk1;
        const float k0_mn = sub_group_reduce_min(k0), k0_mx = sub_group_reduce_max(k0);
        const half  k0_mn_h = (half)k0_mn;
        const float k0_m = (float)k0_mn_h;
        const half  k0_sc_h = (k0_mx > k0_m) ? (half)((k0_mx - k0_m) / 255.0f) : (half)0.0f;
        const float k0_sc = (float)k0_sc_h;
        const int kq0 = (k0_sc > 0.0f) ? clamp((int)rint((k0 - k0_m) / k0_sc), 0, 255) : 0;

        const float k1_mn = sub_group_reduce_min(k1), k1_mx = sub_group_reduce_max(k1);
        const half  k1_mn_h = (half)k1_mn;
        const float k1_m = (float)k1_mn_h;
        const half  k1_sc_h = (k1_mx > k1_m) ? (half)((k1_mx - k1_m) / 255.0f) : (half)0.0f;
        const float k1_sc = (float)k1_sc_h;
        const int kq1 = (k1_sc > 0.0f) ? clamp((int)rint((k1 - k1_m) / k1_sc), 0, 255) : 0;

        if (lane == 0) {
            scales[km_base + sg * 2] = k0_sc_h;
            scales[km_base + sg * 2 + 1] = k0_mn_h;
            scales[km_base + (sg + 4) * 2] = k1_sc_h;
            scales[km_base + (sg + 4) * 2 + 1] = k1_mn_h;
        }
        pool_k[doff + t] = (uchar)kq0;
        pool_k[doff + 64 + t] = (uchar)kq1;

        const float v0 = (float)hv0, v1 = (float)hv1;
        const float v0_mn = sub_group_reduce_min(v0), v0_mx = sub_group_reduce_max(v0);
        const half  v0_mn_h = (half)v0_mn;
        const float v0_m = (float)v0_mn_h;
        const half  v0_sc_h = (v0_mx > v0_m) ? (half)((v0_mx - v0_m) / 255.0f) : (half)0.0f;
        const float v0_sc = (float)v0_sc_h;
        const int vq0 = (v0_sc > 0.0f) ? clamp((int)rint((v0 - v0_m) / v0_sc), 0, 255) : 0;

        const float v1_mn = sub_group_reduce_min(v1), v1_mx = sub_group_reduce_max(v1);
        const half  v1_mn_h = (half)v1_mn;
        const float v1_m = (float)v1_mn_h;
        const half  v1_sc_h = (v1_mx > v1_m) ? (half)((v1_mx - v1_m) / 255.0f) : (half)0.0f;
        const float v1_sc = (float)v1_sc_h;
        const int vq1 = (v1_sc > 0.0f) ? clamp((int)rint((v1 - v1_m) / v1_sc), 0, 255) : 0;

        if (lane == 0) {
            scales[vm_base + sg * 2] = v0_sc_h;
            scales[vm_base + sg * 2 + 1] = v0_mn_h;
            scales[vm_base + (sg + 4) * 2] = v1_sc_h;
            scales[vm_base + (sg + 4) * 2 + 1] = v1_mn_h;
        }
        pool_v[doff + t] = (uchar)vq0;
        pool_v[doff + 64 + t] = (uchar)vq1;
    }
}

/* ---------------- U4 Paged Global Attention (per-token per-16-dim asymmetric half2 + opt r128 fp16) ---------------- */
__kernel __attribute__((reqd_work_group_size(64, 1, 1)))
void attn_part_kv_paged_u4(const __global half* qkv, const __global long* posp,
                           const __global uchar* pool_k, const __global uchar* pool_v,
                           const __global half* scales,
                           const __global half* resid_k, const __global half* resid_v,
                           __global half* cur_kv,
                           const __global int* page_table,
                           const __global float* qnw, const __global float* knw, const __global float* invf,
                           __global float* part, const int g_layer, const int rope,
                           const int nsplit, const int resid_mode) {
    __local float qs[128], kcur[128], vcur[128], red[64], pk[64];
    const int t = get_local_id(0), h = get_group_id(0), sp = get_group_id(1), g = h / 8;
    const long pos = posp[0];
    __global float* P = part + ((size_t)h * nsplit + sp) * 130;
    if (pos < 0) {
        if (t == 0) { P[0] = -INFINITY; P[1] = 0.0f; }
        P[2 + t] = 0.0f; P[66 + t] = 0.0f;
        return;
    }
    const int nv = (int)pos + 1, s0 = sp * CH;
    if (s0 >= nv) {
        if (t == 0) { P[0] = -INFINITY; P[1] = 0.0f; }
        P[2 + t] = 0.0f; P[66 + t] = 0.0f;
        return;
    }
    const int phys = page_table[sp >> 1];
    const int off0 = (sp & 1) * CH;
    const size_t data_base0 = ((((size_t)phys * N_GLOBAL + (size_t)g_layer) * 4 + (size_t)g) * PAGE_SIZE + off0) * 64;
    const size_t km_base0 = (((((size_t)phys * N_GLOBAL + (size_t)g_layer) * 2) * 4 + (size_t)g) * PAGE_SIZE + off0) * 16;
    const size_t vm_base0 = (((((size_t)phys * N_GLOBAL + (size_t)g_layer) * 2 + 1) * 4 + (size_t)g) * PAGE_SIZE + off0) * 16;
    const size_t r_base0 = (((size_t)g_layer * 4 + (size_t)g) * PAGE_SIZE + off0) * 128;
    const int fp16_start = (resid_mode == 2) ? max(0, (int)pos - PAGE_SIZE) : nv;
    const int is_cur = (nv - 1 < s0 + CH);
    float a = (float)qkv[h * 128 + t], b = (float)qkv[h * 128 + 64 + t];
    const float rq = rsqrt(pkv_wg_sum(a * a + b * b, red) / 128.0f + 1e-6f);
    a *= rq * qnw[t]; b *= rq * qnw[64 + t];
    float ang = 0.0f, c = 1.0f, sn = 0.0f;
    if (rope) { ang = (float)pos * invf[t]; c = cos(ang); sn = sin(ang); }
    qs[t] = a * c - b * sn; qs[64 + t] = b * c + a * sn;
    if (is_cur) {
        float ka = (float)qkv[4096 + g * 128 + t], kb = (float)qkv[4096 + g * 128 + 64 + t];
        const float rk = rsqrt(pkv_wg_sum(ka * ka + kb * kb, red) / 128.0f + 1e-6f);
        ka *= rk * knw[t]; kb *= rk * knw[64 + t];
        kcur[t] = ka * c - kb * sn; kcur[64 + t] = kb * c + ka * sn;
        vcur[t] = (float)qkv[4608 + g * 128 + t]; vcur[64 + t] = (float)qkv[4608 + g * 128 + 64 + t];
        if ((h & 7) == 0) {
            cur_kv[g * 128 + t] = (half)kcur[t];
            cur_kv[g * 128 + 64 + t] = (half)kcur[64 + t];
            cur_kv[512 + g * 128 + t] = (half)vcur[t];
            cur_kv[512 + g * 128 + 64 + t] = (half)vcur[64 + t];
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const int s = s0 + t;
    float sc = -INFINITY;
    if (s < fp16_start && s < nv - 1) {
        const __global uchar* kr = pool_k + data_base0 + (size_t)t * 64;
        const __global half* ksc = scales + km_base0 + (size_t)t * 16;
        float acc = 0.0f;
        for (int grp = 0; grp < 4; ++grp) {
            const float ks_lo = (float)ksc[grp * 2];
            const float km_lo = (float)ksc[grp * 2 + 1];
            const float ks_hi = (float)ksc[(grp + 4) * 2];
            const float km_hi = (float)ksc[(grp + 4) * 2 + 1];
            #pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const int d = grp * 16 + sub * 8;
                const uchar8 b8 = vload8(0, kr + d);
                const float8 lo = convert_float8(b8 & (uchar)15) * ks_lo + km_lo;
                const float8 hi = convert_float8(b8 >> 4) * ks_hi + km_hi;
                acc += lo.s0 * qs[d] + lo.s1 * qs[d + 1] + lo.s2 * qs[d + 2] + lo.s3 * qs[d + 3]
                     + lo.s4 * qs[d + 4] + lo.s5 * qs[d + 5] + lo.s6 * qs[d + 6] + lo.s7 * qs[d + 7]
                     + hi.s0 * qs[d + 64] + hi.s1 * qs[d + 65] + hi.s2 * qs[d + 66] + hi.s3 * qs[d + 67]
                     + hi.s4 * qs[d + 68] + hi.s5 * qs[d + 69] + hi.s6 * qs[d + 70] + hi.s7 * qs[d + 71];
            }
        }
        sc = acc * 0.08838834764831845f;
    } else if (s < nv - 1) {
        const __global half* kr = resid_k + r_base0 + (size_t)t * 128;
        float acc = 0.0f;
        for (int d = 0; d < 128; d += 8) {
            const float8 k8 = convert_float8(vload8(0, kr + d));
            acc += k8.s0 * qs[d] + k8.s1 * qs[d + 1] + k8.s2 * qs[d + 2] + k8.s3 * qs[d + 3]
                 + k8.s4 * qs[d + 4] + k8.s5 * qs[d + 5] + k8.s6 * qs[d + 6] + k8.s7 * qs[d + 7];
        }
        sc = acc * 0.08838834764831845f;
    } else if (s == nv - 1) {
        float acc = 0.0f;
        for (int d = 0; d < 128; ++d) acc += qs[d] * kcur[d];
        sc = acc * 0.08838834764831845f;
    }
    const float m = pkv_wg_max(sc, red);
    const float e = (s < nv) ? exp(sc - m) : 0.0f;
    pk[t] = e;
    const float lsum = pkv_wg_sum(e, red);
    const int n = min(CH, nv - s0);
    const int vgrp = t >> 4;
    float a0 = 0.0f, a1 = 0.0f;
    for (int kk = 0; kk < n; ++kk) {
        const int si = s0 + kk;
        if (si == nv - 1) { a0 += pk[kk] * vcur[t]; a1 += pk[kk] * vcur[64 + t]; }
        else if (si >= fp16_start) {
            const __global half* vr = resid_v + r_base0 + (size_t)kk * 128;
            a0 += pk[kk] * (float)vr[t];
            a1 += pk[kk] * (float)vr[64 + t];
        } else {
            const __global half* vsc = scales + vm_base0 + (size_t)kk * 16;
            const float vs_lo = (float)vsc[vgrp * 2];
            const float vm_lo = (float)vsc[vgrp * 2 + 1];
            const float vs_hi = (float)vsc[(vgrp + 4) * 2];
            const float vm_hi = (float)vsc[(vgrp + 4) * 2 + 1];
            const uchar bv = pool_v[data_base0 + (size_t)kk * 64 + t];
            a0 += pk[kk] * ((float)(bv & 15u) * vs_lo + vm_lo);
            a1 += pk[kk] * ((float)(bv >> 4) * vs_hi + vm_hi);
        }
    }
    if (t == 0) { P[0] = m; P[1] = lsum; }
    P[2 + t] = a0; P[66 + t] = a1;
}

__kernel __attribute__((reqd_work_group_size(64, 1, 1))) __attribute__((intel_reqd_sub_group_size(16)))
void kv_store_paged_u4(const __global half* cur_kv, const __global long* posp,
                       __global uchar* pool_k, __global uchar* pool_v,
                       __global half* scales,
                       __global half* resid_k, __global half* resid_v,
                       const __global int* page_table, const int g_layer, const int resid_mode) {
    const int g = get_group_id(0), t = get_local_id(0);
    const long pos = posp[0];
    if (pos < 0) return;
    const int phys = page_table[(int)(pos >> 7)];
    const int off = (int)(pos & 127);
    const size_t koff = ((((size_t)phys * N_GLOBAL + (size_t)g_layer) * 4 + (size_t)g) * PAGE_SIZE + off) * 64;
    const size_t km_base = (((((size_t)phys * N_GLOBAL + (size_t)g_layer) * 2) * 4 + (size_t)g) * PAGE_SIZE + off) * 16;
    const size_t vm_base = (((((size_t)phys * N_GLOBAL + (size_t)g_layer) * 2 + 1) * 4 + (size_t)g) * PAGE_SIZE + off) * 16;
    const int sg = t >> 4, lane = t & 15;

    const half hk0 = cur_kv[g * 128 + t], hk1 = cur_kv[g * 128 + 64 + t];
    const half hv0 = cur_kv[512 + g * 128 + t], hv1 = cur_kv[512 + g * 128 + 64 + t];
    if (resid_mode == 2) {
        const size_t r_off = (((size_t)g_layer * 4 + (size_t)g) * PAGE_SIZE + off) * 128;
        resid_k[r_off + t] = hk0;
        resid_k[r_off + 64 + t] = hk1;
        resid_v[r_off + t] = hv0;
        resid_v[r_off + 64 + t] = hv1;
    }

    /* K: 4 SIMD16 subgroups -> groups 0..3 (dims 0..63, lo) and groups 4..7 (dims 64..127, hi) */
    const float k0 = (float)hk0, k1 = (float)hk1;
    const float k0_mn = sub_group_reduce_min(k0), k0_mx = sub_group_reduce_max(k0);
    const half  k0_mn_h = (half)k0_mn;
    const float k0_m = (float)k0_mn_h;
    const half  k0_sc_h = (k0_mx > k0_m) ? (half)((k0_mx - k0_m) / 15.0f) : (half)0.0f;
    const float k0_sc = (float)k0_sc_h;
    const int kq0 = (k0_sc > 0.0f) ? clamp((int)rint((k0 - k0_m) / k0_sc), 0, 15) : 0;

    const float k1_mn = sub_group_reduce_min(k1), k1_mx = sub_group_reduce_max(k1);
    const half  k1_mn_h = (half)k1_mn;
    const float k1_m = (float)k1_mn_h;
    const half  k1_sc_h = (k1_mx > k1_m) ? (half)((k1_mx - k1_m) / 15.0f) : (half)0.0f;
    const float k1_sc = (float)k1_sc_h;
    const int kq1 = (k1_sc > 0.0f) ? clamp((int)rint((k1 - k1_m) / k1_sc), 0, 15) : 0;

    if (lane == 0) {
        scales[km_base + sg * 2] = k0_sc_h;
        scales[km_base + sg * 2 + 1] = k0_mn_h;
        scales[km_base + (sg + 4) * 2] = k1_sc_h;
        scales[km_base + (sg + 4) * 2 + 1] = k1_mn_h;
    }
    pool_k[koff + t] = (uchar)(kq0 | (kq1 << 4));

    /* V */
    const float v0 = (float)hv0, v1 = (float)hv1;
    const float v0_mn = sub_group_reduce_min(v0), v0_mx = sub_group_reduce_max(v0);
    const half  v0_mn_h = (half)v0_mn;
    const float v0_m = (float)v0_mn_h;
    const half  v0_sc_h = (v0_mx > v0_m) ? (half)((v0_mx - v0_m) / 15.0f) : (half)0.0f;
    const float v0_sc = (float)v0_sc_h;
    const int vq0 = (v0_sc > 0.0f) ? clamp((int)rint((v0 - v0_m) / v0_sc), 0, 15) : 0;

    const float v1_mn = sub_group_reduce_min(v1), v1_mx = sub_group_reduce_max(v1);
    const half  v1_mn_h = (half)v1_mn;
    const float v1_m = (float)v1_mn_h;
    const half  v1_sc_h = (v1_mx > v1_m) ? (half)((v1_mx - v1_m) / 15.0f) : (half)0.0f;
    const float v1_sc = (float)v1_sc_h;
    const int vq1 = (v1_sc > 0.0f) ? clamp((int)rint((v1 - v1_m) / v1_sc), 0, 15) : 0;

    if (lane == 0) {
        scales[vm_base + sg * 2] = v0_sc_h;
        scales[vm_base + sg * 2 + 1] = v0_mn_h;
        scales[vm_base + (sg + 4) * 2] = v1_sc_h;
        scales[vm_base + (sg + 4) * 2 + 1] = v1_mn_h;
    }
    pool_v[koff + t] = (uchar)(vq0 | (vq1 << 4));
}

__kernel __attribute__((reqd_work_group_size(64, 1, 1))) __attribute__((intel_reqd_sub_group_size(16)))
void copy_prefill_to_paged_u4(const __global half* src_k, const __global half* src_v,
                              __global uchar* pool_k, __global uchar* pool_v, __global half* scales,
                              __global half* resid_k, __global half* resid_v,
                              const __global int* page_table, const int src_nslot,
                              const int n_tok, const int g_layer, const int resid_mode) {
    const int p_idx = get_group_id(0), g = get_group_id(1), t = get_local_id(0);
    const int phys = page_table[p_idx];
    const int tok0 = p_idx * PAGE_SIZE;
    const int count = min(PAGE_SIZE, n_tok - tok0);
    const size_t pbase = (((size_t)phys * N_GLOBAL + (size_t)g_layer) * 4 + (size_t)g) * PAGE_SIZE * 64;
    const size_t km_page = ((((size_t)phys * N_GLOBAL + (size_t)g_layer) * 2) * 4 + (size_t)g) * PAGE_SIZE * 16;
    const size_t vm_page = ((((size_t)phys * N_GLOBAL + (size_t)g_layer) * 2 + 1) * 4 + (size_t)g) * PAGE_SIZE * 16;
    const size_t r_head_base = ((size_t)g_layer * 4 + (size_t)g) * PAGE_SIZE * 128;
    const int r_start = (resid_mode == 2) ? max(0, n_tok - PAGE_SIZE) : n_tok;
    const int sg = t >> 4, lane = t & 15;
    for (int i = 0; i < count; ++i) {
        const size_t so = ((size_t)g * src_nslot + (tok0 + i)) * 128;
        const size_t doff = pbase + (size_t)i * 64;
        const size_t km_base = km_page + (size_t)i * 16;
        const size_t vm_base = vm_page + (size_t)i * 16;

        const half hk0 = src_k[so + t], hk1 = src_k[so + 64 + t];
        const half hv0 = src_v[so + t], hv1 = src_v[so + 64 + t];
        if (tok0 + i >= r_start) {
            const size_t ro = r_head_base + (size_t)i * 128;
            resid_k[ro + t] = hk0;
            resid_k[ro + 64 + t] = hk1;
            resid_v[ro + t] = hv0;
            resid_v[ro + 64 + t] = hv1;
        }

        const float k0 = (float)hk0, k1 = (float)hk1;
        const float k0_mn = sub_group_reduce_min(k0), k0_mx = sub_group_reduce_max(k0);
        const half  k0_mn_h = (half)k0_mn;
        const float k0_m = (float)k0_mn_h;
        const half  k0_sc_h = (k0_mx > k0_m) ? (half)((k0_mx - k0_m) / 15.0f) : (half)0.0f;
        const float k0_sc = (float)k0_sc_h;
        const int kq0 = (k0_sc > 0.0f) ? clamp((int)rint((k0 - k0_m) / k0_sc), 0, 15) : 0;

        const float k1_mn = sub_group_reduce_min(k1), k1_mx = sub_group_reduce_max(k1);
        const half  k1_mn_h = (half)k1_mn;
        const float k1_m = (float)k1_mn_h;
        const half  k1_sc_h = (k1_mx > k1_m) ? (half)((k1_mx - k1_m) / 15.0f) : (half)0.0f;
        const float k1_sc = (float)k1_sc_h;
        const int kq1 = (k1_sc > 0.0f) ? clamp((int)rint((k1 - k1_m) / k1_sc), 0, 15) : 0;

        if (lane == 0) {
            scales[km_base + sg * 2] = k0_sc_h;
            scales[km_base + sg * 2 + 1] = k0_mn_h;
            scales[km_base + (sg + 4) * 2] = k1_sc_h;
            scales[km_base + (sg + 4) * 2 + 1] = k1_mn_h;
        }
        pool_k[doff + t] = (uchar)(kq0 | (kq1 << 4));

        const float v0 = (float)hv0, v1 = (float)hv1;
        const float v0_mn = sub_group_reduce_min(v0), v0_mx = sub_group_reduce_max(v0);
        const half  v0_mn_h = (half)v0_mn;
        const float v0_m = (float)v0_mn_h;
        const half  v0_sc_h = (v0_mx > v0_m) ? (half)((v0_mx - v0_m) / 15.0f) : (half)0.0f;
        const float v0_sc = (float)v0_sc_h;
        const int vq0 = (v0_sc > 0.0f) ? clamp((int)rint((v0 - v0_m) / v0_sc), 0, 15) : 0;

        const float v1_mn = sub_group_reduce_min(v1), v1_mx = sub_group_reduce_max(v1);
        const half  v1_mn_h = (half)v1_mn;
        const float v1_m = (float)v1_mn_h;
        const half  v1_sc_h = (v1_mx > v1_m) ? (half)((v1_mx - v1_m) / 15.0f) : (half)0.0f;
        const float v1_sc = (float)v1_sc_h;
        const int vq1 = (v1_sc > 0.0f) ? clamp((int)rint((v1 - v1_m) / v1_sc), 0, 15) : 0;

        if (lane == 0) {
            scales[vm_base + sg * 2] = v0_sc_h;
            scales[vm_base + sg * 2 + 1] = v0_mn_h;
            scales[vm_base + (sg + 4) * 2] = v1_sc_h;
            scales[vm_base + (sg + 4) * 2 + 1] = v1_mn_h;
        }
        pool_v[doff + t] = (uchar)(vq0 | (vq1 << 4));
    }
}

/* ---------------- KIVI U8 Paged Global Attention (per-channel per-page K float2 + per-token per-16-dim V half2) ---------------- */
__kernel __attribute__((reqd_work_group_size(64, 1, 1)))
void attn_part_kv_paged_kivi_u8(const __global half* qkv, const __global long* posp,
                                const __global uchar* pool_k, const __global uchar* pool_v,
                                const __global float* k_scales, const __global half* v_scales,
                                const __global half* resid_k, const __global half* resid_v,
                                __global half* cur_kv,
                                const __global int* page_table,
                                const __global float* qnw, const __global float* knw, const __global float* invf,
                                __global float* part, const int g_layer, const int rope,
                                const int nsplit, const int resid_mode) {
    __local float qs[128], qs_sc[128], kcur[128], vcur[128], red[64], pk[64];
    const int t = get_local_id(0), h = get_group_id(0), sp = get_group_id(1), g = h / 8;
    const long pos = posp[0];
    __global float* P = part + ((size_t)h * nsplit + sp) * 130;
    if (pos < 0) {
        if (t == 0) { P[0] = -INFINITY; P[1] = 0.0f; }
        P[2 + t] = 0.0f; P[66 + t] = 0.0f;
        return;
    }
    const int nv = (int)pos + 1, s0 = sp * CH;
    if (s0 >= nv) {
        if (t == 0) { P[0] = -INFINITY; P[1] = 0.0f; }
        P[2 + t] = 0.0f; P[66 + t] = 0.0f;
        return;
    }
    const int phys = page_table[sp >> 1];
    const int off0 = (sp & 1) * CH;
    const size_t data_base0 = ((((size_t)phys * N_GLOBAL + (size_t)g_layer) * 4 + (size_t)g) * PAGE_SIZE + off0) * 128;
    const size_t ks_base = (((size_t)phys * N_GLOBAL + (size_t)g_layer) * 4 + (size_t)g) * 256;
    const size_t vm_base0 = ((((size_t)phys * N_GLOBAL + (size_t)g_layer) * 4 + (size_t)g) * PAGE_SIZE + off0) * 16;
    const size_t r_base0 = (((size_t)g_layer * 4 + (size_t)g) * PAGE_SIZE + off0) * 128;

    const int k_fp16_start = (resid_mode == 2) ? max(0, (int)pos - PAGE_SIZE) : (int)(pos & ~(long)(PAGE_SIZE - 1));
    const int v_fp16_start = (resid_mode == 2) ? max(0, (int)pos - PAGE_SIZE) : nv;

    const int is_cur = (nv - 1 < s0 + CH);
    float a = (float)qkv[h * 128 + t], b = (float)qkv[h * 128 + 64 + t];
    const float rq = rsqrt(pkv_wg_sum(a * a + b * b, red) / 128.0f + 1e-6f);
    a *= rq * qnw[t]; b *= rq * qnw[64 + t];
    float ang = 0.0f, c = 1.0f, sn = 0.0f;
    if (rope) { ang = (float)pos * invf[t]; c = cos(ang); sn = sin(ang); }
    const float q0 = a * c - b * sn;
    const float q1 = b * c + a * sn;
    qs[t] = q0; qs[64 + t] = q1;
    if (is_cur) {
        float ka = (float)qkv[4096 + g * 128 + t], kb = (float)qkv[4096 + g * 128 + 64 + t];
        const float rk = rsqrt(pkv_wg_sum(ka * ka + kb * kb, red) / 128.0f + 1e-6f);
        ka *= rk * knw[t]; kb *= rk * knw[64 + t];
        kcur[t] = ka * c - kb * sn; kcur[64 + t] = kb * c + ka * sn;
        vcur[t] = (float)qkv[4608 + g * 128 + t]; vcur[64 + t] = (float)qkv[4608 + g * 128 + 64 + t];
        if ((h & 7) == 0) {
            cur_kv[g * 128 + t] = (half)kcur[t];
            cur_kv[g * 128 + 64 + t] = (half)kcur[64 + t];
            cur_kv[512 + g * 128 + t] = (half)vcur[t];
            cur_kv[512 + g * 128 + 64 + t] = (half)vcur[64 + t];
        }
    }
    float q_min_bias = 0.0f;
    if (s0 < k_fp16_start) {
        const float sc0 = k_scales[ks_base + t * 2];
        const float mn0 = k_scales[ks_base + t * 2 + 1];
        const float sc1 = k_scales[ks_base + (64 + t) * 2];
        const float mn1 = k_scales[ks_base + (64 + t) * 2 + 1];
        qs_sc[t] = q0 * sc0;
        qs_sc[64 + t] = q1 * sc1;
        q_min_bias = pkv_wg_sum(q0 * mn0 + q1 * mn1, red);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const int s = s0 + t;
    float sc = -INFINITY;
    if (s < k_fp16_start && s < nv - 1) {
        const __global uchar* kr = pool_k + data_base0 + (size_t)t * 128;
        float acc = q_min_bias;
        for (int d = 0; d < 128; d += 8) {
            const float8 k8 = convert_float8(vload8(0, kr + d));
            acc += k8.s0 * qs_sc[d]     + k8.s1 * qs_sc[d + 1] + k8.s2 * qs_sc[d + 2] + k8.s3 * qs_sc[d + 3]
                 + k8.s4 * qs_sc[d + 4] + k8.s5 * qs_sc[d + 5] + k8.s6 * qs_sc[d + 6] + k8.s7 * qs_sc[d + 7];
        }
        sc = acc * 0.08838834764831845f;
    } else if (s < nv - 1) {
        const __global half* kr = resid_k + r_base0 + (size_t)t * 128;
        float acc = 0.0f;
        for (int d = 0; d < 128; d += 8) {
            const float8 k8 = convert_float8(vload8(0, kr + d));
            acc += k8.s0 * qs[d] + k8.s1 * qs[d + 1] + k8.s2 * qs[d + 2] + k8.s3 * qs[d + 3]
                 + k8.s4 * qs[d + 4] + k8.s5 * qs[d + 5] + k8.s6 * qs[d + 6] + k8.s7 * qs[d + 7];
        }
        sc = acc * 0.08838834764831845f;
    } else if (s == nv - 1) {
        float acc = 0.0f;
        for (int d = 0; d < 128; ++d) acc += qs[d] * kcur[d];
        sc = acc * 0.08838834764831845f;
    }
    const float m = pkv_wg_max(sc, red);
    const float e = (s < nv) ? exp(sc - m) : 0.0f;
    pk[t] = e;
    const float lsum = pkv_wg_sum(e, red);
    const int n = min(CH, nv - s0);
    const int vgrp = t >> 4;
    float a0 = 0.0f, a1 = 0.0f;
    for (int kk = 0; kk < n; ++kk) {
        const int si = s0 + kk;
        if (si == nv - 1) { a0 += pk[kk] * vcur[t]; a1 += pk[kk] * vcur[64 + t]; }
        else if (si >= v_fp16_start) {
            const __global half* vr = resid_v + r_base0 + (size_t)kk * 128;
            a0 += pk[kk] * (float)vr[t];
            a1 += pk[kk] * (float)vr[64 + t];
        } else {
            const __global half* vsc = v_scales + vm_base0 + (size_t)kk * 16;
            const float vs_lo = (float)vsc[vgrp * 2];
            const float vm_lo = (float)vsc[vgrp * 2 + 1];
            const float vs_hi = (float)vsc[(vgrp + 4) * 2];
            const float vm_hi = (float)vsc[(vgrp + 4) * 2 + 1];
            const __global uchar* vr = pool_v + data_base0 + (size_t)kk * 128;
            a0 += pk[kk] * ((float)vr[t] * vs_lo + vm_lo);
            a1 += pk[kk] * ((float)vr[64 + t] * vs_hi + vm_hi);
        }
    }
    if (t == 0) { P[0] = m; P[1] = lsum; }
    P[2 + t] = a0; P[66 + t] = a1;
}

__kernel __attribute__((reqd_work_group_size(64, 1, 1))) __attribute__((intel_reqd_sub_group_size(16)))
void kv_store_paged_kivi_u8(const __global half* cur_kv, const __global long* posp,
                            __global uchar* pool_k, __global uchar* pool_v,
                            __global float* k_scales, __global half* v_scales,
                            __global half* resid_k, __global half* resid_v,
                            const __global int* page_table, const int g_layer, const int resid_mode) {
    const int g = get_group_id(0), t = get_local_id(0);
    const long pos = posp[0];
    if (pos < 0) return;
    const int phys = page_table[(int)(pos >> 7)];
    const int off = (int)(pos & 127);
    const size_t r_head_base = ((size_t)g_layer * 4 + (size_t)g) * PAGE_SIZE * 128;
    const size_t r_off = r_head_base + (size_t)off * 128;
    const size_t voff = ((((size_t)phys * N_GLOBAL + (size_t)g_layer) * 4 + (size_t)g) * PAGE_SIZE + off) * 128;
    const size_t vm_base = ((((size_t)phys * N_GLOBAL + (size_t)g_layer) * 4 + (size_t)g) * PAGE_SIZE + off) * 16;
    const int sg = t >> 4, lane = t & 15;

    /* 1. Store current token K in fp16 residual ring buffer */
    const half hk0 = cur_kv[g * 128 + t], hk1 = cur_kv[g * 128 + 64 + t];
    resid_k[r_off + t] = hk0;
    resid_k[r_off + 64 + t] = hk1;

    /* 2. Store current token V (fp16 residual if resid_mode==2, and always per-token per-16-dim u8) */
    const half hv0 = cur_kv[512 + g * 128 + t], hv1 = cur_kv[512 + g * 128 + 64 + t];
    if (resid_mode == 2) {
        resid_v[r_off + t] = hv0;
        resid_v[r_off + 64 + t] = hv1;
    }
    const float v0 = (float)hv0, v1 = (float)hv1;
    const float v0_mn = sub_group_reduce_min(v0), v0_mx = sub_group_reduce_max(v0);
    const half  v0_mn_h = (half)v0_mn;
    const float v0_m = (float)v0_mn_h;
    const half  v0_sc_h = (v0_mx > v0_m) ? (half)((v0_mx - v0_m) / 255.0f) : (half)0.0f;
    const float v0_sc = (float)v0_sc_h;
    const int vq0 = (v0_sc > 0.0f) ? clamp((int)rint((v0 - v0_m) / v0_sc), 0, 255) : 0;

    const float v1_mn = sub_group_reduce_min(v1), v1_mx = sub_group_reduce_max(v1);
    const half  v1_mn_h = (half)v1_mn;
    const float v1_m = (float)v1_mn_h;
    const half  v1_sc_h = (v1_mx > v1_m) ? (half)((v1_mx - v1_m) / 255.0f) : (half)0.0f;
    const float v1_sc = (float)v1_sc_h;
    const int vq1 = (v1_sc > 0.0f) ? clamp((int)rint((v1 - v1_m) / v1_sc), 0, 255) : 0;

    if (lane == 0) {
        v_scales[vm_base + sg * 2] = v0_sc_h;
        v_scales[vm_base + sg * 2 + 1] = v0_mn_h;
        v_scales[vm_base + (sg + 4) * 2] = v1_sc_h;
        v_scales[vm_base + (sg + 4) * 2 + 1] = v1_mn_h;
    }
    pool_v[voff + t] = (uchar)vq0;
    pool_v[voff + 64 + t] = (uchar)vq1;

    /* 3. On page completion (off == 127), quantize all 128 tokens of this page's K per-channel */
    if (off == PAGE_SIZE - 1) {
        float mn0 = (float)hk0, mx0 = (float)hk0;
        float mn1 = (float)hk1, mx1 = (float)hk1;
        for (int i = 0; i < PAGE_SIZE - 1; ++i) {
            const size_t ro = r_head_base + (size_t)i * 128;
            const float x0 = (float)resid_k[ro + t];
            const float x1 = (float)resid_k[ro + 64 + t];
            mn0 = fmin(mn0, x0); mx0 = fmax(mx0, x0);
            mn1 = fmin(mn1, x1); mx1 = fmax(mx1, x1);
        }
        const float sc0 = (mx0 > mn0) ? ((mx0 - mn0) / 255.0f) : 0.0f;
        const float sc1 = (mx1 > mn1) ? ((mx1 - mn1) / 255.0f) : 0.0f;
        const float inv0 = (sc0 > 0.0f) ? (1.0f / sc0) : 0.0f;
        const float inv1 = (sc1 > 0.0f) ? (1.0f / sc1) : 0.0f;
        const size_t ks_base = (((size_t)phys * N_GLOBAL + (size_t)g_layer) * 4 + (size_t)g) * 256;
        k_scales[ks_base + t * 2] = sc0;
        k_scales[ks_base + t * 2 + 1] = mn0;
        k_scales[ks_base + (64 + t) * 2] = sc1;
        k_scales[ks_base + (64 + t) * 2 + 1] = mn1;

        const size_t pk_page = (((size_t)phys * N_GLOBAL + (size_t)g_layer) * 4 + (size_t)g) * PAGE_SIZE * 128;
        for (int i = 0; i < PAGE_SIZE - 1; ++i) {
            const size_t ro = r_head_base + (size_t)i * 128;
            const size_t po = pk_page + (size_t)i * 128;
            const int q0 = (inv0 > 0.0f) ? clamp((int)rint(((float)resid_k[ro + t] - mn0) * inv0), 0, 255) : 0;
            const int q1 = (inv1 > 0.0f) ? clamp((int)rint(((float)resid_k[ro + 64 + t] - mn1) * inv1), 0, 255) : 0;
            pool_k[po + t] = (uchar)q0;
            pool_k[po + 64 + t] = (uchar)q1;
        }
        const size_t po_last = pk_page + (size_t)(PAGE_SIZE - 1) * 128;
        const int q0_last = (inv0 > 0.0f) ? clamp((int)rint(((float)hk0 - mn0) * inv0), 0, 255) : 0;
        const int q1_last = (inv1 > 0.0f) ? clamp((int)rint(((float)hk1 - mn1) * inv1), 0, 255) : 0;
        pool_k[po_last + t] = (uchar)q0_last;
        pool_k[po_last + 64 + t] = (uchar)q1_last;
    }
}

__kernel __attribute__((reqd_work_group_size(64, 1, 1))) __attribute__((intel_reqd_sub_group_size(16)))
void copy_prefill_to_paged_kivi_u8(const __global half* src_k, const __global half* src_v,
                                   __global uchar* pool_k, __global uchar* pool_v,
                                   __global float* k_scales, __global half* v_scales,
                                   __global half* resid_k, __global half* resid_v,
                                   const __global int* page_table, const int src_nslot,
                                   const int n_tok, const int g_layer, const int resid_mode) {
    const int p_idx = get_group_id(0), g = get_group_id(1), t = get_local_id(0);
    const int phys = page_table[p_idx];
    const int tok0 = p_idx * PAGE_SIZE;
    const int count = min(PAGE_SIZE, n_tok - tok0);
    const size_t pbase = (((size_t)phys * N_GLOBAL + (size_t)g_layer) * 4 + (size_t)g) * PAGE_SIZE * 128;
    const size_t vm_page = (((size_t)phys * N_GLOBAL + (size_t)g_layer) * 4 + (size_t)g) * PAGE_SIZE * 16;
    const size_t r_head_base = ((size_t)g_layer * 4 + (size_t)g) * PAGE_SIZE * 128;
    const int sg = t >> 4, lane = t & 15;

    /* 1. V: per-token per-16-dim u8 across all tokens in this page */
    for (int i = 0; i < count; ++i) {
        const size_t so = ((size_t)g * src_nslot + (tok0 + i)) * 128;
        const size_t doff = pbase + (size_t)i * 128;
        const size_t vm_base = vm_page + (size_t)i * 16;

        const float v0 = (float)src_v[so + t], v1 = (float)src_v[so + 64 + t];
        const float v0_mn = sub_group_reduce_min(v0), v0_mx = sub_group_reduce_max(v0);
        const half  v0_mn_h = (half)v0_mn;
        const float v0_m = (float)v0_mn_h;
        const half  v0_sc_h = (v0_mx > v0_m) ? (half)((v0_mx - v0_m) / 255.0f) : (half)0.0f;
        const float v0_sc = (float)v0_sc_h;
        const int vq0 = (v0_sc > 0.0f) ? clamp((int)rint((v0 - v0_m) / v0_sc), 0, 255) : 0;

        const float v1_mn = sub_group_reduce_min(v1), v1_mx = sub_group_reduce_max(v1);
        const half  v1_mn_h = (half)v1_mn;
        const float v1_m = (float)v1_mn_h;
        const half  v1_sc_h = (v1_mx > v1_m) ? (half)((v1_mx - v1_m) / 255.0f) : (half)0.0f;
        const float v1_sc = (float)v1_sc_h;
        const int vq1 = (v1_sc > 0.0f) ? clamp((int)rint((v1 - v1_m) / v1_sc), 0, 255) : 0;

        if (lane == 0) {
            v_scales[vm_base + sg * 2] = v0_sc_h;
            v_scales[vm_base + sg * 2 + 1] = v0_mn_h;
            v_scales[vm_base + (sg + 4) * 2] = v1_sc_h;
            v_scales[vm_base + (sg + 4) * 2 + 1] = v1_mn_h;
        }
        pool_v[doff + t] = (uchar)vq0;
        pool_v[doff + 64 + t] = (uchar)vq1;
    }

    /* 2. K: seal completed full pages per-channel into pool_k + float2 k_scales */
    if (count == PAGE_SIZE) {
        const size_t so0 = ((size_t)g * src_nslot + tok0) * 128;
        float mn0 = (float)src_k[so0 + t], mx0 = mn0;
        float mn1 = (float)src_k[so0 + 64 + t], mx1 = mn1;
        for (int i = 1; i < PAGE_SIZE; ++i) {
            const size_t so = ((size_t)g * src_nslot + (tok0 + i)) * 128;
            const float x0 = (float)src_k[so + t];
            const float x1 = (float)src_k[so + 64 + t];
            mn0 = fmin(mn0, x0); mx0 = fmax(mx0, x0);
            mn1 = fmin(mn1, x1); mx1 = fmax(mx1, x1);
        }
        const float sc0 = (mx0 > mn0) ? ((mx0 - mn0) / 255.0f) : 0.0f;
        const float sc1 = (mx1 > mn1) ? ((mx1 - mn1) / 255.0f) : 0.0f;
        const float inv0 = (sc0 > 0.0f) ? (1.0f / sc0) : 0.0f;
        const float inv1 = (sc1 > 0.0f) ? (1.0f / sc1) : 0.0f;
        const size_t ks_base = (((size_t)phys * N_GLOBAL + (size_t)g_layer) * 4 + (size_t)g) * 256;
        k_scales[ks_base + t * 2] = sc0;
        k_scales[ks_base + t * 2 + 1] = mn0;
        k_scales[ks_base + (64 + t) * 2] = sc1;
        k_scales[ks_base + (64 + t) * 2 + 1] = mn1;

        for (int i = 0; i < PAGE_SIZE; ++i) {
            const size_t so = ((size_t)g * src_nslot + (tok0 + i)) * 128;
            const size_t doff = pbase + (size_t)i * 128;
            const int q0 = (inv0 > 0.0f) ? clamp((int)rint(((float)src_k[so + t] - mn0) * inv0), 0, 255) : 0;
            const int q1 = (inv1 > 0.0f) ? clamp((int)rint(((float)src_k[so + 64 + t] - mn1) * inv1), 0, 255) : 0;
            pool_k[doff + t] = (uchar)q0;
            pool_k[doff + 64 + t] = (uchar)q1;
        }
    }

    /* 3. Copy active partial page (resid_mode==1) or last 128 tokens (resid_mode==2) into fp16 residual ring */
    const int r_start = (resid_mode == 2) ? max(0, n_tok - PAGE_SIZE) : (n_tok & ~(PAGE_SIZE - 1));
    const int i_r0 = max(0, r_start - tok0);
    for (int i = i_r0; i < count; ++i) {
        const size_t so = ((size_t)g * src_nslot + (tok0 + i)) * 128;
        const size_t ro = r_head_base + (size_t)i * 128;
        resid_k[ro + t] = src_k[so + t];
        resid_k[ro + 64 + t] = src_k[so + 64 + t];
        if (resid_mode == 2) {
            resid_v[ro + t] = src_v[so + t];
            resid_v[ro + 64 + t] = src_v[so + 64 + t];
        }
    }
}

/* ---------------- KIVI U4 Paged Global Attention (per-channel per-page K float2 + per-token per-16-dim V half2) ---------------- */
__kernel __attribute__((reqd_work_group_size(64, 1, 1)))
void attn_part_kv_paged_kivi_u4(const __global half* qkv, const __global long* posp,
                                const __global uchar* pool_k, const __global uchar* pool_v,
                                const __global float* k_scales, const __global half* v_scales,
                                const __global half* resid_k, const __global half* resid_v,
                                __global half* cur_kv,
                                const __global int* page_table,
                                const __global float* qnw, const __global float* knw, const __global float* invf,
                                __global float* part, const int g_layer, const int rope,
                                const int nsplit, const int resid_mode) {
    __local float qs[128], qs_sc[128], kcur[128], vcur[128], red[64], pk[64];
    const int t = get_local_id(0), h = get_group_id(0), sp = get_group_id(1), g = h / 8;
    const long pos = posp[0];
    __global float* P = part + ((size_t)h * nsplit + sp) * 130;
    if (pos < 0) {
        if (t == 0) { P[0] = -INFINITY; P[1] = 0.0f; }
        P[2 + t] = 0.0f; P[66 + t] = 0.0f;
        return;
    }
    const int nv = (int)pos + 1, s0 = sp * CH;
    if (s0 >= nv) {
        if (t == 0) { P[0] = -INFINITY; P[1] = 0.0f; }
        P[2 + t] = 0.0f; P[66 + t] = 0.0f;
        return;
    }
    const int phys = page_table[sp >> 1];
    const int off0 = (sp & 1) * CH;
    const size_t data_base0 = ((((size_t)phys * N_GLOBAL + (size_t)g_layer) * 4 + (size_t)g) * PAGE_SIZE + off0) * 64;
    const size_t ks_base = (((size_t)phys * N_GLOBAL + (size_t)g_layer) * 4 + (size_t)g) * 256;
    const size_t vm_base0 = ((((size_t)phys * N_GLOBAL + (size_t)g_layer) * 4 + (size_t)g) * PAGE_SIZE + off0) * 16;
    const size_t r_base0 = (((size_t)g_layer * 4 + (size_t)g) * PAGE_SIZE + off0) * 128;

    const int k_fp16_start = (resid_mode == 2) ? max(0, (int)pos - PAGE_SIZE) : (int)(pos & ~(long)(PAGE_SIZE - 1));
    const int v_fp16_start = (resid_mode == 2) ? max(0, (int)pos - PAGE_SIZE) : nv;

    const int is_cur = (nv - 1 < s0 + CH);
    float a = (float)qkv[h * 128 + t], b = (float)qkv[h * 128 + 64 + t];
    const float rq = rsqrt(pkv_wg_sum(a * a + b * b, red) / 128.0f + 1e-6f);
    a *= rq * qnw[t]; b *= rq * qnw[64 + t];
    float ang = 0.0f, c = 1.0f, sn = 0.0f;
    if (rope) { ang = (float)pos * invf[t]; c = cos(ang); sn = sin(ang); }
    const float q0 = a * c - b * sn;
    const float q1 = b * c + a * sn;
    qs[t] = q0; qs[64 + t] = q1;
    if (is_cur) {
        float ka = (float)qkv[4096 + g * 128 + t], kb = (float)qkv[4096 + g * 128 + 64 + t];
        const float rk = rsqrt(pkv_wg_sum(ka * ka + kb * kb, red) / 128.0f + 1e-6f);
        ka *= rk * knw[t]; kb *= rk * knw[64 + t];
        kcur[t] = ka * c - kb * sn; kcur[64 + t] = kb * c + ka * sn;
        vcur[t] = (float)qkv[4608 + g * 128 + t]; vcur[64 + t] = (float)qkv[4608 + g * 128 + 64 + t];
        if ((h & 7) == 0) {
            cur_kv[g * 128 + t] = (half)kcur[t];
            cur_kv[g * 128 + 64 + t] = (half)kcur[64 + t];
            cur_kv[512 + g * 128 + t] = (half)vcur[t];
            cur_kv[512 + g * 128 + 64 + t] = (half)vcur[64 + t];
        }
    }
    float q_min_bias = 0.0f;
    if (s0 < k_fp16_start) {
        const float sc0 = k_scales[ks_base + t * 2];
        const float mn0 = k_scales[ks_base + t * 2 + 1];
        const float sc1 = k_scales[ks_base + (64 + t) * 2];
        const float mn1 = k_scales[ks_base + (64 + t) * 2 + 1];
        qs_sc[t] = q0 * sc0;
        qs_sc[64 + t] = q1 * sc1;
        q_min_bias = pkv_wg_sum(q0 * mn0 + q1 * mn1, red);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const int s = s0 + t;
    float sc = -INFINITY;
    if (s < k_fp16_start && s < nv - 1) {
        const __global uchar* kr = pool_k + data_base0 + (size_t)t * 64;
        float acc = q_min_bias;
        for (int d = 0; d < 64; d += 8) {
            const uchar8 b8 = vload8(0, kr + d);
            const float8 lo = convert_float8(b8 & (uchar)15);
            const float8 hi = convert_float8(b8 >> 4);
            acc += lo.s0 * qs_sc[d]      + lo.s1 * qs_sc[d + 1]  + lo.s2 * qs_sc[d + 2]  + lo.s3 * qs_sc[d + 3]
                 + lo.s4 * qs_sc[d + 4]  + lo.s5 * qs_sc[d + 5]  + lo.s6 * qs_sc[d + 6]  + lo.s7 * qs_sc[d + 7]
                 + hi.s0 * qs_sc[d + 64] + hi.s1 * qs_sc[d + 65] + hi.s2 * qs_sc[d + 66] + hi.s3 * qs_sc[d + 67]
                 + hi.s4 * qs_sc[d + 68] + hi.s5 * qs_sc[d + 69] + hi.s6 * qs_sc[d + 70] + hi.s7 * qs_sc[d + 71];
        }
        sc = acc * 0.08838834764831845f;
    } else if (s < nv - 1) {
        const __global half* kr = resid_k + r_base0 + (size_t)t * 128;
        float acc = 0.0f;
        for (int d = 0; d < 128; d += 8) {
            const float8 k8 = convert_float8(vload8(0, kr + d));
            acc += k8.s0 * qs[d] + k8.s1 * qs[d + 1] + k8.s2 * qs[d + 2] + k8.s3 * qs[d + 3]
                 + k8.s4 * qs[d + 4] + k8.s5 * qs[d + 5] + k8.s6 * qs[d + 6] + k8.s7 * qs[d + 7];
        }
        sc = acc * 0.08838834764831845f;
    } else if (s == nv - 1) {
        float acc = 0.0f;
        for (int d = 0; d < 128; ++d) acc += qs[d] * kcur[d];
        sc = acc * 0.08838834764831845f;
    }
    const float m = pkv_wg_max(sc, red);
    const float e = (s < nv) ? exp(sc - m) : 0.0f;
    pk[t] = e;
    const float lsum = pkv_wg_sum(e, red);
    const int n = min(CH, nv - s0);
    const int vgrp = t >> 4;
    float a0 = 0.0f, a1 = 0.0f;
    for (int kk = 0; kk < n; ++kk) {
        const int si = s0 + kk;
        if (si == nv - 1) { a0 += pk[kk] * vcur[t]; a1 += pk[kk] * vcur[64 + t]; }
        else if (si >= v_fp16_start) {
            const __global half* vr = resid_v + r_base0 + (size_t)kk * 128;
            a0 += pk[kk] * (float)vr[t];
            a1 += pk[kk] * (float)vr[64 + t];
        } else {
            const __global half* vsc = v_scales + vm_base0 + (size_t)kk * 16;
            const float vs_lo = (float)vsc[vgrp * 2];
            const float vm_lo = (float)vsc[vgrp * 2 + 1];
            const float vs_hi = (float)vsc[(vgrp + 4) * 2];
            const float vm_hi = (float)vsc[(vgrp + 4) * 2 + 1];
            const uchar bv = pool_v[data_base0 + (size_t)kk * 64 + t];
            a0 += pk[kk] * ((float)(bv & 15u) * vs_lo + vm_lo);
            a1 += pk[kk] * ((float)(bv >> 4) * vs_hi + vm_hi);
        }
    }
    if (t == 0) { P[0] = m; P[1] = lsum; }
    P[2 + t] = a0; P[66 + t] = a1;
}

__kernel __attribute__((reqd_work_group_size(64, 1, 1))) __attribute__((intel_reqd_sub_group_size(16)))
void kv_store_paged_kivi_u4(const __global half* cur_kv, const __global long* posp,
                            __global uchar* pool_k, __global uchar* pool_v,
                            __global float* k_scales, __global half* v_scales,
                            __global half* resid_k, __global half* resid_v,
                            const __global int* page_table, const int g_layer, const int resid_mode) {
    const int g = get_group_id(0), t = get_local_id(0);
    const long pos = posp[0];
    if (pos < 0) return;
    const int phys = page_table[(int)(pos >> 7)];
    const int off = (int)(pos & 127);
    const size_t r_head_base = ((size_t)g_layer * 4 + (size_t)g) * PAGE_SIZE * 128;
    const size_t r_off = r_head_base + (size_t)off * 128;
    const size_t voff = ((((size_t)phys * N_GLOBAL + (size_t)g_layer) * 4 + (size_t)g) * PAGE_SIZE + off) * 64;
    const size_t vm_base = ((((size_t)phys * N_GLOBAL + (size_t)g_layer) * 4 + (size_t)g) * PAGE_SIZE + off) * 16;
    const int sg = t >> 4, lane = t & 15;

    const half hk0 = cur_kv[g * 128 + t], hk1 = cur_kv[g * 128 + 64 + t];
    resid_k[r_off + t] = hk0;
    resid_k[r_off + 64 + t] = hk1;

    const half hv0 = cur_kv[512 + g * 128 + t], hv1 = cur_kv[512 + g * 128 + 64 + t];
    if (resid_mode == 2) {
        resid_v[r_off + t] = hv0;
        resid_v[r_off + 64 + t] = hv1;
    }
    const float v0 = (float)hv0, v1 = (float)hv1;
    const float v0_mn = sub_group_reduce_min(v0), v0_mx = sub_group_reduce_max(v0);
    const half  v0_mn_h = (half)v0_mn;
    const float v0_m = (float)v0_mn_h;
    const half  v0_sc_h = (v0_mx > v0_m) ? (half)((v0_mx - v0_m) / 15.0f) : (half)0.0f;
    const float v0_sc = (float)v0_sc_h;
    const int vq0 = (v0_sc > 0.0f) ? clamp((int)rint((v0 - v0_m) / v0_sc), 0, 15) : 0;

    const float v1_mn = sub_group_reduce_min(v1), v1_mx = sub_group_reduce_max(v1);
    const half  v1_mn_h = (half)v1_mn;
    const float v1_m = (float)v1_mn_h;
    const half  v1_sc_h = (v1_mx > v1_m) ? (half)((v1_mx - v1_m) / 15.0f) : (half)0.0f;
    const float v1_sc = (float)v1_sc_h;
    const int vq1 = (v1_sc > 0.0f) ? clamp((int)rint((v1 - v1_m) / v1_sc), 0, 15) : 0;

    if (lane == 0) {
        v_scales[vm_base + sg * 2] = v0_sc_h;
        v_scales[vm_base + sg * 2 + 1] = v0_mn_h;
        v_scales[vm_base + (sg + 4) * 2] = v1_sc_h;
        v_scales[vm_base + (sg + 4) * 2 + 1] = v1_mn_h;
    }
    pool_v[voff + t] = (uchar)(vq0 | (vq1 << 4));

    if (off == PAGE_SIZE - 1) {
        float mn0 = (float)hk0, mx0 = (float)hk0;
        float mn1 = (float)hk1, mx1 = (float)hk1;
        for (int i = 0; i < PAGE_SIZE - 1; ++i) {
            const size_t ro = r_head_base + (size_t)i * 128;
            const float x0 = (float)resid_k[ro + t];
            const float x1 = (float)resid_k[ro + 64 + t];
            mn0 = fmin(mn0, x0); mx0 = fmax(mx0, x0);
            mn1 = fmin(mn1, x1); mx1 = fmax(mx1, x1);
        }
        const float sc0 = (mx0 > mn0) ? ((mx0 - mn0) / 15.0f) : 0.0f;
        const float sc1 = (mx1 > mn1) ? ((mx1 - mn1) / 15.0f) : 0.0f;
        const float inv0 = (sc0 > 0.0f) ? (1.0f / sc0) : 0.0f;
        const float inv1 = (sc1 > 0.0f) ? (1.0f / sc1) : 0.0f;
        const size_t ks_base = (((size_t)phys * N_GLOBAL + (size_t)g_layer) * 4 + (size_t)g) * 256;
        k_scales[ks_base + t * 2] = sc0;
        k_scales[ks_base + t * 2 + 1] = mn0;
        k_scales[ks_base + (64 + t) * 2] = sc1;
        k_scales[ks_base + (64 + t) * 2 + 1] = mn1;

        const size_t pk_page = (((size_t)phys * N_GLOBAL + (size_t)g_layer) * 4 + (size_t)g) * PAGE_SIZE * 64;
        for (int i = 0; i < PAGE_SIZE - 1; ++i) {
            const size_t ro = r_head_base + (size_t)i * 128;
            const size_t po = pk_page + (size_t)i * 64;
            const int q0 = (inv0 > 0.0f) ? clamp((int)rint(((float)resid_k[ro + t] - mn0) * inv0), 0, 15) : 0;
            const int q1 = (inv1 > 0.0f) ? clamp((int)rint(((float)resid_k[ro + 64 + t] - mn1) * inv1), 0, 15) : 0;
            pool_k[po + t] = (uchar)(q0 | (q1 << 4));
        }
        const size_t po_last = pk_page + (size_t)(PAGE_SIZE - 1) * 64;
        const int q0_last = (inv0 > 0.0f) ? clamp((int)rint(((float)hk0 - mn0) * inv0), 0, 15) : 0;
        const int q1_last = (inv1 > 0.0f) ? clamp((int)rint(((float)hk1 - mn1) * inv1), 0, 15) : 0;
        pool_k[po_last + t] = (uchar)(q0_last | (q1_last << 4));
    }
}

__kernel __attribute__((reqd_work_group_size(64, 1, 1))) __attribute__((intel_reqd_sub_group_size(16)))
void copy_prefill_to_paged_kivi_u4(const __global half* src_k, const __global half* src_v,
                                   __global uchar* pool_k, __global uchar* pool_v,
                                   __global float* k_scales, __global half* v_scales,
                                   __global half* resid_k, __global half* resid_v,
                                   const __global int* page_table, const int src_nslot,
                                   const int n_tok, const int g_layer, const int resid_mode) {
    const int p_idx = get_group_id(0), g = get_group_id(1), t = get_local_id(0);
    const int phys = page_table[p_idx];
    const int tok0 = p_idx * PAGE_SIZE;
    const int count = min(PAGE_SIZE, n_tok - tok0);
    const size_t pbase = (((size_t)phys * N_GLOBAL + (size_t)g_layer) * 4 + (size_t)g) * PAGE_SIZE * 64;
    const size_t vm_page = (((size_t)phys * N_GLOBAL + (size_t)g_layer) * 4 + (size_t)g) * PAGE_SIZE * 16;
    const size_t r_head_base = ((size_t)g_layer * 4 + (size_t)g) * PAGE_SIZE * 128;
    const int sg = t >> 4, lane = t & 15;

    for (int i = 0; i < count; ++i) {
        const size_t so = ((size_t)g * src_nslot + (tok0 + i)) * 128;
        const size_t doff = pbase + (size_t)i * 64;
        const size_t vm_base = vm_page + (size_t)i * 16;

        const float v0 = (float)src_v[so + t], v1 = (float)src_v[so + 64 + t];
        const float v0_mn = sub_group_reduce_min(v0), v0_mx = sub_group_reduce_max(v0);
        const half  v0_mn_h = (half)v0_mn;
        const float v0_m = (float)v0_mn_h;
        const half  v0_sc_h = (v0_mx > v0_m) ? (half)((v0_mx - v0_m) / 15.0f) : (half)0.0f;
        const float v0_sc = (float)v0_sc_h;
        const int vq0 = (v0_sc > 0.0f) ? clamp((int)rint((v0 - v0_m) / v0_sc), 0, 15) : 0;

        const float v1_mn = sub_group_reduce_min(v1), v1_mx = sub_group_reduce_max(v1);
        const half  v1_mn_h = (half)v1_mn;
        const float v1_m = (float)v1_mn_h;
        const half  v1_sc_h = (v1_mx > v1_m) ? (half)((v1_mx - v1_m) / 15.0f) : (half)0.0f;
        const float v1_sc = (float)v1_sc_h;
        const int vq1 = (v1_sc > 0.0f) ? clamp((int)rint((v1 - v1_m) / v1_sc), 0, 15) : 0;

        if (lane == 0) {
            v_scales[vm_base + sg * 2] = v0_sc_h;
            v_scales[vm_base + sg * 2 + 1] = v0_mn_h;
            v_scales[vm_base + (sg + 4) * 2] = v1_sc_h;
            v_scales[vm_base + (sg + 4) * 2 + 1] = v1_mn_h;
        }
        pool_v[doff + t] = (uchar)(vq0 | (vq1 << 4));
    }

    if (count == PAGE_SIZE) {
        const size_t so0 = ((size_t)g * src_nslot + tok0) * 128;
        float mn0 = (float)src_k[so0 + t], mx0 = mn0;
        float mn1 = (float)src_k[so0 + 64 + t], mx1 = mn1;
        for (int i = 1; i < PAGE_SIZE; ++i) {
            const size_t so = ((size_t)g * src_nslot + (tok0 + i)) * 128;
            const float x0 = (float)src_k[so + t];
            const float x1 = (float)src_k[so + 64 + t];
            mn0 = fmin(mn0, x0); mx0 = fmax(mx0, x0);
            mn1 = fmin(mn1, x1); mx1 = fmax(mx1, x1);
        }
        const float sc0 = (mx0 > mn0) ? ((mx0 - mn0) / 15.0f) : 0.0f;
        const float sc1 = (mx1 > mn1) ? ((mx1 - mn1) / 15.0f) : 0.0f;
        const float inv0 = (sc0 > 0.0f) ? (1.0f / sc0) : 0.0f;
        const float inv1 = (sc1 > 0.0f) ? (1.0f / sc1) : 0.0f;
        const size_t ks_base = (((size_t)phys * N_GLOBAL + (size_t)g_layer) * 4 + (size_t)g) * 256;
        k_scales[ks_base + t * 2] = sc0;
        k_scales[ks_base + t * 2 + 1] = mn0;
        k_scales[ks_base + (64 + t) * 2] = sc1;
        k_scales[ks_base + (64 + t) * 2 + 1] = mn1;

        for (int i = 0; i < PAGE_SIZE; ++i) {
            const size_t so = ((size_t)g * src_nslot + (tok0 + i)) * 128;
            const size_t doff = pbase + (size_t)i * 64;
            const int q0 = (inv0 > 0.0f) ? clamp((int)rint(((float)src_k[so + t] - mn0) * inv0), 0, 15) : 0;
            const int q1 = (inv1 > 0.0f) ? clamp((int)rint(((float)src_k[so + 64 + t] - mn1) * inv1), 0, 15) : 0;
            pool_k[doff + t] = (uchar)(q0 | (q1 << 4));
        }
    }

    const int r_start = (resid_mode == 2) ? max(0, n_tok - PAGE_SIZE) : (n_tok & ~(PAGE_SIZE - 1));
    const int i_r0 = max(0, r_start - tok0);
    for (int i = i_r0; i < count; ++i) {
        const size_t so = ((size_t)g * src_nslot + (tok0 + i)) * 128;
        const size_t ro = r_head_base + (size_t)i * 128;
        resid_k[ro + t] = src_k[so + t];
        resid_k[ro + 64 + t] = src_k[so + 64 + t];
        if (resid_mode == 2) {
            resid_v[ro + t] = src_v[so + t];
            resid_v[ro + 64 + t] = src_v[so + 64 + t];
        }
    }
}
"""


KV_QUANT_MODES = ("kivi", "kivi_r128", "pertok_r128", "pertok")


class FlintRTPagedKV(FlintRTLoraFast):
    """FlintRTLoraFast with a fixed-size paged global KV pool and configurable batch size & KV dtype."""

    def __init__(self, save_pt=LORA_NPZ, scaling=2.0, dev=0, max_ctx=4608, batch_ctx=4608,
                 batch_size=4, kv_pool_mb=2048, kv_dtype="fp16", kv_quant_mode="kivi",
                 gguf=None, log=print):
        if kv_dtype != "fp16" and kv_quant_mode not in KV_QUANT_MODES:
            raise ValueError(f"invalid kv_quant_mode={kv_quant_mode!r}; expected one of {KV_QUANT_MODES}")
        self.batch_size = batch_size
        self.kv_pool_mb = kv_pool_mb
        self.kv_dtype = kv_dtype
        self.kv_quant_mode = "fp16" if kv_dtype == "fp16" else kv_quant_mode
        self.is_kivi = (self.kv_dtype != "fp16") and (self.kv_quant_mode in ("kivi", "kivi_r128"))
        self.resid_mode = (
            0 if (self.kv_dtype == "fp16" or self.kv_quant_mode == "pertok")
            else (1 if self.kv_quant_mode == "kivi" else 2)
        )
        super().__init__(save_pt, scaling=scaling, dev=dev, max_ctx=max_ctx, gguf=gguf, log=log)
        self.init_paged_batch(batch_ctx=batch_ctx)

    def _build(self):
        super()._build()
        cl = self.cl
        gemv_bn_src = _make_gemv_bn_src(self.batch_size)
        self.p_bn = {
            ks: cl.Program(self.ctx, gemv_bn_src).build(f"-cl-mad-enable -DKS={ks} {self.clstd}")
            for ks in (8, 16)
        }
        self.p_pkv = cl.Program(self.ctx, PAGED_KV_SRC).build(f"-cl-mad-enable {self.clstd}")

    def init_paged_batch(self, batch_ctx=4608):
        """Allocate fixed paged KV pool + batch-N buffers and build the paged token plan."""
        cl = self.cl
        B = self.batch_size
        self.batch_ctx = batch_ctx
        self.max_pages_per_req = (batch_ctx + PAGE_SIZE - 1) // PAGE_SIZE

        # Compute fixed page pool size from --kv-pool-mb
        n_global = sum(1 for d in self.L if not d["sliding"])
        assert n_global == N_GLOBAL_LAYERS, f"expected {N_GLOBAL_LAYERS} global layers, got {n_global}"
        elem_bytes_k_per_tok = {"fp16": 2, "u8": 1, "u4": 0.5}[self.kv_dtype]
        kv_bytes_per_superpage = int(N_GLOBAL_LAYERS * 2 * F.KVH * PAGE_SIZE * F.HD * elem_bytes_k_per_tok)
        if self.kv_dtype == "fp16":
            k_scale_bytes_per_superpage = 0
            v_scale_bytes_per_superpage = 0
            scale_bytes_per_superpage = 0
        elif self.is_kivi:
            # K: per-channel per-page float2 (scale, min); V: per-token per-16-dim half2 x 8 (scale, min)
            k_scale_bytes_per_superpage = N_GLOBAL_LAYERS * F.KVH * F.HD * 2 * 4
            v_scale_bytes_per_superpage = N_GLOBAL_LAYERS * F.KVH * PAGE_SIZE * 16 * 2
            scale_bytes_per_superpage = k_scale_bytes_per_superpage + v_scale_bytes_per_superpage
        else:
            # Both K and V: per-token per-16-dim half2 x 8 (scale, min)
            k_scale_bytes_per_superpage = 0
            v_scale_bytes_per_superpage = 0
            scale_bytes_per_superpage = N_GLOBAL_LAYERS * 2 * F.KVH * PAGE_SIZE * 16 * 2
        bytes_per_superpage = kv_bytes_per_superpage + scale_bytes_per_superpage
        pool_bytes_target = int(self.kv_pool_mb) * 1024 * 1024
        self.n_pages = max(1, pool_bytes_target // bytes_per_superpage)

        per_pool_bytes = self.n_pages * (kv_bytes_per_superpage // 2)
        self.kv_pool_k = self.buf(per_pool_bytes)
        self.kv_pool_v = self.buf(per_pool_bytes)
        self.dummy_buf = self.buf(64)
        cl.enqueue_fill_buffer(self.q, self.dummy_buf, np.zeros(1, np.uint32), 0, 64)
        resid_bytes = N_GLOBAL_LAYERS * F.KVH * PAGE_SIZE * F.HD * 2
        if self.kv_dtype != "fp16":
            if self.is_kivi:
                self.kv_scales = None
                ks_bytes = self.n_pages * k_scale_bytes_per_superpage
                vs_bytes = self.n_pages * v_scale_bytes_per_superpage
                self.kv_k_scales = self.buf(ks_bytes)
                self.kv_v_scales = self.buf(vs_bytes)
                cl.enqueue_fill_buffer(self.q, self.kv_k_scales, np.zeros(1, np.uint32), 0, ks_bytes)
                cl.enqueue_fill_buffer(self.q, self.kv_v_scales, np.zeros(1, np.uint32), 0, vs_bytes)
                scale_bytes_total = ks_bytes + vs_bytes
            else:
                self.kv_k_scales = None
                self.kv_v_scales = None
                scale_bytes = self.n_pages * scale_bytes_per_superpage
                self.kv_scales = self.buf(scale_bytes)
                cl.enqueue_fill_buffer(self.q, self.kv_scales, np.zeros(1, np.uint32), 0, scale_bytes)
                scale_bytes_total = scale_bytes
            self.cur_kv_s = [self.buf(2 * F.KVH * F.HD * 2) for _ in range(B)]
            for cur_b in self.cur_kv_s:
                cl.enqueue_fill_buffer(self.q, cur_b, np.zeros(1, np.uint32), 0, cur_b.size)
            if self.resid_mode >= 1:
                self.resid_k_s = [self.buf(resid_bytes) for _ in range(B)]
                for rb in self.resid_k_s:
                    cl.enqueue_fill_buffer(self.q, rb, np.zeros(1, np.uint32), 0, resid_bytes)
            else:
                self.resid_k_s = [self.dummy_buf] * B
            if self.resid_mode == 2:
                self.resid_v_s = [self.buf(resid_bytes) for _ in range(B)]
                for rb in self.resid_v_s:
                    cl.enqueue_fill_buffer(self.q, rb, np.zeros(1, np.uint32), 0, resid_bytes)
            else:
                self.resid_v_s = [self.dummy_buf] * B
        else:
            self.kv_scales = None
            self.kv_k_scales = None
            self.kv_v_scales = None
            self.cur_kv_s = [None] * B
            self.resid_k_s = [self.dummy_buf] * B
            self.resid_v_s = [self.dummy_buf] * B
            scale_bytes_total = 0

        self.page_table_h = [np.zeros(self.max_pages_per_req, np.int32) for _ in range(B)]
        self.page_table_b = [self.buf(self.max_pages_per_req * 4) for _ in range(B)]

        # Batch-N activation buffers + persistent host staging arrays for non-blocking step_batch copies
        self.tp_h = [np.zeros(1, np.int32) for _ in range(B)]
        self.posb_h = [np.zeros(1, np.int64) for _ in range(B)]
        self.tp_b = [self.buf(arr=np.zeros(1, np.int32)) for _ in range(B)]
        self.posb_b = [self.buf(arr=np.zeros(1, np.int64)) for _ in range(B)]
        self.x_bn = self.buf(B * F.HID * 4)
        self.xh_bn = self.buf(B * F.HID * 2)
        self.qkv_bn = self.buf(B * 5120 * 2)
        self.att_bn = self.buf(B * 4096 * 2)
        self.gub_bn = self.buf(B * 12288 * 2)
        self.moe_bn = self.buf(B * F.HID * 4)
        self.logits_bn = self.buf(B * self.V * 2)
        self.logits_bn_h = np.empty((B, self.V), np.float16)

        sub = lambda buf, nbytes: [buf.get_sub_region(b * nbytes, nbytes) for b in range(B)]
        x_s = sub(self.x_bn, F.HID * 4)
        xh_s = sub(self.xh_bn, F.HID * 2)
        qkv_s = sub(self.qkv_bn, 5120 * 2)
        att_s = sub(self.att_bn, 4096 * 2)
        gub_s = sub(self.gub_bn, 12288 * 2)
        moe_s = sub(self.moe_bn, F.HID * 4)
        self.keep.extend(x_s + xh_s + qkv_s + att_s + gub_s + moe_s)

        b_nsplit = {F.WIN: -(-F.WIN // 64), batch_ctx: -(-batch_ctx // 64)}
        part_s = [self.buf(F.H * max(b_nsplit.values()) * 130 * 4) for _ in range(B)]
        rlog_s = [self.buf(256 * 4) for _ in range(B)]
        idx_s = [self.buf(6 * 4) for _ in range(B)]
        rw_s = [self.buf(6 * 4) for _ in range(B)]
        eact_s = [self.buf(6 * 512 * 4) for _ in range(B)]
        xrot_s = [self.buf(F.HID * 4) for _ in range(B)]
        eact_rot_s = [self.buf(6 * 512 * 4) for _ in range(B)]
        lg_s = [self.buf(512 * 4) for _ in range(B)]
        lu_s = [self.buf(512 * 4) for _ in range(B)]

        # Sliding-window layers keep fixed 513-token ring buffers per batch slot
        slide_kv_b = {}
        global_layer_map = {}
        g_idx = 0
        for L, d in enumerate(self.L):
            if d["sliding"]:
                slide_kv_b[L] = [(self.buf(F.KVH * F.WIN * F.HD * 2), self.buf(F.KVH * F.WIN * F.HD * 2))
                                 for _ in range(B)]
            else:
                global_layer_map[L] = g_idx
                g_idx += 1
        self.slide_kv_b = slide_kv_b
        self.global_layer_map = global_layer_map

        # Precompile copy_prefill_to_paged kernel
        if self.kv_dtype == "fp16":
            copy_kname = "copy_prefill_to_paged_f16"
        elif self.is_kivi:
            copy_kname = f"copy_prefill_to_paged_kivi_{self.kv_dtype}"
        else:
            copy_kname = f"copy_prefill_to_paged_{self.kv_dtype}"
        self.k_copy_paged = cl.Kernel(self.p_pkv, copy_kname)

        P = []

        def k(prog, name, gws, lws, *args):
            kern = cl.Kernel(prog, name)
            kern.set_args(*args)
            P.append((kern, gws, lws))

        for b in range(B):
            k(self.p_rt, "embed", (F.HID,), None, self.emb, self.tp_b[b], x_s[b])

        for L, d in enumerate(self.L):
            k(self.p_bn[8], "gemv_f16_norm_bn", (d["qkv"]["N"], 8), (16, 8),
              d["qkv"]["w"], self.x_bn, d["attn_norm"], self.qkv_bn, np.int32(d["qkv"]["K16"]), np.int32(5120))
            if d["sliding"]:
                ns = b_nsplit[F.WIN]
                for b in range(B):
                    kc, vc = slide_kv_b[L][b]
                    k(self.p_pkv, "attn_part_kv_safe", (F.H * 64, ns), (64, 1),
                      qkv_s[b], self.posb_b[b], kc, vc, d["qn"], d["kn"],
                      self.invf, part_s[b], np.int32(F.WIN), np.int32(F.WIN), np.int32(1), np.int32(ns))
                    k(self.p_pkv, "attn_combine_safe", (F.H * 128,), (128,),
                      part_s[b], d["sinks"], self.posb_b[b], att_s[b], np.int32(F.WIN), np.int32(ns))
            else:
                ns = b_nsplit[batch_ctx]
                gl = global_layer_map[L]
                for b in range(B):
                    if self.kv_dtype == "fp16":
                        k(self.p_pkv, "attn_part_kv_paged_f16", (F.H * 64, ns), (64, 1),
                          qkv_s[b], self.posb_b[b], self.kv_pool_k, self.kv_pool_v, self.page_table_b[b],
                          d["qn"], d["kn"], self.invf, part_s[b], np.int32(gl), np.int32(0), np.int32(ns))
                    elif self.is_kivi:
                        k(self.p_pkv, f"attn_part_kv_paged_kivi_{self.kv_dtype}", (F.H * 64, ns), (64, 1),
                          qkv_s[b], self.posb_b[b], self.kv_pool_k, self.kv_pool_v,
                          self.kv_k_scales, self.kv_v_scales, self.resid_k_s[b], self.resid_v_s[b],
                          self.cur_kv_s[b], self.page_table_b[b], d["qn"], d["kn"], self.invf,
                          part_s[b], np.int32(gl), np.int32(0), np.int32(ns), np.int32(self.resid_mode))
                        k(self.p_pkv, f"kv_store_paged_kivi_{self.kv_dtype}", (F.KVH * 64, 1), (64, 1),
                          self.cur_kv_s[b], self.posb_b[b], self.kv_pool_k, self.kv_pool_v,
                          self.kv_k_scales, self.kv_v_scales, self.resid_k_s[b], self.resid_v_s[b],
                          self.page_table_b[b], np.int32(gl), np.int32(self.resid_mode))
                    else:
                        k(self.p_pkv, f"attn_part_kv_paged_{self.kv_dtype}", (F.H * 64, ns), (64, 1),
                          qkv_s[b], self.posb_b[b], self.kv_pool_k, self.kv_pool_v, self.kv_scales,
                          self.resid_k_s[b], self.resid_v_s[b],
                          self.cur_kv_s[b], self.page_table_b[b], d["qn"], d["kn"], self.invf,
                          part_s[b], np.int32(gl), np.int32(0), np.int32(ns), np.int32(self.resid_mode))
                        k(self.p_pkv, f"kv_store_paged_{self.kv_dtype}", (F.KVH * 64, 1), (64, 1),
                          self.cur_kv_s[b], self.posb_b[b], self.kv_pool_k, self.kv_pool_v,
                          self.kv_scales, self.resid_k_s[b], self.resid_v_s[b],
                          self.page_table_b[b], np.int32(gl), np.int32(self.resid_mode))
                    k(self.p_pkv, "attn_combine_safe", (F.H * 128,), (128,),
                      part_s[b], d["sinks"], self.posb_b[b], att_s[b], np.int32(0), np.int32(ns))

            k(self.p_bn[16], "gemv_f16_acc_bn", (d["o"]["N"], 16), (16, 16),
              d["o"]["w"], self.att_bn, self.x_bn, np.int32(d["o"]["K16"]), np.int32(F.HID))
            if L >= 2:
                for b in range(B):
                    k(self.p_rt, "router_norm", (256 * 64,), (64,), d["router"], x_s[b], d["ffn_norm"], rlog_s[b])
                    k(self.p_rt, "topk_prep", (5 * 256,), (256,), rlog_s[b], idx_s[b], rw_s[b], x_s[b], d["ffn_norm"],
                      xh_s[b], xrot_s[b])
                    k(self.p_lora, "lora_gate_up_exps", (16 * 256,), (256,), xrot_s[b],
                      self.lora_exps[f"L{L}.ffn_gate_exps.A"], self.lora_exps[f"L{L}.ffn_gate_exps.B"],
                      self.lora_exps[f"L{L}.ffn_up_exps.A"], self.lora_exps[f"L{L}.ffn_up_exps.B"],
                      lg_s[b], lu_s[b], self.lora_scaling)
                    k(self.p_gu_rot_lora, "flint_gate_up", (6 * 32 * 16, self.KSG), (16, self.KSG),
                      xrot_s[b], idx_s[b], d["wg"], d["sg"], d["wu"], d["su"], eact_s[b], lg_s[b], lu_s[b])
                k(self.p_bn[16], "gemv_f16_bn", (d["gu"]["N"], 16), (16, 16),
                  d["gu"]["w"], self.xh_bn, self.gub_bn, np.int32(d["gu"]["K16"]), np.int32(2 * d["ffn"]))
                for b in range(B):
                    k(self.p_f16[16], "gemv_f16_rot6", (6 * 16, 16), (16, 16),
                      d["gu"]["w"], xh_s[b], gub_s[b], np.int32(d["gu"]["K16"]), np.int32(0), eact_s[b], eact_rot_s[b])
                    k(self.p_dn_rot, "flint_down", (128 * 16, self.KSD), (16, self.KSD),
                      eact_rot_s[b], idx_s[b], rw_s[b], d["wd"], d["sd"], moe_s[b])
                    k(self.p_lora, "lora_exp_down_rot", (16 * 256,), (256,), eact_rot_s[b], rw_s[b],
                      self.lora_exps[f"L{L}.ffn_down_exps.A"], self.lora_exps[f"L{L}.ffn_down_exps.B"],
                      moe_s[b], self.lora_scaling)
            else:
                k(self.p_bn[16], "gemv_f16_norm_bn", (d["gu"]["N"], 16), (16, 16),
                  d["gu"]["w"], self.x_bn, d["ffn_norm"], self.gub_bn, np.int32(d["gu"]["K16"]), np.int32(2 * d["ffn"]))
            k(self.p_bn[16], "gemv_f16_acc_glu_add_bn", (d["down"]["N"], 16), (16, 16),
              d["down"]["w"], self.gub_bn, self.x_bn, np.int32(d["down"]["K16"]), np.int32(d["ffn"]),
              self.moe_bn, np.int32(L >= 2))

        k(self.p_bn[16], "gemv_q41_norm_bn", (self.head["N"], 16), (16, 16),
          self.head["w"], self.head["d"], self.head["m"], self.x_bn, self.out_norm, self.logits_bn,
          np.int32(self.head["G"]), np.int32(self.V))
        self.plan_bn = P
        actual_pool_mb = (per_pool_bytes * 2 + scale_bytes_total) / (1024 ** 2)
        resid_mb = (B * resid_bytes * (1 if self.resid_mode == 1 else (2 if self.resid_mode == 2 else 0))) / (1024 ** 2)
        total_vram_mb = sum(getattr(b, "size", 0) for b in self.keep) / (1024 ** 2)
        mode_tag = f"{self.kv_dtype}" if self.kv_dtype == "fp16" else f"{self.kv_dtype}/{self.kv_quant_mode}"
        self.log(f"paged batch-{B} plan: {len(P)} launches (batch_ctx={batch_ctx}, "
                 f"kv={mode_tag}, pages={self.n_pages} x {PAGE_SIZE} tok = {actual_pool_mb:.1f} MiB, "
                 f"resid={resid_mb:.1f} MiB, total_vram={total_vram_mb:.1f} MiB)")
        if total_vram_mb > 14500.0:
            self.log(f"  [WARN] total allocated VRAM ({total_vram_mb:.1f} MiB) > 14500 MiB; on 16 GiB WDDM GPUs "
                     f"this can trigger PCIe eviction (consider lowering --kv-pool-mb, e.g. 768-1024)")

    def read_paged_kv_dequant(self, pages, n_tok, slot=0):
        """Read effective stored global-layer K and V for `pages` (tokens 0..n_tok-1) as seen by attention
        at position `n_tok`, dequantized to float32 arrays of shape (N_GLOBAL_LAYERS, F.KVH, n_tok, F.HD)."""
        cl = self.cl
        self.q.finish()
        n_pages_req = len(pages)
        assert n_tok <= n_pages_req * PAGE_SIZE
        k_out = np.zeros((N_GLOBAL_LAYERS, F.KVH, n_tok, F.HD), np.float32)
        v_out = np.zeros((N_GLOBAL_LAYERS, F.KVH, n_tok, F.HD), np.float32)

        for p_idx, phys in enumerate(pages):
            tok0 = p_idx * PAGE_SIZE
            cnt = min(PAGE_SIZE, n_tok - tok0)
            if cnt <= 0:
                break
            if self.kv_dtype == "fp16":
                stride = N_GLOBAL_LAYERS * F.KVH * PAGE_SIZE * F.HD * 2
                hk = np.empty((N_GLOBAL_LAYERS, F.KVH, PAGE_SIZE, F.HD), np.float16)
                hv = np.empty((N_GLOBAL_LAYERS, F.KVH, PAGE_SIZE, F.HD), np.float16)
                cl.enqueue_copy(self.q, hk, self.kv_pool_k, device_offset=phys * stride)
                cl.enqueue_copy(self.q, hv, self.kv_pool_v, device_offset=phys * stride)
                k_out[:, :, tok0:tok0 + cnt, :] = hk[:, :, :cnt, :].astype(np.float32)
                v_out[:, :, tok0:tok0 + cnt, :] = hv[:, :, :cnt, :].astype(np.float32)
            elif self.is_kivi:
                # V: per-token per-16-dim half2
                vs_stride = N_GLOBAL_LAYERS * F.KVH * PAGE_SIZE * 16 * 2
                hvs = np.empty((N_GLOBAL_LAYERS, F.KVH, PAGE_SIZE, 8, 2), np.float16)
                cl.enqueue_copy(self.q, hvs, self.kv_v_scales, device_offset=phys * vs_stride)
                vsc = hvs[:, :, :cnt, :, 0:1].astype(np.float32)
                vmn = hvs[:, :, :cnt, :, 1:2].astype(np.float32)
                # K: per-channel float2 (only sealed full pages are in pool_k)
                ks_stride = N_GLOBAL_LAYERS * F.KVH * F.HD * 2 * 4
                if cnt == PAGE_SIZE:
                    fks = np.empty((N_GLOBAL_LAYERS, F.KVH, F.HD, 2), np.float32)
                    cl.enqueue_copy(self.q, fks, self.kv_k_scales, device_offset=phys * ks_stride)
                    ksc = fks[:, :, None, :, 0]
                    kmn = fks[:, :, None, :, 1]
                if self.kv_dtype == "u8":
                    stride = N_GLOBAL_LAYERS * F.KVH * PAGE_SIZE * F.HD
                    qv = np.empty((N_GLOBAL_LAYERS, F.KVH, PAGE_SIZE, F.HD), np.uint8)
                    cl.enqueue_copy(self.q, qv, self.kv_pool_v, device_offset=phys * stride)
                    dv = qv[:, :, :cnt, :].reshape(N_GLOBAL_LAYERS, F.KVH, cnt, 8, 16).astype(np.float32) * vsc + vmn
                    v_out[:, :, tok0:tok0 + cnt, :] = dv.reshape(N_GLOBAL_LAYERS, F.KVH, cnt, F.HD)
                    if cnt == PAGE_SIZE:
                        qk = np.empty((N_GLOBAL_LAYERS, F.KVH, PAGE_SIZE, F.HD), np.uint8)
                        cl.enqueue_copy(self.q, qk, self.kv_pool_k, device_offset=phys * stride)
                        k_out[:, :, tok0:tok0 + cnt, :] = qk.astype(np.float32) * ksc + kmn
                else:  # u4
                    stride = N_GLOBAL_LAYERS * F.KVH * PAGE_SIZE * 64
                    qv = np.empty((N_GLOBAL_LAYERS, F.KVH, PAGE_SIZE, 64), np.uint8)
                    cl.enqueue_copy(self.q, qv, self.kv_pool_v, device_offset=phys * stride)
                    qv_lo = (qv[:, :, :cnt, :] & 0x0F).reshape(N_GLOBAL_LAYERS, F.KVH, cnt, 4, 16).astype(np.float32)
                    qv_hi = (qv[:, :, :cnt, :] >> 4).reshape(N_GLOBAL_LAYERS, F.KVH, cnt, 4, 16).astype(np.float32)
                    dv = np.concatenate([qv_lo, qv_hi], axis=3) * vsc + vmn
                    v_out[:, :, tok0:tok0 + cnt, :] = dv.reshape(N_GLOBAL_LAYERS, F.KVH, cnt, F.HD)
                    if cnt == PAGE_SIZE:
                        qk = np.empty((N_GLOBAL_LAYERS, F.KVH, PAGE_SIZE, 64), np.uint8)
                        cl.enqueue_copy(self.q, qk, self.kv_pool_k, device_offset=phys * stride)
                        qk_full = np.concatenate([qk & 0x0F, qk >> 4], axis=3).astype(np.float32)
                        k_out[:, :, tok0:tok0 + cnt, :] = qk_full * ksc + kmn
            else:
                sc_stride = N_GLOBAL_LAYERS * 2 * F.KVH * PAGE_SIZE * 16 * 2
                hsc = np.empty((N_GLOBAL_LAYERS, 2, F.KVH, PAGE_SIZE, 8, 2), np.float16)
                cl.enqueue_copy(self.q, hsc, self.kv_scales, device_offset=phys * sc_stride)
                ksc = hsc[:, 0, :, :cnt, :, 0:1].astype(np.float32)
                kmn = hsc[:, 0, :, :cnt, :, 1:2].astype(np.float32)
                vsc = hsc[:, 1, :, :cnt, :, 0:1].astype(np.float32)
                vmn = hsc[:, 1, :, :cnt, :, 1:2].astype(np.float32)
                if self.kv_dtype == "u8":
                    stride = N_GLOBAL_LAYERS * F.KVH * PAGE_SIZE * F.HD
                    qk = np.empty((N_GLOBAL_LAYERS, F.KVH, PAGE_SIZE, F.HD), np.uint8)
                    qv = np.empty((N_GLOBAL_LAYERS, F.KVH, PAGE_SIZE, F.HD), np.uint8)
                    cl.enqueue_copy(self.q, qk, self.kv_pool_k, device_offset=phys * stride)
                    cl.enqueue_copy(self.q, qv, self.kv_pool_v, device_offset=phys * stride)
                    dk = qk[:, :, :cnt, :].reshape(N_GLOBAL_LAYERS, F.KVH, cnt, 8, 16).astype(np.float32) * ksc + kmn
                    dv = qv[:, :, :cnt, :].reshape(N_GLOBAL_LAYERS, F.KVH, cnt, 8, 16).astype(np.float32) * vsc + vmn
                    k_out[:, :, tok0:tok0 + cnt, :] = dk.reshape(N_GLOBAL_LAYERS, F.KVH, cnt, F.HD)
                    v_out[:, :, tok0:tok0 + cnt, :] = dv.reshape(N_GLOBAL_LAYERS, F.KVH, cnt, F.HD)
                else:  # u4
                    stride = N_GLOBAL_LAYERS * F.KVH * PAGE_SIZE * 64
                    qk = np.empty((N_GLOBAL_LAYERS, F.KVH, PAGE_SIZE, 64), np.uint8)
                    qv = np.empty((N_GLOBAL_LAYERS, F.KVH, PAGE_SIZE, 64), np.uint8)
                    cl.enqueue_copy(self.q, qk, self.kv_pool_k, device_offset=phys * stride)
                    cl.enqueue_copy(self.q, qv, self.kv_pool_v, device_offset=phys * stride)
                    qk_lo = (qk[:, :, :cnt, :] & 0x0F).reshape(N_GLOBAL_LAYERS, F.KVH, cnt, 4, 16).astype(np.float32)
                    qk_hi = (qk[:, :, :cnt, :] >> 4).reshape(N_GLOBAL_LAYERS, F.KVH, cnt, 4, 16).astype(np.float32)
                    qv_lo = (qv[:, :, :cnt, :] & 0x0F).reshape(N_GLOBAL_LAYERS, F.KVH, cnt, 4, 16).astype(np.float32)
                    qv_hi = (qv[:, :, :cnt, :] >> 4).reshape(N_GLOBAL_LAYERS, F.KVH, cnt, 4, 16).astype(np.float32)
                    dk = np.concatenate([qk_lo, qk_hi], axis=3) * ksc + kmn
                    dv = np.concatenate([qv_lo, qv_hi], axis=3) * vsc + vmn
                    k_out[:, :, tok0:tok0 + cnt, :] = dk.reshape(N_GLOBAL_LAYERS, F.KVH, cnt, F.HD)
                    v_out[:, :, tok0:tok0 + cnt, :] = dv.reshape(N_GLOBAL_LAYERS, F.KVH, cnt, F.HD)

        # Overlay active fp16 residual tokens matching attention at position `n_tok`
        if self.resid_mode >= 1 and n_tok > 0:
            k_fp16_start = max(0, n_tok - PAGE_SIZE) if self.resid_mode == 2 else (n_tok & ~(PAGE_SIZE - 1))
            if k_fp16_start < n_tok:
                rk = np.empty((N_GLOBAL_LAYERS, F.KVH, PAGE_SIZE, F.HD), np.float16)
                cl.enqueue_copy(self.q, rk, self.resid_k_s[slot])
                rk_f32 = rk.astype(np.float32)
                for s in range(k_fp16_start, n_tok):
                    k_out[:, :, s, :] = rk_f32[:, :, s & (PAGE_SIZE - 1), :]
        if self.resid_mode == 2 and n_tok > 0:
            v_fp16_start = max(0, n_tok - PAGE_SIZE)
            rv = np.empty((N_GLOBAL_LAYERS, F.KVH, PAGE_SIZE, F.HD), np.float16)
            cl.enqueue_copy(self.q, rv, self.resid_v_s[slot])
            rv_f32 = rv.astype(np.float32)
            for s in range(v_fp16_start, n_tok):
                v_out[:, :, s, :] = rv_f32[:, :, s & (PAGE_SIZE - 1), :]
        return k_out, v_out

    def set_page_table(self, b, pages):
        n = len(pages)
        self.page_table_h[b][:n] = pages
        self.cl.enqueue_copy(self.q, self.page_table_b[b], self.page_table_h[b][:n])

    def set_page_table_entry(self, b, logical_idx, phys_page):
        self.page_table_h[b][logical_idx] = phys_page
        arr = np.array([phys_page], np.int32)
        self.cl.enqueue_copy(self.q, self.page_table_b[b], arr, device_offset=logical_idx * 4)

    def copy_kv_to_slot(self, b, n_tok, pages):
        """Copy prefilled single-stream KV cache (positions 0..n_tok-1) into batch slot b's sliding + paged KV."""
        cl = self.cl
        self.set_page_table(b, pages)
        n_pages_req = len(pages)
        slide_bytes = F.KVH * F.WIN * F.HD * 2
        for L, d in enumerate(self.L):
            if d["sliding"]:
                dst_kc, dst_vc = self.slide_kv_b[L][b]
                cl.enqueue_copy(self.q, dst_kc, d["kc"], byte_count=slide_bytes)
                cl.enqueue_copy(self.q, dst_vc, d["vc"], byte_count=slide_bytes)
            else:
                gl = self.global_layer_map[L]
                if self.kv_dtype == "fp16":
                    self.k_copy_paged.set_args(
                        d["kc"], d["vc"], self.kv_pool_k, self.kv_pool_v,
                        self.page_table_b[b], np.int32(d["nslot"]), np.int32(n_tok), np.int32(gl)
                    )
                elif self.is_kivi:
                    self.k_copy_paged.set_args(
                        d["kc"], d["vc"], self.kv_pool_k, self.kv_pool_v,
                        self.kv_k_scales, self.kv_v_scales, self.resid_k_s[b], self.resid_v_s[b],
                        self.page_table_b[b], np.int32(d["nslot"]), np.int32(n_tok),
                        np.int32(gl), np.int32(self.resid_mode)
                    )
                else:
                    self.k_copy_paged.set_args(
                        d["kc"], d["vc"], self.kv_pool_k, self.kv_pool_v, self.kv_scales,
                        self.resid_k_s[b], self.resid_v_s[b],
                        self.page_table_b[b], np.int32(d["nslot"]), np.int32(n_tok),
                        np.int32(gl), np.int32(self.resid_mode)
                    )
                cl.enqueue_nd_range_kernel(self.q, self.k_copy_paged, (n_pages_req * 64, F.KVH), (64, 1))

    def step_batch(self, toks, poss):
        """Step B tokens simultaneously -> float32 logits [B, V]. Inactive slots should pass pos=-1."""
        cl = self.cl
        B = self.batch_size
        for b in range(B):
            self.tp_h[b][0] = toks[b]
            self.posb_h[b][0] = poss[b]
            cl.enqueue_copy(self.q, self.tp_b[b], self.tp_h[b], is_blocking=False)
            cl.enqueue_copy(self.q, self.posb_b[b], self.posb_h[b], is_blocking=False)
        for i, (kern, g, l) in enumerate(self.plan_bn):
            cl.enqueue_nd_range_kernel(self.q, kern, g, l)
            if (i + 1) % 96 == 0:
                self.q.flush()
        cl.enqueue_copy(self.q, self.logits_bn_h, self.logits_bn)
        return self.logits_bn_h.astype(np.float32)


class _Req:
    """Per-request state for continuous paged-KV batch decoding."""

    def __init__(self, ids, n_predict, body, stops, hold, emit, rng):
        self.ids = ids
        self.n_predict = n_predict
        self.body = body
        self.stops = stops
        self.hold = hold
        self.emit = emit
        self.rng = rng
        self.done = threading.Event()
        self.result = None
        self.error = None

        self.lg = None
        self.reused = 0
        self.t_queued = time.perf_counter()
        self.t_prefill_start = 0.0
        self.t_prefill_end = 0.0
        self.hist = list(ids)
        self.gen = []
        self.stop_type = "limit"
        self.word = ""
        self.text = ""
        self.sent = 0
        self.base = 0
        self.base_txt = ""
        self.pos = len(ids)
        self.think_closed = False
        self.pages = []


class PagedKVServer:
    """Drop-in replacement for flint_server.Server with fixed-pool paged KV and batch-N execution."""

    def __init__(self, a, engine, tok):
        self.a = a
        self.eng = engine
        self.rt = engine.rt
        self.tok = tok
        self.batch_size = self.rt.batch_size
        self.batch_ctx = self.rt.batch_ctx
        self.rng_lock = threading.Lock()
        self.seed_counter = a.seed
        self.cond = threading.Condition()
        self.queue = collections.deque()
        self.free_pages = collections.deque(range(self.rt.n_pages))
        self.stop_flag = False
        self.last_progress = time.perf_counter()
        self.active_count = 0
        self.worker = threading.Thread(target=self._worker_loop, daemon=True)
        self.worker.start()

    def is_healthy(self, stall_s=240.0):
        if self.stop_flag or not self.worker.is_alive():
            return False, "worker_dead"
        if (self.active_count > 0 or len(self.queue) > 0) and (time.perf_counter() - self.last_progress > stall_s):
            return False, "stalled"
        return True, "ok"

    def pool_stats(self):
        total = self.rt.n_pages
        free = len(self.free_pages)
        return {
            "kv_dtype": self.rt.kv_dtype,
            "kv_quant_mode": self.rt.kv_quant_mode,
            "kv_pool_mb": self.rt.kv_pool_mb,
            "page_size": PAGE_SIZE,
            "pages_total": total,
            "pages_free": free,
            "pages_used": total - free,
            "batch_size": self.batch_size,
            "queued": len(self.queue),
        }

    def prepare(self, prompt, think=None):
        prompt = FS.to_flint(prompt)
        if prompt.endswith("<|assistant|>"):
            mode = think if think in ("off", "on", "auto") else self.a.think
            prompt += {"off": "<think></think>", "on": "<think>", "auto": ""}[mode]
        return prompt

    def _next_rng(self):
        with self.rng_lock:
            s = self.seed_counter
            self.seed_counter += 1
        return np.random.default_rng(s)

    def generate(self, body, emit):
        if self.stop_flag or not self.worker.is_alive():
            raise RuntimeError("paged-kv worker thread is not alive")
        prompt = self.prepare(str(body.get("prompt", "")), body.get("think"))
        ids = self.tok.encode(prompt, add_special_tokens=False).ids
        if not ids:
            raise ValueError("empty prompt")
        n_predict = int(body.get("n_predict", 512))
        if n_predict < 0:
            n_predict = self.batch_ctx
        room = min(self.eng.ctx, self.batch_ctx) - len(ids)
        if room < 1:
            raise ValueError(f"prompt is {len(ids)} tokens; batch_ctx is {self.batch_ctx}")
        n_predict = min(n_predict, room)
        pages_needed = (len(ids) + PAGE_SIZE - 1) // PAGE_SIZE
        if pages_needed > self.rt.n_pages:
            raise ValueError(f"prompt needs {pages_needed} pages, pool only has {self.rt.n_pages} pages")
        stops = [s for s in (body.get("stop") or []) if s]
        hold = max((len(s) for s in stops), default=1) - 1
        req = _Req(ids, n_predict, body, stops, hold, emit, self._next_rng())
        with self.cond:
            self.queue.append(req)
            self.cond.notify()
        while not req.done.wait(timeout=5.0):
            if self.stop_flag or not self.worker.is_alive():
                raise RuntimeError("paged-kv worker thread stopped")
        if req.error is not None:
            raise req.error
        return req.result

    def _free_req_pages(self, req):
        while req.pages:
            self.free_pages.append(req.pages.pop())

    def _prefill_into_slot(self, req, b):
        req.t_prefill_start = time.perf_counter()
        req.lg = self.eng.prefill(req.ids)
        req.reused = getattr(self.eng, "reused", 0)
        self.rt.copy_kv_to_slot(b, len(req.ids), req.pages)
        req.t_prefill_end = time.perf_counter()

    def _finish_slot(self, req):
        self._free_req_pages(req)
        if len(req.text) > req.sent:
            req.emit(req.text[req.sent:])
        t2 = time.perf_counter()
        pm = (req.t_prefill_end - req.t_prefill_start) * 1e3
        gm = (t2 - req.t_prefill_end) * 1e3
        pn = len(req.ids) - req.reused
        if self.a.log:
            print(f"[flint-paged] prompt {len(req.ids)} tok ({req.reused} cached, {pn} run in {pm / 1e3:.2f}s), "
                  f"{len(req.gen)} new tok in {gm / 1e3:.1f}s = {len(req.gen) / max(gm, 1e-6) * 1e3:.1f} tok/s, "
                  f"stop: {req.stop_type}, pages_free={len(self.free_pages)}/{self.rt.n_pages}", flush=True)
        req.result = {
            "content": "",
            "stop": True,
            "stop_type": req.stop_type,
            "stopped_eos": req.stop_type == "eos",
            "stopped_word": req.stop_type == "word",
            "stopped_limit": req.stop_type == "limit",
            "stopping_word": req.word,
            "tokens_predicted": len(req.gen),
            "tokens_evaluated": len(req.ids),
            "tokens_cached": req.reused,
            "timings": {
                "prompt_n": pn,
                "cache_n": req.reused,
                "prompt_ms": round(pm, 1),
                "prompt_per_second": round(pn / max(pm, 1e-6) * 1e3, 1),
                "predicted_n": len(req.gen),
                "predicted_ms": round(gm, 1),
                "predicted_per_second": round(len(req.gen) / max(gm, 1e-6) * 1e3, 1),
            },
        }
        req.done.set()

    def _advance_slot_from_logits(self, req):
        """Sample one token from req.lg, update text/stops, and return next_tok or None if finished."""
        if len(req.gen) >= req.n_predict:
            req.stop_type = "limit"
            return None
        budget = getattr(self.a, "think_budget", 0) or 0
        if budget > 0 and not req.think_closed and len(req.gen) >= budget:
            t = END_THINK_ID
            req.think_closed = True
        else:
            t = FS.sample(req.lg, req.hist, req.body, req.rng)
            if t == END_THINK_ID:
                req.think_closed = True
            elif t in FS.EOS_IDS:
                req.stop_type = "eos"
                return None
        req.gen.append(t)
        req.hist.append(t)
        tail = self.tok.decode(req.gen[req.base:], skip_special_tokens=False)
        if tail.endswith("\ufffd"):
            if len(req.gen) >= req.n_predict:
                req.stop_type = "limit"
                return None
            return t
        req.text = req.base_txt + tail
        if len(req.gen) - req.base > 32:
            req.base, req.base_txt = len(req.gen), req.text
        hits = [(req.text.find(s), s) for s in req.stops if s in req.text]
        if hits:
            cut, word = min(hits)
            req.text, req.stop_type, req.word = req.text[:cut], "word", word
            return None
        if len(req.text) - req.hold > req.sent:
            req.emit(req.text[req.sent:len(req.text) - req.hold])
            req.sent = len(req.text) - req.hold
        if len(req.gen) >= req.n_predict:
            req.stop_type = "limit"
            return None
        return t

    def _fill_empty_slots(self, slots):
        for b in range(self.batch_size):
            if slots[b] is not None:
                continue
            with self.cond:
                if not self.queue:
                    break
                head = self.queue[0]
                pages_needed = (len(head.ids) + PAGE_SIZE - 1) // PAGE_SIZE
                if len(self.free_pages) < pages_needed:
                    break
                req = self.queue.popleft()
            req.pages = [self.free_pages.popleft() for _ in range(pages_needed)]
            try:
                self._prefill_into_slot(req, b)
                slots[b] = req
            except Exception as e:
                self._free_req_pages(req)
                req.error = e
                req.done.set()

    def _fail_slot(self, slots, b, err):
        req = slots[b]
        if req is not None:
            print(f"[flint-paged] slot {b} failed: {err!r}", flush=True)
            self._free_req_pages(req)
            req.error = err
            req.done.set()
            slots[b] = None

    def _worker_loop(self):
        B = self.batch_size
        slots = [None] * B
        while not self.stop_flag:
            with self.cond:
                while not self.queue and all(s is None for s in slots) and not self.stop_flag:
                    self.cond.wait()
            if self.stop_flag:
                break
            self.last_progress = time.perf_counter()
            self._fill_empty_slots(slots)

            next_tok = [0] * B
            next_pos = [-1] * B
            any_active = False

            for b in range(B):
                req = slots[b]
                if req is None:
                    continue
                try:
                    t = self._advance_slot_from_logits(req)
                    if t is None:
                        self._finish_slot(req)
                        slots[b] = None
                        self._fill_empty_slots(slots)
                        req = slots[b]
                        if req is None:
                            continue
                        t = self._advance_slot_from_logits(req)
                        if t is None:
                            self._finish_slot(req)
                            slots[b] = None
                            continue
                except Exception as e:
                    self._fail_slot(slots, b, e)
                    continue

                logical_page = req.pos // PAGE_SIZE
                if logical_page >= len(req.pages):
                    if not self.free_pages:
                        print(f"[flint-paged] slot {b} stopped: KV pool full ({self.rt.n_pages} pages)", flush=True)
                        req.stop_type = "limit"
                        self._finish_slot(req)
                        slots[b] = None
                        continue
                    phys = self.free_pages.popleft()
                    req.pages.append(phys)
                    self.rt.set_page_table_entry(b, logical_page, phys)

                next_tok[b] = t
                next_pos[b] = req.pos
                req.pos += 1
                any_active = True

            self.active_count = sum(1 for s in slots if s is not None)
            if not any_active:
                continue

            try:
                lg_bn = self.rt.step_batch(next_tok, next_pos)
            except Exception as e:
                print(f"[flint-paged] step_batch failed: {e!r}", flush=True)
                for b in range(B):
                    self._fail_slot(slots, b, e)
                self.active_count = 0
                continue
            self.last_progress = time.perf_counter()
            for b in range(B):
                if slots[b] is not None:
                    slots[b].lg = lg_bn[b]


def handler_for(srv):
    Base = FS.handler_for(srv)

    class PagedHandler(Base):
        def do_GET(self):
            if self.path.rstrip("/") == "/health":
                ok, reason = srv.is_healthy()
                payload = {"status": "ok" if ok else "unhealthy", "reason": reason, "active": srv.active_count}
                payload.update(srv.pool_stats())
                return self._json(payload, code=200 if ok else 503)
            return super().do_GET()

        def _chat(self, body):
            try:
                return super()._chat(body)
            except RuntimeError as e:
                return self._json({"error": {"message": str(e)}}, 500)

    return PagedHandler


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--lora", default=LORA_NPZ, help="path to LoRA .npz")
    ap.add_argument("--cache", default="flint_cache", help="folder for the repacked weights")
    ap.add_argument("--dev", type=int, default=0, help="OpenCL GPU index")
    ap.add_argument("--port", type=int, default=8095)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--ctx", type=int, default=4608, help="prefill/batch context length (prompt + answer)")
    ap.add_argument("--ckpt", type=int, default=1024, help="prefix cache checkpoint interval")
    ap.add_argument("--batch", type=int, default=4, help="concurrent batch size (e.g. 2, 4, 6)")
    ap.add_argument("--kv-pool-mb", type=int, default=2048, help="fixed paged KV pool size in MiB")
    ap.add_argument("--kv-dtype", choices=("fp16", "u8", "u4"), default="fp16", help="paged KV cache precision")
    ap.add_argument("--kv-quant-mode", choices=KV_QUANT_MODES, default="kivi",
                    help="quantization scheme for u8/u4 (kivi=per-channel K + active-page fp16, "
                         "kivi_r128=+last-128-tok fp16 K/V window, pertok_r128=per-token + r128, pertok=baseline)")
    ap.add_argument("--think", choices=("off", "on", "auto"), default="off")
    ap.add_argument("--think-budget", type=int, default=0, help="Force </think> after N thinking tokens (0=off)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log", action="store_true", help="one line per request (tokens, cache, speed)")
    a = ap.parse_args(argv)

    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(a.tokenizer)
    F.CFG.update(tokenizer=a.tokenizer, cache=a.cache)
    rt = FlintRTPagedKV(
        a.lora, scaling=2.0, dev=a.dev, max_ctx=a.ctx, batch_ctx=a.ctx,
        batch_size=a.batch, kv_pool_mb=a.kv_pool_mb, kv_dtype=a.kv_dtype,
        kv_quant_mode=a.kv_quant_mode, gguf=a.gguf,
        log=lambda s="": print(f"[flint-paged] {s}", flush=True),
    )
    eng = FS.FlintEngine(rt, every=a.ckpt)
    srv = PagedKVServer(a, eng, tok)
    httpd = ThreadingHTTPServer((a.host, a.port), handler_for(srv))
    print(f"[flint-paged] ready on http://{a.host}:{a.port} (think {a.think}, ctx {a.ctx}, "
          f"batch {a.batch}, kv_pool_mb {a.kv_pool_mb}, kv_dtype {a.kv_dtype}, "
          f"kv_quant_mode {rt.kv_quant_mode})", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("[flint-paged] stopped (Ctrl+C)")
    return httpd


if __name__ == "__main__":
    main()
