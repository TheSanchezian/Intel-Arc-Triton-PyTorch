"""Fast FlintRT + exact LoRA runtime:
- Attention, dense, and shared-expert projections merged into fp16 (W' = dequant(Q4_1 W) + scale * B @ A) on GPU at load.
- Uses k18 fused token plan (on-the-fly RMSNorm, in-kernel KV store, Hadamard rotation in topk_prep & shared gate+up).
- Routed-expert LoRA adapters fused into 2 launches per MoE layer (lora_gate_up_exps + lora_exp_down_rot) using pre-rotated activations.
"""
import os
import sys
import time
import numpy as np

sys.path.insert(0, r"E:\flint_train")
import flint_rt as F

LORA_FAST_SRC = r"""
#pragma OPENCL EXTENSION cl_khr_fp16 : enable

/* Dequantize Q4_1 (N/16, G, 4, 16) + merge scale * B @ A into fp16 packed (N_tot/16, K/8, 4, 16) uint32 */
__attribute__((reqd_work_group_size(16, 1, 1))) __attribute__((intel_reqd_sub_group_size(16)))
__kernel void dequant_merge_q41_to_f16(
        const __global uint* restrict w,
        const __global half* restrict d,
        const __global half* restrict m,
        const __global float* restrict A,
        const __global float* restrict B,
        __global uint* restrict out,
        const int G, const int K, const int nb_off, const float scale) {
    const int lane = get_local_id(0);
    const int nb = get_group_id(0);
    const int g = get_group_id(1);
    const size_t blk = (size_t)nb * G + g;
    const uint u0 = w[blk * 64 + 0 * 16 + lane];
    const uint u1 = w[blk * 64 + 1 * 16 + lane];
    const uint u2 = w[blk * 64 + 2 * 16 + lane];
    const uint u3 = w[blk * 64 + 3 * 16 + lane];
    const uint u[4] = {u0, u1, u2, u3};
    const float dv = (float)d[blk * 16 + lane];
    const float mv = (float)m[blk * 16 + lane];
    const int row = nb * 16 + lane;
    float brow[16];
    for (int r = 0; r < 16; ++r) brow[r] = B[(size_t)row * 16 + r];

    for (int q = 0; q < 4; ++q) {
        const int k_base = (q & 1) * 2;
        const int shift = (q >> 1) * 4;
        const size_t out_blk = (size_t)(nb_off + nb) * (G * 4) + (g * 4 + q);
        for (int i = 0; i < 4; ++i) {
            const int k = k_base + (i >> 1);
            const int b0 = (i & 1) * 2;
            const int b1 = b0 + 1;
            const float n0 = (float)((u[k] >> (8 * b0 + shift)) & 15u);
            const float n1 = (float)((u[k] >> (8 * b1 + shift)) & 15u);
            const int col0 = g * 32 + q * 8 + 2 * i;
            const int col1 = col0 + 1;
            float d0 = 0.0f, d1 = 0.0f;
            for (int r = 0; r < 16; ++r) {
                d0 += brow[r] * A[(size_t)r * K + col0];
                d1 += brow[r] * A[(size_t)r * K + col1];
            }
            const half w0 = (half)(dv * n0 + mv + scale * d0);
            const half w1 = (half)(dv * n1 + mv + scale * d1);
            out[out_blk * 64 + i * 16 + lane] = as_uint((half2)(w0, w1));
        }
    }
}

/* Fused routed-expert gate + up LoRA using pre-rotated xrot (2048 floats):
   16 workgroups (0..7 = gate, 8..15 = up), each WG computes 64 output rows */
__attribute__((reqd_work_group_size(256, 1, 1))) __attribute__((intel_reqd_sub_group_size(16)))
__kernel void lora_gate_up_exps(
        const __global float* restrict xrot,
        const __global float* restrict Ag, const __global float* restrict Bg,
        const __global float* restrict Au, const __global float* restrict Bu,
        __global float* restrict lg, __global float* restrict lu,
        const float scale) {
    const int g = get_group_id(0);
    const int is_up = g >> 3;
    const int chunk = g & 7;
    const int tid = get_local_id(0);
    const int r = tid >> 4, lane = tid & 15;
    const __global float* A = is_up ? Au : Ag;
    const __global float* B = is_up ? Bu : Bg;
    __global float* out = is_up ? lu : lg;
    __local float h[16];
    float acc = 0.0f;
    const __global float* Ar = A + (size_t)r * 2048;
    for (int i = lane; i < 2048; i += 16) acc += Ar[i] * xrot[i];
    const float s = sub_group_reduce_add(acc);
    if (lane == 0) h[r] = s * scale;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid < 64) {
        const int o = chunk * 64 + tid;
        const __global float* Bo = B + (size_t)o * 16;
        float out_v = 0.0f;
        for (int k = 0; k < 16; ++k) out_v += Bo[k] * h[k];
        out[o] = out_v;
    }
}

/* Routed-expert down LoRA using pre-rotated eact_rot (6 x 512 floats) -> no FWHT needed;
   16 workgroups, each WG computes 128 output rows */
__attribute__((reqd_work_group_size(256, 1, 1))) __attribute__((intel_reqd_sub_group_size(16)))
__kernel void lora_exp_down_rot(
        const __global float* restrict eact_rot,
        const __global float* restrict rw,
        const __global float* restrict A,
        const __global float* restrict B,
        __global float* restrict moe,
        const float scale) {
    const int chunk = get_group_id(0);
    const int tid = get_local_id(0);
    const int r = tid >> 4, lane = tid & 15;
    __local float w_act[512];
    __local float h[16];
    for (int i = tid; i < 512; i += 256) {
        float s = 0.0f;
        for (int slot = 0; slot < 6; ++slot) s += rw[slot] * eact_rot[slot * 512 + i];
        w_act[i] = s;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float acc = 0.0f;
    const __global float* Ar = A + (size_t)r * 512;
    for (int i = lane; i < 512; i += 16) acc += Ar[i] * w_act[i];
    const float s = sub_group_reduce_add(acc);
    if (lane == 0) h[r] = s * scale;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid < 128) {
        const int o = chunk * 128 + tid;
        const __global float* Bo = B + (size_t)o * 16;
        float out_v = 0.0f;
        for (int k = 0; k < 16; ++k) out_v += Bo[k] * h[k];
        moe[o] += out_v;
    }
}
"""

GEMV_F16_SRC = r"""
#pragma OPENCL EXTENSION cl_khr_fp16 : enable

inline float f16_dot16(const __global uint* restrict w, const size_t blk16, const float xl) {
    const uint4 v0 = intel_sub_group_block_read4(w + (blk16 * 2) * 64);
    const uint4 v1 = intel_sub_group_block_read4(w + (blk16 * 2 + 1) * 64);
    const uint u[8] = {v0.s0, v0.s1, v0.s2, v0.s3, v1.s0, v1.s1, v1.s2, v1.s3};
    float acc = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const half2 h2 = as_half2(u[i]);
        acc += (float)h2.x * intel_sub_group_shuffle(xl, 2 * i)
             + (float)h2.y * intel_sub_group_shuffle(xl, 2 * i + 1);
    }
    return acc;
}

__attribute__((reqd_work_group_size(16, KS, 1))) __attribute__((intel_reqd_sub_group_size(16)))
__kernel void gemv_f16(const __global uint* restrict w, const __global half* restrict x,
                       __global half* restrict y, const int K16) {
    const int lane = get_local_id(0), ks = get_local_id(1), nb = get_group_id(0);
    const int k0 = (K16 * ks) / KS, k1 = (K16 * (ks + 1)) / KS;
    float acc = 0.0f;
    for (int k16 = k0; k16 < k1; ++k16) {
        const float xl = (float)x[k16 * 16 + lane];
        acc += f16_dot16(w, (size_t)nb * K16 + k16, xl);
    }
    __local float red[KS][16];
    red[ks][lane] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (ks == 0) {
        float t = 0.0f;
        for (int k = 0; k < KS; ++k) t += red[k][lane];
        y[nb * 16 + lane] = (half)t;
    }
}

__attribute__((reqd_work_group_size(16, KS, 1))) __attribute__((intel_reqd_sub_group_size(16)))
__kernel void gemv_f16_norm(const __global uint* restrict w, const __global float* restrict xr,
                            const __global float* restrict nw, __global half* restrict y, const int K16) {
    __local float rs[KS];
    __local float red[KS][16];
    const int lane = get_local_id(0), ks = get_local_id(1), nb = get_group_id(0), tid = ks * 16 + lane;
    float s0 = 0.0f;
    for (int i = tid; i < 2048; i += 16 * KS) { const float v = xr[i]; s0 += v * v; }
    s0 = sub_group_reduce_add(s0);
    if (lane == 0) rs[ks] = s0;
    barrier(CLK_LOCAL_MEM_FENCE);
    float tot = 0.0f;
    for (int k = 0; k < KS; ++k) tot += rs[k];
    const float inv = rsqrt(tot / 2048.0f + 1e-6f);
    const int k0 = (K16 * ks) / KS, k1 = (K16 * (ks + 1)) / KS;
    float acc = 0.0f;
    for (int k16 = k0; k16 < k1; ++k16) {
        const int idx = k16 * 16 + lane;
        const float xl = xr[idx] * inv * nw[idx];
        acc += f16_dot16(w, (size_t)nb * K16 + k16, xl);
    }
    red[ks][lane] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (ks == 0) {
        float t = 0.0f;
        for (int k = 0; k < KS; ++k) t += red[k][lane];
        y[nb * 16 + lane] = (half)t;
    }
}

__attribute__((reqd_work_group_size(16, KS, 1))) __attribute__((intel_reqd_sub_group_size(16)))
__kernel void gemv_f16_acc(const __global uint* restrict w, const __global half* restrict x,
                           __global float* restrict y, const int K16) {
    const int lane = get_local_id(0), ks = get_local_id(1), nb = get_group_id(0);
    const int k0 = (K16 * ks) / KS, k1 = (K16 * (ks + 1)) / KS;
    float acc = 0.0f;
    for (int k16 = k0; k16 < k1; ++k16) {
        const float xl = (float)x[k16 * 16 + lane];
        acc += f16_dot16(w, (size_t)nb * K16 + k16, xl);
    }
    __local float red[KS][16];
    red[ks][lane] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (ks == 0) {
        float t = 0.0f;
        for (int k = 0; k < KS; ++k) t += red[k][lane];
        y[nb * 16 + lane] += t;
    }
}

__attribute__((reqd_work_group_size(16, KS, 1))) __attribute__((intel_reqd_sub_group_size(16)))
__kernel void gemv_f16_rot6(const __global uint* restrict w, const __global half* restrict x,
                            __global half* restrict y, const int K16, const int nblocks,
                            const __global float* restrict act, __global float* restrict actrot) {
    __local float xs[512];
    __local float red[KS][16];
    const int lane = get_local_id(0), ks = get_local_id(1), nb = get_group_id(0), tid = ks * 16 + lane;
    if (nb >= nblocks) {
        const int e = nb - nblocks;
        for (int j = tid; j < 512; j += 16 * KS) xs[j] = act[e * 512 + j];
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int h = 1; h < 512; h <<= 1) {
            for (int q = tid; q < 256; q += 16 * KS) {
                const int j = (q / h) * 2 * h + (q % h);
                const float a0 = xs[j], c0 = xs[j + h];
                xs[j] = a0 + c0; xs[j + h] = a0 - c0;
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        for (int j = tid; j < 512; j += 16 * KS) actrot[e * 512 + j] = xs[j];
        return;
    }
    const int k0 = (K16 * ks) / KS, k1 = (K16 * (ks + 1)) / KS;
    float acc = 0.0f;
    for (int k16 = k0; k16 < k1; ++k16) {
        const float xl = (float)x[k16 * 16 + lane];
        acc += f16_dot16(w, (size_t)nb * K16 + k16, xl);
    }
    red[ks][lane] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (ks == 0) {
        float t = 0.0f;
        for (int k = 0; k < KS; ++k) t += red[k][lane];
        y[nb * 16 + lane] = (half)t;
    }
}

__attribute__((reqd_work_group_size(16, KS, 1))) __attribute__((intel_reqd_sub_group_size(16)))
__kernel void gemv_f16_acc_glu_add(const __global uint* restrict w, const __global half* restrict gu,
                                   __global float* restrict y, const int K16, const int n,
                                   const __global float* restrict add, const int do_add) {
    const int lane = get_local_id(0), ks = get_local_id(1), nb = get_group_id(0);
    const int k0 = (K16 * ks) / KS, k1 = (K16 * (ks + 1)) / KS;
    float acc = 0.0f;
    for (int k16 = k0; k16 < k1; ++k16) {
        const int idx = k16 * 16 + lane;
        const float ga = (float)gu[idx];
        const float xl = ga / (1.0f + exp(-ga)) * (float)gu[n + idx];
        acc += f16_dot16(w, (size_t)nb * K16 + k16, xl);
    }
    __local float red[KS][16];
    red[ks][lane] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (ks == 0) {
        float t = 0.0f;
        for (int k = 0; k < KS; ++k) t += red[k][lane];
        const int row = nb * 16 + lane;
        y[row] += t + (do_add ? add[row] : 0.0f);
    }
}
"""

GEMV_B4_SRC = r"""
#pragma OPENCL EXTENSION cl_khr_fp16 : enable

__attribute__((reqd_work_group_size(16, KS, 1))) __attribute__((intel_reqd_sub_group_size(16)))
__kernel void gemv_f16_norm_b4(const __global uint* restrict w, const __global float* restrict xr,
                               const __global float* restrict nw, __global half* restrict y,
                               const int K16, const int N) {
    __local float rs[4][KS];
    __local float red[4][KS][16];
    const int lane = get_local_id(0), ks = get_local_id(1), nb = get_group_id(0), tid = ks * 16 + lane;
    float inv[4];
    for (int b = 0; b < 4; ++b) {
        float s0 = 0.0f;
        for (int i = tid; i < 2048; i += 16 * KS) { const float v = xr[b * 2048 + i]; s0 += v * v; }
        s0 = sub_group_reduce_add(s0);
        if (lane == 0) rs[b][ks] = s0;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int b = 0; b < 4; ++b) {
        float tot = 0.0f;
        for (int k = 0; k < KS; ++k) tot += rs[b][k];
        inv[b] = rsqrt(tot / 2048.0f + 1e-6f);
    }
    const int k0 = (K16 * ks) / KS, k1 = (K16 * (ks + 1)) / KS;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (int k16 = k0; k16 < k1; ++k16) {
        const int idx = k16 * 16 + lane;
        const float nwv = nw[idx];
        const float x0 = xr[0 * 2048 + idx] * inv[0] * nwv;
        const float x1 = xr[1 * 2048 + idx] * inv[1] * nwv;
        const float x2 = xr[2 * 2048 + idx] * inv[2] * nwv;
        const float x3 = xr[3 * 2048 + idx] * inv[3] * nwv;
        const size_t blk16 = (size_t)nb * K16 + k16;
        const uint4 v0 = intel_sub_group_block_read4(w + (blk16 * 2) * 64);
        const uint4 v1 = intel_sub_group_block_read4(w + (blk16 * 2 + 1) * 64);
        const uint u[8] = {v0.s0, v0.s1, v0.s2, v0.s3, v1.s0, v1.s1, v1.s2, v1.s3};
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const half2 h2 = as_half2(u[i]);
            const float w0 = (float)h2.x, w1 = (float)h2.y;
            acc0 += w0 * intel_sub_group_shuffle(x0, 2 * i) + w1 * intel_sub_group_shuffle(x0, 2 * i + 1);
            acc1 += w0 * intel_sub_group_shuffle(x1, 2 * i) + w1 * intel_sub_group_shuffle(x1, 2 * i + 1);
            acc2 += w0 * intel_sub_group_shuffle(x2, 2 * i) + w1 * intel_sub_group_shuffle(x2, 2 * i + 1);
            acc3 += w0 * intel_sub_group_shuffle(x3, 2 * i) + w1 * intel_sub_group_shuffle(x3, 2 * i + 1);
        }
    }
    red[0][ks][lane] = acc0; red[1][ks][lane] = acc1;
    red[2][ks][lane] = acc2; red[3][ks][lane] = acc3;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (ks == 0) {
        const int row = nb * 16 + lane;
        for (int b = 0; b < 4; ++b) {
            float t = 0.0f;
            for (int k = 0; k < KS; ++k) t += red[b][k][lane];
            y[b * N + row] = (half)t;
        }
    }
}

__attribute__((reqd_work_group_size(16, KS, 1))) __attribute__((intel_reqd_sub_group_size(16)))
__kernel void gemv_f16_b4(const __global uint* restrict w, const __global half* restrict x,
                          __global half* restrict y, const int K16, const int N) {
    const int lane = get_local_id(0), ks = get_local_id(1), nb = get_group_id(0);
    const int K = K16 * 16;
    const int k0 = (K16 * ks) / KS, k1 = (K16 * (ks + 1)) / KS;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (int k16 = k0; k16 < k1; ++k16) {
        const int idx = k16 * 16 + lane;
        const float x0 = (float)x[0 * K + idx];
        const float x1 = (float)x[1 * K + idx];
        const float x2 = (float)x[2 * K + idx];
        const float x3 = (float)x[3 * K + idx];
        const size_t blk16 = (size_t)nb * K16 + k16;
        const uint4 v0 = intel_sub_group_block_read4(w + (blk16 * 2) * 64);
        const uint4 v1 = intel_sub_group_block_read4(w + (blk16 * 2 + 1) * 64);
        const uint u[8] = {v0.s0, v0.s1, v0.s2, v0.s3, v1.s0, v1.s1, v1.s2, v1.s3};
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const half2 h2 = as_half2(u[i]);
            const float w0 = (float)h2.x, w1 = (float)h2.y;
            acc0 += w0 * intel_sub_group_shuffle(x0, 2 * i) + w1 * intel_sub_group_shuffle(x0, 2 * i + 1);
            acc1 += w0 * intel_sub_group_shuffle(x1, 2 * i) + w1 * intel_sub_group_shuffle(x1, 2 * i + 1);
            acc2 += w0 * intel_sub_group_shuffle(x2, 2 * i) + w1 * intel_sub_group_shuffle(x2, 2 * i + 1);
            acc3 += w0 * intel_sub_group_shuffle(x3, 2 * i) + w1 * intel_sub_group_shuffle(x3, 2 * i + 1);
        }
    }
    __local float red[4][KS][16];
    red[0][ks][lane] = acc0; red[1][ks][lane] = acc1;
    red[2][ks][lane] = acc2; red[3][ks][lane] = acc3;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (ks == 0) {
        const int row = nb * 16 + lane;
        for (int b = 0; b < 4; ++b) {
            float t = 0.0f;
            for (int k = 0; k < KS; ++k) t += red[b][k][lane];
            y[b * N + row] = (half)t;
        }
    }
}

__attribute__((reqd_work_group_size(16, KS, 1))) __attribute__((intel_reqd_sub_group_size(16)))
__kernel void gemv_f16_acc_b4(const __global uint* restrict w, const __global half* restrict x,
                              __global float* restrict y, const int K16, const int N) {
    const int lane = get_local_id(0), ks = get_local_id(1), nb = get_group_id(0);
    const int K = K16 * 16;
    const int k0 = (K16 * ks) / KS, k1 = (K16 * (ks + 1)) / KS;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (int k16 = k0; k16 < k1; ++k16) {
        const int idx = k16 * 16 + lane;
        const float x0 = (float)x[0 * K + idx];
        const float x1 = (float)x[1 * K + idx];
        const float x2 = (float)x[2 * K + idx];
        const float x3 = (float)x[3 * K + idx];
        const size_t blk16 = (size_t)nb * K16 + k16;
        const uint4 v0 = intel_sub_group_block_read4(w + (blk16 * 2) * 64);
        const uint4 v1 = intel_sub_group_block_read4(w + (blk16 * 2 + 1) * 64);
        const uint u[8] = {v0.s0, v0.s1, v0.s2, v0.s3, v1.s0, v1.s1, v1.s2, v1.s3};
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const half2 h2 = as_half2(u[i]);
            const float w0 = (float)h2.x, w1 = (float)h2.y;
            acc0 += w0 * intel_sub_group_shuffle(x0, 2 * i) + w1 * intel_sub_group_shuffle(x0, 2 * i + 1);
            acc1 += w0 * intel_sub_group_shuffle(x1, 2 * i) + w1 * intel_sub_group_shuffle(x1, 2 * i + 1);
            acc2 += w0 * intel_sub_group_shuffle(x2, 2 * i) + w1 * intel_sub_group_shuffle(x2, 2 * i + 1);
            acc3 += w0 * intel_sub_group_shuffle(x3, 2 * i) + w1 * intel_sub_group_shuffle(x3, 2 * i + 1);
        }
    }
    __local float red[4][KS][16];
    red[0][ks][lane] = acc0; red[1][ks][lane] = acc1;
    red[2][ks][lane] = acc2; red[3][ks][lane] = acc3;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (ks == 0) {
        const int row = nb * 16 + lane;
        for (int b = 0; b < 4; ++b) {
            float t = 0.0f;
            for (int k = 0; k < KS; ++k) t += red[b][k][lane];
            y[b * N + row] += t;
        }
    }
}

__attribute__((reqd_work_group_size(16, KS, 1))) __attribute__((intel_reqd_sub_group_size(16)))
__kernel void gemv_f16_acc_glu_add_b4(const __global uint* restrict w, const __global half* restrict gu,
                                      __global float* restrict y, const int K16, const int n,
                                      const __global float* restrict add, const int do_add) {
    const int lane = get_local_id(0), ks = get_local_id(1), nb = get_group_id(0);
    const int gu_stride = 2 * n;
    const int k0 = (K16 * ks) / KS, k1 = (K16 * (ks + 1)) / KS;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (int k16 = k0; k16 < k1; ++k16) {
        const int idx = k16 * 16 + lane;
        const float g0 = (float)gu[0 * gu_stride + idx], x0 = g0 / (1.0f + exp(-g0)) * (float)gu[0 * gu_stride + n + idx];
        const float g1 = (float)gu[1 * gu_stride + idx], x1 = g1 / (1.0f + exp(-g1)) * (float)gu[1 * gu_stride + n + idx];
        const float g2 = (float)gu[2 * gu_stride + idx], x2 = g2 / (1.0f + exp(-g2)) * (float)gu[2 * gu_stride + n + idx];
        const float g3 = (float)gu[3 * gu_stride + idx], x3 = g3 / (1.0f + exp(-g3)) * (float)gu[3 * gu_stride + n + idx];
        const size_t blk16 = (size_t)nb * K16 + k16;
        const uint4 v0 = intel_sub_group_block_read4(w + (blk16 * 2) * 64);
        const uint4 v1 = intel_sub_group_block_read4(w + (blk16 * 2 + 1) * 64);
        const uint u[8] = {v0.s0, v0.s1, v0.s2, v0.s3, v1.s0, v1.s1, v1.s2, v1.s3};
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const half2 h2 = as_half2(u[i]);
            const float w0 = (float)h2.x, w1 = (float)h2.y;
            acc0 += w0 * intel_sub_group_shuffle(x0, 2 * i) + w1 * intel_sub_group_shuffle(x0, 2 * i + 1);
            acc1 += w0 * intel_sub_group_shuffle(x1, 2 * i) + w1 * intel_sub_group_shuffle(x1, 2 * i + 1);
            acc2 += w0 * intel_sub_group_shuffle(x2, 2 * i) + w1 * intel_sub_group_shuffle(x2, 2 * i + 1);
            acc3 += w0 * intel_sub_group_shuffle(x3, 2 * i) + w1 * intel_sub_group_shuffle(x3, 2 * i + 1);
        }
    }
    __local float red[4][KS][16];
    red[0][ks][lane] = acc0; red[1][ks][lane] = acc1;
    red[2][ks][lane] = acc2; red[3][ks][lane] = acc3;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (ks == 0) {
        const int row = nb * 16 + lane;
        for (int b = 0; b < 4; ++b) {
            float t = 0.0f;
            for (int k = 0; k < KS; ++k) t += red[b][k][lane];
            y[b * 2048 + row] += t + (do_add ? add[b * 2048 + row] : 0.0f);
        }
    }
}

__attribute__((reqd_work_group_size(16, KS, 1))) __attribute__((intel_reqd_sub_group_size(16)))
__kernel void gemv_q41_norm_b4(const __global uint* restrict w, const __global half* restrict d,
                               const __global half* restrict m, const __global float* restrict xr,
                               const __global float* restrict nw, __global half* restrict y,
                               const int G, const int N) {
    __local float rs[4][KS];
    __local float red[4][KS][16];
    const int lane = get_local_id(0), ks = get_local_id(1), nb = get_group_id(0), tid = ks * 16 + lane;
    float inv[4];
    for (int b = 0; b < 4; ++b) {
        float s0 = 0.0f;
        for (int i = tid; i < 2048; i += 16 * KS) { const float v = xr[b * 2048 + i]; s0 += v * v; }
        s0 = sub_group_reduce_add(s0);
        if (lane == 0) rs[b][ks] = s0;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int b = 0; b < 4; ++b) {
        float tot = 0.0f;
        for (int k = 0; k < KS; ++k) tot += rs[b][k];
        inv[b] = rsqrt(tot / 2048.0f + 1e-6f);
    }
    const int g0 = (G * ks) / KS, g1 = (G * (ks + 1)) / KS;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (int g = g0; g < g1; ++g) {
        const size_t blk = (size_t)nb * G + g;
        const uint4 v = intel_sub_group_block_read4(w + blk * 64);
        const int i0 = g * 32 + lane, i1 = g * 32 + 16 + lane;
        const float nw0 = nw[i0], nw1 = nw[i1];
        const float dv = (float)d[blk * 16 + lane], mv = (float)m[blk * 16 + lane];
        const uint u[4] = {v.s0, v.s1, v.s2, v.s3};
        for (int b = 0; b < 4; ++b) {
            const float x0 = xr[b * 2048 + i0] * inv[b] * nw0;
            const float x1 = xr[b * 2048 + i1] * inv[b] * nw1;
            const float sx = sub_group_reduce_add(x0 + x1);
            float s = 0.0f;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                #pragma unroll
                for (int bb = 0; bb < 4; ++bb) {
                    const int j = k * 4 + bb;
                    s += (float)((u[k] >> (8 * bb)) & 15u) * intel_sub_group_shuffle(x0, j)
                       + (float)((u[k] >> (8 * bb + 4)) & 15u) * intel_sub_group_shuffle(x1, j);
                }
            }
            const float res = dv * s + mv * sx;
            if (b == 0) acc0 += res; else if (b == 1) acc1 += res; else if (b == 2) acc2 += res; else acc3 += res;
        }
    }
    red[0][ks][lane] = acc0; red[1][ks][lane] = acc1;
    red[2][ks][lane] = acc2; red[3][ks][lane] = acc3;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (ks == 0) {
        const int row = nb * 16 + lane;
        for (int b = 0; b < 4; ++b) {
            float t = 0.0f;
            for (int k = 0; k < KS; ++k) t += red[b][k][lane];
            y[b * N + row] = (half)t;
        }
    }
}
"""


class FlintRTLoraFast(F.FlintRT):
    def __init__(self, save_pt, scaling=2.0, dev=0, max_ctx=2048, gguf=None, log=print):
        self.save_pt = save_pt
        self.lora_scaling = np.float32(scaling)
        self.extra_vram_bytes = 0
        self.replaced_q41_bytes = 0
        super().__init__(dev=dev, max_ctx=max_ctx, gguf=gguf, log=log, fast=True, plan="k18")

    def _build(self):
        super()._build()
        cl = self.cl
        moe, _, _ = F._kernel_sources()
        fix = lambda s, tot: s.replace("for (int i = 0; i < INPUT0_DIMS_SIZE; ++i) tot *= INPUT0_DIMS[i];", f"tot = {tot};")
        gu_src = fix(moe["CL_COMMON"] + moe["CL_GATE_UP"], 2048)
        assert "        FWHT_LOCAL(xl, 4, tid, 16 * KSG);\n" in gu_src
        gu_rot_lora_src = gu_src.replace(
            "        FWHT_LOCAL(xl, 4, tid, 16 * KSG);\n",
            "        /* input already Hadamard-rotated */\n"
        ).replace(
            "__global OUTPUT0_TYPE* act) {",
            "__global OUTPUT0_TYPE* act, const __global float* lg, const __global float* lu) {"
        ).replace(
            "gs *= INV512; us *= INV512;",
            "gs = gs * INV512 + lg[nb * 16 + lane]; us = us * INV512 + lu[nb * 16 + lane];"
        )
        assert "lg[nb * 16 + lane]" in gu_rot_lora_src
        self.p_gu_rot_lora = cl.Program(self.ctx, gu_rot_lora_src).build(
            f"-cl-mad-enable -DKSG={self.KSG} -DKSD={self.KSD} -DINPUT0_TYPE=float -DINPUT1_TYPE=int "
            f"-DINPUT3_TYPE=half -DINPUT5_TYPE=half -DOUTPUT0_TYPE=float")
        self.p_lora = cl.Program(self.ctx, LORA_FAST_SRC).build(f"-cl-mad-enable {self.clstd}")
        self.p_f16 = {ks: cl.Program(self.ctx, GEMV_F16_SRC).build(f"-cl-mad-enable -DKS={ks} {self.clstd}")
                      for ks in (8, 16)}
        self.p_b4 = {ks: cl.Program(self.ctx, GEMV_B4_SRC).build(f"-cl-mad-enable -DKS={ks} {self.clstd}")
                     for ks in (8, 16)}

    def _load(self, gguf):
        cl = self.cl
        mm, _, _, T = F.read_gguf(gguf)
        lora = np.load(self.save_pt)

        def f32(name):
            t = T[name]
            n = int(np.prod(t["dims"]))
            dt = {0: np.float32, 1: np.float16}[t["type"]]
            return np.asarray(mm[t["off"]:t["off"] + n * np.dtype(dt).itemsize]).view(dt).astype(np.float32)

        def q41_raw(names_rows):
            raws = []
            for name, rows in names_rows:
                t = T[name]
                if t["type"] != 3:
                    raise ValueError(f"{name}: expected Q4_1 (type 3), got {t['type']}")
                K = t["dims"][0]
                raws.append(np.asarray(mm[t["off"]:t["off"] + rows * (K // 32) * 20]).reshape(rows, K // 32, 20))
            raw = np.concatenate(raws, 0)
            N, G, _ = raw.shape
            d = np.ascontiguousarray(raw[..., 0:2]).view(np.float16).reshape(N, G)
            m = np.ascontiguousarray(raw[..., 2:4]).view(np.float16).reshape(N, G)
            u = np.ascontiguousarray(raw[..., 4:20]).view(np.uint32).reshape(N, G, 4)
            return [np.ascontiguousarray(u.reshape(N // 16, 16, G, 4).transpose(0, 2, 3, 1)),
                    np.ascontiguousarray(d.reshape(N // 16, 16, G).transpose(0, 2, 1)),
                    np.ascontiguousarray(m.reshape(N // 16, 16, G).transpose(0, 2, 1))]

        def fc_q41(name, parts):
            c, d, m = self._cached(name, lambda: q41_raw(parts))
            return dict(w=self.buf(arr=c), d=self.buf(arr=d), m=self.buf(arr=m), N=c.shape[0] * 16, G=c.shape[1])

        k_deq = cl.Kernel(self.p_lora, "dequant_merge_q41_to_f16")

        def fc_merged_f16(cache_prefix, parts_with_lora):
            # parts_with_lora: list of (gguf_name, rows, lora_key)
            # Load/cache base Q4_1 parts individually or concatenated, then dequant + merge on GPU
            # Wait: flint_cache_p2 caches concatenated parts (e.g. L0.qkv, L0.o, L0.gu, L0.down)
            c, d, m = self._cached(cache_prefix, lambda: q41_raw([(n, r) for n, r, _ in parts_with_lora]))
            N = c.shape[0] * 16
            G = c.shape[1]
            K = G * 32
            self.replaced_q41_bytes += c.nbytes + d.nbytes + m.nbytes
            out_bytes = N * K * 2
            self.extra_vram_bytes += out_bytes
            w_f16 = self.buf(out_bytes)

            nb_off = 0
            for _, rows, lkey in parts_with_lora:
                nb_part = rows // 16
                c_part = np.ascontiguousarray(c[nb_off:nb_off + nb_part])
                d_part = np.ascontiguousarray(d[nb_off:nb_off + nb_part])
                m_part = np.ascontiguousarray(m[nb_off:nb_off + nb_part])
                A_arr = np.ascontiguousarray(lora[lkey + ".A"].astype(np.float32))
                B_arr = np.ascontiguousarray(lora[lkey + ".B"].astype(np.float32))
                bc = cl.Buffer(self.ctx, cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR, hostbuf=c_part)
                bd = cl.Buffer(self.ctx, cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR, hostbuf=d_part)
                bm = cl.Buffer(self.ctx, cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR, hostbuf=m_part)
                ba = cl.Buffer(self.ctx, cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR, hostbuf=A_arr)
                bb = cl.Buffer(self.ctx, cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR, hostbuf=B_arr)
                k_deq.set_args(bc, bd, bm, ba, bb, w_f16, np.int32(G), np.int32(K), np.int32(nb_off), self.lora_scaling)
                cl.enqueue_nd_range_kernel(self.q, k_deq, (rows, G), (16, 1))
                self.q.finish()
                bc.release(); bd.release(); bm.release(); ba.release(); bb.release()
                nb_off += nb_part

            return dict(w=w_f16, N=N, K16=K // 16)

        t = T["token_embd.weight"]
        V = t["dims"][1]
        dt = {0: np.float32, 1: np.float16}[t["type"]]
        emb = np.asarray(mm[t["off"]:t["off"] + V * F.HID * np.dtype(dt).itemsize]).view(dt).astype(np.float16)
        self.V = V
        self.emb = self.buf(arr=emb)
        del emb
        self.invf = self.buf(arr=(1.0 / (10000.0 ** (np.arange(64, dtype=np.float32) * 2.0 / F.HD))).astype(np.float32))
        self.L = []
        self.lora_exps = {}
        for L in range(F.NL):
            b = f"blk.{L}."
            d = dict(sliding=bool(F.SLIDING[L]))
            d["attn_norm"] = self.buf(arr=f32(b + "attn_norm.weight"))
            d["ffn_norm"] = self.buf(arr=f32(b + "ffn_norm.weight"))
            d["qn"] = self.buf(arr=f32(b + "attn_q_norm.weight"))
            d["kn"] = self.buf(arr=f32(b + "attn_k_norm.weight"))
            d["sinks"] = self.buf(arr=f32(b + "attn_sinks.weight"))
            d["qkv"] = fc_merged_f16(f"L{L}.qkv", [
                (b + "attn_q.weight", 4096, f"L{L}.attn_q"),
                (b + "attn_k.weight", 512, f"L{L}.attn_k"),
                (b + "attn_v.weight", 512, f"L{L}.attn_v"),
            ])
            d["o"] = fc_merged_f16(f"L{L}.o", [(b + "attn_output.weight", 2048, f"L{L}.attn_o")])
            nslot = F.WIN if d["sliding"] else self.max_ctx
            d["nslot"] = nslot
            d["kc"] = self.buf(F.KVH * nslot * F.HD * 2)
            d["vc"] = self.buf(F.KVH * nslot * F.HD * 2)
            if L < 2:
                d["gu"] = fc_merged_f16(f"L{L}.gu", [
                    (b + "ffn_gate.weight", 6144, f"L{L}.ffn_gate"),
                    (b + "ffn_up.weight", 6144, f"L{L}.ffn_up"),
                ])
                d["down"] = fc_merged_f16(f"L{L}.down", [(b + "ffn_down.weight", 2048, f"L{L}.ffn_down")])
                d["ffn"] = 6144
            else:
                d["router"] = self.buf(arr=f32(b + "ffn_gate_inp.weight").reshape(256, F.HID))
                d["gu"] = fc_merged_f16(f"L{L}.shgu", [
                    (b + "ffn_gate_shexp.weight", 1024, f"L{L}.ffn_gate_shexp"),
                    (b + "ffn_up_shexp.weight", 1024, f"L{L}.ffn_up_shexp"),
                ])
                d["down"] = fc_merged_f16(f"L{L}.shdown", [(b + "ffn_down_shexp.weight", 2048, f"L{L}.ffn_down_shexp")])
                d["ffn"] = 1024
                packed = self._cached(f"L{L}.exps", lambda: [a for kind in ("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps")
                                                             for a in F.pack_for_gpu(F.raw_expert_tensor(mm, T, L, kind))])
                for key, a in zip(("wg", "sg", "wu", "su", "wd", "sd"), packed):
                    d[key] = self.buf(arr=a)
                for kind in ("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"):
                    for ab in ("A", "B"):
                        kname = f"L{L}.{kind}.{ab}"
                        arr = np.ascontiguousarray(lora[kname].astype(np.float32))
                        self.lora_exps[kname] = self.buf(arr=arr)
                        self.extra_vram_bytes += arr.nbytes
            self.L.append(d)
            if L % 8 == 0:
                self.log(f"  layer {L} loaded & merged")
        self.out_norm = self.buf(arr=f32("output_norm.weight"))
        self.head = fc_q41("head", [("output.weight", self.V)])
        self.lg_exp = self.buf(512 * 4)
        self.lu_exp = self.buf(512 * 4)
        self.extra_vram_bytes += 512 * 4 * 2
        net_mb = (self.extra_vram_bytes - self.replaced_q41_bytes) / (1024 ** 2)
        gross_mb = self.extra_vram_bytes / (1024 ** 2)
        self.log(f"merged fp16 weights: {gross_mb:.1f} MiB gross, {net_mb:+.1f} MiB net vs Q4_1")

    def _plan(self):
        cl = self.cl
        self.tp = self.buf(arr=np.zeros(1, np.int32))
        self.posb = self.buf(arr=np.zeros(1, np.int64))
        self.x = self.buf(F.HID * 4)
        self.xh, self.xf = self.buf(F.HID * 2), self.buf(F.HID * 4)
        self.qkv = self.buf(5120 * 2)
        self.att = self.buf(4096 * 2)
        self.gub, self.act = self.buf(12288 * 2), self.buf(6144 * 2)
        self.rlog, self.idx, self.rw = self.buf(256 * 4), self.buf(6 * 4), self.buf(6 * 4)
        self.eact, self.moe = self.buf(6 * 512 * 4), self.buf(F.HID * 4)
        self.xrot = self.buf(F.HID * 4)
        self.eact_rot = self.buf(6 * 512 * 4)
        self.nsplit = {F.WIN: -(-F.WIN // 64), self.max_ctx: -(-self.max_ctx // 64)}
        self.part = self.buf(F.H * max(self.nsplit.values()) * 130 * 4)
        self.ntmp = self.buf(F.HID * 4)
        self.logits = self.buf(self.V * 2)
        self.logits_h = np.empty(self.V, np.float16)

        P = []
        self.tags = []
        cur = ["setup"]

        def k(prog, name, gws, lws, *args, role=None):
            kern = cl.Kernel(prog, name)
            kern.set_args(*args)
            P.append((kern, gws, lws))
            self.tags.append(f"{role or name} {cur[0]}")

        def gemv_f16_norm(w, nw, y, ks=16, role="gemv_f16_norm"):
            k(self.p_f16[ks], "gemv_f16_norm", (w["N"], ks), (16, ks),
              w["w"], self.x, nw, y, np.int32(w["K16"]), role=role)

        k(self.p_rt, "embed", (F.HID,), None, self.emb, self.tp, self.x, role="embed")
        for L, d in enumerate(self.L):
            cur[0] = "dense" if L < 2 else ("sliding" if d["sliding"] else "global")
            gemv_f16_norm(d["qkv"], d["attn_norm"], self.qkv, ks=8, role="qkv+norm(f16)")
            ns = self.nsplit[d["nslot"]]
            win = F.WIN if d["sliding"] else 0
            k(self.p_rt, "attn_part_kv", (F.H * 64, ns), (64, 1), self.qkv, self.posb, d["kc"], d["vc"], d["qn"], d["kn"],
              self.invf, self.part, np.int32(d["nslot"]), np.int32(win), np.int32(d["sliding"]), np.int32(ns),
              role="attn_part_kv")
            k(self.p_rt, "attn_combine", (F.H * 128,), (128,), self.part, d["sinks"], self.posb, self.att,
              np.int32(win), np.int32(ns), role="attn_combine")
            k(self.p_f16[16], "gemv_f16_acc", (d["o"]["N"], 16), (16, 16),
              d["o"]["w"], self.att, self.x, np.int32(d["o"]["K16"]), role="o(f16)")
            if L >= 2:
                k(self.p_rt, "router_norm", (256 * 64,), (64,), d["router"], self.x, d["ffn_norm"], self.rlog,
                  role="router_norm")
                k(self.p_rt, "topk_prep", (5 * 256,), (256,), self.rlog, self.idx, self.rw, self.x, d["ffn_norm"],
                  self.xh, self.xrot, role="topk_prep")
                k(self.p_lora, "lora_gate_up_exps", (16 * 256,), (256,), self.xrot,
                  self.lora_exps[f"L{L}.ffn_gate_exps.A"], self.lora_exps[f"L{L}.ffn_gate_exps.B"],
                  self.lora_exps[f"L{L}.ffn_up_exps.A"], self.lora_exps[f"L{L}.ffn_up_exps.B"],
                  self.lg_exp, self.lu_exp, self.lora_scaling, role="lora_gate_up_exps")
                k(self.p_gu_rot_lora, "flint_gate_up", (6 * 32 * 16, self.KSG), (16, self.KSG),
                  self.xrot, self.idx, d["wg"], d["sg"], d["wu"], d["su"], self.eact, self.lg_exp, self.lu_exp,
                  role="flint_gate_up_rot_lora")
                w = d["gu"]
                k(self.p_f16[16], "gemv_f16_rot6", (w["N"] + 6 * 16, 16), (16, 16),
                  w["w"], self.xh, self.gub, np.int32(w["K16"]), np.int32(w["N"] // 16), self.eact, self.eact_rot,
                  role="shgu(f16)+rot6")
                k(self.p_dn_rot, "flint_down", (128 * 16, self.KSD), (16, self.KSD),
                  self.eact_rot, self.idx, self.rw, d["wd"], d["sd"], self.moe, role="flint_down_rot")
                k(self.p_lora, "lora_exp_down_rot", (16 * 256,), (256,), self.eact_rot, self.rw,
                  self.lora_exps[f"L{L}.ffn_down_exps.A"], self.lora_exps[f"L{L}.ffn_down_exps.B"],
                  self.moe, self.lora_scaling, role="lora_exp_down_rot")
            else:
                gemv_f16_norm(d["gu"], d["ffn_norm"], self.gub, role="dense gu+norm(f16)")
            w = d["down"]
            k(self.p_f16[16], "gemv_f16_acc_glu_add", (w["N"], 16), (16, 16),
              w["w"], self.gub, self.x, np.int32(w["K16"]), np.int32(d["ffn"]), self.moe, np.int32(L >= 2),
              role="down(f16)+glu+moe")

        cur[0] = "head"
        k(self.p_g[16], "gemv_q41_norm", (self.head["N"], 16), (16, 16),
          self.head["w"], self.head["d"], self.head["m"], self.x, self.out_norm, self.logits,
          np.int32(self.head["G"]), role="lm head+norm")
        self._finish_plan(P)

    def init_batch(self, batch_ctx=512):
        """Allocate B=4 batch buffers and build the B=4 token plan."""
        cl = self.cl
        B = 4
        self.batch_ctx = batch_ctx
        self.tp_b = [self.buf(arr=np.zeros(1, np.int32)) for _ in range(B)]
        self.posb_b = [self.buf(arr=np.zeros(1, np.int64)) for _ in range(B)]
        self.x_b4 = self.buf(B * F.HID * 4)
        self.xh_b4 = self.buf(B * F.HID * 2)
        self.qkv_b4 = self.buf(B * 5120 * 2)
        self.att_b4 = self.buf(B * 4096 * 2)
        self.gub_b4 = self.buf(B * 12288 * 2)
        self.moe_b4 = self.buf(B * F.HID * 4)
        self.logits_b4 = self.buf(B * self.V * 2)
        self.logits_b4_h = np.empty((B, self.V), np.float16)

        sub = lambda buf, nbytes: [buf.get_sub_region(b * nbytes, nbytes) for b in range(B)]
        x_s = sub(self.x_b4, F.HID * 4)
        xh_s = sub(self.xh_b4, F.HID * 2)
        qkv_s = sub(self.qkv_b4, 5120 * 2)
        att_s = sub(self.att_b4, 4096 * 2)
        gub_s = sub(self.gub_b4, 12288 * 2)
        moe_s = sub(self.moe_b4, F.HID * 4)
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

        kv_b = []
        for L, d in enumerate(self.L):
            nslot = F.WIN if d["sliding"] else batch_ctx
            kv_b.append([(self.buf(F.KVH * nslot * F.HD * 2), self.buf(F.KVH * nslot * F.HD * 2), nslot) for _ in range(B)])

        P = []
        def k(prog, name, gws, lws, *args):
            kern = cl.Kernel(prog, name)
            kern.set_args(*args)
            P.append((kern, gws, lws))

        for b in range(B):
            k(self.p_rt, "embed", (F.HID,), None, self.emb, self.tp_b[b], x_s[b])
        for L, d in enumerate(self.L):
            k(self.p_b4[8], "gemv_f16_norm_b4", (d["qkv"]["N"], 8), (16, 8),
              d["qkv"]["w"], self.x_b4, d["attn_norm"], self.qkv_b4, np.int32(d["qkv"]["K16"]), np.int32(5120))
            win = F.WIN if d["sliding"] else 0
            for b in range(B):
                kc, vc, nslot = kv_b[L][b]
                ns = b_nsplit[nslot]
                k(self.p_rt, "attn_part_kv", (F.H * 64, ns), (64, 1), qkv_s[b], self.posb_b[b], kc, vc, d["qn"], d["kn"],
                  self.invf, part_s[b], np.int32(nslot), np.int32(win), np.int32(d["sliding"]), np.int32(ns))
                k(self.p_rt, "attn_combine", (F.H * 128,), (128,), part_s[b], d["sinks"], self.posb_b[b], att_s[b],
                  np.int32(win), np.int32(ns))
            k(self.p_b4[16], "gemv_f16_acc_b4", (d["o"]["N"], 16), (16, 16),
              d["o"]["w"], self.att_b4, self.x_b4, np.int32(d["o"]["K16"]), np.int32(F.HID))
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
                k(self.p_b4[16], "gemv_f16_b4", (d["gu"]["N"], 16), (16, 16),
                  d["gu"]["w"], self.xh_b4, self.gub_b4, np.int32(d["gu"]["K16"]), np.int32(2 * d["ffn"]))
                for b in range(B):
                    # reuse gemv_f16_rot6 with nblocks=0 just for the 6 expert rotations
                    k(self.p_f16[16], "gemv_f16_rot6", (6 * 16, 16), (16, 16),
                      d["gu"]["w"], xh_s[b], gub_s[b], np.int32(d["gu"]["K16"]), np.int32(0), eact_s[b], eact_rot_s[b])
                    k(self.p_dn_rot, "flint_down", (128 * 16, self.KSD), (16, self.KSD),
                      eact_rot_s[b], idx_s[b], rw_s[b], d["wd"], d["sd"], moe_s[b])
                    k(self.p_lora, "lora_exp_down_rot", (16 * 256,), (256,), eact_rot_s[b], rw_s[b],
                      self.lora_exps[f"L{L}.ffn_down_exps.A"], self.lora_exps[f"L{L}.ffn_down_exps.B"],
                      moe_s[b], self.lora_scaling)
            else:
                k(self.p_b4[16], "gemv_f16_norm_b4", (d["gu"]["N"], 16), (16, 16),
                  d["gu"]["w"], self.x_b4, d["ffn_norm"], self.gub_b4, np.int32(d["gu"]["K16"]), np.int32(2 * d["ffn"]))
            k(self.p_b4[16], "gemv_f16_acc_glu_add_b4", (d["down"]["N"], 16), (16, 16),
              d["down"]["w"], self.gub_b4, self.x_b4, np.int32(d["down"]["K16"]), np.int32(d["ffn"]),
              self.moe_b4, np.int32(L >= 2))

        k(self.p_b4[16], "gemv_q41_norm_b4", (self.head["N"], 16), (16, 16),
          self.head["w"], self.head["d"], self.head["m"], self.x_b4, self.out_norm, self.logits_b4,
          np.int32(self.head["G"]), np.int32(self.V))
        self.plan_b4 = P
        self.log(f"batch-4 token plan: {len(P)} launches")

    def step_batch(self, toks, poss):
        """Step 4 tokens simultaneously -> float32 logits [4, V]."""
        cl = self.cl
        for b in range(4):
            cl.enqueue_copy(self.q, self.tp_b[b], np.array([toks[b]], np.int32))
            cl.enqueue_copy(self.q, self.posb_b[b], np.array([poss[b]], np.int64))
        for i, (kern, g, l) in enumerate(self.plan_b4):
            cl.enqueue_nd_range_kernel(self.q, kern, g, l)
            if (i + 1) % 96 == 0:
                self.q.flush()
        cl.enqueue_copy(self.q, self.logits_b4_h, self.logits_b4)
        return self.logits_b4_h.astype(np.float32)
