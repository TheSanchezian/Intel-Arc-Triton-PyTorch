# arc-bitcos-triton-pytorch-kernels

Triton kernels and PyTorch XPU building blocks for training the BITCOS (ternary and int4 packed) mixture-of-experts Gemma-4-26B-A4B on Intel Arc A770 16 GB cards under Windows. The expert weights stay frozen and bit-packed on the GPU; only small per-group scales, deltas and norm weights are trained.

Base model: [TheSanchezian/Gemma-4-26B-A4B-BITCOS-Ternary-OpenVINO-A770](https://huggingface.co/TheSanchezian/Gemma-4-26B-A4B-BITCOS-Ternary-OpenVINO-A770) (Hugging Face).

The design is a hybrid. The matrix multiplies stay on torch `bmm`, because Triton `tl.dot` does not use the matrix engines on Alchemist (see below). Triton is used only for the memory-bound work around them: unpacking, routing scatter/gather, the GEGLU backward, dequantisation and RMSNorm.

Written with help from Claude (Anthropic).

## Hardware and software

- GPU: Intel Arc A770 16 GB (Alchemist), driver 32.0.101.9150
- OS: Windows 11 Pro, build 10.0.26300
- Python 3.12.10, PyTorch 2.14.1+xpu, Triton 3.8.0 (Intel XPU)
- Level Zero SDK 1.36.0 (Triton needs it to compile launchers), Visual Studio 2022 build tools

## How it was timed

`torch.xpu.synchronize()` does not wait for Triton kernels on this stack. Every number below is timed with a host readback (a `.item()` / `.cpu()` of a value that depends on the result), as a mean over several calls after warm-up. The tests print the numbers they measure; the raw output is in [tests/RESULTS.txt](tests/RESULTS.txt).

## Results

All numbers measured on one A770 unless stated otherwise.

### Unpack kernels (16 experts per call, bf16 output)

| Mode | Matrix | torch shift/mask ms | torch LUT gather ms | `unpack_group` ms | `unpack_group2` ms | `unpack_group2` GB/s (output) |
|---|---|---:|---:|---:|---:|---:|
| ternary | gate_up | 9.85 | 2.80 | 0.65 | 0.39 | 327 |
| ternary | down | 5.26 | 1.59 | 0.39 | 0.23 | 278 |
| int4 | gate_up | 10.82 | 3.97 | 0.66 | 0.45 | 285 |
| int4 | down | 5.81 | 2.24 | 0.39 | 0.25 | 256 |

Both Triton unpack variants are bit-identical to the torch reference (`torch.equal`) for ternary and int4, gate_up and down shapes. `unpack_group2` (byte-wise) is the default.

### One MoE layer, forward and forward + backward

Measured by `tests/bench_moe_layer.py` at its default shape (H=2816, I=704, 128 experts, top-8, 4096 tokens, rank-4 LoRA, random weights, uniform-random routing). The plan cache is reset on every call so the hybrid path pays for routing each time.

| Mode | Path | fwd ms | fwd + bwd ms | bwd ms (diff) | peak MiB (fwd + bwd) |
|---|---|---:|---:|---:|---:|
| ternary | grouped (plain torch) | 70.2 | 187.3 | 117.1 | 1159 |
| ternary | hybrid | 35.6 | 89.7 | 54.1 | 972 |
| int4 | grouped (plain torch) | 82.5 | 214.3 | 131.8 | 1429 |
| int4 | hybrid | 36.9 | 90.6 | 53.8 | 1160 |

### Fused dequantisation and RMSNorm (forward + backward per call)

| Kernel | Shape | torch ms | fused ms |
|---|---|---:|---:|
| `fused_dequant` int8 | 2816 x 2048 | 1.18 | 0.51 |
| `fused_dequant` int8 | 1024 x 2816 | 0.63 | 0.59 |
| `fused_dequant` w4 | 2112 x 2816 | 1.28 | 0.73 |
| `fused_dequant` w4 | 2816 x 2112 | 1.29 | 0.55 |
| `rms_fused` | hd 2816, 4096 rows | 4.83 | 1.81 |
| `rms_fused` | hd 256, 65536 rows | 6.86 | 2.00 |
| `rms_fused` | hd 256, 32768 rows, no weight | 3.00 | 0.92 |
| `rms_fused` | hd 512, 16384 rows | 3.65 | 1.06 |

The forward of both fused kernels is bit-identical to torch (`torch.equal`).

### Two-card pipeline-parallel training step (30 layers, 2x A770, steps of the real training script)

These come from the training script this package was extracted from, not from a test in this folder. Each row adds one change.

| Change | s/step |
|---|---:|
| Starting point (grouped torch experts, B=4) | 19.54 |
| Hybrid kernel, fused dequant, fused RMSNorm (B=4) | 9.9 |
| Same at B=8 | 14.96 |
| Threaded two-stage pipeline, B=24, 3 micro-batches | 31.8 (bench) |

The 30-layer KL evaluation against the grouped path was identical to five decimals after each speed change.

A 30-step training run at B=24 (peak reserved under 14 GiB per card, all gradient norms finite):

KL is top-64 KL against the BF16 teacher on two held-out evaluation sets (lower is better).

| Schedule | Typical s/step | val48_clean KL | model_4k KL |
|---|---:|---:|---:|
| Threaded pipeline, 3 micro-batches | 33-40 (range 32-65) | 0.20004 | 0.41218 |
| Sequential gradient accumulation, 6 micro-batches | 59-67 | 0.19417 | 0.41991 |

The pipeline is about 1.7x faster. The two end-of-run KL values differ by 0.006 and 0.008, which is more than the 0.002 we had hoped for. The per-step training losses of the two runs track each other closely, and both runs show large gradient-norm spikes at different steps, so we think the gap is chaotic bf16 noise. We did not run several seeds per arm to confirm that.

## What worked

- Shift-and-mask unpack in Triton, bit-identical to torch, and a byte-wise variant that is faster still.
- Hybrid MoE layer: torch `bmm` for matmuls, Triton for scatter, combine, GEGLU backward and the row dot.
- Fused dequantisation with an exact fp32 product (round-to-nearest) so results match torch bit for bit.
- Fused RMSNorm that uses `tl.fma(a, b, 0.0)` for products, which is exact and fast.
- Caching the routing plan between the forward and the recompute pass.
- A two-stage pipeline with one host thread per card.

## What did not work

- **`tl.dot` on Alchemist.** It does not use DPAS/XMX, so fused unpack-and-matmul kernels lose to torch `bmm`. That is why matmuls stay in torch.
- **Triton `tanh` and similar.** Single-ulp differences from torch flipped about 1% of bf16 GELU outputs, invisible in per-layer tests but worth 2-3e-3 KL over 30 layers. The GELU forward stays in torch; only bit-exact work is fused.
- **Plain fp32 multiply and add in Triton are not IEEE round-to-nearest on this stack.** An RMSNorm using `x * rs * w` differed from torch in about half of the values and drifted a 30-layer KL by up to 4e-3. Use `tl.fma(a, b, 0.0)` (exact) or libdevice `mul_rn` / `add_rn` (exact, slower).
- **`expandable_segments:True`** breaks the 30-layer evaluation on this stack.
- **Second card launches.** Triton launches on `xpu:1` need a `with torch.xpu.device(x.device):` context; without it the process exited silently (no traceback).
- **Single-thread micro-batching** is launch-bound and slower than one micro-batch; the gain only appears with one host thread per card.
- **`torch.xpu.synchronize()`** does not wait for Triton. Always time with a host readback.
- Windows spills to shared memory above about 14 GiB per card; watch reserved memory.

## Layout

```
kernels/__init__.py
kernels/bitcos_unpack.py   Triton unpack kernels (ternary and int4), reference format
kernels/moe_plan.py        routing plan, Hadamard matrix, LUT dequant
kernels/moe_hybrid.py      hybrid MoE layer (torch bmm + Triton), PackedExperts module
kernels/qlin_fused.py      fused dequantisation with trainable scale delta
kernels/rms_fused.py       fused RMSNorm (exact)
tests/                     standalone tests and benches (random data, no model)
tests/RESULTS.txt          raw output of every test on an A770
setup/                     Windows Triton setup notes and triton_env.bat
```

## Setup

See [setup/windows_triton_setup.md](setup/windows_triton_setup.md). In short: install Visual Studio 2022 build tools and the Level Zero SDK, set `LEVEL_ZERO_V1_SDK_PATH`, call `setup\triton_env.bat`.

## Run the tests

No model needed. From a shell with the Triton environment set up:

```
python tests\test_unpack.py --device xpu
python tests\test_qlin_fused.py --device xpu
python tests\test_rms_fused.py --device xpu
python tests\test_moe_hybrid.py --device xpu
python tests\test_moe_hybrid.py --device xpu --full
python tests\bench_moe_layer.py --device xpu
```

Each test prints PASS or FAIL per check and exits non-zero on failure. `test_moe_hybrid.py` accepts a hybrid result if its error against an fp32 reference is within 1.5 times the grouped torch path's error (plus 1e-3), because bf16 results are not bit-equal across summation orders.

## License

Apache 2.0, same as the repo.
