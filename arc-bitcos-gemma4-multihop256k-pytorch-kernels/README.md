# arc-bitcos-gemma4-multihop256k-pytorch-kernels

Memory-lean PyTorch XPU autograd kernels, Dual Intel Arc A770 trainer, and OpenVINO GPU inference backend for **Frozen-Memory Multi-Hop 256k Looped Gemma-4-26B-A4B** on top of packed BITCOS-Ternary (2-bit) / INT4 group-64 MoE weights.

Base model (BITCOS Mixed-Ternary OpenVINO release): [`TheSanchezian/Gemma-4-26B-A4B-BITCOS-Ternary-OpenVINO-A770`](https://huggingface.co/TheSanchezian/Gemma-4-26B-A4B-BITCOS-Ternary-OpenVINO-A770).

Only the `14.05M` FP32 loop adapter parameters (`53.63 MB` safetensors: `WorkspaceEntry`, per-layer `CrossPassMixer`, pass-conditioned core LoRAs, and unconditioned coda LoRAs on `L24..L29`) are trained. All 128 routed experts stay 100% frozen and packed in BITCOS-Ternary / INT4, and `L17` (the only global 256k layer inside the looped core `L12..L17`) keeps a **single frozen Pass-0 256k K/V memory bank** that passes `p >= 1` re-read strictly read-only with pass-conditioned refined queries `Q_p` (saving `~1.15 GiB` VRAM at `T=3` and unlocking `T=4` at full `256k` on a single 16 GB A770).

## Hardware and software

- GPUs: 2× Intel Arc A770 16 GB (Alchemist, `15.559 GiB` reported per card)
- Driver: Intel Arc `32.0.101.9150`
- OS: Windows 11 (`Microsoft Windows NT 10.0.26200.0`)
- Training runtime: Python 3.12, PyTorch `2.14.1+xpu`
- Inference IR verification: OpenVINO `2026.4.1-63022`
- Timing method: `time.perf_counter()` bracketed by `torch.xpu.synchronize()` on both devices (`xpu:0`, `xpu:1`), after an `L=256` XPU JIT warmup step.

## Results

### 1. Dual-Arc A770 Training Throughput & Peak VRAM (`T=3` + Live `T=1` Top-64 Teacher + Backward + AdamW)

Each row measures one full `T=3` sequence step (`Prelude L0..L11` + `Pass 0` + live `T=1` Top-64 teacher logits + trainable `Passes 1..2` + `Coda L18..L29` + 262k vocab FP32 softcap CE & Top-64 KL + 2-stage backward + AdamW `foreach=False`) in `balanced` layout (`xpu:0 = embed + L0..L17`, `xpu:1 = L18..L29 + lm_head`):

| Seq Len | RoPE Offset | Stem + Teacher | Train Fwd+Bwd | Total / Seq | Throughput | Peak `xpu:0` | Peak `xpu:1` |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2,048 | 0 | 14.5s | 23.8s | **38.3s** | **53.5 tok/s** | 9.43 GiB | 7.34 GiB |
| 4,096 | 0 | 18.9s | 28.7s | **47.6s** | **86.0 tok/s** | **10.19 GiB** | **7.68 GiB** |
| 8,192 | **200,000** | 18.4s | 40.0s | **58.4s** | **140.3 tok/s** | **12.67 GiB** | **9.44 GiB** |

Optimization progression at `L=2,048` / `L=4,096` / `L=8,192`:

| Step | Change | Measured |
|---|---|---|
| 0 | Uncheckpointed chunked 262k `lm_head` + per-expert `_FrozenQuantLinearFn` + eager SDPA | `L=2048`: `177.0s` (`11.6 tok/s`), `xpu:1 = 11.62 GiB`; `L=4096`: WDDM PCIe spill |
| 1 | Fused single-pass `ChunkedSoftcapCEKLFn` (~0.4 GiB flat) + 16-expert `FrozenMoEChunkFn` (analytic GeGLU+H64 backward) + 2-stage Dual-Arc backward | `L=2048`: `37.4s` (`54.8 tok/s`), `xpu:1 = 7.34 GiB`; `L=4096`: `41.8s` (`98.0 tok/s`), `xpu:0 = 11.88 GiB`; `L=8192`: OOM (4.00 GiB eager `head_dim=512` SDPA) |
| 2 | `BlockwiseCausalFlashAttnFn` (`bq=512, bk=1024`) for global `head_dim=512` | `L=4096`: `44.2s`, `xpu:0 = 10.89 GiB`; `L=8192` (`off=200k`): `95.6s` (`85.7 tok/s`), `14.04 / 10.65 GiB` |
| 3 | Extend `BlockwiseCausalFlashAttnFn` to sliding `W=1024` layers | `L=4096`: `47.6s` (`86.0 tok/s`), **`10.19 / 7.68 GiB`**; `L=8192` (`off=200k`): **`58.4s` (`140.3 tok/s`)**, **`12.67 / 9.44 GiB`** |

### 2. Correctness & Parity Gates

- **`ChunkedSoftcapCEKLFn` vs plain PyTorch autograd (random data):** `loss_err = 0.000000`, `max_grad_err = 0.000000` (BF16 on XPU; `< 1e-5` FP32 on CPU).
- **`BlockwiseCausalFlashAttnFn` vs plain SDPA (random data):** FP32 `< 1e-5` fwd / `< 1e-4` `(dq, dk, dv)`; BF16 sliding `W=1024` (`L=2300`) `max_abs_err = 9.77e-4`.
- **`FrozenMoEChunkFn` analytic GeGLU + Hadamard-64 backward vs autograd (random data):** FP32 `< 1e-6` fwd / `< 1e-5` `(gx, gw)`.
- **Gate A Zero-Init Parity (`T=1 == T=2 == T=3` at step 0, both `pos_offset=0` and `pos_offset=200,000`):** `max|s1 - s0| = 0.000000`, `max|s2 - s0| = 0.000000`, `max|h_T3 - h_T1| = 0.000000`.
- **OpenVINO Multi-Hop 256k IR rewrite (`gemma4_26b_mixed_ternary.xml`, validated with `validate_nodes_and_infer_types()`):**
  - `T=3` Frozen-Memory `L17`: **`76` KV variables** (`4` fewer 256k global KV buffers than isolated-KV `80`, saving `~1.15 GiB` VRAM; `L17_p1/p2.gqa8_splitk_ro` wired strictly read-only to Pass 0's `kv_k_17` / `kv_v_17`).
  - `T=4` Frozen-Memory `L17`: **`86` KV variables** (still `0` extra 256k global KV buffers).
  - Backward-compatible standard `gemmaloop` checkpoint: **`80` KV variables** at `T=3`.

## What worked

- **Explicit 2-stage Dual-Arc chain-rule backward (`xpu:1 -> xpu:0`).** Detaching `h_core_out` across the GPU boundary, completing `xpu:1` backward + `torch.xpu.synchronize(dev1)`, then calling `h_core_out.backward(grad_core)` on `xpu:0` eliminated cross-GPU Level Zero stalls completely.
- **Single-pass fused Cut-CE+KL (`ChunkedSoftcapCEKLFn`).** Since `lm_head` is frozen, computing exact FP32 softcap CE + Top-64 KL + `grad_h` in 128-token chunks keeps LM-head VRAM flat at `~0.4 GiB` instead of `6–12+ GiB` and halves `lm_head` compute.
- **Tiled FlashAttention-2 (`BlockwiseCausalFlashAttnFn`) for both global (`head_dim=512`) and sliding (`W=1024`).** Keeps transient attention VRAM flat at `~32 MB` and skips `dK/dV` completely on frozen Pass-0 `L17` K/V.
- **Pure `no_grad` analytic GeGLU + Hadamard-64 backward in 16-expert chunks (`FrozenMoEChunkFn`).** Zero unpacked BF16 expert weights retained in autograd, 16× fewer dequant launches than per-expert autograd functions, and per-expert `index_add_` avoids XPU BF16 duplicate-index races.
- **Read-only OpenVINO `Gemma4GlobalGQA8SplitK128ROR` kernel.** Removing the `sid==0` KV write block and setting `cache_end = total_len` lets `L17` Pass `p >= 1` re-read Pass 0's 256k KV bank for `M=1` decode, `M=5` MTP verify, and `M=256+` prefill with zero extra global KV memory.

## What did not work (negative results)

- **PyTorch XPU SDPA on `head_dim=512` global attention.** `F.scaled_dot_product_attention(..., is_causal=True)` fell back to eager `[B, 16, L, L]` FP32 math attention (`4.00 GiB` at `L=8,192` → OOM on `xpu:0`). Fixed by `BlockwiseCausalFlashAttnFn`.
- **Direct cross-GPU autograd across Dual Arc A770 (`xpu:1 -> xpu:0`).** Calling `loss.backward()` across a `.to("xpu:1")` tensor stalled indefinitely in Level Zero. Fixed by the explicit 2-stage chain-rule backward.
- **Calling `torch.autograd.grad` inside a custom `Function.backward` nested under `torch.utils.checkpoint(..., use_reentrant=False)`.** Hung on XPU during `L=256` warmup. Replaced with pure `torch.no_grad()` analytic GeGLU + Hadamard-64 backward.
- **Chunked `index_add_` with duplicate token indices in BF16 on XPU.** Grouping 16 experts into one `final.index_add_(0, tok_chunk, out_chunk)` had non-deterministic BF16 concurrent-write error (`max_err = 2.25`). Calling `index_add_` per expert (strictly unique token indices per expert) restored exact `0.000000` parity.
- **Zero-initializing both `entry_b` and `g_mix_base` (or `mix_b` and `gamma`).** Creates an exact zero-gradient saddle point; initializing `g_mix_base = 1` / `gamma = 1` while `entry_b = 0` / `mix_b = 0` preserves exact `0.000000` Gate A identity with immediate non-zero step-1 gradients.
- **`L=16,384` in `balanced` layout (`7.46 GiB` static on `xpu:0`).** `xpu:1` Coda passed `16,384`, while `xpu:0` crossed `15.56 GiB` (`UR_RESULT_ERROR_DEVICE_LOST`) during Core backward because frozen `L0..L11` + `embed` occupy `5.5 GiB` on `xpu:0`. `16k` steps require detaching/caching `L0..L11` stem outputs on disk or CPU offload.

## Layout

```text
kernels/multihop_ops.py         standalone PyTorch autograd ops (Cut-CE+KL, FlashAttn2 global/sliding, 16-expert BITCOS MoE)
tests/test_multihop_ops.py      standalone random-data correctness tests (no model weights needed, CPU or XPU)
trainer/gemma4_loader.py        lazy safetensors shard reader for Gemma-4-26B-A4B
trainer/multihop_loop_gemma4.py Dual-Arc A770 Frozen-Memory Multi-Hop 256k model
trainer/smoke_bench.py          Gate A zero-init parity + 2k/4k/8k VRAM & speed profiler
trainer/build_dataset.py        untruncated Gemma-4 thinking dataset curator + synthetic multi-hop retrieval
trainer/train_multihop.py       resumable Stage 1 / Stage 2 Dual-Arc trainer (50-step save points, T=1 coda anchor)
inference/gemma4_multihop_ov.py OpenVINO Arc GPU Multi-Hop 256k backend (read-only L17 shared KV)
inference/run_multihop_ov.py    CLI runner for single Arc A770 inference
inference/test_multihop_ov_cpu.py OpenVINO IR verification test (CPU-only, no GPU needed)
```

## Measured v1 Training Curves & 4-Gate Benchmarks (Dual / Single Intel Arc A770 16 GB)

### Stage 1 & Stage 2 Held-Out Validation (Dual Arc A770, `torch 2.14.1+xpu`)

| Stage | Checkpoint | Held-Out Context / RoPE Offset | `val_ppl` | `val_ce` | `val_kl` (vs Stock) | `val_stop_ce` (`<channel\|>`) |
|---|---|---|---:|---:|---:|---:|
| Stage 1 (`<=4k`, 200 steps) | Step 0 (Stock BITCOS) | `<=4k`, `offset=0` | `4.340` | `1.4679` | `0.0000` | `1.3882` |
| Stage 1 (`<=4k`, 200 steps) | **Step 200 (`ckpt_best`)** | `<=4k`, `offset=0` | **`2.420`** | **`0.8838`** | **`0.2280`** | **`0.0018`** |
| Stage 2 (`4k–8k`, 100 steps) | Step 0 (Stage 1 Best) | `4k–8k`, **`offset=120,000`** | `1.460` | `0.3785` | `0.3448` | `0.0177` |
| Stage 2 (`4k–8k`, 100 steps) | Step 50 | `4k–8k`, **`offset=120,000`** | `1.428` | `0.3564` | `0.3241` | `0.0254` |
| Stage 2 (`4k–8k`, 100 steps) | **Step 100 (`ckpt_best`)** | `4k–8k`, **`offset=120,000`** | **`1.414`** | **`0.3464`** | **`0.3344`** | **`0.0222`** |

### v1 4-Gate Verification on Single Arc A770 16 GB (OpenVINO `2026.4.1`, Full 256k KV)

| Gate / Benchmark | Stock BITCOS (`T=1`) | **v1 Looped (`T=3` / `T=1→T=3→T=1`)** | Notes |
|---|---|---|---|
| **Gate 1 — 256k Passkey (`8k → 249,848` tok, No-Think)** | — | **`5 / 5` (`100.0%`)** | `249,848` tok exact passkey, `92.7 tok/s` prefill |
| **Gate 1 — Multi-Hop 2-Hop & 3-Hop (`32k` & `131k`)** | — | **`4 / 4` (`100.0%`)** | `195–302` think tok, `closed=True`, `33–38 tok/s` |
| **Gate 4 — Peak VRAM @ `249,848` tok** | `~13.5 GiB` | **`13.95 GiB`** (`T=3`) / **`15.27 GiB`** (Split) | **`0.000 GB` host-RAM spill** on single 16 GB A770 |
| **Gate 2 — `IFEval-50` (`temp=1.0`, Think ON)** | `96.0%` (`48/50`) | **`94.0%`** (`47/50`) / **`96.25%` instr** (`T=1→T=3→T=1`) | `0` loops, `0` unclosed, `-12%` think tok (`2,940` vs `3,348`); pure `T=3` was `86.0%` |
| **Gate 2b — `IFEval-50` (`--no-thinking`, `T=3`)** | — | **`76.0%` strict / `80.0%` loose** (`87.5%` instr) | `0` think tok, **`7.96 min`** (`8.4×` faster wall-clock) |
| **Gate 3 — `LiveCodeBench-50` (`64k` cap, `temp=1.0`)** | **`31 / 50` (`62.0%`)** | **`24 / 50` (`48.0%`)** *(Easy `6/6`, Med `11/19`, Hard `7/25`)* | Solved 3 Hard problems Stock missed (`abc399_f`, `abc400_e`, `3789`); **`16/21` (`76.2%`)** on clean non-looping runs! |

### Additional Negative Results & Root-Cause Findings (Why v1 Missed 26 on LCB-50 → v2 Fix)

1. **OpenVINO Multi-Consumer `ReadValue_kv_k_17` Copy Bug (`18.0 → 73.6 tok/s`, `4.1×` fix):** Sharing an internal `ReadValue` state variable across Pass 0 + Passes `1..2` caused OpenVINO's state planner to copy the `640 MB` `L17` KV buffer per pass (`18.04 tok/s`). Exposing `kv_k_17` / `kv_v_17` as explicit zero-copy USM `Parameter`s jumped `T=3` + Official MTP greedy speed to **`73.55 tok/s`** (`91.1%` MTP).
2. **Dual-Arc Level Zero `torch.xpu.empty_cache()` `UR_RESULT_ERROR_DEVICE_LOST`:** Variable-length `4k–8k` sequences fragment PyTorch XPU's caching allocator across ~10 steps (`85 → 30 tok/s` WDDM spill on `GPU.0`), yet calling `torch.xpu.empty_cache()` after Dual-GPU AdamW triggers `UR_RESULT_ERROR_DEVICE_LOST` on the next cross-GPU transfer. A clean 10-step process handoff (`--chunk-steps 10`, exit code `42` → 3s WDDM reclaim → `--resume`) held **`80–110 tok/s`** across 8 handoffs with zero crashes.
3. **Bucket B — Coda-KV Mismatch EOS Loops (`15 / 26 = 58%` of all LCB-50 misses!):** In our v1 3-submodel `T=1 → T=3 → T=1` split (`coda_scale = 1.0` during `T=3` think → `0.0` during `T=1` answer), `L18..L29` wrote KV keys/values with `coda_lora` ON and then read them with `coda_lora` OFF, suppressing `<turn|>` EOS and causing `7.6k–64.5k` answer loops (`Final.\nFinal.` / `(End).\n(End).`).
   - **Verified on the Dyno (`coda_lora_enabled=False`, zero retraining):** On `LCB #35 (3751)`, answer length dropped **32×** from **`57,655` tok (`fin=length` `Final.` loop)** → **`1,793` tok (`fin=stop`, clean `return k_count + max_gain\n``` ` @ `79.8 tok/s`, `78.9%` MTP)**!
4. **Bucket A — Unclosed `<channel|>` Thinking Loops (`6 / 26 = 23%` of LCB-50 misses):** Pure SFT had no penalty for long reasoning loops on brutal AtCoder/ARC Hard problems.
5. **v2 Fix In Progress:**
   - **Freeze `L18..L29` Coda 100% Stock (`0` Coda LoRA, `38.3 MB` adapter):** Guarantees identical `L18..L29` KV across `T=1` prefill, `T=3` think, and `T=1` + Official MTP answer (eliminates Bucket B + protects stock `T=1` speed).
   - **Stage 3 Anti-Loop GRPO/DPO (70% Coding unit tests + 30% Math exact verifier + IF/240k replay):** Eliminates Bucket A thinking loops and pushes `LiveCodeBench-50` decisively past Stock's `62.0%`.

## Quickstart

```bash
# 1. Run standalone random-data correctness tests (CPU or XPU, no model weights needed)
python tests/test_multihop_ops.py --device cpu
python tests/test_multihop_ops.py --device xpu

# 2. Verify OpenVINO Multi-Hop 256k IR rewrite on CPU
python inference/test_multihop_ov_cpu.py --release-dir /path/to/Gemma-4-26B-A4B-BITCOS-Ternary-OpenVINO-A770

# 3. Run Stage 1 training on Dual Arc A770
python trainer/train_multihop.py \
  --model-dir /path/to/gemma-4-26B-A4B-it \
  --quant-dir /path/to/bitcos_quant_dir \
  --data ./cache/datasets/stage1_4k.pt \
  --out-dir ./checkpoints/stage1 \
  --max-steps 200 --grad-accum 4 --save-every 50
```

License: Apache 2.0 (see repository `LICENSE` and `NOTICE`).
