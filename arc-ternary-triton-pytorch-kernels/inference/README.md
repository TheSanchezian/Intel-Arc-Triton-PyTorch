# Flint-40B inference on Intel Arc A770 (OpenCL, live LoRA, paged KV)

Batch inference server for ternary Flint-40B with the trained LoRA applied live (no lossy merge into ternary/Q4_1 weights), plus a fixed-size paged KV cache so VRAM stays flat regardless of answer length.

Requires `flint_rt.py` from `../trainer/`, PyOpenCL, numpy, tokenizers. Tested with Python 3.14 on Windows 11, 1x Arc A770 16 GB. Some files contain local paths (model/LoRA/tokenizer); adjust them or pass CLI flags.

## Files
- `flint_rt_lora_fast.py` - runtime with LoRA: attention/dense/shared weights merged to fp16 at load (+1.7 GB), routed-expert adapters fused.
- `flint_server.py` - base server/sampling helpers.
- `flint_server_lora_fast_b4_budget.py` - batch-4 server with a runtime think budget (forces `</think>` after N thinking tokens), worker exception isolation and `/health`.
- `flint_server_paged_kv.py` - paged KV server: fixed pool (`--kv-pool-mb`), 128-token pages, requests queue when the pool is full (no allocation during serving). `--kv-dtype fp16|u8|u4`, `--kv-quant-mode` for u8/u4, `--batch 2|4|6`.
- `test_paged_kv.py` - verification: greedy and teacher-forced comparison against the batch-4 reference, per-layer KV dequant error, VRAM growth, throughput.

## Measured (1x A770, 256-token generations, 5 prompts)
| Mode | Teacher-forced argmax match | Max / p95 logit diff | Greedy token match |
|---|---|---|---|
| fp16 paged | 100% | 0 / 0 | 1280/1280 (100%) |
| u8, per-channel K + fp16 last 128 tokens (`kivi_r128`) | 99.69% | 2.38 / 0.89 | 85.9% |
| u4 (`kivi_r128`) | 98.36% | 9.41 / 1.41 | 56.2% |

**fp16 paged is exact. u8/u4 are experimental** (u8 fails our strict max-logit-diff gate of 1.0).

Throughput and VRAM (pool 1024 MiB; VRAM growth 0.00 MiB in every run):
| Batch | KV | Peak VRAM | ms/step | tok/s per stream | tok/s total |
|---|---|---|---|---|---|
| 2 | fp16 | 14,133 MiB | 28.5 | 35.1 | 70.1 |
| 4 | fp16 | 14,205 MiB | 44.8 | 22.3 | 89.2 |
| 6 | fp16 | 14,277 MiB | 62.2 | 16.1 | 96.5 |
| 4 | u8 kivi_r128 | 14,221 MiB | 45.2 | 22.1 | 88.5 |
| 4 (reference non-paged batch-4 server) | fp16 | 13,407 MiB | 44.8 | 22.3 | 89.2 |

Note: on Windows, keep total allocation under ~14.5 GB on a 16 GB card; above that WDDM evicts buffers to system RAM and decode slows ~4.5x.

## Run the test
```
python test_paged_kv.py --dev 0 --kv-pool-mb 1024 --n-gen 256
```
