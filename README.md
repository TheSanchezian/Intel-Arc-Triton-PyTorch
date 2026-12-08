# Intel-Arc-Triton-PyTorch

Triton kernels and PyTorch (XPU) tools for running and training quantized models on Intel Arc GPUs under Windows.

| Folder | What it is |
|---|---|
| [arc-ternary-triton-pytorch-kernels](arc-ternary-triton-pytorch-kernels/) | Triton unpack kernels for ternary PQ2_0 (2-bit) MoE weights, plus a PyTorch XPU trainer: Flint-40B trained on one Arc A770 16 GB, 12 -> ~100 tokens/s; LoRA with fused kernels and sequence packing (1.8x on short examples) |
| [arc-bitcos-gemma4-multihop256k-pytorch-kernels](arc-bitcos-gemma4-multihop256k-pytorch-kernels/) | Memory-lean PyTorch XPU autograd ops (fused 262k Cut-CE+KL, tiled FlashAttn2 for `head_dim=512` global + `W=1024` sliding, 16-expert BITCOS-Ternary/INT4 analytic MoE), Dual Arc A770 trainer (`140.3 tok/s` @ `8k` `T=3` with `pos_offset=200k`), and OpenVINO read-only shared-`L17` 256k Multi-Hop backend (`76` KV vars, `~1.15 GiB` saved) |
| [arc-bitcos-triton-pytorch-kernels](arc-bitcos-triton-pytorch-kernels/) | Triton kernels for BITCOS ternary/INT4 packed MoE training on Arc A770: bit-exact unpack (256-327 GB/s, 7-9x vs torch LUT gather), hybrid MoE layer (torch `bmm` + Triton, ~2x fwd+bwd per layer), fused dequant and exact fused RMSNorm; 2-card 30-layer Gemma-4-26B-A4B step 19.5 s -> 9.9 s at B=4 |

More Intel-Arc quant formats will be added as separate folders.

## Contributing: Arc developers wanted

This repo is meant to grow into a shared toolbox for Intel Arc. If you work on Arc hardware (A-series Alchemist, B-series Battlemage, Lunar Lake or other Xe GPUs), contributions are very welcome:

- **New quant formats:** int4, int8, other GGUF or OpenVINO layouts, each in its own folder.
- **Faster kernels:** especially anything that reaches the XMX/DPAS matrix engines from Triton or SYCL.
- **Benchmarks on other cards and drivers:** B580, A750, Lunar Lake, Linux.
- **Bug reports and fixes** for the Windows setup.

See [CONTRIBUTING.md](CONTRIBUTING.md) for the few rules (bit-exact tests, measured numbers only). Open an issue to discuss ideas before large changes.
License: Apache 2.0 (see [LICENSE](LICENSE) and [NOTICE](NOTICE)).