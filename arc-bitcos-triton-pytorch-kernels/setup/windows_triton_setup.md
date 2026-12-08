# Triton on Windows with an Intel Arc GPU (PyTorch XPU)

Setup that worked for these kernels. Versions: PyTorch 2.14.1+xpu, triton 3.8.0, Level Zero SDK 1.36.0, Intel Arc A770 16 GB (driver 32.0.101.9150), Windows 11.

## What Triton needs on Windows

Triton compiles a small C launcher for the XPU driver helper, so it needs a C compiler and the Level Zero headers and import library.

1. **Visual Studio 2022** with the C++ build tools (provides `cl` and `vcvars64.bat`).
2. **Level Zero SDK v1.36.0** from the releases page of github.com/oneapi-src/level-zero. Unzip it anywhere; it supplies `lib\ze_loader.lib` and `include\level_zero\ze_api.h`.
3. A Python venv with PyTorch XPU (2.14.1+xpu) and triton (3.8.0).

## Environment

In a plain `cmd` window:

```
set LEVEL_ZERO_V1_SDK_PATH=PATH\TO\level-zero-sdk-1.36.0
call setup\triton_env.bat
```

`triton_env.bat` calls `vcvars64.bat` and sets `CC=cl`. Triton 3.8.0 reads `LEVEL_ZERO_V1_SDK_PATH` (the SDK root containing `include` and `lib`). If your build does not, put the SDK on `INCLUDE` / `LIB` instead (commented lines in the .bat).

Then run any test, for example `python tests\test_unpack.py`. If compilation fails with a missing `ze_api.h` or `ze_loader.lib`, the SDK path is wrong; if `cl` is not found, `vcvars64.bat` was not called in the same window.

## Notes from this setup

- `torch.xpu.synchronize()` does not wait for Triton kernels. Time Triton work with a host readback (for example `float(t.flatten()[0])`).
- A Triton launch on a non-current XPU device (xpu:1) dies silently unless it is wrapped in `with torch.xpu.device(x.device):`. The kernels here do that.
- Run a tiny torch kernel on each GPU once, before loading a big model, when using two cards (a first kernel on xpu:1 issued after xpu:0 was loaded heavily hung here).
- `PYTORCH_ALLOC_CONF=expandable_segments:True` broke a 30-layer forward on this stack (UR_RESULT_ERROR_UNKNOWN); leave it unset.
- `torch.xpu.empty_cache()` can crash the driver, especially after dual-GPU AdamW. Avoid it in long runs.
- Windows spills to shared GPU memory silently above ~14 GiB per card; keep peak RESERVED memory below that (peak allocated is not enough).
- With several GPUs installed, select one with `ZE_AFFINITY_MASK=<index>`.
