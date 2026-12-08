# Copyright 2026 TheSanchezian
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
"""Shared helpers for the standalone tests. Timing uses a host readback: torch.xpu.synchronize() does not wait for Triton
kernels on this stack."""
import argparse
import os
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def parse(desc, extra=None):
    ap = argparse.ArgumentParser(description=desc)
    ap.add_argument("--device", default="xpu", help="xpu (default) or xpu:1 ...; the Triton kernels need an XPU")
    if extra:
        extra(ap)
    a = ap.parse_args()
    if not a.device.startswith("xpu") or not torch.xpu.is_available():
        sys.exit("[SKIP] this test needs an Intel XPU device (the Triton kernels have no CPU path)")
    return a


def readback(t):
    if isinstance(t, (list, tuple)):
        t = t[-1]
    return float(t.flatten()[0])


def timeit(fn, reps=10):
    readback(fn()); readback(fn())                       # compile + settle
    t0 = time.perf_counter()
    for _ in range(reps):
        r = fn()
    readback(r)
    return (time.perf_counter() - t0) / reps * 1e3       # ms


class Checker:
    def __init__(self):
        self.fails = 0

    def check(self, name, ok, detail=""):
        print(("PASS " if ok else "FAIL ") + name + (("  " + detail) if detail else ""), flush=True)
        if not ok:
            self.fails += 1

    def finish(self):
        print("ALL PASS" if self.fails == 0 else f"{self.fails} FAILED", flush=True)
        sys.exit(0 if self.fails == 0 else 1)


def versions(dev):
    import triton
    return f"torch {torch.__version__}, triton {triton.__version__}, device {torch.xpu.get_device_name(torch.device(dev))}"
