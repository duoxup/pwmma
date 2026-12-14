"""Benchmark FP64 coupling construction, excluding guide setup, disk I/O and GSM."""

from statistics import median
from time import perf_counter

import numpy as np
from waveguides import CirWG, RecWG

import pwmma
from pwmma.gpu import is_gpu_ready
from pwmma.numerics import ApertureProjections


def cases():
    port = RecWG(a=0.381e-3, b=0.1905e-3, N=240)
    feed = CirWG(r=0.328e-3, N=1116)
    disk = CirWG(r=0.766e-3, N=6090, er=5.68)
    yield "port to feed", port, feed
    yield "feed to disk", feed, disk
    yield "offset feed to disk", CirWG(r=feed.r, N=feed.N, x0=40e-6, y0=-20e-6), disk
    outer = RecWG(a=8e-3, b=5e-3, N=1700)
    yield "rect to rect", RecWG(a=3e-3, b=2e-3, N=700, x0=0.5e-3, y0=-0.3e-3), outer
    yield "circle to rect", CirWG(r=1.7e-3, N=700, x0=0.5e-3, y0=-0.3e-3), outer
    yield "circular lens", CirWG(r=3.9e-3, N=128, x0=0.5e-3, y0=-0.3e-3), CirWG(r=4.2e-3, N=160)


def benchmark(name, left, right, cp):
    t = pwmma.Transition(left, right)
    cpu = pwmma.Config(use_gpu=False, nproc=4)
    gpu = pwmma.Config(use_gpu=True, nproc=4)
    stream = cp.cuda.get_current_stream()
    pool = cp.get_default_memory_pool()
    stream.synchronize()
    pool.free_all_blocks()
    baseline = pool.total_bytes()

    def timed(cfg):
        start = perf_counter()
        result = pwmma.get_coupling_matrix(t, cfg)
        if cfg.use_gpu:
            stream.synchronize()
        return (perf_counter() - start) * 1000, result

    first, device = timed(gpu)
    reserved = (pool.total_bytes() - baseline) / 2**20
    _, host = timed(cpu)
    if not isinstance(device, ApertureProjections):
        device, host = (device,), (host,)
    assert all(isinstance(block, cp.ndarray) for block in device)
    error = max(np.max(np.abs(a.get() - b)) for a, b in zip(device, host, strict=True))
    del device, host
    gpu_ms = median(timed(gpu)[0] for _ in range(5))
    cpu_ms = median(timed(cpu)[0] for _ in range(3))
    print(
        f"{name:20s} {left.N:4d}x{right.N:<4d}  {cpu_ms:9.2f} {first:9.2f} {gpu_ms:9.2f}"
        f" {cpu_ms / gpu_ms:8.1f}x {reserved:9.1f} {error:10.2e}",
        flush=True,
    )


if __name__ == "__main__":
    if not is_gpu_ready():
        raise SystemExit("This benchmark requires a working CuPy GPU backend.")
    import cupy as cp

    print(cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)["name"].decode())
    print("CPU uses four BLAS threads. Times in ms. Pool is reserved CuPy memory in MiB.")
    print(
        "Junction             Modes          CPU      GPU1       GPU   Speedup      Pool   Max diff"
    )
    for case in cases():
        benchmark(*case, cp)
