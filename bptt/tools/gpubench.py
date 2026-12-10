"""Engine-free GPU and host timings, to compare machines: float32 matrix product, compute-bound and memory-bound
elementwise work, gather, and a loop of tiny kernels (launch latency). Prints one JSON line.

  python tools/gpubench.py
"""
import json
import platform
import subprocess
import time

import jax
import jax.numpy as jnp
from jax import lax


def timed(f, *a, reps=3):
    jax.block_until_ready(f(*a))
    t0 = time.perf_counter()
    for _ in range(reps):
        jax.block_until_ready(f(*a))
    return (time.perf_counter() - t0) / reps


def main():
    key = jax.random.PRNGKey(0)
    out = {"host": platform.node(), "machine": platform.machine(), "jax": jax.__version__}
    try:
        out["gpu"] = subprocess.run(["nvidia-smi", "--query-gpu=name,power.limit,clocks.max.sm", "--format=csv,noheader", "-i", "0"],
                                    capture_output=True, text=True).stdout.strip()
    except Exception:
        pass
    n = 8192
    A = jax.random.normal(key, (n, n), jnp.float32)
    t = timed(jax.jit(lambda A: A @ A), A)
    out["matmul_f32_tflops"] = round(2 * n ** 3 / t / 1e12, 2)

    x = jax.random.normal(key, (1 << 24,), jnp.float32)

    def heavy(x):                                      # 100 kernels of about 12 arithmetic operations per element
        return lax.fori_loop(0, 100, lambda i, x: jnp.sin(x) * 0.5 + x * x * 0.1 - jnp.sqrt(jnp.abs(x) + 1.0) * 0.2 + jnp.tanh(x) * 0.3, x)
    t = timed(jax.jit(heavy), x)
    out["elementwise_f32_gelem_per_s"] = round(100 * x.size / t / 1e9, 2)

    y = jax.random.normal(key, (1 << 28,), jnp.float32)   # 1 GiB: memory-bound

    def saxpy(y):
        return lax.fori_loop(0, 20, lambda i, y: y * 1.0001 + 0.5, y)
    t = timed(jax.jit(saxpy), y)
    out["memory_gb_per_s"] = round(20 * 2 * y.size * 4 / t / 1e9, 1)

    idx = jax.random.randint(key, (1 << 24,), 0, 1 << 24)

    def gather(x, idx):
        return lax.fori_loop(0, 20, lambda i, x: x[idx] + 1.0, x)
    t = timed(jax.jit(gather), x, idx)
    out["gather_gelem_per_s"] = round(20 * x.size / t / 1e9, 2)

    z = jnp.ones((1024,), jnp.float32)

    def tiny(z):                                       # 5,000 tiny kernels in a row: launch latency
        return lax.fori_loop(0, 5000, lambda i, z: z * 0.999 + 0.001, z)
    t = timed(jax.jit(tiny), z)
    out["tiny_kernel_us"] = round(1e6 * t / 5000, 2)

    f = jax.jit(lambda z: z * 0.999 + 0.001)           # the same from Python: host dispatch per call
    jax.block_until_ready(f(z))
    t0 = time.perf_counter()
    for _ in range(2000):
        z = f(z)
    jax.block_until_ready(z)
    out["python_dispatch_us"] = round(1e6 * (time.perf_counter() - t0) / 2000, 1)

    t0 = time.perf_counter()                           # one CPU core, pure Python
    s = 0
    for i in range(3_000_000):
        s += i * i % 7
    out["python_loop_s"] = round(time.perf_counter() - t0, 3)
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
