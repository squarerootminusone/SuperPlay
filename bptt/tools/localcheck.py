"""Checks of task.jump_local (the switch-time term dated by the gap's exact local second-order model).

  python tools/localcheck.py [--envs 64]

1. HandTask._integrate against mujoco.mj_integratePos on random states (max abs difference of qpos, quaternion sign
   fixed).
2. The forward-mode first and second time derivatives of body positions along q(s) = q + v s + a s^2 / 2 (what the
   local model differentiates) against central differences.
3. Five control steps with jump=1 + jump_local and with jump=1 alone from the same reset states and actions: values
   equal (the term is zero in value), the gradient of a fixed linear function of the final qpos finite, and the two
   gradients' relative difference.
Prints one JSON line.
"""
import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--envs", type=int, default=64)
    args = ap.parse_args()
    import jax
    import jax.numpy as jnp
    import mujoco
    from handplay.task import HandplayConfig, HandplayTask
    out = {}
    B = args.envs
    key = jax.random.PRNGKey(3)

    def make(**kw):
        cfg = dataclasses.replace(HandplayConfig(), goal_angle_min=180.0, goal_angle_max=180.0, **kw)
        return HandplayTask(cfg).make_env()
    env = make(jump=1, jump_local=True)
    tk = env.task
    m0 = tk.original
    s = env.batch_reset(key, B)
    q = s.ts.qpos
    v = 0.5 * jax.random.normal(jax.random.fold_in(key, 1), (B, tk.nv))
    acc = 20.0 * jax.random.normal(jax.random.fold_in(key, 2), (B, tk.nv))
    h = float(m0.opt.timestep)

    # 1. integration
    qi = np.asarray(tk._integrate(q, v * h))
    ref = np.zeros_like(qi)
    for b in range(B):
        x = np.asarray(q[b], np.float64).copy()
        mujoco.mj_integratePos(m0, x, np.asarray(v[b], np.float64), h)
        ref[b] = x
    d = np.abs(qi - ref)
    for j in range(m0.njnt):
        if int(m0.jnt_type[j]) == 0:
            a = int(m0.jnt_qposadr[j]) + 3
            d[:, a:a + 4] = np.minimum(np.abs(qi[:, a:a + 4] - ref[:, a:a + 4]), np.abs(qi[:, a:a + 4] + ref[:, a:a + 4]))
    out["integrate_maxabs"] = float(d.max())

    # 2. derivatives along the motion
    wv = jax.random.normal(jax.random.fold_in(key, 3), (m0.nbody, 3))

    def f(sv):
        F = tk.kin.fk(tk.o, tk._integrate(q, v * sv + 0.5 * acc * (sv * sv)))
        return jnp.sum(F.xpos * wv, (1, 2))

    def df(sv):
        return jax.jvp(f, (sv,), (jnp.ones_like(sv),))[1]
    s0 = jnp.zeros((), jnp.float32)
    d1, d2 = jax.jvp(df, (s0,), (jnp.ones_like(s0),))
    for eps in (1e-3, 4e-3):
        e = jnp.asarray(eps, jnp.float32)
        fp, fm, f0 = f(e), f(-e), f(s0)
        fd1, fd2 = (fp - fm) / (2 * e), (fp - 2 * f0 + fm) / (e * e)
        out[f"d1_relerr_eps{eps}"] = float(jnp.median(jnp.abs(d1 - fd1) / (jnp.abs(fd1) + 1e-6)))
        out[f"d2_relerr_eps{eps}"] = float(jnp.median(jnp.abs(d2 - fd2) / (jnp.abs(fd2) + 1e-6)))
    out["d2_median_abs"] = float(jnp.median(jnp.abs(d2)))

    # 3. one control step, with and without the local model
    acts = jax.random.uniform(jax.random.fold_in(key, 4), (5, B, tk.nu), minval=-1.0, maxval=1.0)
    wq = jax.random.normal(jax.random.fold_in(key, 5), (tk.nq,))
    res = {}
    for name, e in (("local", env), ("poly1", make(jump=1))):
        t2 = e.task
        st = e.batch_reset(key, B).ts

        def loss(a):
            s2 = st
            for k in range(a.shape[0]):
                s2 = t2.step(s2, a[k])
            return jnp.sum(s2.qpos * wq), s2.qpos
        g = jax.jit(jax.grad(lambda a: loss(a)[0]))
        t0 = time.time()
        gv = np.asarray(g(acts))
        t1 = time.time()
        gv = np.asarray(g(acts))
        t2_ = time.time()
        qv = np.asarray(jax.jit(lambda a: loss(a)[1])(acts))
        res[name] = (gv, qv)
        out[f"{name}_compile_s"], out[f"{name}_grad_ms"] = round(t1 - t0, 1), round(1000 * (t2_ - t1), 1)
        out[f"{name}_grad_finite"] = bool(np.all(np.isfinite(gv)))
    out["value_maxabs"] = float(np.abs(res["local"][1] - res["poly1"][1]).max())
    ga, gb = res["local"][0], res["poly1"][0]
    out["grad_reldiff"] = float(np.linalg.norm(ga - gb) / (np.linalg.norm(gb) + 1e-12))
    print(json.dumps(out))


if __name__ == "__main__":
    main()
