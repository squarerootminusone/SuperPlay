"""Checks of task.split (event-split substeps).

  python tools/splitcheck.py [--envs 64]

1. HandTask._one_hs: the derivative of the step's end state with respect to the step scale hs, from its custom rule,
   against central differences of hs (relative error of a random linear function of qpos and qvel).
2. Five control steps with task.split=1 and 3 from the same reset and random actions: the share of substeps split,
   final states finite, the gradient of a linear function of the final qpos finite, compile and gradient times.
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
    a = ap.parse_args()
    import jax
    import jax.numpy as jnp
    from handplay.task import HandplayConfig, HandplayTask
    out = {}
    B = a.envs
    key = jax.random.PRNGKey(3)

    def make(**kw):
        cfg = dataclasses.replace(HandplayConfig(), goal_angle_min=180.0, goal_angle_max=180.0, **kw)
        return HandplayTask(cfg).make_env()
    env = make(split=3)
    tk = env.task
    s = env.batch_reset(key, B).ts
    acts = jax.random.uniform(jax.random.fold_in(key, 4), (5, B, tk.nu), minval=-1.0, maxval=1.0)
    st = s
    for k in range(2):
        st = tk.step(st, acts[k])
    q, v, w = st.qpos, st.qvel, st.warm
    tgt = st.aux["tgt"]
    com = jnp.zeros((B, tk._com_words), jnp.float32)
    wq = jax.random.normal(jax.random.fold_in(key, 5), (tk.nq,))
    wv = jax.random.normal(jax.random.fold_in(key, 6), (tk.nv,))

    def lin(hs):
        q2, v2, _ = tk._one_hs(q, v, w, tgt, hs, com)
        return jnp.sum(q2 * wq, -1) + 1e-3 * jnp.sum(v2 * wv, -1)
    for h0 in (0.3, 0.7):
        hs = jnp.full((B,), h0, jnp.float32)
        g = jax.grad(lambda x: lin(x).sum())(hs)
        e = 1e-3
        fd = (lin(hs + e) - lin(hs - e)) / (2 * e)
        out[f"dhs_relerr_at{h0}"] = float(np.median(np.abs(np.asarray(g - fd)) / (np.abs(np.asarray(fd)) + 1e-9)))
        out[f"dhs_p90relerr_at{h0}"] = float(np.percentile(np.abs(np.asarray(g - fd)) / (np.abs(np.asarray(fd)) + 1e-9), 90))
    for name, e in (("split1", make(split=1)), ("split3", env), ("plain", make())):
        t2 = e.task
        s0 = e.batch_reset(key, B).ts

        def loss(aa):
            s2 = s0
            for k in range(aa.shape[0]):
                s2 = t2.step(s2, aa[k])
            return jnp.sum(s2.qpos * wq), s2.qpos
        g = jax.jit(jax.grad(lambda aa: loss(aa)[0]))
        t0 = time.time()
        gv = np.asarray(g(acts))
        t1 = time.time()
        gv = np.asarray(g(acts))
        t2_ = time.time()
        qv = np.asarray(jax.jit(lambda aa: loss(aa)[1])(acts))
        out[f"{name}_compile_s"], out[f"{name}_grad_ms"] = round(t1 - t0, 1), round(1000 * (t2_ - t1), 1)
        out[f"{name}_finite"] = bool(np.all(np.isfinite(gv)) and np.all(np.isfinite(qv)))
        out[f"{name}_q"] = qv
    out["split1_vs_plain_maxabs"] = float(np.abs(out.pop("split1_q") - out["plain_q"]).max())
    out["split3_vs_plain_maxabs"] = float(np.abs(out.pop("split3_q") - out.pop("plain_q")).max())
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
