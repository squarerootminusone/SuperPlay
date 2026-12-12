"""Checks of forest_engine.hscale (the per-world step scale, DK_HSCALE=1) on the handplay task.

  python tools/hscheck.py dump OUT.npz [--refine 1] [--steps 5] [--envs 64]
  python tools/hscheck.py compare A.npz B.npz ...

dump: from the same reset states and the same random actions, the object and hand state after STEPS control steps
  plain   the task's physics (one engine call per control step, the model's timestep / refine)
  calls   one call per substep, scale 1 (DK_HSCALE=1 only)
  quarter four calls of scale 1/4 per substep (DK_HSCALE=1 only): the step of a refine=4 model
and for plain and quarter the gradient of a fixed linear function of the final state with respect to the targets.
compare: max abs differences between named arrays of the files (plain of a refine=4 file against quarter of a
refine=1 file, and so on), printed as one JSON line.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def dump(out, refine, steps, envs):
    import dataclasses
    import jax
    import jax.numpy as jnp
    from handplay.task import HandplayConfig, HandplayTask
    cfg = dataclasses.replace(HandplayConfig(), refine=refine, goal_angle_min=90.0, goal_angle_max=90.0)
    task = HandplayTask(cfg)
    env = task.make_env()
    tk = env.task
    hs_on = os.environ.get("DK_HSCALE") == "1"
    key = jax.random.PRNGKey(7)
    s = env.batch_reset(key, envs)
    acts = jax.random.uniform(jax.random.fold_in(key, 1), (steps, envs, tk.nu), minval=-1.0, maxval=1.0)
    B = envs
    com = jnp.zeros((B, tk._com_words), jnp.float32)
    n = tk.n_sub * tk.refine
    w_lin = jax.random.normal(jax.random.fold_in(key, 2), (tk.nq,))

    def targets(ts, a):
        return tk.targets(ts, a)

    def run(mode, ctrl_bias):
        ts = s.ts
        q, v, w = ts.qpos, ts.qvel, ts.warm
        aux = ts.aux
        for t in range(steps):
            from nablaengine.envs.env import TaskState
            tgt = targets(TaskState(q, v, w, ts.t, aux), acts[t]) + ctrl_bias[t]
            aux = {**aux, "tgt": tgt}
            if mode == "plain":
                q, v, w = tk.physics(q, v, w, tgt, n)
            elif mode == "calls":
                for _ in range(n):
                    q, v, w, _c = tk._one(q, v, w, tgt, jnp.ones((B,), jnp.float32), com)
            elif mode == "quarter":
                for _ in range(4 * n):
                    q, v, w, _c = tk._one(q, v, w, tgt, jnp.full((B,), 0.25, jnp.float32), com)
        return q, v

    res = {}
    zero = jnp.zeros((steps, B, tk.nu), jnp.float32)
    modes = ["plain"] + (["calls", "quarter"] if hs_on else [])
    for mode in modes:
        f = jax.jit(lambda b, mode=mode: run(mode, b))
        q, v = f(zero)
        res[f"{mode}_q"], res[f"{mode}_v"] = np.asarray(q), np.asarray(v)
        if mode in ("plain", "quarter"):
            g = jax.jit(jax.grad(lambda b, mode=mode: jnp.sum(run(mode, b)[0] @ w_lin)))(zero)
            res[f"{mode}_g"] = np.asarray(g)
    np.savez(out, refine=refine, hscale=int(hs_on), **res)
    print(json.dumps(dict(out=out, refine=refine, hscale=hs_on, modes=modes,
                          finite={k: bool(np.isfinite(v).all()) for k, v in res.items()})), flush=True)


def compare(files):
    d = {Path(f).stem: dict(np.load(f)) for f in files}
    out = {}
    names = list(d)
    for i, a in enumerate(names):
        for b in names[i:]:
            for ka in d[a]:
                for kb in d[b]:
                    if (a, ka) >= (b, kb) or ka.split("_")[-1] != kb.split("_")[-1] or ka in ("refine", "hscale"):
                        continue
                    x, y = d[a][ka], d[b][kb]
                    if x.shape == y.shape:
                        out[f"{a}.{ka} vs {b}.{kb}"] = float(np.max(np.abs(x - y)))
    print(json.dumps(out, indent=0), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "dump":
        args = sys.argv[2:]
        out = args[0]
        kw = dict(zip(args[1::2], args[2::2]))
        from nablapo.core.trainer import jax_setup
        jax_setup()
        dump(out, int(kw.get("--refine", 1)), int(kw.get("--steps", 5)), int(kw.get("--envs", 64)))
    else:
        compare(sys.argv[2:])
