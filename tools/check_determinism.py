"""Bitwise check of an engine build or switch on the task: a fixed forward rollout and the exact gradient of a window's
return, saved for comparison with another build or switch (same config, same GPU type).

  python tools/check_determinism.py CONFIG --out A.npz [--n 1024 --warm 150 --horizon 16] [--set task.x=v ...]
  python tools/check_determinism.py --compare A.npz B.npz

The run: reset n worlds (fixed key), `warm` control steps with fixed random actions (forward only: k_pre, k_post), then
the gradient of the summed reward (plus a fixed weighting of the policy's observations) of `horizon` more steps with respect to their actions (forward and k_adjoint). Saved:
the states after the warm-up and after the window, the rewards and the gradient, and per-world hand-tool contact counts
(so the check says how many worlds had contacts). --compare prints, per array, whether the bytes are equal, and the
largest difference otherwise; exit status 0 only if every array is bitwise equal.
"""
import argparse
import json
import os
import sys

import numpy as np


def compare(a, b):
    A, B = np.load(a), np.load(b)
    ok = True
    for k in sorted(set(A.files) | set(B.files)):
        if k not in A.files or k not in B.files:
            print(f"{k:12s} missing in one file")
            ok = False
            continue
        x, y = A[k], B[k]
        same = x.shape == y.shape and x.dtype == y.dtype and x.tobytes() == y.tobytes()
        ok &= same
        if same:
            d = ""
        elif x.shape != y.shape:
            d = f"  shape mismatch ({x.shape} vs {y.shape})"
        else:
            d = (f"  max |diff| {float(np.nanmax(np.abs(x.astype(np.float64) - y.astype(np.float64)))):.3e}"
                 f"  differing {int((x != y).sum())}/{x.size}")
        print(f"{k:12s} {'bitwise equal' if same else 'DIFFERENT'} {x.shape}{d}")
    print("ALL BITWISE EQUAL" if ok else "NOT EQUAL")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config", nargs="?")
    ap.add_argument("--out")
    ap.add_argument("--compare", nargs=2)
    ap.add_argument("--n", type=int, default=1024)
    ap.add_argument("--warm", type=int, default=150)
    ap.add_argument("--horizon", type=int, default=16)
    ap.add_argument("--set", nargs="+", default=[])
    a = ap.parse_args(sys.argv[1:] + os.environ.get("BITCHECK_ARGS", "").replace(",", " ").split())  # (BITCHECK_ARGS: per phase line)
    if a.compare:
        sys.exit(0 if compare(*a.compare) else 1)
    import jax
    import jax.numpy as jnp
    from nablapo.config import resolve
    from nablapo.core.trainer import jax_setup
    from nablapo.tasks import registry
    jax_setup()
    res = resolve(a.config, list(a.set))
    task = registry.get(res.config.task.family)(res.config.task)
    env = task.build({"batch_sizes": (a.n,)}).env
    tk = env.task
    key = jax.random.PRNGKey(0)
    s = env.batch_reset(jax.random.fold_in(key, 3), a.n)
    act_w = env.action_dim + env.mem_dim
    Aw = 0.5 * jax.random.normal(jax.random.fold_in(key, 4), (a.warm, a.n, act_w))
    Ah = 0.3 * jax.random.normal(jax.random.fold_in(key, 5), (a.horizon, a.n, act_w))

    def fwd(s, A):
        def body(s, u):
            s2 = env.batch_step(s, u)
            return s2, s2.ts.aux["tipc"].sum(-1) if "tipc" in s2.ts.aux else jnp.zeros(a.n)
        return jax.lax.scan(body, s, A)

    o0 = env.policy_obs(s)[0]
    Wo = jax.random.normal(jax.random.fold_in(key, 6), o0.shape[1:])  # a fixed weighting of the observation entries

    def ret(A, s):
        def body(s, u):
            s2 = env.batch_step(s, u)
            r, _ = env.reward(s, s2, u)
            o = env.policy_obs(s2)[0]
            return s2, (r, (o.astype(jnp.float32) * Wo).sum(-1))
        s2, (r, ow) = jax.lax.scan(body, s, A)
        return r.sum() + 1e-3 * ow.sum(), (s2, r)

    sw, tipc = jax.jit(fwd)(s, Aw)
    (_, (sh, r)), g = jax.jit(jax.value_and_grad(ret, has_aux=True))(Ah, sw)
    out = {"obs_warm": jax.jit(lambda s: env.policy_obs(s)[0])(sw), "qpos_warm": sw.ts.qpos, "qvel_warm": sw.ts.qvel, "qpos_end": sh.ts.qpos, "qvel_end": sh.ts.qvel,
           "reward": r, "grad": g}
    out = {k: np.asarray(v) for k, v in out.items()}
    tipc = np.asarray(tipc)
    np.savez(a.out, **out)
    print(json.dumps({"out": a.out, "n": a.n, "warm": a.warm, "horizon": a.horizon,
                      "worlds_with_tip_contacts": int((tipc.max(0) > 0).sum()),
                      "grad_finite": bool(np.isfinite(out["grad"]).all()),
                      "info": {k: str(v) for k, v in tk.info.items() if k in ("engine", "version", "arch")}}))


if __name__ == "__main__":
    main()
