"""Sweeps of the servo on the two-joint arm:  python sweep.py METHOD SWEEP SEEDS OUT [key=value ...]
One JSON line per setting (values per seed). SWEEP: zeta, wn, scale, delay, zeta_scale, zeta_delay, zeta_wn, zeta_window,
noise, smoke. key=value: learner options (e.g. window=8)."""
import itertools
import json
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

import learners

BASE = dict(zeta=0.7, wn=10.0, scale=0.05, delay=0, noise=1.0, alim=1e9, load=1.0, wr=14.0, ff=0.0)
Z = [0.1, 0.25, 0.5, 0.7, 1.0, 1.5, 2.5, 5.0]
SW = {"zeta": dict(zeta=Z), "wn": dict(wn=[3, 5, 7, 10, 15, 20, 40]), "scale": dict(scale=[0.00625, 0.0125, 0.025, 0.05, 0.1, 0.2]),
      "delay": dict(delay=[0, 1, 2, 4, 6, 8]),
      "zeta_scale": dict(zeta=[0.25, 0.7, 2.5], scale=[0.0125, 0.025, 0.05, 0.1, 0.2]),
      "zeta_delay": dict(zeta=[0.25, 0.7, 2.5], delay=[0, 2, 4, 8]),
      "zeta_wn": dict(zeta=[0.25, 0.7, 2.5], wn=[5, 10, 20, 40]),
      "noise": dict(zeta=[0.25, 0.7, 2.5], noise=[0.0, 1.0, 3.0]),
      "zeta_alim": dict(zeta=Z, alim=[3.0, 6.0, 12.0]),                  # a load that slips
      "wn_alim": dict(wn=[5, 7, 10, 15, 20, 40], alim=[6.0]), "scale_alim": dict(scale=[0.0125, 0.025, 0.05, 0.1, 0.2], zeta=[0.25, 0.7, 2.5], alim=[6.0]),
      "bc_slip": dict(zeta=Z, alim=[6.0], wr=[5.0]),                    # imitation of a gentle demonstrator
      "bc_slip_wn": dict(wn=[5, 10, 20, 40], alim=[6.0], wr=[5.0]),
      "ff": dict(zeta=[0.25, 0.7, 1.5, 2.5], ff=[0.0, 0.5, 0.8], alim=[1e9, 6.0]),
      "start": dict(zeta=[0.25, 0.7, 1.5], alim=[1e9, 6.0]),            # for learn=1, choose=1
      "scale_alim2": dict(scale=[0.0125, 0.025, 0.035, 0.05, 0.1], zeta=[0.25, 0.7, 1.5, 2.5], alim=[6.0]),
      "zeta_lag": dict(zeta=[0.25, 0.5, 0.7, 1.0, 1.5, 2.5], lag=[0.14], alim=[1e9, 6.0]),   # wn = 2 zeta / lag
      "smoke": dict(zeta=[0.25, 0.7])}


def main():
    method, sweep, seeds, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
    kw = {k: (float(v) if "." in v else int(v)) for k, v in (a.split("=") for a in sys.argv[5:])}
    tag = kw.pop("tag", None)
    ax = SW[sweep]
    if method == "bc" and "scale" not in ax:           # imitation copies whole target positions: no speed cap, so that
        BASE["scale"] = 1.0                            # the demonstrated motion is the same on every servo
    cfgs = [dict(BASE, **dict(zip(ax, c))) for c in itertools.product(*ax.values())]
    for c in cfgs:
        if "lag" in c:
            c["wn"] = 2 * c["zeta"] / c["lag"]
    P = {k: jnp.asarray(np.repeat([c[k] for c in cfgs], seeds), jnp.int32 if k == "delay" else jnp.float32) for k in BASE}
    keys = jnp.tile(jax.random.split(jax.random.PRNGKey(5), seeds), (len(cfgs), 1))
    fn = jax.jit(jax.vmap(lambda p, k: learners.RUN[method](p, k, **kw)))
    n, B, t0, res = len(keys), {"mbrl": 24, "bc": 48}.get(method, 48), time.time(), []
    for i in range(0, n, B):
        idx = np.minimum(np.arange(i, i + B), n - 1)   # padded, so one compilation
        r = jax.device_get(fn({k: v[idx] for k, v in P.items()}, keys[idx]))
        res.append({k: np.asarray(v)[:min(B, n - i)] for k, v in r.items()})
    r = {k: np.concatenate([x[k] for x in res]) for k in res[0]}
    dt = time.time() - t0
    with open(out, "a") as f:
        for j, c in enumerate(cfgs):
            row = dict(method=method, sweep=sweep, **c, opts=kw, seeds=seeds, wall_s=round(dt, 1),
                       **{k: np.round(v[j * seeds:(j + 1) * seeds], 5).tolist() for k, v in r.items()})
            f.write(json.dumps(row) + "\n")
            g = np.array(row["goals"])
            print(method, sweep, {k: c[k] for k in ax}, kw, "goals %.2f +- %.2f" % (g.mean(), g.std()),
                  {k: round(float(np.mean(row[k])), 3) for k in r if k not in ("goals", "curve", "impulse")}, flush=True)
    print("SWEEP_OK", method, sweep, "%.0f s" % dt, flush=True)


if __name__ == "__main__":
    main()
