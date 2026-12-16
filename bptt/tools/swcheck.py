"""Does the gradient predict the measured change of the return? A direct check without training.

  python tools/swcheck.py RUN OUT [--envs 256] [--horizon 16] [--t0 40] [--set task.jump=3 ...] [--tag NAME]

For the last checkpoint of RUN, the policy (with fixed action noise) is rolled out from the table to step t0, then
for H more steps with a perturbation eps * d_t added to every action (d: one random direction per environment,
RMS 1 over the window). J(eps) is the discounted return of the H steps, the policy in the loop (as in the learner).
For each range sigma, J is measured at 21 points of [-sigma, sigma]; the gradient g = dJ/deps at 0 comes from the
simulator (with --set, the task options of the variant: task.adapt, task.jump, ...). Per environment and range:
the secant slope (J(sigma) - J(-sigma)) / 2 sigma and the least-squares slope through the 21 points, and how far g
is from each. Written to OUT/swcheck_<tag>.npz with one JSON summary line.
"""
import argparse
import dataclasses
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
SIGMAS = (1e-3, 1e-2, 1e-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("out")
    ap.add_argument("--envs", type=int, default=256)
    ap.add_argument("--horizon", type=int, default=16)
    ap.add_argument("--t0", type=int, default=40)
    ap.add_argument("--points", type=int, default=21)
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--tag", default="plain")
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--taylor", type=float, default=1e-4, help="step of the derivative differences (0: off)")
    a = ap.parse_args()
    import jax
    import jax.numpy as jnp
    from nablapo.config import resolve
    from nablapo.core import checkpoint
    from nablapo.core.trainer import actor_spec_for, jax_setup
    from nablapo.eval.runner import light_checkpoints
    from nablapo.nets import actor as actor_net
    from nablapo.tasks import registry
    from handplay.task import _actor
    jax_setup()
    run, out = Path(a.run), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = resolve(run / "config.resolved.toml").config
    tcfg = cfg.task
    for kv in a.set:
        k, v = kv.split("=", 1)
        assert k.startswith("task."), kv
        k = k[5:]
        cur = getattr(tcfg, k)
        tcfg = dataclasses.replace(tcfg, **{k: (v.lower() in ("1", "true")) if isinstance(cur, bool) else type(cur)(v)})
    task = registry.get(tcfg.family)(tcfg)
    env = task.make_env()
    spec = actor_spec_for(env, cfg, task.actor_family)
    act = _actor(spec, {})
    cks = dict(light_checkpoints(run))
    u = max(cks)
    arrays, _ = checkpoint.read(cks[u])
    actor = checkpoint.restore(arrays, "actor", actor_net.init(jax.random.PRNGKey(0), spec))
    tk, n, H = env.task, a.envs, a.horizon
    gamma, noise = float(cfg.learner.gamma), float(cfg.learner.window.act_noise)
    key = jax.random.PRNGKey(a.seed)

    def policy(s, k):
        o, g = env.policy_obs(s)
        uu = act(actor, o, g)
        return uu + noise * jax.random.normal(k, uu.shape)

    @jax.jit
    def advance(s, k):
        def body(s, kk):
            return env.batch_step(s, policy(s, kk)), None
        return jax.lax.scan(body, s, jax.random.split(k, a.t0))[0]

    d = jax.random.normal(jax.random.fold_in(key, 3), (H, n, tk.nu))
    d = d / jnp.sqrt(jnp.mean(d ** 2, axis=(0, 2), keepdims=True))
    wkeys = jax.random.split(jax.random.fold_in(key, 4), H)

    def J(eps, s):
        def body(c, xs):
            s, disc = c
            kk, dt = xs
            uu = policy(s, kk) + eps[:, None] * dt
            s2 = env.batch_step(s, uu)
            r, _ = env.reward(s, s2, uu)
            return (s2, disc * gamma), disc * r
        _, R = jax.lax.scan(body, (s, jnp.float32(1.0)), (wkeys, d))
        return R.sum(0)                                                     # (n,)

    Jf = jax.jit(J)
    gf = jax.jit(jax.grad(lambda e, s: J(e, s).sum()))
    s0 = env.batch_reset(jax.random.fold_in(key, 1), n)
    s = advance(s0, jax.random.fold_in(key, 2))
    z = jnp.zeros((n,), jnp.float32)
    g = np.asarray(gf(z, s))
    J0 = np.asarray(Jf(z, s))
    rec = dict(run=run.name, update=int(u), tag=a.tag, sets=a.set, envs=n, H=H, t0=a.t0,
               grad_finite=float(np.isfinite(g).mean()), grad_median_abs=float(np.median(np.abs(g))),
               grad_p99_abs=float(np.percentile(np.abs(g), 99)), ranges={})
    keep = dict(g=g, J0=J0)
    for sg in SIGMAS:
        pts = np.linspace(-sg, sg, a.points)
        Js = np.stack([np.asarray(Jf(jnp.full((n,), e, jnp.float32), s)) for e in pts])   # (P, n)
        sec = (Js[-1] - Js[0]) / (2 * sg)
        X = pts - pts.mean()
        fit = (X[:, None] * (Js - Js.mean(0))).sum(0) / (X ** 2).sum()
        ok = np.isfinite(g) & np.isfinite(sec)
        chg = np.abs(Js[-1] - Js[0])
        moved = ok & (chg > 1e-6 * np.maximum(1.0, np.abs(J0)))
        rel = lambda ref: float(np.median(np.abs(g[moved] - ref[moved]) / np.maximum(np.abs(ref[moved]), 1e-12))) if moved.any() else None
        corr = lambda ref: float(np.corrcoef(g[moved], ref[moved])[0, 1]) if moved.sum() > 2 else None
        # the path of J: total variation against the net change (1: monotone; large: jumps back and forth)
        tv = np.abs(np.diff(Js, axis=0)).sum(0)
        rec["ranges"][f"{sg:g}"] = dict(
            moved=int(moved.sum()), err_vs_secant=rel(sec), err_vs_fit=rel(fit),
            sign_vs_secant=float(np.mean(np.sign(g[moved]) == np.sign(sec[moved]))) if moved.any() else None,
            sign_vs_fit=float(np.mean(np.sign(g[moved]) == np.sign(fit[moved]))) if moved.any() else None,
            corr_vs_fit=corr(fit), corr_vs_secant=corr(sec),
            path_over_change=float(np.median(tv[moved] / np.maximum(chg[moved], 1e-12))) if moved.any() else None)
        keep[f"J_{sg:g}"], keep[f"fit_{sg:g}"], keep[f"sec_{sg:g}"] = Js, fit, sec
    # the idea read literally: higher derivatives of J itself at eps = 0, by central differences of the gradient at
    # +-delta and +-2 delta, and the Taylor polynomials of order 1 to 4 against the measured change over each range
    if a.taylor > 0:
        dl = a.taylor
        G = {e: np.asarray(gf(jnp.full((n,), e, jnp.float32), s)) for e in (-2 * dl, -dl, dl, 2 * dl)}
        d2 = (G[dl] - G[-dl]) / (2 * dl)
        d3 = (G[dl] - 2 * g + G[-dl]) / dl ** 2
        d4 = (G[2 * dl] - 2 * G[dl] + 2 * G[-dl] - G[-2 * dl]) / (2 * dl ** 3)
        der = [g, d2, d3, d4]
        import math
        tay = {}
        for sg in SIGMAS:
            Js = keep[f"J_{sg:g}"]
            dJ = Js[-1] - Js[0]
            moved = np.isfinite(dJ) & (np.abs(dJ) > 1e-6 * np.maximum(1.0, np.abs(J0)))
            row = {}
            for k in range(1, 5):
                # odd terms only survive in T(sigma) - T(-sigma)
                pred = sum(2 * der[i - 1] * sg ** i / math.factorial(i) for i in range(1, k + 1) if i % 2 == 1)
                ok = moved & np.isfinite(pred)
                row[f"order{k}"] = float(np.median(np.abs(pred[ok] - dJ[ok]) / np.abs(dJ[ok]))) if ok.any() else None
            tay[f"{sg:g}"] = row
        rec["taylor"] = dict(delta=dl, median_abs=[float(np.median(np.abs(x[np.isfinite(x)]))) for x in der], ranges=tay)
        keep.update(d2=d2, d3=d3, d4=d4)
    np.savez_compressed(out / f"swcheck_{a.tag}.npz", **keep)
    print(json.dumps(rec), flush=True)
    print("SWCHECK_OK", flush=True)


if __name__ == "__main__":
    main()
