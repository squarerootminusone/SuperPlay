"""Check of task.finger_action: the servo-target rule against its closed form, its slope with respect to the action,
and a short rollout. One JSON line per check.

  python tools/abscheck.py configs/bptt.toml --set task.finger_action=absolute ...

rule     60 steps of a constant action a in {-1, 0, 0.5, 1} on the targets alone. absolute: a finger target tends to
         lo + (a + 1) / 2 x (hi - lo) by the factor (1 - finger_ema) per step; an arm target moves d_arm x a per step
slope    d target / d action after those 60 steps at a = 0.9 (delta: zero for every finger pinned at its range end;
         absolute: finger_ema x (hi - lo) / 2 for every finger)
rollout  50 control steps of random actions: finite states and rewards, the action cost
"""
import argparse
import json

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--set", nargs="+", default=[])
    a = ap.parse_args()
    import jax
    import jax.numpy as jnp
    from nablapo.config import resolve
    from nablapo.core.trainer import jax_setup
    from nablapo.tasks import registry
    jax_setup()
    res = resolve(a.config, list(a.set))
    cfg = res.config.task
    env = registry.get(cfg.family)(cfg).build({"batch_sizes": (64,)}).env
    tk = env.task
    c = tk.spec.consts(tk)
    lo, hi, fabs, ds = (np.asarray(c[k]) for k in ("lo", "hi", "fabs", "dscale"))
    fing = (ds > 0) & ~np.isin(np.arange(tk.nu), c["L"]["base_act"])
    arm = np.isin(np.arange(tk.nu), c["L"]["base_act"])
    emit = lambda name, **kw: print(json.dumps({"check": name, **kw}), flush=True)
    emit("build", finger_action=cfg.finger_action, finger_ema=cfg.finger_ema, nu=tk.nu, fingers=int(fing.sum()),
         absolute=int(fabs.sum()), arm=int(arm.sum()))
    assert (fabs == fing).all() if cfg.finger_action == "absolute" else not fabs.any()
    s = env.batch_reset(jax.random.PRNGKey(0), 64)
    tgt0 = np.asarray(s.ts.aux["tgt"])
    step = jax.jit(lambda ts, u: tk.targets(ts, env.applied(u)))
    jac = jax.jit(lambda ts, u: jax.grad(lambda x: jnp.sum(tk.targets(ts, env.applied(x))))(u))
    rows = []
    for av in (-1.0, 0.0, 0.5, 1.0, 0.9):
        ts, u = s.ts, jnp.full((64, tk.nu), av, jnp.float32)
        for _ in range(60):
            ts = ts._replace(aux={**ts.aux, "tgt": step(ts, u)})
        t = np.asarray(ts.aux["tgt"])
        row = {"a": av, "inside_range": bool(((t >= lo - 1e-6) & (t <= hi + 1e-6)).all()),
               "fingers_at_range_end": float(((np.abs(t - lo) < 1e-6) | (np.abs(t - hi) < 1e-6))[:, fing].mean()),
               "arm_err": float(np.abs(t - np.clip(tgt0 + 60 * ds * av, lo, hi))[:, arm].max())}
        if cfg.finger_action == "absolute":
            want = lo + 0.5 * (av + 1) * (hi - lo)
            exact = want + (1 - cfg.finger_ema) ** 60 * (tgt0 - want)
            row["finger_err"] = float(np.abs(t - exact)[:, fing].max())
        else:
            row["finger_err"] = float(np.abs(t - np.clip(tgt0 + 60 * ds * av, lo, hi))[:, fing].max())
        if av == 0.9:
            g = np.asarray(jac(ts, u))
            row["slope_fingers"] = [float(g[:, fing].min()), float(g[:, fing].max())]
            row["slope_fingers_zero_share"] = float((g[:, fing] == 0).mean())
            row["slope_arm"] = [float(g[:, arm].min()), float(g[:, arm].max())]
            if cfg.finger_action == "absolute":
                row["slope_err"] = float(np.abs(g - cfg.finger_ema * 0.5 * (hi - lo))[:, fing].max())
        rows.append(row)
    emit("rule", rows=rows)
    emit("slope", ok=bool(rows[-1]["slope_fingers_zero_share"] == 0.0) if cfg.finger_action == "absolute" else None,
         zero_share=rows[-1]["slope_fingers_zero_share"])

    def body(st, u):
        s2 = env.batch_step(st, u)
        r, terms = tk.reward(s2.ts, env.applied(u), st.ts)
        return s2, (r, terms["act"])

    A = 0.7 * jax.random.normal(jax.random.PRNGKey(1), (50, 64, tk.nu))
    s2, (r, act) = jax.jit(lambda st, A: jax.lax.scan(body, st, A))(s, A)
    cl = np.asarray(env.applied(A)) ** 2              # the cost is on the action as the policy gave it
    want = -cfg.w_act * (np.where(fabs, 0.0, cl).sum(-1) / tk.nu if fabs.any() else cl.mean(-1))
    emit("rollout", finite=bool(np.isfinite(np.asarray(s2.ts.qpos)).all() and np.isfinite(np.asarray(r)).all()),
         reward_mean=float(np.asarray(r).mean()), act_cost_mean=float(np.asarray(act).mean()),
         act_cost_err=float(np.abs(np.asarray(act) - want).max()),
         target_moved_fingers=float(np.abs(np.asarray(s2.ts.aux["tgt"]) - tgt0)[:, fing].mean()))


if __name__ == "__main__":
    main()
