"""How big is the contact force at the moment of touch, against the closing speed? A check of the guess that the
exact saltation term (task.jump_exact) failed because in this servo-driven hand the force at first touch comes from
the actuators pushing the finger in, not from damping of the closing speed (so it does not go to zero at grazing).

  DK_HSCALE=1 python tools/onsetprobe.py RUN OUT [--envs 256] [--steps 200] [--seed 1]

RUN's last policy is rolled out from table starts with the switch-time machinery switched on in observe-only form
(task.jump=1, jump_exact, jump_local, jump_fine=64: the value of the step is unchanged). For every object contact
that starts in a substep it records:
- the closing speed |g'| at the dated touch (m/s) and the gap's second derivative g'' along the motion just before;
- the force at the first of 64 fine starts that has the contact (within h/64 = 31 us of the touch: the force at
  touch), its normal part;
- the force the coarse step detects one substep start later and the penetration there;
- the force the exact term used (the detected force with its spring part removed).
Which bodies: fingertip, other hand link, table. Writes OUT/onset.npz and prints one JSON summary: per closing-speed
bin the count, the median touch force, the median force / speed (what the saltation product scales with) and how
much of the touch force a damping-only model (force proportional to speed) would explain.
"""
import argparse
import dataclasses
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
BINS = (0.0, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 10.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("out")
    ap.add_argument("--envs", type=int, default=256)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    import jax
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
    tcfg = dataclasses.replace(cfg.task, jump=1, jump_exact=True, jump_local=True, jump_fine=64, jump_value=False)
    task = registry.get(tcfg.family)(tcfg)
    env = task.make_env()
    spec = actor_spec_for(env, cfg, task.actor_family)
    act = _actor(spec, {})
    cks = dict(light_checkpoints(run))
    u = max(cks)
    arrays, _ = checkpoint.read(cks[u])
    actor = checkpoint.restore(arrays, "actor", actor_net.init(jax.random.PRNGKey(0), spec))
    tk = env.task
    c = tk.spec.consts(tk)
    ob, tips = c["L"]["obj_body"], set(int(t) for t in c["L"]["tip_bodies"])
    import mujoco
    m0 = tk.original
    table_body = 0                                     # the table plane belongs to the world body
    rows = []

    def probe(x):
        x = {k: np.asarray(v) for k, v in x.items()}
        sel = x["ev"]
        if not sel.any():
            return
        n = x["n"][sel]
        other = np.where(x["b1"][sel] == ob, x["b2"][sel], x["b1"][sel])
        kind = np.where(np.isin(other, list(tips)), 0, np.where(other == table_body, 2, 1))
        fn = lambda f: np.abs(np.sum(f[sel] * n, -1))
        rows.append(np.stack([np.abs(x["slope"][sel]), x["c2"][sel], -np.minimum(x["d"][sel], 0.0),
                              fn(x["f_fine"]), fn(x["f_det"]), fn(x["f_used"]),
                              np.linalg.norm(x["f_fine"][sel], axis=-1), kind.astype(np.float64)], 1))
    tk._probe = probe

    @jax.jit
    def run_fn(actor, key):
        s = env.batch_reset(key, a.envs)

        def body(s, _):
            o, g = env.policy_obs(s)
            return env.batch_step(s, act(actor, o, g)), None
        s2, _ = jax.lax.scan(body, s, None, length=a.steps)
        return s2.ts.aux["succ"]
    succ = np.asarray(run_fn(actor, jax.random.PRNGKey(a.seed)))
    E = np.concatenate(rows, 0) if rows else np.zeros((0, 8))
    cols = ["speed", "gdd", "pen_det", "f_touch", "f_det", "f_used", "f_touch_total", "kind"]
    np.savez(out / "onset.npz", events=E, cols=np.array(cols), run=str(run), update=u)
    rec = dict(run=run.name, update=int(u), envs=a.envs, steps=a.steps, success=float((succ > 0).mean()),
               events=int(len(E)), per_kind={k: int((E[:, 7] == i).sum()) for i, k in enumerate(("tip", "hand", "table"))})
    for i, k in enumerate(("tip", "hand", "table", "all")):
        Ek = E if k == "all" else E[E[:, 7] == i]
        if len(Ek) < 5:
            continue
        sp, ft = Ek[:, 0], Ek[:, 3]
        # damping-only model: touch force = c * speed, c fitted on the fastest third (where damping should dominate)
        fast = sp >= np.quantile(sp, 2 / 3)
        cfit = float(np.median(ft[fast] / np.maximum(sp[fast], 1e-6)))
        bins = []
        for lo, hi in zip(BINS[:-1], BINS[1:]):
            s_ = (sp >= lo) & (sp < hi)
            if s_.sum() < 3:
                continue
            f = ft[s_]
            bins.append(dict(speed=f"{lo:g}-{hi:g}", n=int(s_.sum()), f_touch_med=float(np.median(f)),
                             f_det_med=float(np.median(Ek[s_, 4])), f_used_med=float(np.median(Ek[s_, 5])),
                             f_over_speed_med=float(np.median(f / np.maximum(sp[s_], 1e-6))),
                             damping_share_med=float(np.median(np.minimum(cfit * sp[s_] / np.maximum(f, 1e-9), 10.0))),
                             approach_acc_med=float(np.median(-Ek[s_, 1])), pen_det_mm=float(1e3 * np.median(Ek[s_, 2]))))
        rho = lambda x, y: float(np.corrcoef(np.argsort(np.argsort(x)), np.argsort(np.argsort(y)))[0, 1])
        slow = sp < np.quantile(sp, 1 / 3)
        rec[k] = dict(n=int(len(Ek)), damping_fit_N_per_mps=cfit, spearman_force_speed=rho(sp, ft),
                      spearman_force_approach_acc_slow_third=rho(-Ek[slow, 1], ft[slow]) if slow.sum() > 5 else None,
                      touch_zero_share=float((ft < 1e-6).mean()), bins=bins)
    print(json.dumps(rec), flush=True)
    (out / "onset.json").write_text(json.dumps(rec, indent=1))


if __name__ == "__main__":
    main()
