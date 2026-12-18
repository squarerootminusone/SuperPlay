"""Which episodes never lift the tool, and why: the run's evaluated actor on every tool of the pool from REPEAT starts each
(world i gets pool entry i % 1,200), the first SECONDS of each episode, one summary per episode (no trajectories).

  python tools/liftfail.py RUN OUT [--repeat 2] [--seconds 20] [--seed 1] [--set task.x=y ...]

Per episode: the tool (type, handle and head sizes, mass), its start pose, the highest it got above its rest height, the
step it first rose 3 cm (the evaluator's lift), the first fingertip contact, steps with 1, 2 and 3+ fingertips on it,
the closest mean fingertip distance to its centre, how far it slid and tipped, whether the episode ended (fall or the
box) and goals reached. Writes OUT/liftfail.npz and prints the failure share by type, size, mass and start pose, the
kinds of failure (never touched, touched by fewer than 2 tips, held by 2+ but not lifted, ended first) and the tools that
fail from every start. Uses the run's own config, so a noisy-config run keeps its delays, noise and pushes.
"""
import argparse
import dataclasses
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def rollout(a):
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
    run = Path(a.run)
    cfg = resolve(run / "config.resolved.toml").config
    tcfg = cfg.task
    for kv in a.set:
        k, v = kv.split("=", 1)
        cur = getattr(tcfg, k[5:])
        tcfg = dataclasses.replace(tcfg, **{k[5:]: (v.lower() in ("1", "true")) if isinstance(cur, bool) else type(cur)(v)})
    task = registry.get(tcfg.family)(tcfg)
    env = task.make_env()
    spec = actor_spec_for(env, cfg, task.actor_family)
    act = _actor(spec, {})
    cks = dict(light_checkpoints(run))
    u = max(cks)
    arrays, _ = checkpoint.read(cks[u])
    actor = checkpoint.restore(arrays, "actor", actor_net.init(jax.random.PRNGKey(0), spec))
    tk, sp = env.task, env.task.spec
    pool = sp.consts(tk)["pool"]
    assert pool is not None, "liftfail: task.objects=p2p"
    N = len(pool["rest_z"])
    n, T = N * a.repeat, int(round(a.seconds / tcfg.control_dt))

    @jax.jit
    def run_fn(actor, key):
        s = env.batch_reset(key, n)
        F0 = tk.frames(s.ts)
        p0, R0 = sp.obj_pose(tk, F0)
        rest = s.ts.aux["rest_z"]
        z0 = jnp.zeros(n)
        big = jnp.full((n,), 1e9)
        c0 = dict(zmax=z0 - 1.0, t_lift=big, t_touch=big, n1=z0, n2=z0, n3=z0, dmin=big, slide=z0, tilt=z0,
                  ended=jnp.zeros(n, bool), t_end=big, goals=z0)

        def body(carry, t):
            s, c = carry
            o, g = env.policy_obs(s)
            s2 = env.batch_step(s, act(actor, o, g))
            alive = ~c["ended"]
            F = tk.frames(s2.ts)
            p, R = sp.obj_pose(tk, F)
            h = p[:, 2] - rest
            k = s2.ts.aux["tipc"].sum(-1)
            d = jnp.linalg.norm(sp.tips(tk, F) - p[:, None, :], axis=-1).mean(-1)
            up = jnp.einsum("bi,bi->b", R[:, :, 2], R0[:, :, 2])          # cos of the tool's z axis against its start
            w = alive.astype(jnp.float32)
            c = dict(zmax=jnp.where(alive, jnp.maximum(c["zmax"], h), c["zmax"]),
                     t_lift=jnp.where(alive & (h > 0.03), jnp.minimum(c["t_lift"], t), c["t_lift"]),
                     t_touch=jnp.where(alive & (k >= 1), jnp.minimum(c["t_touch"], t), c["t_touch"]),
                     n1=c["n1"] + w * (k >= 1), n2=c["n2"] + w * (k >= 2), n3=c["n3"] + w * (k >= 3),
                     dmin=jnp.where(alive, jnp.minimum(c["dmin"], d), c["dmin"]),
                     slide=jnp.where(alive, jnp.maximum(c["slide"], jnp.linalg.norm(p[:, :2] - p0[:, :2], axis=-1)), c["slide"]),
                     tilt=jnp.where(alive, jnp.maximum(c["tilt"], jnp.arccos(jnp.clip(up, -1.0, 1.0))), c["tilt"]),
                     ended=c["ended"] | env.terminated(s2),
                     t_end=jnp.where(alive & env.terminated(s2), t, c["t_end"]),
                     goals=jnp.where(alive, s2.ts.aux["goals"], c["goals"]))
            return (s2, c), None
        (s, c), _ = jax.lax.scan(body, (s, c0), jnp.arange(T, dtype=jnp.float32))
        return dict(c, oid=s.ts.aux["oid"], p0=p0, R0=R0, rest=rest)
    r = {k: np.asarray(v) for k, v in jax.device_get(run_fn(actor, jax.random.PRNGKey(a.seed))).items()}
    r["update"], r["dt"], r["steps"] = np.asarray(u), np.asarray(tcfg.control_dt), np.asarray(T)
    return r, pool["P"]


def report(r, P):
    from handplay.p2p_objects import TYPES
    oid = r["oid"].astype(int)
    typ = np.asarray(TYPES)[P["type"][oid]]
    fail = r["t_lift"] > 1e8
    dt = float(r["dt"])
    n = len(oid)
    hl = np.where(P["cyl"][oid], 2 * P["cyl_size"][oid, 1], 2 * P["box"][oid, 0])             # handle length, m
    wid = np.where(P["cyl"][oid], 2 * P["cyl_size"][oid, 0], 2 * np.maximum(P["box"][oid, 1], P["box"][oid, 2]))
    thin = np.where(P["cyl"][oid], 2 * P["cyl_size"][oid, 0], 2 * np.minimum(P["box"][oid, 1], P["box"][oid, 2]))
    mass = P["mass"][oid]
    upax = np.argmax(np.abs(r["R0"][:, 2, :]), -1)        # the tool axis that points up at the start (0: handle on end)
    out = {"update": int(r["update"]), "episodes": n, "seconds": float(r["steps"]) * dt,
           "fail_share": round(float(fail.mean()), 4), "fails": int(fail.sum())}

    def share(mask):
        return dict(n=int(mask.sum()), fail=round(float(fail[mask].mean()), 4) if mask.any() else None)
    out["by_type"] = {t: share(typ == t) for t in TYPES if (typ == t).any()}
    for name, v in (("handle_cm", 100 * hl), ("width_cm", 100 * wid), ("thin_cm", 100 * thin), ("mass_g", 1000 * mass)):
        q = np.quantile(v, [0, .25, .5, .75, 1])
        out["by_" + name] = {f"{q[i]:.1f}-{q[i + 1]:.1f}": share((v >= q[i]) & (v <= q[i + 1])) for i in range(4)}
    out["by_start_up_axis"] = {["x (handle)", "y", "z"][k]: share(upax == k) for k in range(3)}
    out["by_cylinder"] = {"round handle": share(P["cyl"][oid]), "flat handle": share(~P["cyl"][oid])}
    # kinds of failure, in order
    kinds = np.full(n, "", object)
    kinds[fail & r["ended"] & (r["t_end"] < 1e8)] = "ended before a lift (fall or box)"
    kinds[fail & (kinds == "") & (r["t_touch"] > 1e8)] = "never touched"
    kinds[fail & (kinds == "") & (r["n2"] == 0)] = "touched, never 2 tips"
    kinds[fail & (kinds == "") & (r["zmax"] > 0.01)] = "held, raised 1-3 cm"
    kinds[fail & (kinds == "")] = "held by 2+ tips, not raised"
    out["kinds"] = {k: int((kinds == k).sum()) for k in sorted(set(kinds[fail]))}
    f = fail
    out["fails_detail"] = dict(
        slide_cm=np.round(np.quantile(100 * r["slide"][f], [.5, .9]), 1).tolist() if f.any() else None,
        tilt_deg=np.round(np.quantile(np.degrees(r["tilt"][f]), [.5, .9]), 0).tolist() if f.any() else None,
        dmin_cm=np.round(np.quantile(100 * r["dmin"][f], [.5, .9]), 1).tolist() if f.any() else None,
        steps_2tips_s=np.round(np.quantile(r["n2"][f] * dt, [.5, .9]), 1).tolist() if f.any() else None)
    out["lifted_detail"] = dict(t_lift_s=np.round(np.quantile(r["t_lift"][~f] * dt, [.5, .9, .99]), 2).tolist(),
                                slide_cm=np.round(np.quantile(100 * r["slide"][~f], [.5, .9]), 1).tolist())
    # tools that fail from every start, and from some
    per = {}
    for i in np.flatnonzero(fail):
        per.setdefault(int(oid[i]), []).append(i)
    starts = np.bincount(oid, minlength=len(P["mass"]))
    always = [t for t, v in per.items() if len(v) == starts[t]]
    out["tools_failing"] = len(per)
    out["tools_failing_every_start"] = len(always)
    out["worst"] = [dict(oid=t, type=str(np.asarray(TYPES)[P["type"][t]]), fails=len(per[t]), of=int(starts[t]),
                         handle_cm=round(100 * float(hl[per[t][0]]), 1), width_cm=round(100 * float(wid[per[t][0]]), 1),
                         thin_cm=round(100 * float(thin[per[t][0]]), 1), mass_g=round(1000 * float(mass[per[t][0]])),
                         head=bool(P["head_on"][t]), kinds=sorted(set(kinds[per[t]])))
                    for t in sorted(per, key=lambda t: (-len(per[t]) / starts[t], t))[:30]]
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("out")
    p.add_argument("--repeat", type=int, default=2)
    p.add_argument("--seconds", type=float, default=20.0)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--set", nargs="*", default=[])
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    r, P = rollout(a)
    np.savez_compressed(out / "liftfail.npz", **r)
    rep = report(r, P)
    (out / "liftfail.json").write_text(json.dumps(rep, indent=1))
    print("LIFTFAIL " + json.dumps(rep), flush=True)


if __name__ == "__main__":
    main()
