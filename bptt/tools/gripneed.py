"""How much grip does each tool need, and is the simulator or the policy behind the rest? Per tool (weight, type), on
the run's last checkpoint under config overrides (--set, e.g. task.play_timestep=0 or task.obj_mass_scale=10):

  hold  the policy plays --at seconds, then every servo target is frozen for --hold seconds with the finger servos' push
        (target - angle) scaled by each of --scales. No policy acts, so force that still changes is the simulator's.
        For tools held off the table at the freeze: dropped or not, the force, its jump per control step, steps without
        contact and the slide in the palm over the last second
  play  the policy plays --seconds with the push of the servos of fingers that touch the tool scaled by each of
        --play-scales in the physics only (the policy's targets, their moving average and its inputs stay its own, so
        the scaling does not compound as in tools/dropwhy.py --relax): goals, drops, force and jumps while carried

  python tools/gripneed.py RUN OUT NAME [--set k=v ...]
Writes OUT/gripneed_NAME.npz: per world arrays (scales x worlds) and histograms, analysed off the cluster.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

EDGES = np.logspace(-2, 3, 401)                         # N


def main(a):
    import jax
    import jax.numpy as jnp
    from nablapo.config import resolve
    from nablapo.core import checkpoint
    from nablapo.core.trainer import actor_spec_for, jax_setup
    from nablapo.eval.runner import light_checkpoints
    from nablapo.nets import actor as actor_net
    from nablapo.tasks import registry
    from handplay.task import _actor
    from nablaengine.envs.dmc import _pair_bodies
    jax_setup()
    run, out = Path(a.run), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = resolve(run / "config.resolved.toml", overrides=a.set).config
    task = registry.get(cfg.task.family)(cfg.task)
    env = task.make_env(eval_mode=True)
    spec = actor_spec_for(env, cfg, task.actor_family)
    act = _actor(spec, {})
    tk, sp = env.task, env.task.spec
    c = sp.consts(tk)
    n, dt, m = len(c["pool"]["rest_z"]) * a.repeat, cfg.task.control_dt, tk.original
    P = {k: np.asarray(v) for k, v in c["pool"]["P"].items() if np.asarray(v).dtype != object}
    print(f"{a.name}: {a.set}; timestep {m.opt.timestep * 1e3:.3f} ms x {tk.n_sub}, impratio {m.opt.impratio:g}, {n} worlds", flush=True)
    names = [m.body(i).name for i in range(m.nbody)]
    palm, ob = names.index("left_hand_C_MC"), c["L"]["obj_body"]
    b1, b2 = (np.asarray(x) for x in _pair_bodies(tk))
    npair = len(b1)
    TBL = np.zeros(npair + 1, np.float32)
    TBL[:npair] = [(x == 0 and y == ob) or (y == 0 and x == ob) for x, y in zip(b1, b2)]
    TBL, READ = jnp.asarray(TBL), jnp.asarray(c["read"])
    fof, kn = tk.finger_servos()
    FING, KN = jnp.asarray(fof >= 0), jnp.asarray(np.where(fof >= 0, kn, 0.0))
    nf = float((fof >= 0).sum())
    edges = jnp.asarray(EDGES, jnp.float32)
    mtab = jnp.asarray(np.asarray(P["mass"], np.float32))
    bins = cfg.task.obj_mass_scale * jnp.asarray([0.05, 0.1, 0.2, 0.4], jnp.float32)   # kg, tools/rattle.py's, of the unscaled mass
    box, ctl = {}, {}
    orig_con, orig_t, orig_c = tk.tip_contacts, tk.targets, tk.command

    def tip_contacts(con):
        box["con"] = con
        return orig_con(con)

    def targets(state, action):
        return ctl["fixed"] if "fixed" in ctl else orig_t(state, action)

    def command(state, tgt, action=None):
        u = orig_c(state, tgt, action)
        if "scale" not in ctl:
            return u
        q = state.qpos @ READ.T
        return jnp.where(tk._touching_servos(state) & FING[None], q + ctl["scale"] * (tgt - q), u)
    tk.tip_contacts, tk.targets, tk.command = tip_contacts, targets, command

    def sig(s2):
        con = box["con"]
        tbl = jnp.any(con["valid"] & (TBL[jnp.where(con["pair"] >= 0, con["pair"], npair)] > 0), -1)
        F = tk.frames(s2.ts)
        p, _ = sp.obj_pose(tk, F)
        return tk.hand_force(con), tbl, jnp.einsum("bji,bj->bi", F.xmat[:, palm], p - F.xpos[:, palm]), p[:, 2]

    def policy_step(actor, s):
        o, g = env.policy_obs(s)
        return env.batch_step(s, act(actor, o, g))

    @jax.jit
    def lead(actor, key):                                # to the freeze
        s = env.batch_reset(key, n)
        s, _ = jax.lax.scan(lambda s, _: (policy_step(actor, s), None), s, None, length=int(round(a.at / dt)))
        return s, env.terminated(s)

    @jax.jit
    def hold(s, scale):
        q, t0 = s.ts.qpos @ READ.T, s.ts.aux["tgt"]
        ctl["fixed"] = jnp.where(FING[None], q + scale * (t0 - q), t0)
        u0 = jnp.zeros((n, tk.nu))

        def body(s, _):
            s2 = env.batch_step(s, u0)
            return s2, sig(s2)
        _, R = jax.lax.scan(body, s, None, length=int(round(a.hold / dt)))
        del ctl["fixed"]
        return R

    @jax.jit
    def play(actor, key, scale):
        ctl["scale"] = scale
        s = env.batch_reset(key, n)
        rest, oid = s.ts.aux["rest_z"], s.ts.aux["oid"].astype(jnp.int32)
        mb = jnp.searchsorted(bins, mtab[oid])
        z0, f0 = jnp.zeros(n), jnp.zeros(n, bool)
        c0 = dict(up=f0, ended=f0, last=z0, goals=z0, gend=z0, drops=z0, carry=z0, fsum=z0, eff=z0, fp=z0, onp=f0,
                  hf=jnp.zeros((5, len(EDGES) + 1)), hj=jnp.zeros((5, len(EDGES) + 1)))

        def body(carry, t):
            s, c = carry
            s2 = policy_step(actor, s)
            fn, _, _, z = sig(s2)
            alive, h = ~c["ended"], z - rest
            end = env.terminated(s2) & alive
            g2 = s2.ts.aux["goals"]
            last = jnp.where(g2 > c["goals"], t, c["last"])
            tout = alive & ~end & ((t + 1 - last) * dt >= 10.0)
            up = jnp.where(h > 0.03, True, jnp.where(h < 0.01, False, c["up"]))
            drop = alive & c["up"] & ((~up & ~tout) | end)
            on = alive & (fn > 0)
            car = (on & up).astype(jnp.float32)
            e = (s2.ts.aux["tgt"] - s2.ts.qpos @ READ.T) * KN[None]
            c = dict(up=up & alive, ended=c["ended"] | end | tout, last=last, goals=g2, gend=jnp.where(alive, g2, c["gend"]),
                     drops=c["drops"] + drop, carry=c["carry"] + car, fsum=c["fsum"] + car * fn,
                     eff=c["eff"] + car * jnp.sum(e * e, -1) / nf, fp=fn, onp=on,
                     hf=c["hf"].at[mb, jnp.searchsorted(edges, fn)].add(car),
                     hj=c["hj"].at[mb, jnp.searchsorted(edges, jnp.abs(fn - c["fp"]))].add(car * c["onp"]))
            return (s2, c), None
        (_, c), _ = jax.lax.scan(body, (s, c0), jnp.arange(int(round(a.seconds / dt)), dtype=jnp.float32))
        del ctl["scale"]
        return {**{k: c[k] for k in ("gend", "drops", "carry", "fsum", "eff", "hf", "hj")}, "oid": oid}

    u, path = sorted(dict(light_checkpoints(run)).items())[-1]
    arrays, _ = checkpoint.read(path)
    actor = checkpoint.restore(arrays, "actor", actor_net.init(jax.random.PRNGKey(0), spec))
    key, t0 = jax.random.PRNGKey(a.seed), time.time()
    res = dict(scales=np.asarray(a.scales), play_scales=np.asarray(a.play_scales), update=u, timestep=m.opt.timestep, dt=dt,
               **{"pool_" + k: v for k, v in P.items()})

    def save():
        np.savez(out / f"gripneed_{a.name}.npz", **res)
    if a.scales:
        s, dead = lead(actor, key)
        rest, oid = np.asarray(s.ts.aux["rest_z"]), np.asarray(s.ts.aux["oid"]).astype(int)
        k1, rows = int(round(1.0 / dt)), []
        for sc in a.scales:
            f, tbl, rel, z = (np.asarray(x) for x in jax.device_get(hold(s, jnp.float32(sc))))
            if not rows:                                 # held off the table one step into the first (unscaled) hold
                held = ~np.asarray(dead) & (f[0] > 0) & ~tbl[0] & (z[0] - rest > 0.03)
            tail, df = f[-k1:], np.abs(np.diff(f[-k1:], axis=0))
            rows.append(dict(lost=(f[-5:] == 0).all(0), low=z[-1] < z[0] - 0.02, f=np.median(tail, 0), f1=f[0],
                             jump=np.percentile(df, 95, axis=0), jump50=np.median(df, 0), gap=(tail == 0).mean(0),
                             slide=np.linalg.norm(rel[-1] - rel[-k1], axis=-1) * 1e3))
            ok = held & ~rows[-1]["lost"]
            print("HOLD", json.dumps(dict(name=a.name, scale=sc, held=int(held.sum()), dropped=round(float(rows[-1]["lost"][held].mean()), 4),
                                          f50=round(float(np.median(rows[-1]["f"][ok])), 2))), f"{time.time() - t0:.0f} s", flush=True)
        res.update(hold_oid=oid, hold_held=held, **{"hold_" + k: np.stack([r[k] for r in rows]) for k in rows[0]})
        save()
    if a.play_scales:
        rows = []
        for sc in a.play_scales:
            r = {k: np.asarray(v) for k, v in jax.device_get(play(actor, key, jnp.float32(sc))).items()}
            rows.append(r)
            print("PLAY", json.dumps(dict(name=a.name, scale=sc, goals=round(float(r["gend"].mean()), 2), drops=round(float(r["drops"].mean()), 3),
                                          force=round(float(r["fsum"].sum() / r["carry"].sum()), 2))), f"{time.time() - t0:.0f} s", flush=True)
            res.update(**{"play_" + k: np.stack([x[k] for x in rows]) for k in rows[0]})
            save()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("out")
    p.add_argument("name")
    p.add_argument("--set", action="append", default=[])
    p.add_argument("--repeat", type=int, default=2)
    p.add_argument("--at", type=float, default=5.0)
    p.add_argument("--hold", type=float, default=2.0)
    p.add_argument("--seconds", type=float, default=20.0)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--scales", type=float, nargs="*", default=[1.0, 0.5, 0.25, 0.12, 0.06, 0.03])
    p.add_argument("--play-scales", type=float, nargs="*", default=[1.0, 0.5, 0.25, 0.12])
    main(p.parse_args())
