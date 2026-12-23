"""Why a lighter grip drops more: what the squeeze is needed for, in a frozen hand and while the policy plays. All variants
of one process start from the same episodes; the random pushes on the tool (task.push_*) are switched at runtime.

  hold  the policy plays --at seconds, then every servo target is frozen for --settle seconds without pushes. Tools still
        held off the table then get, per variant "scale,force,torque": the finger servos' push (target - angle) eased to
        scale over 0.5 s, and --hold seconds with the pushes' force and torque times those factors
  play  the policy plays --seconds per variant "steady,quick,force,torque": the push of touching fingers' servos split in
        its running mean (0.4 s), the standing squeeze, and the rest, the corrections, each times its factor (in the
        physics only: the policy's targets and inputs stay its own). Equal factors: the whole push scaled (stiffness too)

  python tools/gripwhy.py RUN OUT NAME [--set k=v ...] --hold-variants "1,1,1;0.25,0,0" --play-variants "1,1,1,1;0.25,1,1,1"
Writes OUT/gripwhy_NAME.npz: per world arrays (variants x worlds), and per step signals of the tools below --light kg.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

SIG = ("force", "tips", "height", "turn_in_palm", "goal_angle", "goals", "up", "on")


def variants(s):
    return [tuple(float(x) for x in v.split(",")) for v in s.split(";") if v]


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
    fof, _ = tk.finger_servos()
    FING = jnp.asarray(fof >= 0)
    box, ctl = {}, {}
    orig_con, orig_t, orig_c, orig_p = tk.tip_contacts, tk.targets, tk.command, tk.push

    def tip_contacts(con):
        box["con"] = con
        return orig_con(con)

    def targets(state, action):
        return ctl["fixed"] if "fixed" in ctl else orig_t(state, action)

    def command(state, tgt, action=None):
        u = orig_c(state, tgt, action)
        if "part" not in ctl:
            return u
        q, es, (steady, quick) = state.qpos @ READ.T, state.aux["es"], ctl["part"]
        return jnp.where(tk._touching_servos(state) & FING[None], q + steady * es + quick * (tgt - q - es), u)

    def push(state, mass):
        f, t = orig_p(state, mass)
        kf, kt = ctl.get("push", (1.0, 1.0))
        return kf * f, kt * t
    tk.tip_contacts, tk.targets, tk.command, tk.push = tip_contacts, targets, command, push

    def sig(s2):
        con = box["con"]
        tbl = jnp.any(con["valid"] & (TBL[jnp.where(con["pair"] >= 0, con["pair"], npair)] > 0), -1)
        F = tk.frames(s2.ts)
        p, R = sp.obj_pose(tk, F)
        rel, Rr = jnp.einsum("bji,bj->bi", F.xmat[:, palm], p - F.xpos[:, palm]), jnp.einsum("bji,bjk->bik", F.xmat[:, palm], R)
        return dict(fn=tk.hand_force(con), tbl=tbl, rel=rel, Rr=Rr, z=p[:, 2], tips=s2.ts.aux["tipc"].sum(-1), ang=sp.errors(tk, s2.ts, F)[3])

    def angle(A, B):
        return jnp.arccos(jnp.clip((jnp.sum(A * B, (1, 2)) - 1.0) * 0.5, -1.0, 1.0))

    def policy_step(actor, s):
        o, g = env.policy_obs(s)
        return env.batch_step(s, act(actor, o, g))

    @jax.jit
    def lead(actor, key):                                # to the freeze, then settled at the full push without pushes
        s = env.batch_reset(key, n)
        s, _ = jax.lax.scan(lambda s, _: (policy_step(actor, s), None), s, None, length=int(round(a.at / dt)))
        dead, t0 = env.terminated(s), s.ts.aux["tgt"]
        ctl["fixed"], ctl["push"] = t0, (0.0, 0.0)

        def body(s, _):
            s2 = env.batch_step(s, jnp.zeros((n, tk.nu)))
            r = sig(s2)
            return s2, (r["fn"], r["tbl"], r["z"])
        s, (fn, tbl, z) = jax.lax.scan(body, s, None, length=int(round(a.settle / dt)))
        ctl.clear()
        rest = s.ts.aux["rest_z"]
        carried = ~dead & (fn[0] > 0) & ~tbl[0] & (z[0] - rest > 0.03)
        return s, t0, carried, carried & (fn[-1] > 0) & ~tbl[-1] & (z[-1] - rest > 0.03)

    @jax.jit
    def hold(s, t0, scale, kf, kt):
        q, nr = s.ts.qpos @ READ.T, 0.5 / dt

        def body(c, i):
            s, R0 = c
            ctl["fixed"] = jnp.where(FING[None], q + (1.0 + (scale - 1.0) * jnp.minimum((i + 1) / nr, 1.0)) * (t0 - q), t0)
            ctl["push"] = (kf, kt)
            s2 = env.batch_step(s, jnp.zeros((n, tk.nu)))
            r = sig(s2)
            R0 = jnp.where(i == 0, r["Rr"], R0)
            return (s2, R0), (r["fn"], r["tips"], angle(r["Rr"], R0), r["rel"], r["z"])
        _, R = jax.lax.scan(body, (s, jnp.zeros((n, 3, 3))), jnp.arange(int(round((0.5 + a.hold) / dt)), dtype=jnp.float32))
        ctl.clear()
        return R

    oid_of = jax.jit(lambda key: env.batch_reset(key, n).ts.aux["oid"])
    key, t0_ = jax.random.PRNGKey(a.seed), time.time()
    light = np.nonzero(np.asarray(P["mass"])[np.asarray(oid_of(key)).astype(int)] < a.light * cfg.task.obj_mass_scale)[0]
    LI = jnp.asarray(light)

    @jax.jit
    def play(actor, key, steady, quick, kf, kt):
        s = env.batch_reset(key, n)
        s = env._with_aux(s, {"es": jnp.zeros((n, tk.nu))})
        rest = s.ts.aux["rest_z"]
        z0, f0 = jnp.zeros(n), jnp.zeros(n, bool)
        c0 = dict(up=f0, ended=f0, last=z0, goals=z0, gend=z0, drops=z0, carry=z0, fsum=z0, Rr=jnp.zeros((n, 3, 3)))

        def body(carry, t):
            s, c = carry
            ctl["part"], ctl["push"] = (steady, quick), (kf, kt)
            s2 = policy_step(actor, s)
            e = s2.ts.aux["tgt"] - s2.ts.qpos @ READ.T
            s2 = env._with_aux(s2, {"es": s2.ts.aux["es"] + dt / 0.4 * (e - s2.ts.aux["es"])})
            r = sig(s2)
            fn, h, alive = r["fn"], r["z"] - rest, ~c["ended"]
            end, g2 = env.terminated(s2) & alive, s2.ts.aux["goals"]
            last = jnp.where(g2 > c["goals"], t, c["last"])
            tout = alive & ~end & ((t + 1 - last) * dt >= 10.0)
            up = jnp.where(h > 0.03, True, jnp.where(h < 0.01, False, c["up"]))
            drop = alive & c["up"] & ((~up & ~tout) | end)
            car = (alive & (fn > 0) & up).astype(jnp.float32)
            turn = angle(r["Rr"], c["Rr"]) / dt
            c = dict(up=up & alive, ended=c["ended"] | end | tout, last=last, goals=g2, gend=jnp.where(alive, g2, c["gend"]),
                     drops=c["drops"] + drop, carry=c["carry"] + car, fsum=c["fsum"] + car * fn, Rr=r["Rr"])
            y = jnp.stack([fn, r["tips"], h, turn, r["ang"], g2, up.astype(jnp.float32), alive.astype(jnp.float32)], -1)[LI]
            return (s2, c), y
        (_, c), Y = jax.lax.scan(body, (s, c0), jnp.arange(int(round(a.seconds / dt)), dtype=jnp.float32))
        ctl.clear()
        return {k: c[k] for k in ("gend", "drops", "carry", "fsum")}, Y

    u, path = sorted(dict(light_checkpoints(run)).items())[-1]
    arrays, _ = checkpoint.read(path)
    actor = checkpoint.restore(arrays, "actor", actor_net.init(jax.random.PRNGKey(0), spec))
    HV, PV = variants(a.hold_variants), variants(a.play_variants)
    oid = np.asarray(oid_of(key)).astype(int)
    lt = np.asarray(P["mass"])[oid] < a.light * cfg.task.obj_mass_scale
    res = dict(hold_variants=np.asarray(HV), play_variants=np.asarray(PV), update=u, timestep=m.opt.timestep, dt=dt, oid=oid,
               light=light, sig=np.asarray(SIG), **{"pool_" + k: v for k, v in P.items()})

    def save():
        np.savez(out / f"gripwhy_{a.name}.npz", **res)
    if HV:
        s, t0, carried, held = lead(actor, key)
        held, rows = np.asarray(held), []
        res.update(hold_carried=np.asarray(carried), hold_held=held)
        for v in HV:
            f, tips, rot, rel, z = (np.asarray(x) for x in jax.device_get(hold(s, t0, *(jnp.float32(x) for x in v))))
            T = len(f)
            tl = T - 1 - np.argmax(f[::-1] > 0, 0)                   # the last step with a hand contact
            lost, k = (f[-5:] == 0).all(0), np.maximum(tl - 5, 0)    # and the grasp 0.1 s before it
            W = np.arange(n)
            rows.append(dict(lost=lost, tlost=np.where(lost, (tl + 1) * dt, np.inf), f=np.median(f[-50:], 0), f_pre=f[k, W], tips0=tips[0],
                             tips_pre=tips[k, W], rot_pre=rot[k, W], slide_pre=np.linalg.norm(rel[k, W] - rel[0], axis=-1) * 1e3))
            print("HOLD", json.dumps(dict(name=a.name, variant=v, held=int(held.sum()), dropped=round(float(lost[held].mean()), 4),
                                          light=int((held & lt).sum()), light_dropped=round(float(lost[held & lt].mean()), 4),
                                          light_f50=round(float(np.median(rows[-1]["f"][held & lt & ~lost])), 2))), f"{time.time() - t0_:.0f} s", flush=True)
        res.update(**{"hold_" + k: np.stack([r[k] for r in rows]) for k in rows[0]})
        save()
    if PV:
        rows, ys = [], []
        for v in PV:
            r, Y = jax.device_get(play(actor, key, *(jnp.float32(x) for x in v)))
            r = {k: np.asarray(x) for k, x in r.items()}
            rows.append(r)
            ys.append(np.asarray(Y).astype(np.float16))
            print("PLAY", json.dumps(dict(name=a.name, variant=v, goals=round(float(r["gend"].mean()), 2), light_goals=round(float(r["gend"][lt].mean()), 2),
                                          light_drops_min=round(float(r["drops"][lt].sum() / (r["carry"][lt].sum() * dt / 60)), 2),
                                          light_goals_per_carried_s=round(float(r["gend"][lt].sum() / (r["carry"][lt].sum() * dt)), 3),
                                          light_force=round(float(r["fsum"][lt].sum() / r["carry"][lt].sum()), 2))), f"{time.time() - t0_:.0f} s", flush=True)
        res.update(play_y=np.stack(ys), **{"play_" + k: np.stack([x[k] for x in rows]) for k in rows[0]})
        save()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("out")
    p.add_argument("name")
    p.add_argument("--set", action="append", default=[])
    p.add_argument("--repeat", type=int, default=2)
    p.add_argument("--at", type=float, default=5.0)
    p.add_argument("--settle", type=float, default=1.0)
    p.add_argument("--hold", type=float, default=4.0)
    p.add_argument("--seconds", type=float, default=20.0)
    p.add_argument("--light", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--hold-variants", default="")
    p.add_argument("--play-variants", default="")
    main(p.parse_args())
