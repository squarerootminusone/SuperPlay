"""Grasp rattle, impacts and play under engine settings: a run's last checkpoint plays every tool from REPEAT starts for
SECONDS with config overrides (e.g. task.timestep=0.0033333333 task.impratio=1), on the engine's own contact forces.

  python tools/rattle.py RUN OUT NAME [--set task.key=value ...] [--repeat 2] [--seconds 20] [--seed 1] [--update U]

Per run of the policy (Play2Perfect's end rules: the tool leaves the workspace, or 10 s pass without a goal):
  goals, share with a goal, drops (as tools/dropforce.py)
  force     hand-tool normal force summed over contacts at the step's last substep, while touching: p5 p50 p95 p99, and
            steps above 60 N per touching second (impacts)
  flip      frame-to-frame flipping of that force and of the tool's angular velocity (from its orientation one step apart),
            over three touching steps in a row: -sum(d_t . d_t-1) / sum(|d_t|^2) with d the step's change; 0.5 flips
            every step, about 0 a random walk, below 0 smooth
  jump      |change of the force| per control step while touching: p50 p95
  carry     while the tool is carried (lifted, hysteresis 3 / 1 cm) and touched, per tool type and per mass bin: the force
            (p5 p50 p95) and the grip safety factor r = force / (m |a - g| / mu), mu = 1 (the fingertips'), a the tool's
            acceleration from its positions over three control steps: how many times the squeeze that keeps the tool
            from sliding at that moment, so that 20 N on 500 g and 10 N on 250 g score the same; and the jump p50 p95
            between two touching steps; per mass bin also the goals and the drops per carried minute
Writes OUT/rattle_NAME.json, per episode (same starts for the same SEED and REPEAT) tool, goals, drops, carried seconds and
mean carried force in OUT/rattle_NAME.npz, and prints a RATTLE line.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

EDGES = np.logspace(-2, 3, 401)                         # N
REDGES = np.logspace(-2, 4, 481)                        # safety factor
MASS_EDGES = np.array([0.05, 0.1, 0.2, 0.4])            # kg: below 50 g, 50-100, 100-200, 200-400, 400 g and up
MASS_BINS = ("<50 g", "50-100 g", "100-200 g", "200-400 g", ">=400 g")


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
    from handplay.p2p_objects import TYPES
    from nablaengine.envs.dmc import _pair_bodies
    jax_setup()
    run, out = Path(a.run), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = resolve(run / "config.resolved.toml", overrides=a.set).config
    task = registry.get(cfg.task.family)(cfg.task)
    env = task.make_env(eval_mode=True)               # task.play_timestep, if set
    spec = actor_spec_for(env, cfg, task.actor_family)
    act = _actor(spec, {})
    tk, sp = env.task, env.task.spec
    pool = sp.consts(tk)["pool"]
    N = len(pool["rest_z"]); n, T = N * a.repeat, int(round(a.seconds / cfg.task.control_dt))
    TO, dt = int(round(10.0 / cfg.task.control_dt)), cfg.task.control_dt
    m = tk.original
    print(f"{a.name}: overrides {a.set}; model timestep {m.opt.timestep * 1e3:.3f} ms x {tk.n_sub}, impratio {m.opt.impratio:g}, "
          f"cone {m.opt.cone}, iterations {cfg.task.iterations}; {n} episodes of {a.seconds:g} s", flush=True)
    names = [m.body(i).name for i in range(m.nbody)]
    palm, ob = names.index("left_hand_C_MC"), sp.consts(tk)["L"]["obj_body"]
    hand = {palm}
    for b in range(m.nbody):
        if int(m.body_parentid[b]) in hand:
            hand.add(b)
    b1, b2 = (np.asarray(x) for x in _pair_bodies(tk))
    HP = np.asarray([((x in hand) and y == ob) or ((y in hand) and x == ob) for x, y in zip(b1, b2)], np.float32)
    HP[-1] = 0.0
    HP = jnp.asarray(HP)
    box = {}
    orig = tk.tip_contacts

    def tip_contacts(con):
        box["con"] = con
        return orig(con)
    tk.tip_contacts = tip_contacts
    edges = jnp.asarray(EDGES, jnp.float32)
    redges, medges = jnp.asarray(REDGES, jnp.float32), jnp.asarray(MASS_EDGES, jnp.float32)
    P = pool["P"]
    ktab, mtab = jnp.asarray(np.asarray(P["type"], np.int32)), jnp.asarray(np.asarray(P["mass"], np.float32))
    K, MB = len(TYPES), len(MASS_BINS)
    gvec = jnp.asarray([0.0, 0.0, 9.81], jnp.float32)

    def spin(R, R0):                                    # angular velocity over the step from two rotation matrices
        A = jnp.einsum("bij,bkj->bik", R, R0)
        return 0.5 * jnp.stack([A[:, 2, 1] - A[:, 1, 2], A[:, 0, 2] - A[:, 2, 0], A[:, 1, 0] - A[:, 0, 1]], -1) / dt

    @jax.jit
    def run_fn(actor, key):
        s = env.batch_reset(key, n)
        rest = s.ts.aux["rest_z"]
        z0 = jnp.zeros(n)
        p0, q0 = sp.obj_pose(tk, tk.frames(s.ts))
        q0 = q0.reshape(n, 3, 3)
        c0 = dict(drops=z0, up=jnp.zeros(n, bool), ended=jnp.zeros(n, bool), tout=jnp.zeros(n, bool), last=z0,
                  goals=z0, gend=z0, touch=z0, spikes=z0, f1=z0, f2=z0, on1=jnp.zeros(n, bool), on2=jnp.zeros(n, bool),
                  df1=z0, w1=jnp.zeros((n, 3)), dw1=jnp.zeros((n, 3)), q=q0,
                  sf=jnp.zeros(2), sw=jnp.zeros(2),
                  hist=jnp.zeros(len(EDGES) + 1, jnp.float32), hjump=jnp.zeros(len(EDGES) + 1, jnp.float32),
                  p1=p0, p2=p0, kf=jnp.zeros((K, len(EDGES) + 1)), kr=jnp.zeros((K, len(REDGES) + 1)),
                  mf=jnp.zeros((MB, len(EDGES) + 1)), mr=jnp.zeros((MB, len(REDGES) + 1)),
                  kj=jnp.zeros((K, len(EDGES) + 1)), mj=jnp.zeros((MB, len(EDGES) + 1)), carry=z0, fsum=z0)

        def body(carry, t):
            s, c = carry
            o, g = env.policy_obs(s)
            s2 = env.batch_step(s, act(actor, o, g))
            con = box["con"]
            pair = jnp.where(con["pair"] >= 0, con["pair"], HP.shape[0] - 1)
            fn = jnp.sum(jnp.where(con["valid"] & (HP[pair] > 0), jnp.maximum(con["force_normal"], 0.0), 0.0), -1)
            alive = ~c["ended"]
            p, q = sp.obj_pose(tk, tk.frames(s2.ts))
            q = q.reshape(n, 3, 3)
            w = spin(q, c["q"])                                              # the tool's angular velocity over the step
            h = p[:, 2] - rest
            end = env.terminated(s2) & alive
            g2 = s2.ts.aux["goals"]
            last = jnp.where(g2 > c["goals"], t, c["last"])
            tout = alive & ~end & (t + 1 - last >= TO)
            up = jnp.where(h > 0.03, True, jnp.where(h < 0.01, False, c["up"]))
            drop = alive & c["up"] & ((~up & ~tout) | end)
            on = alive & (fn > 0)
            df, dw = fn - c["f1"], w - c["w1"]
            three = on & c["on1"] & c["on2"]                                 # touching at t, t-1 and t-2
            sf = c["sf"] + jnp.stack([jnp.sum(jnp.where(three, df * c["df1"], 0.0)), jnp.sum(jnp.where(three, df * df, 0.0))])
            sw = c["sw"] + jnp.stack([jnp.sum(jnp.where(three, jnp.sum(dw * c["dw1"], -1), 0.0)),
                                      jnp.sum(jnp.where(three, jnp.sum(dw * dw, -1), 0.0))])
            two = on & c["on1"]
            hist = c["hist"].at[jnp.searchsorted(edges, fn)].add(on.astype(jnp.float32))
            hjump = c["hjump"].at[jnp.searchsorted(edges, jnp.abs(df))].add(two.astype(jnp.float32))
            oid = s2.ts.aux["oid"].astype(jnp.int32)
            kind, mass = ktab[oid], mtab[oid]
            acc = (p - 2.0 * c["p1"] + c["p2"]) / (dt * dt)                  # the tool's acceleration over the last two steps
            r = fn / jnp.maximum(mass * jnp.linalg.norm(acc + gvec, axis=-1), 1e-6)
            carried = (on & up & (t >= 2)).astype(jnp.float32)
            fi, ri, mb = jnp.searchsorted(edges, fn), jnp.searchsorted(redges, r), jnp.searchsorted(medges, mass)
            kf, kr = c["kf"].at[kind, fi].add(carried), c["kr"].at[kind, ri].add(carried)
            mf, mr = c["mf"].at[mb, fi].add(carried), c["mr"].at[mb, ri].add(carried)
            ji, cj = jnp.searchsorted(edges, jnp.abs(df)), carried * c["on1"]
            kj, mj = c["kj"].at[kind, ji].add(cj), c["mj"].at[mb, ji].add(cj)
            c = dict(drops=c["drops"] + drop, up=up & alive, ended=c["ended"] | end | tout, tout=c["tout"] | tout,
                     last=last, goals=g2, gend=jnp.where(alive, g2, c["gend"]), touch=c["touch"] + on,
                     spikes=c["spikes"] + (on & (fn > 60.0)), f1=fn, f2=c["f1"], on1=on, on2=c["on1"], df1=df, w1=w,
                     dw1=dw, q=q, sf=sf, sw=sw, hist=hist, hjump=hjump, p1=p, p2=c["p1"], kf=kf, kr=kr, mf=mf, mr=mr, kj=kj, mj=mj,
                     carry=c["carry"] + carried, fsum=c["fsum"] + carried * fn)
            return (s2, c), None
        oid0 = s.ts.aux["oid"]
        (s, c), _ = jax.lax.scan(body, (s, c0), jnp.arange(T, dtype=jnp.float32))
        return {"oid": oid0} | {k: c[k] for k in ("carry", "fsum", "drops", "gend", "touch", "spikes", "sf", "sw", "hist", "hjump", "tout", "ended",
                                  "kf", "kr", "mf", "mr", "kj", "mj")}

    def pct(hh, qq, E=EDGES):
        cs = np.cumsum(hh)
        if cs[-1] == 0:
            return None
        i = int(np.searchsorted(cs, qq * cs[-1]))
        lo, hi = E[max(i - 1, 0)], E[min(i, len(E) - 1)]
        return float(np.sqrt(lo * hi))

    cks = sorted(dict(light_checkpoints(run)).items())
    if a.update:                                        # the newest checkpoint at or before update a.update
        cks = [x for x in cks if x[0] <= a.update] or cks[:1]
    u, path = cks[-1]
    arrays, _ = checkpoint.read(path)
    actor = checkpoint.restore(arrays, "actor", actor_net.init(jax.random.PRNGKey(0), spec))
    t0 = time.time()
    r = {k: np.asarray(v) for k, v in jax.device_get(run_fn(actor, jax.random.PRNGKey(a.seed))).items()}
    sec = time.time() - t0
    ts = r["touch"].sum() * dt
    row = dict(name=a.name, overrides=a.set, update=int(u), episodes=n, seconds=a.seconds, wall_s=round(sec, 1),
               timestep_ms=float(m.opt.timestep * 1e3), n_sub=int(tk.n_sub), impratio=float(m.opt.impratio),
               goals=float(r["gend"].mean()), share_goal=float((r["gend"] >= 1).mean()), drops=float(r["drops"].mean()),
               ended_fall=float((r["ended"] & ~r["tout"]).mean()),
               f5=pct(r["hist"], .05), f50=pct(r["hist"], .5), f95=pct(r["hist"], .95), f99=pct(r["hist"], .99),
               spikes_per_touch_s=float(r["spikes"].sum() / max(ts, 1e-9)),
               flip_force=float(-r["sf"][0] / max(r["sf"][1], 1e-12)), flip_spin=float(-r["sw"][0] / max(r["sw"][1], 1e-12)),
               jump50=pct(r["hjump"], .5), jump95=pct(r["hjump"], .95))

    def carry(hf, hr, hj, extra):
        return dict(carry_s=round(float(hf.sum()) * dt, 1), **extra,
                    **{f"f{q}": pct(hf, q / 100) for q in (5, 50, 95)}, **{f"r{q}": pct(hr, q / 100, REDGES) for q in (5, 50, 95)},
                    **{f"jump{q}": pct(hj, q / 100) for q in (50, 95)})
    ty, ms = np.asarray(P["type"]), np.asarray(P["mass"], float)
    row["carry_kind"] = {TYPES[k]: carry(r["kf"][k], r["kr"][k], r["kj"][k], dict(mass_med_g=round(float(np.median(ms[ty == k])) * 1e3, 1)))
                         for k in range(len(TYPES)) if (ty == k).any()}
    mbin = np.searchsorted(MASS_EDGES, ms)
    eb = mbin[r["oid"].astype(int)]                     # each episode's mass bin

    def play(b):
        e = eb == b
        return dict(goals=float(r["gend"][e].mean()), drops_per_min=float(r["drops"][e].sum() / max(r["carry"][e].sum() * dt / 60, 1e-9)))
    row["carry_mass"] = {MASS_BINS[b]: carry(r["mf"][b], r["mr"][b], r["mj"][b], dict(tools=int((mbin == b).sum()), **play(b)))
                         for b in range(len(MASS_BINS))}
    row["carry_all"] = carry(r["kf"].sum(0), r["kr"].sum(0), r["kj"].sum(0), {})
    print("RATTLE", json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
    (out / f"rattle_{a.name}.json").write_text(json.dumps(row, indent=1))
    np.savez_compressed(out / f"rattle_{a.name}.npz", oid=r["oid"], mass=ms[r["oid"].astype(int)], goals=r["gend"], drops=r["drops"],
                        carry_s=r["carry"] * dt, force=r["fsum"] / np.maximum(r["carry"], 1))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("out")
    p.add_argument("name")
    p.add_argument("--set", action="append", default=[])
    p.add_argument("--repeat", type=int, default=2)
    p.add_argument("--seconds", type=float, default=20.0)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--update", type=int, default=0, help="score the newest checkpoint at or before this update (0: the newest)")
    main(p.parse_args())
