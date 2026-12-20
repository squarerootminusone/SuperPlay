"""Grasp rattle, impacts and play under engine settings: a run's last checkpoint plays every tool from REPEAT starts for
SECONDS with config overrides (e.g. task.timestep=0.0033333333 task.impratio=1), on the engine's own contact forces.

  python tools/rattle.py RUN OUT NAME [--set task.key=value ...] [--repeat 2] [--seconds 20] [--seed 1]

Per run of the policy (Play2Perfect's end rules: the tool leaves the workspace, or 10 s pass without a goal):
  goals, share with a goal, drops (as tools/dropforce.py)
  force     hand-tool normal force summed over contacts at the step's last substep, while touching: p5 p50 p95 p99, and
            steps above 60 N per touching second (impacts)
  flip      frame-to-frame flipping of that force and of the tool's angular velocity (from its orientation one step apart),
            over three touching steps in a row: -sum(d_t . d_t-1) / sum(|d_t|^2) with d the step's change; 0.5 flips
            every step, about 0 a random walk, below 0 smooth
  jump      |change of the force| per step while touching: p50 p95
Writes OUT/rattle_NAME.json and prints a RATTLE line.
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
                  hist=jnp.zeros(len(EDGES) + 1, jnp.float32), hjump=jnp.zeros(len(EDGES) + 1, jnp.float32))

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
            c = dict(drops=c["drops"] + drop, up=up & alive, ended=c["ended"] | end | tout, tout=c["tout"] | tout,
                     last=last, goals=g2, gend=jnp.where(alive, g2, c["gend"]), touch=c["touch"] + on,
                     spikes=c["spikes"] + (on & (fn > 60.0)), f1=fn, f2=c["f1"], on1=on, on2=c["on1"], df1=df, w1=w,
                     dw1=dw, q=q, sf=sf, sw=sw, hist=hist, hjump=hjump)
            return (s2, c), None
        (s, c), _ = jax.lax.scan(body, (s, c0), jnp.arange(T, dtype=jnp.float32))
        return {k: c[k] for k in ("drops", "gend", "touch", "spikes", "sf", "sw", "hist", "hjump", "tout", "ended")}

    def pct(hh, qq):
        cs = np.cumsum(hh)
        if cs[-1] == 0:
            return None
        i = int(np.searchsorted(cs, qq * cs[-1]))
        lo, hi = EDGES[max(i - 1, 0)], EDGES[min(i, len(EDGES) - 1)]
        return float(np.sqrt(lo * hi))

    u, path = sorted(dict(light_checkpoints(run)).items())[-1]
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
    print("RATTLE", json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
    (out / f"rattle_{a.name}.json").write_text(json.dumps(row, indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("out")
    p.add_argument("name")
    p.add_argument("--set", action="append", default=[])
    p.add_argument("--repeat", type=int, default=2)
    p.add_argument("--seconds", type=float, default=20.0)
    p.add_argument("--seed", type=int, default=1)
    main(p.parse_args())
