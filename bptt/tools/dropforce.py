"""Tool drops and hand contact forces over training: every light checkpoint of a run on every tool from REPEAT starts.

  python tools/dropforce.py RUN OUT [--repeat 2] [--seconds 20] [--seed 1] [--every 1]

For each checkpoint (the actor_*.npz the run saved, every 10,000 updates) the policy plays the run's own config (noise,
delays and pushes stay on) for SECONDS from the same starts, and per tool type:
  drops   the tool was raised over 3 cm above its rest height and then came back down to within 1 cm of it, or left
          the workspace while raised; an episode ends, as Play2Perfect's, when the tool leaves the workspace or 10 s
          pass without a goal (ended_fall and ended_timeout: the shares; a tool knocked off the table is an ended_fall
          but no drop), as tools/isaacdrops.py measures the released policy
  force   the normal force between the hand (every body of the hand's subtree) and the tool, summed over their
          contacts at the step's last substep, in each step where it is above zero: a histogram with 0.01 to 1000 N
          log bins, so p5, p50 and p95 come out per type and pooled
Writes OUT/dropforce.json (per checkpoint: update, drops per episode by type and kind, force percentiles) and prints a
DROPFORCE line per checkpoint.
"""
import argparse
import json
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
    from handplay.p2p_objects import TYPES
    from nablaengine.envs.dmc import _pair_bodies
    jax_setup()
    run, out = Path(a.run), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = resolve(run / "config.resolved.toml").config
    task = registry.get(cfg.task.family)(cfg.task)
    env = task.make_env(eval_mode=True)               # task.play_timestep, if set
    spec = actor_spec_for(env, cfg, task.actor_family)
    act = _actor(spec, {})
    tk, sp = env.task, env.task.spec
    pool = sp.consts(tk)["pool"]
    assert pool is not None, "dropforce: task.objects=p2p"
    N = len(pool["rest_z"]); n, T = N * a.repeat, int(round(a.seconds / cfg.task.control_dt))
    TO = int(round(10.0 / cfg.task.control_dt))
    ptype = np.asarray(pool["P"]["type"])

    # the pairs that join a body of the hand's subtree and the tool
    m = tk.original
    names = [m.body(i).name for i in range(m.nbody)]
    palm, ob = names.index("left_hand_C_MC"), sp.consts(tk)["L"]["obj_body"]
    hand = {palm}
    for b in range(m.nbody):                            # parents come before their children
        if int(m.body_parentid[b]) in hand:
            hand.add(b)
    b1, b2 = (np.asarray(x) for x in _pair_bodies(tk))
    HP = np.asarray([((x in hand) and y == ob) or ((y in hand) and x == ob) for x, y in zip(b1, b2)], np.float32)
    HP[-1] = 0.0
    HP = jnp.asarray(HP)
    print("hand bodies", len(hand), "hand-tool pairs", int(HP.sum()), flush=True)

    box = {}                                            # the step's contact table, read inside the same trace
    orig = tk.tip_contacts

    def tip_contacts(con):
        box["con"] = con
        return orig(con)
    tk.tip_contacts = tip_contacts
    edges = jnp.asarray(EDGES, jnp.float32)

    @jax.jit
    def run_fn(actor, key):
        s = env.batch_reset(key, n)
        rest = s.ts.aux["rest_z"]
        z0 = jnp.zeros(n)
        c0 = dict(drops=z0, up=jnp.zeros(n, bool), ended=jnp.zeros(n, bool), touch=z0, tout=jnp.zeros(n, bool),
                  last=z0, goals=z0,
                  hist=jnp.zeros((len(TYPES), len(EDGES) + 1), jnp.float32))
        typ = jnp.asarray(ptype)[s.ts.aux["oid"].astype(jnp.int32)]

        def body(carry, t):
            s, c = carry
            o, g = env.policy_obs(s)
            s2 = env.batch_step(s, act(actor, o, g))
            con = box["con"]
            pair = jnp.where(con["pair"] >= 0, con["pair"], HP.shape[0] - 1)
            fn = jnp.sum(jnp.where(con["valid"] & (HP[pair] > 0), jnp.maximum(con["force_normal"], 0.0), 0.0), -1)
            alive = ~c["ended"]
            F = tk.frames(s2.ts)
            p, _ = sp.obj_pose(tk, F)
            h = p[:, 2] - rest
            end = env.terminated(s2) & alive
            g2 = s2.ts.aux["goals"]
            last = jnp.where(g2 > c["goals"], t, c["last"])
            tout = alive & ~end & (t + 1 - last >= TO)         # Play2Perfect's timer: 10 s without a goal ends it
            up = jnp.where(h > 0.03, True, jnp.where(h < 0.01, False, c["up"]))
            drop = alive & c["up"] & ((~up & ~tout) | end)
            on = alive & (fn > 0)
            b = jnp.searchsorted(edges, fn)
            hist = c["hist"].at[typ, b].add(on.astype(jnp.float32))
            c = dict(drops=c["drops"] + drop, up=up & alive, ended=c["ended"] | end, tout=c["tout"] | tout,
                     touch=c["touch"] + on, hist=hist, last=last, goals=g2)
            c["ended"] = c["ended"] | c["tout"]
            return (s2, c), None
        (s, c), _ = jax.lax.scan(body, (s, c0), jnp.arange(T, dtype=jnp.float32))
        return dict(drops=c["drops"], ended=c["ended"] & ~c["tout"], tout=c["tout"], touch=c["touch"], hist=c["hist"], oid=s.ts.aux["oid"])

    def pct(hh, q):
        cs = np.cumsum(hh)
        if cs[-1] == 0:
            return None
        i = int(np.searchsorted(cs, q * cs[-1]))
        lo, hi = EDGES[max(i - 1, 0)], EDGES[min(i, len(EDGES) - 1)]
        return float(np.sqrt(lo * hi))                  # the bin's geometric middle

    cks = sorted(dict(light_checkpoints(run)).items())[::a.every]
    rows = []
    for u, path in cks:
        arrays, _ = checkpoint.read(path)
        actor = checkpoint.restore(arrays, "actor", actor_net.init(jax.random.PRNGKey(0), spec))
        r = {k: np.asarray(v) for k, v in jax.device_get(run_fn(actor, jax.random.PRNGKey(a.seed))).items()}
        t = ptype[r["oid"].astype(int)]
        row = dict(update=int(u), episodes=n, seconds=a.seconds, by_type={})
        for k, name in [(i, x) for i, x in enumerate(TYPES)] + [(None, "all")]:
            w = np.ones(n, bool) if k is None else (t == k)
            hh = r["hist"].sum(0) if k is None else r["hist"][k]
            row["by_type"][name] = dict(n=int(w.sum()), drops=float(r["drops"][w].mean()), ended_fall=float(r["ended"][w].mean()),
                                        ended_timeout=float(r["tout"][w].mean()),
                                        touch_s=float(r["touch"][w].mean() * cfg.task.control_dt),
                                        f5=pct(hh, 0.05), f50=pct(hh, 0.5), f95=pct(hh, 0.95))
        rows.append(row)
        print("DROPFORCE", json.dumps({"update": row["update"], **{k: {x: (round(y, 3) if isinstance(y, float) else y)
              for x, y in v.items()} for k, v in row["by_type"].items() if k == "all"}}), flush=True)
        (out / "dropforce.json").write_text(json.dumps(dict(run=str(run), rows=rows), indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("out")
    p.add_argument("--repeat", type=int, default=2)
    p.add_argument("--seconds", type=float, default=20.0)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--every", type=int, default=1)
    main(p.parse_args())
