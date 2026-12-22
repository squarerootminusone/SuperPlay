"""Does a frozen grasp hold? The policy plays its run's config for --at seconds; then every command is frozen (the arm's
targets stay where they are, each finger servo target stays fixed) for --hold seconds, with the touching fingers'
targets moved to angle + scale x (target - angle) as they stood at the freeze. Gravity is then the only load. For the
worlds holding the tool off the table at the freeze, per scale: the share that drops it, how far it slides and turns in
the palm's frame, and the hand's normal force. With friction 1 a grasp squeezing well over the tool's weight should
hold still; sliding under a frozen grasp is the contact model's creep.

  python tools/holdtest.py RUN OUT [--at 5] [--hold 1] [--scales 1 0.5 0.25 0.1] [--set k=v ...]
Writes OUT/holdtest.json, prints HOLD lines.
"""
import argparse
import json
from pathlib import Path

import numpy as np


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
    cfg = resolve(run / "config.resolved.toml", list(a.set)).config
    task = registry.get(cfg.task.family)(cfg.task)
    env = task.make_env()
    spec = actor_spec_for(env, cfg, task.actor_family)
    act = _actor(spec, {})
    tk, sp = env.task, env.task.spec
    c = sp.consts(tk)
    pool = c["pool"]
    n = len(pool["rest_z"]) * a.repeat
    dt = cfg.task.control_dt
    T0, T1 = int(round(a.at / dt)), int(round(a.hold / dt))
    pmass = np.asarray(sp.pool["mass"], np.float32)
    m = tk.original
    names = [m.body(i).name for i in range(m.nbody)]
    palm, ob = names.index("left_hand_C_MC"), c["L"]["obj_body"]
    hand = {palm}
    for b in range(m.nbody):
        if int(m.body_parentid[b]) in hand:
            hand.add(b)
    b1, b2 = (np.asarray(x) for x in _pair_bodies(tk))
    npair = len(b1)
    HP = np.zeros(npair + 1, np.float32); TBL = np.zeros(npair + 1, np.float32)
    HP[:npair] = [((x in hand) and y == ob) or ((y in hand) and x == ob) for x, y in zip(b1, b2)]
    TBL[:npair] = [(x == 0 and y == ob) or (y == 0 and x == ob) for x, y in zip(b1, b2)]
    HP, TBL = jnp.asarray(HP), jnp.asarray(TBL)
    lo, hi, fabs = (np.asarray(c[k]) for k in ("lo", "hi", "fabs"))
    assert fabs.any(), "holdtest: absolute finger actions (task.finger_action=absolute)"
    fing = (np.asarray(c["dscale"]) > 0) & ~np.isin(np.arange(tk.nu), c["L"]["base_act"])
    tb = list(c["L"]["tip_bodies"])
    fof = np.full(tk.nu, -1)
    for fi, t0 in enumerate(tb):
        bs, b = set(), t0
        while b > 0 and names[b] != "left_hand_C_MC":
            bs.add(b); b = int(m.body_parentid[b])
        for i in np.nonzero(fing)[0]:
            if int(m.jnt_bodyid[m.actuator_trnid[i, 0]]) in bs:
                fof[i] = fi
    FOF, FOK = jnp.asarray(np.maximum(fof, 0)), jnp.asarray(fof >= 0)
    READ = jnp.asarray(c["read"])
    box = {}
    orig = tk.tip_contacts

    def tip_contacts(con):
        box["con"] = con
        return orig(con)
    tk.tip_contacts = tip_contacts
    fixed = {}
    orig_t = tk.targets

    def targets(state, action):
        return fixed["t"] if "t" in fixed else orig_t(state, action)
    tk.targets = targets

    def sig(s2):
        con = box["con"]
        pair = jnp.where(con["pair"] >= 0, con["pair"], npair)
        v = con["valid"]
        hfn = jnp.sum(jnp.where(v, jnp.maximum(con["force_normal"], 0.0), 0.0) * HP[pair], -1)
        tbl = jnp.sum((v & (TBL[pair] > 0)).astype(jnp.float32), -1) > 0
        F = tk.frames(s2.ts)
        p, Ro = sp.obj_pose(tk, F)
        pp, pR = F.xpos[:, palm], F.xmat[:, palm]
        return hfn, tbl, jnp.einsum("bji,bj->bi", pR, p - pp), jnp.einsum("bji,bjk->bik", pR, Ro), p[:, 2]

    @jax.jit
    def play(actor, key):
        s = env.batch_reset(key, n)

        def body(s, t):
            o, g = env.policy_obs(s)
            return env.batch_step(s, act(actor, o, g)), None
        s, _ = jax.lax.scan(body, s, jnp.arange(T0, dtype=jnp.float32))
        return s

    def hold(s, scale):
        q = s.ts.qpos @ READ.T
        t0 = s.ts.aux["tgt"]
        on = (s.ts.aux["tipc"][:, FOF] > 0) & FOK[None]
        fixed["t"] = jnp.where(on, q + scale * (t0 - q), t0)
        u0 = jnp.zeros((n, tk.nu))

        def body(s, t):
            s2 = env.batch_step(s, u0)
            return s2, sig(s2)
        s2, R = jax.lax.scan(body, s, jnp.arange(T1, dtype=jnp.float32))
        del fixed["t"]
        return R

    cks = sorted(dict(light_checkpoints(run)).items())
    u, path = cks[-1]
    arrays, _ = checkpoint.read(path)
    actor = checkpoint.restore(arrays, "actor", actor_net.init(jax.random.PRNGKey(0), spec))
    s = play(actor, jax.random.PRNGKey(a.seed))
    s0 = s
    # the state at the freeze: which worlds hold the tool off the table
    fixed["t"] = s0.ts.aux["tgt"]                       # one frozen step to read the contacts (not counted)
    first = jax.jit(lambda s: sig(env.batch_step(s, jnp.zeros((n, tk.nu)))))
    hfn0, tbl0, rel0, Rrel0, z0 = (np.asarray(x) for x in jax.device_get(first(s0)))
    fixed.clear()
    rest = np.asarray(s.ts.aux["rest_z"])
    oid = np.asarray(s.ts.aux["oid"]).astype(int)
    alive = ~np.asarray(env.terminated(s))
    held = alive & (hfn0 > 0) & ~tbl0 & (z0 - rest > 0.03)
    mg = pmass[oid] * float(np.linalg.norm(m.opt.gravity))
    print("worlds", n, "held at the freeze", int(held.sum()), flush=True)
    res = dict(run=str(run), update=int(u), at=a.at, hold=a.hold, sets=list(a.set), worlds=n, held=int(held.sum()), by_scale={})
    for sc in a.scales:
        hfn, tbl, rel, Rrel, z = (np.asarray(x) for x in jax.device_get(jax.jit(hold, static_argnums=1)(s0, sc)))
        lost = (hfn == 0)[-5:].all(0) & (z[-1] < z0 - 0.02)                  # no contact over the last 0.1 s and fallen
        slide = np.linalg.norm(rel[-1] - rel0, axis=-1) * 1e3
        tr = np.sum(Rrel[-1] * Rrel0, (1, 2))
        turn = np.degrees(np.arccos(np.clip((tr - 1) * 0.5, -1, 1)))
        kept = held & ~lost
        r = dict(dropped=float(lost[held].mean()), slide_mm_p50=float(np.median(slide[kept])),
                 slide_mm_p90=float(np.percentile(slide[kept], 90)), turn_deg_p50=float(np.median(turn[kept])),
                 turn_deg_p90=float(np.percentile(turn[kept], 90)),
                 squeeze_over_mg_p50=float(np.median((hfn[-1] / mg)[kept])), force_N_p5=float(np.percentile(hfn[-1][kept], 5)), force_N_p50=float(np.median(hfn[-1][kept])),
                 force_N_p95=float(np.percentile(hfn[-1][kept], 95)),
                 slide_mm_s_last_half_p50=float(np.median(np.linalg.norm(rel[-1] - rel[T1 // 2], axis=-1)[kept] * 1e3 / (a.hold / 2))))
        # sliding speed against squeeze, in quartiles of squeeze (the last half of the hold)
        sq = (hfn[-1] / mg)[kept]
        sp_ = np.linalg.norm(rel[-1] - rel[T1 // 2], axis=-1)[kept] * 1e3 / (a.hold / 2)
        qs = np.percentile(sq, [0, 25, 50, 75, 100])
        r["slide_mm_s_by_squeeze_quartile"] = [[float(qs[i]), float(qs[i + 1]), float(np.median(sp_[(sq >= qs[i]) & (sq <= qs[i + 1])]))] for i in range(4)]
        res["by_scale"][str(sc)] = r
        print("HOLD", json.dumps({"scale": sc, **r}), flush=True)
    (out / "holdtest.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("out")
    p.add_argument("--repeat", type=int, default=2)
    p.add_argument("--at", type=float, default=5.0)
    p.add_argument("--hold", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--scales", type=float, nargs="+", default=[1.0, 0.5, 0.25, 0.1])
    p.add_argument("--set", nargs="*", default=[])
    main(p.parse_args())
