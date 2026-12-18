"""How far the finger targets sit inside the tool: why the hand squeezes tools with tens of newtons.

  python tools/gripdepth.py RUN OUT [--repeat 2] [--seconds 20] [--seed 1] [--update U]

The policy of RUN's last light checkpoint (or update U) plays its own config from the same starts as tools/dropforce.py.
Each step, per finger (thumb, index, middle, ring, pinky), the measures are split by whether that finger's tip (the
distal phalanx) touches the tool or the hand is off it:
  depth   the distance between where the fingertip would be at the servo targets of the finger's joints (forward
          kinematics with the finger joints set to their targets, the rest of the hand as it is) and where it is, mm:
          with the tip on the tool, how far the target sits inside it
  err     the finger joints' |target - angle|, degrees, the largest of the finger's joints
  load    the finger actuators' force over their force limit (kp (target - angle) - kd velocity, as MuJoCo's position
          servo), the largest of the finger's joints; 1 = at the limit
  fn      the normal force of that tip's contacts with the tool, N
p5, p50 and p95 of each over the steps (log-binned histograms), per tool type and pooled, plus the share of touching
steps with a finger actuator at its limit. Writes OUT/gripdepth.json and prints GRIPDEPTH lines.
"""
import argparse
import json
from pathlib import Path

import numpy as np

FINGERS = ("thumb", "index", "middle", "ring", "pinky")
EDGES = {"depth": np.logspace(-2, 3, 301), "err": np.logspace(-3, 2.5, 301), "load": np.logspace(-4, 0.5, 301),
         "fn": np.logspace(-2, 3, 301)}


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
    env = task.make_env()
    spec = actor_spec_for(env, cfg, task.actor_family)
    act = _actor(spec, {})
    tk, sp = env.task, env.task.spec
    c = sp.consts(tk)
    pool = c["pool"]
    N = len(pool["rest_z"]); n, T = N * a.repeat, int(round(a.seconds / cfg.task.control_dt))
    ptype = np.asarray(pool["P"]["type"])
    m = tk.original
    names = [m.body(i).name for i in range(m.nbody)]
    ob = c["L"]["obj_body"]

    def subtree(root):
        s = {root}
        for b in range(m.nbody):                        # parents come before their children
            if int(m.body_parentid[b]) in s:
                s.add(b)
        return s
    tips = [names.index(f"left_{f}_DP") for f in FINGERS]
    # each finger's actuated joints: the joints of the bodies between the palm's child that starts the finger and its tip
    fing_act = (np.asarray(c["dscale"]) > 0) & ~np.isin(np.arange(tk.nu), c["L"]["base_act"])
    assert (m.actuator_trntype[fing_act] == 0).all(), "finger actuators drive joints"
    aj = m.actuator_trnid[:, 0]
    jb = m.jnt_bodyid
    chain = []
    for t in tips:
        bs, b = set(), t
        while names[b] != "left_hand_C_MC" and b > 0:
            bs.add(b); b = int(m.body_parentid[b])
        chain.append(bs)
    F_ACT = [np.nonzero(fing_act & np.isin(jb[aj], list(bs)))[0] for bs in chain]
    for f, ids in zip(FINGERS, F_ACT):
        print("finger", f, "actuators", [m.actuator(int(i)).name for i in ids], flush=True)
    left = sorted(set(np.nonzero(fing_act)[0]) - set(np.concatenate(F_ACT).tolist()))
    print("hand actuators in no finger", [m.actuator(int(i)).name for i in left], flush=True)
    nf, K = len(FINGERS), max(len(x) for x in F_ACT)
    AI = np.full((nf, K), -1)
    for i, ids in enumerate(F_ACT):
        AI[i, :len(ids)] = ids
    AM = jnp.asarray(AI >= 0)
    AIc = np.where(AI >= 0, AI, 0)
    QA = jnp.asarray(m.jnt_qposadr[aj[AIc]]); DA = jnp.asarray(m.jnt_dofadr[aj[AIc]])
    G0 = jnp.asarray(m.actuator_gainprm[AIc, 0]); B0, B1, B2 = (jnp.asarray(m.actuator_biasprm[AIc, k]) for k in range(3))
    FL = jnp.asarray(np.where(m.actuator_forcelimited[AIc], np.abs(m.actuator_forcerange[AIc]).max(-1), np.inf))
    print("finger kp", np.round(m.actuator_gainprm[AIc, 0], 3).tolist(), "kd", np.round(-m.actuator_biasprm[AIc, 2], 4).tolist(),
          "force limit", np.round(np.asarray(FL), 3).tolist(), flush=True)
    FAC = jnp.asarray(AIc)
    AIn = AI[AI >= 0]; QAn = m.jnt_qposadr[aj[AIn]]           # every finger actuator, its joint's qpos slot
    # pairs that join a finger's tip and the tool
    b1, b2 = (np.asarray(x) for x in _pair_bodies(tk))
    TP = np.zeros((len(b1) + 1, nf), np.float32)
    for i, t in enumerate(tips):
        TP[:len(b1), i] = ((b1 == t) & (b2 == ob)) | ((b2 == t) & (b1 == ob))
    TP = jnp.asarray(TP)
    TIPS = jnp.asarray(tips)
    box = {}
    orig = tk.tip_contacts

    def tip_contacts(con):
        box["con"] = con
        return orig(con)
    tk.tip_contacts = tip_contacts
    E = {k: jnp.asarray(v, jnp.float32) for k, v in EDGES.items()}

    @jax.jit
    def run_fn(actor, key):
        s = env.batch_reset(key, n)
        typ = jnp.asarray(ptype)[s.ts.aux["oid"].astype(jnp.int32)]
        H0 = {k: jnp.zeros((2, len(TYPES), len(v) + 1)) for k, v in EDGES.items()}
        c0 = dict(ended=jnp.zeros(n, bool), sat=jnp.zeros((2, len(TYPES))), cnt=jnp.zeros((2, len(TYPES))), **H0)

        def body(carry, t):
            s, cc = carry
            o, g = env.policy_obs(s)
            s2 = env.batch_step(s, act(actor, o, g))
            con = box["con"]
            pair = jnp.where(con["pair"] >= 0, con["pair"], TP.shape[0] - 1)
            fpos = jnp.where(con["valid"], jnp.maximum(con["force_normal"], 0.0), 0.0)
            fn = jnp.einsum("bc,bcf->bf", fpos, TP[pair])                  # (n, fingers) normal force on each tip
            on = fn > 0
            q, qd, tgt = s2.ts.qpos, s2.ts.qvel, s2.ts.aux["tgt"]
            tq = tgt[:, FAC]                                               # (n, fingers, K)
            qq, vv = q[:, QA], qd[:, DA]
            force = G0 * tq + B0 + B1 * qq + B2 * vv
            load = jnp.max(jnp.where(AM, jnp.abs(force) / FL, 0.0), -1)
            err = jnp.max(jnp.where(AM, jnp.abs(tq - qq), 0.0), -1) * 180 / np.pi
            qt = q.at[:, QAn].set(tgt[:, AIn])
            x0 = tk.kin.fk(tk.o, q).xpos[:, TIPS]
            x1 = tk.kin.fk(tk.o, qt).xpos[:, TIPS]
            depth = 1e3 * jnp.linalg.norm(x1 - x0, axis=-1)
            alive = ~cc["ended"]
            hand_on = jnp.any(on, -1)
            # split 0: the tip touches the tool; 1: the whole hand is off the tool (free motion)
            W = jnp.stack([on & alive[:, None], (~hand_on & alive)[:, None] & jnp.ones_like(on)])
            tt = jnp.broadcast_to(typ[:, None], on.shape)
            new = dict(cc)
            for k, v in (("depth", depth), ("err", err), ("load", load), ("fn", fn)):
                b = jnp.searchsorted(E[k], v)
                for j in range(2):
                    new[k] = new[k].at[j, tt, b].add(W[j].astype(jnp.float32))
            for j in range(2):
                new["sat"] = new["sat"].at[j, tt].add((W[j] & (load >= 0.99)).astype(jnp.float32))
                new["cnt"] = new["cnt"].at[j, tt].add(W[j].astype(jnp.float32))
            new["ended"] = cc["ended"] | (env.terminated(s2) & alive)
            return (s2, new), None
        (s, cc), _ = jax.lax.scan(body, (s, c0), jnp.arange(T, dtype=jnp.float32))
        return cc

    def pct(hh, q, ed):
        cs = np.cumsum(hh)
        if cs[-1] == 0:
            return None
        i = int(np.searchsorted(cs, q * cs[-1]))
        return float(np.sqrt(ed[max(i - 1, 0)] * ed[min(i, len(ed) - 1)]))

    cks = sorted(dict(light_checkpoints(run)).items())
    u, path = cks[-1] if a.update is None else next(x for x in cks if x[0] == a.update)
    arrays, _ = checkpoint.read(path)
    actor = checkpoint.restore(arrays, "actor", actor_net.init(jax.random.PRNGKey(0), spec))
    r = {k: np.asarray(v) for k, v in jax.device_get(run_fn(actor, jax.random.PRNGKey(a.seed))).items()}
    res = dict(run=str(run), update=int(u), episodes=n, seconds=a.seconds, fingers=list(FINGERS), splits=["touching", "free"],
               by_type={})
    for k, name in [(i, x) for i, x in enumerate(TYPES)] + [(None, "all")]:
        row = {}
        for j, sname in enumerate(("touching", "free")):
            d = {}
            for key, ed in EDGES.items():
                hh = r[key][j].sum(0) if k is None else r[key][j][k]
                d[key] = [pct(hh, q, ed) for q in (0.05, 0.5, 0.95)]
            cnt = r["cnt"][j].sum() if k is None else r["cnt"][j][k]
            sat = r["sat"][j].sum() if k is None else r["sat"][j][k]
            d["at_limit"] = float(sat / max(cnt, 1)); d["finger_steps"] = int(cnt)
            row[sname] = d
        res["by_type"][name] = row
        if name in ("all", "marker", "hammer"):
            print("GRIPDEPTH", json.dumps({"type": name, **row}), flush=True)
    (out / "gripdepth.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("out")
    p.add_argument("--repeat", type=int, default=2)
    p.add_argument("--seconds", type=float, default=20.0)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--update", type=int, default=None)
    main(p.parse_args())
