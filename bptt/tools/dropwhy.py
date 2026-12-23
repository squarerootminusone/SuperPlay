"""Why tools get dropped and why the hand squeezes: per-step signals of a policy playing its run's config, every counted
drop sorted by what happened, a check of the contact-force readout, and evaluation-time changes to test causes.

  python tools/dropwhy.py RUN OUT [--update U] [--repeat 2] [--seconds 20] [--seed 1] [--cap-deg D] [--set k=v ...]

Drops are counted exactly as tools/dropforce.py counts them (raised over 3 cm above the rest height of the tool's centre,
then back within 1 cm, or a fall out of the workspace while raised; episodes end on a fall or 10 s without a goal), and
each is sorted by the steps before it:
  fall       the episode ended with the tool out of the workspace (off the table)
  tipped     the tool touched the table during the whole raised stretch: turned over or stood up, never lifted
  set_down   a hand-tool contact at the step the tool got back within 1 cm, or in the 2 steps before
  released   no hand contact from some step while the tool was over 2 cm up until it landed, and the fingers opened
             (mean finger servo target moved over 5% of its range towards open in the 5 steps before the contact ended)
  slipped    the same, without the fingers opening
For released and slipped: whether a goal was reached in the second before the hand let go (after_goal).
Force readout check (steps with the tool held off the table): |sum of all contact forces on the tool - m (a - g)| over
m g, with a from the tool's positions; and the squeeze: summed hand normal force over m g.
--cap-deg D: every finger servo target is kept within D degrees of its joint's angle (a compliance cap: in steady contact
the servo pushes at most kp D); --set: config overrides (e.g. task.mu_rest=0.5 task.mu_tip=1.5, task.obj_solref=0.04,1).
Writes OUT/dropwhy.json and prints DROPWHY lines.
"""
import argparse
import json
from pathlib import Path

import numpy as np

EDGES = np.logspace(-2, 3, 401)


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
    cfg = resolve(run / "config.resolved.toml", list(a.set)).config
    task = registry.get(cfg.task.family)(cfg.task)
    env = task.make_env()
    spec = actor_spec_for(env, cfg, task.actor_family)
    act = _actor(spec, {})
    tk, sp = env.task, env.task.spec
    c = sp.consts(tk)
    pool = c["pool"]
    N = len(pool["rest_z"]); n, T = N * a.repeat, int(round(a.seconds / cfg.task.control_dt))
    dt = cfg.task.control_dt
    TO = int(round(10.0 / dt))
    ptype = np.asarray(pool["P"]["type"])
    pmass = np.asarray(sp.pool["mass"], np.float32)
    m = tk.original
    g = np.asarray(m.opt.gravity, np.float32)
    names = [m.body(i).name for i in range(m.nbody)]
    palm, ob = names.index("left_hand_C_MC"), c["L"]["obj_body"]
    hand = {palm}
    for b in range(m.nbody):
        if int(m.body_parentid[b]) in hand:
            hand.add(b)
    tips = [names.index(f"left_{f}_DP") for f in ("thumb", "index", "middle", "ring", "pinky")]
    b1, b2 = (np.asarray(x) for x in _pair_bodies(tk))
    npair = len(b1)
    HP = np.zeros(npair + 1, np.float32); TBL = np.zeros(npair + 1, np.float32); OBJ = np.zeros(npair + 1, np.float32)
    TIP = np.zeros(npair + 1, np.float32)
    HP[:npair] = [((x in hand) and y == ob) or ((y in hand) and x == ob) for x, y in zip(b1, b2)]
    TBL[:npair] = [(x == 0 and y == ob) or (y == 0 and x == ob) for x, y in zip(b1, b2)]
    OBJ[:npair] = (b1 == ob) | (b2 == ob)
    TIP[:npair] = [((x in tips) and y == ob) or ((y in tips) and x == ob) for x, y in zip(b1, b2)]
    SGN = np.zeros(npair + 1, np.float32)
    SGN[:npair] = np.where(b2 == ob, 1.0, np.where(b1 == ob, -1.0, 0.0))     # +1: the tool is the pair's second body
    HP, TBL, OBJ, TIP, SGN = (jnp.asarray(x) for x in (HP, TBL, OBJ, TIP, SGN))
    print("pairs hand-tool", int(HP.sum()), "table-tool", int(TBL.sum()), "tool", int(OBJ.sum()), "tip-tool", int(TIP.sum()),
          flush=True)
    lo, hi, fabs = (np.asarray(c[k]) for k in ("lo", "hi", "fabs"))
    fing = (np.asarray(c["dscale"]) > 0) & ~np.isin(np.arange(tk.nu), c["L"]["base_act"])
    FI = jnp.asarray(np.nonzero(fing)[0]); LO, HI = jnp.asarray(lo), jnp.asarray(hi)
    # closure: the flexion servos only (abduction has no open side)
    FX = jnp.asarray([i for i in np.nonzero(fing)[0] if "_AA" not in m.actuator(int(i)).name])
    READ = jnp.asarray(c["read"])
    cap = np.radians(a.cap_deg) if a.cap_deg > 0 else None
    if cap is not None:
        orig_t = tk.targets
        FM = jnp.asarray(fing)

        def targets(state, action):
            t = orig_t(state, action)
            q = state.qpos @ READ.T
            return jnp.where(FM, jnp.clip(t, q - cap, q + cap), t)
        tk.targets = targets
    if a.relax < 1.0:
        # each finger actuator's finger: the tip body whose chain (tip up to the palm) holds the actuator's joint
        tb = list(c["L"]["tip_bodies"])
        fof = np.full(tk.nu, -1)
        for fi, t0 in enumerate(tb):
            bs, b = set(), t0
            while b > 0 and names[b] != "left_hand_C_MC":
                bs.add(b); b = int(m.body_parentid[b])
            for i in np.nonzero(fing)[0]:
                if int(m.jnt_bodyid[m.actuator_trnid[i, 0]]) in bs:
                    fof[i] = fi
        print("relax", a.relax, "finger of each finger actuator", fof[fing].tolist(), flush=True)
        FOF = jnp.asarray(np.maximum(fof, 0)); FOK = jnp.asarray(fof >= 0)
        orig_r = tk.targets

        def targets_r(state, action):
            t = orig_r(state, action)
            q = state.qpos @ READ.T
            on = (state.aux["tipc"][:, FOF] > 0) & FOK[None]          # the actuator's finger touches the tool
            return jnp.where(on, q + a.relax * (t - q), t)
        tk.targets = targets_r
    box = {}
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
        oid = s.ts.aux["oid"].astype(jnp.int32)
        mass = jnp.asarray(pmass)[oid]
        F0 = tk.frames(s.ts)
        p0, R0 = sp.obj_pose(tk, F0)
        pp0, pR0 = F0.xpos[:, palm], F0.xmat[:, palm]
        rel0 = jnp.einsum("bji,bj->bi", pR0, p0 - pp0)
        z0 = jnp.zeros(n)
        c0 = dict(drops=z0, up=jnp.zeros(n, bool), ended=jnp.zeros(n, bool), tout=jnp.zeros(n, bool), last=z0, goals=z0,
                  p1=p0, p2=p0, pp1=pp0, pp2=pp0, rel1=rel0, Rrel1=jnp.einsum("bji,bjk->bik", pR0, R0), R1=R0, hist=jnp.zeros((len(TYPES), len(EDGES) + 1)), touch=z0)

        def body(carry, t):
            s, cc = carry
            o, gg = env.policy_obs(s)
            u = act(actor, o, gg)
            s2 = env.batch_step(s, u)
            con = box["con"]
            pair = jnp.where(con["pair"] >= 0, con["pair"], npair)
            v = con["valid"]
            fnp = jnp.where(v, jnp.maximum(con["force_normal"], 0.0), 0.0)
            hfn = jnp.sum(fnp * HP[pair], -1)
            ntip = jnp.sum((fnp > 0) * TIP[pair], -1)
            pen = jnp.max(jnp.where(v & (TIP[pair] > 0) & (fnp > 0), -con["dist"], -1.0), -1)   # deepest fingertip contact, m
            tbl = jnp.sum((v & (TBL[pair] > 0)).astype(jnp.float32), -1) > 0
            fv = con["force"] if "force" in con else (con["normal"] * con["force_normal"][..., None]
                                                      + con["tangent1"] * con["force_t1"][..., None]
                                                      + con["tangent2"] * con["force_t2"][..., None])
            Fw = jnp.sum(jnp.where(v[..., None], fv * SGN[pair][..., None], 0.0), 1)     # (n, 3) on the tool, if b2
            F = tk.frames(s2.ts)
            p, Ro = sp.obj_pose(tk, F)
            acc = (p - 2 * cc["p1"] + cc["p2"]) / (dt * dt)
            pp, pR = F.xpos[:, palm], F.xmat[:, palm]
            pacc = jnp.linalg.norm((pp - 2 * cc["pp1"] + cc["pp2"]) / (dt * dt), axis=-1)
            pspd = jnp.linalg.norm(pp - cc["pp1"], axis=-1) / dt
            rel = jnp.einsum("bji,bj->bi", pR, p - pp)                    # the tool's centre in the palm's frame
            creep = jnp.linalg.norm(rel - cc["rel1"], axis=-1) / dt
            Rrel = jnp.einsum("bji,bjk->bik", pR, Ro)
            rtr = jnp.sum(Rrel * cc["Rrel1"], (1, 2))
            rcreep = jnp.arccos(jnp.clip((rtr - 1) * 0.5, -1.0, 1.0)) / dt   # its turning in the palm's frame, rad/s
            wtr = jnp.sum(Ro * cc["R1"], (1, 2))
            wspd = jnp.arccos(jnp.clip((wtr - 1) * 0.5, -1.0, 1.0)) / dt
            alive = ~cc["ended"]
            h = p[:, 2] - rest
            end = env.terminated(s2) & alive
            g2 = s2.ts.aux["goals"]
            last = jnp.where(g2 > cc["goals"], t, cc["last"])
            tout = alive & ~end & (t + 1 - last >= TO)
            up = jnp.where(h > 0.03, True, jnp.where(h < 0.01, False, cc["up"]))
            drop = alive & cc["up"] & ((~up & ~tout) | end)
            clos = jnp.mean(((s2.ts.aux["tgt"] - LO) / (HI - LO))[:, FX], -1)
            sat = jnp.mean((jnp.abs(u[:, FI]) > 0.95).astype(jnp.float32), -1)
            qa = s2.ts.qpos @ READ.T
            lag = jnp.max(jnp.abs(s2.ts.aux["tgt"] - qa)[:, FI], -1)
            on = alive & (hfn > 0)
            hist = cc["hist"].at[jnp.asarray(ptype)[oid], jnp.searchsorted(edges, hfn)].add(on.astype(jnp.float32))
            new = dict(drops=cc["drops"] + drop, up=up & alive, ended=cc["ended"] | end | tout, tout=cc["tout"] | tout,
                       last=last, goals=g2, p1=p, p2=cc["p1"], pp1=pp, pp2=cc["pp1"], rel1=rel, Rrel1=Rrel, R1=Ro, hist=hist, touch=cc["touch"] + on)
            rec = dict(h=h, hfn=hfn, ntip=ntip, tbl=tbl, alive=alive, drop=drop, end=end, goal=(g2 > cc["goals"]) & alive,
                       clos=clos, sat=sat, lag=lag, res=Fw - mass[:, None] * (acc - jnp.asarray(g)[None]), res2=-Fw - mass[:, None] * (acc - jnp.asarray(g)[None]),
                       net=Fw, acc=acc, vz=(p[:, 2] - cc["p1"][:, 2]) / dt,
                       pacc=pacc, pspd=pspd, creep=creep, rcreep=rcreep, wspd=wspd, pen=pen)
            return (s2, new), rec
        (s, cc), R = jax.lax.scan(body, (s, c0), jnp.arange(T, dtype=jnp.float32))
        return cc, R, oid, mass

    cks = sorted(dict(light_checkpoints(run)).items())
    u, path = cks[-1] if a.update is None else next(x for x in cks if x[0] == a.update)
    arrays, _ = checkpoint.read(path)
    actor = checkpoint.restore(arrays, "actor", actor_net.init(jax.random.PRNGKey(0), spec))
    cc, R, oid, mass = jax.device_get(run_fn(actor, jax.random.PRNGKey(a.seed)))
    R = {k: np.asarray(v) for k, v in R.items()}
    oid, mass = np.asarray(oid), np.asarray(mass)
    typ = ptype[oid]
    gn = float(np.linalg.norm(g))

    # ---- every counted drop, sorted
    cats = ("fall", "tipped", "set_down", "released", "slipped")
    ev = []
    for e in np.nonzero(R["drop"].any(0))[0]:
        h, hfn, tbl, clos, goal = R["h"][:, e], R["hfn"][:, e], R["tbl"][:, e], R["clos"][:, e], R["goal"][:, e]
        for t in np.nonzero(R["drop"][:, e])[0]:
            s0 = t                                      # the raised stretch: back to the step h last crossed 3 cm
            while s0 > 0 and h[s0 - 1] > 0.01:
                s0 -= 1
            if R["end"][t, e]:
                cat = "fall"
            elif tbl[s0:t + 1].all():
                cat = "tipped"
            elif (hfn[max(t - 2, 0):t + 1] > 0).any():
                cat = "set_down"
            else:
                k = t                                   # the step the hand let go: last contact before landing
                while k > s0 and hfn[k] == 0:
                    k -= 1
                opened = clos[max(k - 5, 0)] - clos[k] > 0.05 if k > 0 else False
                cat = "released" if opened else "slipped"
            k = t
            while k > s0 and hfn[k] == 0:
                k -= 1
            after_goal = bool(goal[max(k - int(1 / dt), 0):k + 1].any())
            peak = float(h[s0:t + 1].max())
            kk = slice(max(k - 3, 0), k + 1)
            kin = dict(palm_acc=float(R["pacc"][kk, e].max()), palm_speed=float(R["pspd"][kk, e].max()),
                       tool_turn=float(R["wspd"][kk, e].max()), creep_before=float(R["creep"][max(k - 10, 0):k - 2, e].mean())
                       if k > 3 else None)
            ev.append(dict(env=int(e), t=int(t), type=TYPES[typ[e]], cat=cat, after_goal=after_goal, peak_h=peak, **kin,
                           raised_s=float((t - s0) * dt), hfn_before=float(hfn[max(k - 3, 0):k + 1].mean()),
                           ntip_before=float(R["ntip"][max(k - 3, 0):k + 1, e].mean())))
    by = {}
    for tname in list(TYPES[:6]) + ["all"]:
        es = [x for x in ev if tname == "all" or x["type"] == tname]
        ne = int(n if tname == "all" else (typ == TYPES.index(tname)).sum())
        if ne == 0:
            continue
        by[tname] = dict(episodes=ne, drops=len(es) / ne, **{k: sum(x["cat"] == k for x in es) / ne for k in cats},
                         after_goal_share=(sum(x["after_goal"] for x in es if x["cat"] in ("released", "slipped"))
                                           / max(sum(x["cat"] in ("released", "slipped") for x in es), 1)),
                         peak_h_p50=float(np.median([x["peak_h"] for x in es])) if es else None)
    # ---- force readout check on held steps (off the table, hand touching, alive)
    held = R["alive"] & ~R["tbl"] & (R["hfn"] > 0) & (R["h"] > 0.02)
    mg = (mass * gn)[None, :]
    rres = np.linalg.norm(R["res"], axis=-1) / mg
    rres2 = np.linalg.norm(R["res2"], axis=-1) / mg
    quiet = held & (np.linalg.norm(R["acc"], axis=-1) < 2.0)
    sq = R["hfn"] / mg
    chk = dict(held_steps=int(held.sum()), quiet_steps=int(quiet.sum()),
               residual_over_mg_p50=float(np.median(rres[held])), residual_quiet_p50=float(np.median(rres[quiet])),
               residual_quiet_p90=float(np.percentile(rres[quiet], 90)),
               residual_quiet_p50_other_sign=float(np.median(rres2[quiet])),
               net_over_mg_quiet_p50=float(np.median((np.linalg.norm(R["net"], axis=-1) / mg)[quiet])),
               squeeze_over_mg_p50=float(np.median(sq[held])), squeeze_over_mg_p95=float(np.percentile(sq[held], 95)))
    # ---- carrying: how long, how the grasp looks, how much the tool creeps in it, the hand's motion
    carry = R["alive"] & (R["hfn"] > 0) & (R["h"] > 0.03)
    held_s = float(carry.sum(0).mean() * dt)
    nt = R["ntip"][carry]
    sqc = (R["hfn"] / (mass * gn)[None, :])[carry]
    cr, rc = R["creep"][carry] * 1e3, np.degrees(R["rcreep"][carry])
    bins = np.percentile(sqc, [0, 25, 50, 75, 100])
    carry_stats = dict(held_s=held_s, tips_share=[float((nt == k).mean()) for k in range(5)] + [float((nt >= 5).mean())],
                       creep_mm_s_p50=float(np.median(cr)), creep_mm_s_p90=float(np.percentile(cr, 90)),
                       turn_deg_s_p50=float(np.median(rc)),
                       creep_by_squeeze_quartile=[[float(bins[i]), float(bins[i + 1]), float(np.median(cr[(sqc >= bins[i]) & (sqc <= bins[i + 1])])),
                                                   float(np.median(rc[(sqc >= bins[i]) & (sqc <= bins[i + 1])]))] for i in range(4)],
                       palm_acc_p50=float(np.median(R["pacc"][carry])), palm_acc_p90=float(np.percentile(R["pacc"][carry], 90)),
                       palm_speed_p50=float(np.median(R["pspd"][carry])), tool_turn_p50=float(np.median(R["wspd"][carry])),
                       tool_turn_p90=float(np.percentile(R["wspd"][carry], 90)))
    pe = R["pen"][R["alive"] & (R["pen"] > -1.0)] * 1e3
    carry_stats["tip_penetration_mm"] = [float(np.percentile(pe, q)) for q in (5, 50, 95)] if pe.size else None
    sl = [x for x in ev if x["cat"] == "slipped"]
    if sl:
        carry_stats["at_slip"] = {k: float(np.median([x[k] for x in sl if x[k] is not None])) for k in
                                  ("palm_acc", "palm_speed", "tool_turn", "creep_before")}
        carry_stats["at_slip"]["creep_before_mm_s"] = carry_stats["at_slip"].pop("creep_before") * 1e3

    # ---- episode outcomes and grip signals
    goals = cc["goals"]
    tch = R["alive"] & (R["hfn"] > 0)

    def pct(hh, q):
        cs = np.cumsum(hh)
        if cs[-1] == 0:
            return None
        i = int(np.searchsorted(cs, q * cs[-1]))
        return float(np.sqrt(EDGES[max(i - 1, 0)] * EDGES[min(i, len(EDGES) - 1)]))
    H = np.asarray(cc["hist"]).sum(0)
    res = dict(run=str(run), update=int(u), sets=list(a.set), cap_deg=a.cap_deg, relax=a.relax, episodes=n, seconds=a.seconds,
               goals=float(np.mean(goals)), share_1_goal=float(np.mean(goals > 0)),
               ended_fall=float(R["end"].any(0).mean()), f50=pct(H, 0.5), f5=pct(H, 0.05), f95=pct(H, 0.95),
               touch_s=float(tch.sum(0).mean() * dt), finger_sat_touch=float(R["sat"][tch].mean()),
               closure_touch_p50=float(np.median(R["clos"][tch])), lag_touch_p50_deg=float(np.degrees(np.median(R["lag"][tch]))),
               drops=by, force_check=chk, n_events=len(ev), carry=carry_stats,
               drops_per_goal=len(ev) / max(float(np.sum(goals)), 1.0), drops_per_carry_min=len(ev) / max(held_s * n / 60, 1e-9))
    (out / "dropwhy.json").write_text(json.dumps(res, indent=1))
    (out / "events.json").write_text(json.dumps(ev))
    print("DROPWHY", json.dumps({k: v for k, v in res.items() if k not in ("drops",)} | {"all": by.get("all")}), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("out")
    p.add_argument("--update", type=int, default=None)
    p.add_argument("--repeat", type=int, default=2)
    p.add_argument("--seconds", type=float, default=20.0)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--cap-deg", type=float, default=0.0)
    p.add_argument("--relax", type=float, default=1.0, help="< 1: a touching finger's servo targets moved to angle + "
                   "relax x (target - angle), free motion unchanged. With finger_ema this compounds every control step "
                   "(0.75 leaves about a quarter of the push): tools/gripneed.py scales the push itself")
    p.add_argument("--set", nargs="*", default=[])
    main(p.parse_args())
