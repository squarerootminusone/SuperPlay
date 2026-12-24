"""Forensic autopsy of G1 tools-only eval episodes: why local goals (0-3) fail vs KUKA one-hand.

Runs a trained G1 tools checkpoint across 256 eval episodes on GPU in ~15 seconds and prints:
  1. Counterfactual evals (standard vs no rot_tol vs hold=1 vs tol=4cm)
  2. Per-goal failure autopsy (timeout vs drop, pos vs rot error, wrist limit & 5 N*m torque saturation,
     gravity sag |tgt - q|, goal z/y/zone/angle-delta breakdown).

Usage:
  python tools/g1_tool_autopsy.py RUN_DIR [--protocol configs/eval_p2pchain_2cm.toml] [--envs 256]
"""
import argparse
import dataclasses
import json
import math
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def pct(x, p):
    return round(float(np.percentile(x, p)), 2) if len(x) else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", help="run directory (e.g. runs/v4_spec_75m/spec_tool_h64)")
    ap.add_argument("--protocol", default="configs/eval_p2pchain_2cm.toml")
    ap.add_argument("--envs", type=int, default=256)
    ap.add_argument("--max-steps", type=int, default=2000, help="rollout steps for autopsy trace (2000 = 40 s)")
    a = ap.parse_args()

    from nablapo.config import resolve
    from nablapo.core import checkpoint
    from nablapo.core.trainer import actor_spec_for, jax_setup
    from nablapo.eval.runner import light_checkpoints, load_protocol
    from nablapo.nets import actor as actor_net
    from nablapo.tasks import registry

    jax_setup()
    run = Path(a.run)
    cfg = resolve(run / "config.resolved.toml").config
    tcfg = cfg.task
    task = registry.get(tcfg.family)(tcfg)
    env = task.make_env(eval_mode=True)
    spec = actor_spec_for(env, cfg, task.actor_family)
    proto = load_protocol(a.protocol)

    cks = dict(light_checkpoints(run))
    u = max(cks)
    arrs, meta = checkpoint.read(cks[u])
    actor = checkpoint.restore(arrs, "actor", actor_net.init(jax.random.PRNGKey(0), spec))
    print(f"=== AUTOPSY: {run.name} u={u} (actor={meta.get('actor')}) ===", flush=True)

    # 1. Counterfactual evaluator sweeps (zero training!)
    print("\n--- 1. Counterfactual Eval Sweeps (same policy, 256 eps) ---", flush=True)
    sweeps = [
        ("standard (2cm, 15deg, hold=10)", {}),
        ("no rot limit (2cm, rot=inf, hold=10)", {"p2p_rot_tol": 0.0}),
        ("hold=1 step (2cm, 15deg, hold=1)", {"hold_steps": 1}),
        ("no rot + hold=1 (2cm, rot=inf, hold=1)", {"p2p_rot_tol": 0.0, "hold_steps": 1}),
        ("4cm tol (4cm, 15deg, hold=10)", {"_proto_tol": 0.04}),
        ("4cm + no rot (4cm, rot=inf, hold=10)", {"p2p_rot_tol": 0.0, "_proto_tol": 0.04}),
    ]
    for label, ov in sweeps:
        ov2 = {k: v for k, v in ov.items() if not k.startswith("_")}
        tc = dataclasses.replace(tcfg, **ov2)
        tk = registry.get(tc.family)(tc)
        ev_env = tk.make_env(eval_mode=True)
        pr = dict(proto)
        if "_proto_tol" in ov:
            pr["scenario"] = f"p2p_chain:{ov['_proto_tol']}"
        ev = tk.evaluator(pr, {"actor_spec": spec, "env": ev_env})
        rec = ev.evaluate(actor)
        print(
            f"  {label:42s} | T={rec.get('goals_tool',0):5.2f} | med={rec.get('goals_median',0):4.1f} "
            f"| max={rec.get('goals_max',0):4.0f} | s1={100*rec.get('share_1_goal',0):5.1f}% "
            f"| s5={100*rec.get('share_5_goals',0):5.1f}% | ep_s={rec.get('episode_s',0):5.1f} "
            f"| g0_s={rec.get('first_goal_s',0):4.2f} | HO={rec.get('handovers_per_tool_episode',0):.3f}",
            flush=True,
        )

    # 2. Detailed per-step rollout trace on GPU for all 256 eval worlds
    print("\n--- 2. Tracing 256 Eval Episodes for Local Goal Failure Autopsy ---", flush=True)
    B = a.envs
    m = env.task.original
    sp = env.task.spec
    c = sp.consts(env.task)
    L = c["L"]
    act_apply, _, _ = actor_net.make(spec)
    tables = env.tables()
    e = env.bind(tables)

    # Identify left & right arm joint indices (qpos, qvel, actuator, forcelim, kp, kv, qlo, qhi)
    arm_names = ["shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw"]
    arm_q, arm_v, arm_act, arm_kp, arm_kv, arm_flim, arm_qlo, arm_qhi = [], [], [], [], [], [], [], []
    act_names = list(L["names"])
    for side in ("left", "right"):
        for jn in arm_names:
            full_j = f"{side}_{jn}_joint"
            jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, full_j)
            qa = int(m.jnt_qposadr[jid])
            va = int(m.jnt_dofadr[jid])
            # find actuator for this joint
            ai = [i for i in range(m.nu) if int(m.actuator_trnid[i, 0]) == jid][0]
            arm_q.append(qa)
            arm_v.append(va)
            arm_act.append(ai)
            arm_kp.append(float(m.actuator_gainprm[ai, 0]))
            arm_kv.append(float(-m.actuator_biasprm[ai, 2]))
            fl = float(m.actuator_forcerange[ai, 1]) if m.actuator_forcelimited[ai] else 1e6
            arm_flim.append(fl)
            arm_qlo.append(float(m.jnt_range[jid, 0]))
            arm_qhi.append(float(m.jnt_range[jid, 1]))
    arm_q = np.array(arm_q, np.int32)
    arm_v = np.array(arm_v, np.int32)
    arm_act = np.array(arm_act, np.int32)
    arm_kp = np.array(arm_kp, np.float32)
    arm_kv = np.array(arm_kv, np.float32)
    arm_flim = np.array(arm_flim, np.float32)
    arm_qlo = np.array(arm_qlo, np.float32)
    arm_qhi = np.array(arm_qhi, np.float32)
    print("  Arm servo specs (left 7):", flush=True)
    for k, jn in enumerate(arm_names):
        print(f"    {jn:16s}: kp={arm_kp[k]:5.1f} kv={arm_kv[k]:4.1f} flim={arm_flim[k]:4.1f}Nm range=[{math.degrees(arm_qlo[k]):6.1f}, {math.degrees(arm_qhi[k]):6.1f}]deg")

    # Initialize eval worlds identically to ChainEvaluator
    key = jax.random.PRNGKey(int(proto.get("seed", 1)))
    s = e.batch_reset(key, B)
    # Pin gseed = -(1..B) and tol = 0.02 just like ChainEvaluator
    gseed = -jnp.arange(1, B + 1, dtype=jnp.float32)
    aux = {**s.ts.aux, "gseed": gseed, "tol": jnp.full((B,), 0.02, jnp.float32)}
    s = sp.bank_start(env.task, s, aux)

    aq_j, av_j, aa_j = jnp.asarray(arm_q), jnp.asarray(arm_v), jnp.asarray(arm_act)
    T_steps = a.max_steps

    @jax.jit
    def rollout(st):
        def body(carry, t):
            s_, alive = carry
            k_obs = jax.random.split(jax.random.fold_in(key, t), B)
            hist, goal = e.policy_obs(s_, k_obs)
            act = act_apply(actor, hist, goal)
            s2 = e.batch_step(s_, act)
            F = env.task.frames(s2.ts)
            _, dmax, dpos, rot = sp.errors(env.task, s2.ts, F)
            op, _ = sp.obj_pose(env.task, F)
            term = e.terminated(s2)
            trunc = e.truncated(s2)
            # Check why terminated: out_of_bounds vs since>=500 vs 50 goals
            oob = sp._out(op)
            tout = s2.ts.aux["since"] >= round(10.0 / tcfg.control_dt)
            alive2 = alive & (~term) & (~trunc)
            rec = (
                alive,
                s2.ts.aux["goals"].astype(jnp.int16),
                s2.ts.aux["since"].astype(jnp.int16),
                dmax.astype(jnp.float16),
                dpos.astype(jnp.float16),
                rot.astype(jnp.float16),
                op.astype(jnp.float16),
                s_.ts.aux["goal_pos"].astype(jnp.float16),
                s2.ts.qpos[:, aq_j].astype(jnp.float16),
                s2.ts.qvel[:, av_j].astype(jnp.float16),
                s2.ts.aux["tgt"][:, aa_j].astype(jnp.float16),
                s2.ts.aux["tipc"].astype(jnp.float16),
                oob,
                tout,
            )
            return (s2, alive2), rec

        _, seq = jax.lax.scan(body, (st, jnp.ones((B,), bool)), jnp.arange(T_steps))
        return seq

    t0 = time.time()
    seq = jax.device_get(rollout(s))
    print(f"  Traced {B} x {T_steps} steps in {time.time() - t0:.1f} s", flush=True)

    alive, goals, since, dmax, dpos, rot, op, gpos, aq, av, atgt, tipc, oob, tout = [np.asarray(x) for x in seq]
    oid0 = np.asarray(jax.device_get(s.ts.aux["oid"])).astype(int)
    rest_z0 = np.asarray(jax.device_get(s.ts.aux["rest_z"]))
    P = sp.pool
    from handplay import p2p_objects as po
    subtypes = [po.TYPES[int(P["type"][i])] for i in oid0]
    start_y = op[0, :, 1]

    # Segment each episode into goal attempts (g = 0, 1, 2, 3 = local; g >= 4 = post-cross)
    local_ok, local_fail = [], []
    post_ok, post_fail = [], []
    ep_end_reason = {"timeout": 0, "oob": 0, "still_alive": 0, "other": 0}

    for b in range(B):
        lv = np.flatnonzero(alive[:, b])
        if len(lv) == 0:
            continue
        last_t = lv[-1]
        if last_t == T_steps - 1 and alive[-1, b]:
            ep_end_reason["still_alive"] += 1
        elif oob[last_t, b]:
            ep_end_reason["oob"] += 1
        elif tout[last_t, b]:
            ep_end_reason["timeout"] += 1
        else:
            ep_end_reason["other"] += 1

        # Goal index in force at step t is goals[t-1] (0 at t=0)
        g_in = np.zeros(len(lv), int)
        g_in[1:] = goals[lv[:-1], b]
        for g_idx in np.unique(g_in):
            ts = lv[g_in == g_idx]
            if len(ts) < 2:
                continue
            reached = bool(goals[ts[-1], b] > g_idx)
            dm = dmax[ts, b].astype(float)
            dp = dpos[ts, b].astype(float)
            rt = np.degrees(rot[ts, b].astype(float))
            oz = op[ts, b, 2].astype(float)
            gp = gpos[ts[0], b].astype(float)
            tc = tipc[ts, b].astype(float)  # (len, 10): 0..4 left, 5..9 right
            left_on = tc[:, :5].sum(1) > 0
            right_on = tc[:, 5:].sum(1) > 0
            # closest approach step by dmax
            ci = int(np.argmin(dm))
            t_c = ts[ci]
            # which hand is holding (or closer side by goal_y)
            l_frac, r_frac = float(left_on.mean()), float(right_on.mean())
            side = 0 if (l_frac > r_frac or (l_frac == r_frac and gp[1] >= 0)) else 1
            sl = slice(0, 7) if side == 0 else slice(7, 14)
            q_c = aq[t_c, b, sl].astype(float)
            v_c = av[t_c, b, sl].astype(float)
            tg_c = atgt[t_c, b, sl].astype(float)
            qlo_s, qhi_s = arm_qlo[sl], arm_qhi[sl]
            kp_s, kv_s, fl_s = arm_kp[sl], arm_kv[sl], arm_flim[sl]
            # joint limit margin (deg) and torque saturation
            lim_margin_deg = np.degrees(np.minimum(q_c - qlo_s, qhi_s - q_c))
            tau_cmd = np.abs(kp_s * (tg_c - q_c) - kv_s * v_c)
            tau_sat = tau_cmd >= 0.90 * fl_s
            lag_deg = np.degrees(np.abs(tg_c - q_c))
            # Check if within tol on at least 1 step
            both_once = bool(np.any((dm <= 0.03) & (rt <= 15.0)))
            pos_once = bool(np.any(dp <= 0.02))
            dmax_once = bool(np.any(dm <= 0.03))
            rot_once = bool(np.any(rt <= 15.0))
            ever_lifted = bool(np.any(oz > rest_z0[b] + 0.03))
            end_on_table = bool(oz[-1] <= rest_z0[b] + 0.02)
            end_oob = bool(oob[ts[-1], b])
            rec = dict(
                b=b, g=int(g_idx), reached=reached, steps=len(ts), end_oob=end_oob,
                min_dmax_cm=100 * float(dm.min()), min_pos_cm=100 * float(dp.min()), min_rot_deg=float(rt.min()),
                at_min_dmax_rot_deg=float(rt[ci]), at_min_dmax_pos_cm=100 * float(dp[ci]),
                both_once=both_once, pos_once=pos_once, dmax_once=dmax_once, rot_once=rot_once,
                ever_lifted=ever_lifted, end_on_table=end_on_table,
                l_frac=l_frac, r_frac=r_frac, both_hand_frac=float((left_on & right_on).mean()),
                goal_x=float(gp[0]), goal_y=float(gp[1]), goal_z=float(gp[2]), start_y=float(start_y[b]),
                subtype=subtypes[b],
                lim_hit=(lim_margin_deg < 3.0), tau_sat=tau_sat, lag_deg=lag_deg,
                wrist_lim_hit=bool(np.any(lim_margin_deg[4:] < 3.0)),
                wrist_tau_sat=bool(np.any(tau_sat[4:])),
            )
            if g_idx < 4:
                (local_ok if reached else local_fail).append(rec)
            else:
                (post_ok if reached else post_fail).append(rec)

    print(f"\nEpisode termination reasons (B={B}): {ep_end_reason}")
    print(f"Local goals (g=0..3): reached={len(local_ok)} failed={len(local_fail)} "
          f"(pass={100*len(local_ok)/max(len(local_ok)+len(local_fail),1):.1f}%)")
    print(f"Post-cross goals (g>=4): reached={len(post_ok)} failed={len(post_fail)} "
          f"(pass={100*len(post_ok)/max(len(post_ok)+len(post_fail),1):.1f}%)")

    # Failure category breakdown on local_fail
    F = local_fail
    nF = max(len(F), 1)
    print(f"\n--- 3. Breakdown of {len(F)} FAILED LOCAL GOALS (g=0..3) ---")
    cats = {
        "dropped_off_table (oob)": sum(r["end_oob"] for r in F),
        "timed_out (10s)": sum(not r["end_oob"] for r in F),
        "never_lifted": sum(not r["ever_lifted"] for r in F),
        "lifted_then_dropped_on_table": sum(r["ever_lifted"] and r["end_on_table"] and not r["end_oob"] for r in F),
        "dmax<=3cm achieved (any step)": sum(r["dmax_once"] for r in F),
        "pos<=2cm achieved (any step)": sum(r["pos_once"] for r in F),
        "rot<=15deg achieved (any step)": sum(r["rot_once"] for r in F),
        "dmax<=3cm OK but rot>15deg (ROT BLOCKER)": sum(r["dmax_once"] and not r["both_once"] for r in F),
        "pos<=2cm OK but rot>15deg (ROT BLOCKER)": sum(r["pos_once"] and not r["rot_once"] for r in F),
        "BOTH dmax<=3cm & rot<=15deg hit, failed 10-step hold": sum(r["both_once"] for r in F),
        "lifted & held, stuck far (min_dmax > 5cm)": sum(r["ever_lifted"] and not r["end_on_table"] and not r["end_oob"] and r["min_dmax_cm"] > 5.0 for r in F),
    }
    for k, v in cats.items():
        print(f"  {k:55s}: {v:3d} ({100*v/nF:5.1f}%)")

    for name, grp in [("FAILED local", local_fail), ("PASSED local", local_ok)]:
        if not grp:
            continue
        print(f"\n  [{name}, n={len(grp)}]")
        for k in ("min_dmax_cm", "min_pos_cm", "min_rot_deg", "at_min_dmax_rot_deg", "goal_z", "steps"):
            vs = [r[k] for r in grp]
            print(f"    {k:22s}: p25={pct(vs,25):6} p50={pct(vs,50):6} p75={pct(vs,75):6} p90={pct(vs,90):6}")
        lim_rates = np.mean([r["lim_hit"] for r in grp], axis=0)
        sat_rates = np.mean([r["tau_sat"] for r in grp], axis=0)
        lag_med = np.median([r["lag_deg"] for r in grp], axis=0)
        print("    Joint limit hit (<3deg) % :", {jn: round(100*float(lim_rates[i]), 1) for i, jn in enumerate(arm_names)})
        print("    Torque sat (>90% lim) %   :", {jn: round(100*float(sat_rates[i]), 1) for i, jn in enumerate(arm_names)})
        print("    Servo lag |tgt-q| p50 deg :", {jn: round(float(lag_med[i]), 1) for i, jn in enumerate(arm_names)})
        print(f"    |goal_y| p50={pct([abs(r['goal_y']) for r in grp], 50):.3f} | "
              f"p90={pct([abs(r['goal_y']) for r in grp], 90):.3f} | "
              f"goal_z p50={pct([r['goal_z'] for r in grp], 50):.3f} | "
              f"both_hands_on={100*np.mean([r['both_hand_frac']>0.05 for r in grp]):.1f}%")

    # By subtype pass rate on local goals
    print("\n--- 4. Local Goal (g=0..3) Pass Rate by Tool Subtype & |goal_y| ---")
    all_loc = local_ok + local_fail
    for st in sorted(set(r["subtype"] for r in all_loc)):
        sub = [r for r in all_loc if r["subtype"] == st]
        pr = 100 * np.mean([r["reached"] for r in sub])
        print(f"  subtype {st:14s}: n={len(sub):3d} pass={pr:5.1f}%")
    for lo, hi in [(0.0, 0.15), (0.15, 0.30), (0.30, 0.40), (0.40, 0.55)]:
        sub = [r for r in all_loc if lo <= abs(r["goal_y"]) < hi]
        if sub:
            print(f"  |goal_y| in [{lo:.2f},{hi:.2f}): n={len(sub):3d} pass={100*np.mean([r['reached'] for r in sub]):5.1f}%")
    for lo, hi in [(0.05, 0.10), (0.10, 0.15), (0.15, 0.25), (0.25, 0.45)]:
        sub = [r for r in all_loc if lo <= r["goal_z"] < hi]
        if sub:
            print(f"  goal_z   in [{lo:.2f},{hi:.2f}): n={len(sub):3d} pass={100*np.mean([r['reached'] for r in sub]):5.1f}%")
    return 0


if __name__ == "__main__":
    sys.exit(main())
