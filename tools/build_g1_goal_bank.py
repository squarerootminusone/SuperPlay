"""Start poses and goal chains of two-hand play on the G1, per pool object (the env reads them: task.robot=g1,
task.g1_bank), from a reach map of tools/build_g1_reach_map.py (MuJoCo C, a login node, no engine):

  python tools/build_g1_goal_bank.py --reach ../out/reach_main.npz --out handplay/data/g1_bank_v1.npz [--chains 32] [--eval 4]

For each object of the pool (two_hand_objects.pool(), its default mix) `chains` chains. Each starts on the table by
tools/sample_g1_goals.py's rule (balls and boxes: a pose both palms can hold; tools: one hand reaches the handle palm down and
the handle points to it) at least --gap from every robot shape with the arms at home (handplay.g1.HOME; the object's
own model, scene.p2p_model), then has --goals goals by handplay.g1_goals.chain (tools: --p_cross of them in the other
hand's zone) whose object clears the table top by 5 mm and the robot's fixed shapes (pelvis, torso, head:
tools/check_g1_bank_clearance.py) by --body_gap. The last --eval chains of each object are the evaluator's
(gseed < 0), the others training's.

Writes start_pos (N, J, 3), start_quat (N, J, 4), pos (N, J, G, 3), quat (N, J, G, 4) (w x y z), zone (N, J, G) and
start_zone (N, J) (0 neither hand, 1 left only, 2 right only, 3 both), cross and held (N, J, G), start_ok and start_gap
(N, J), kind (N,), mass (N,) (the env checks its pool against it), n_eval, and the settings."""
import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import check_g1_bank_clearance as gb  # noqa: E402
import check_g1_scene as g1check  # noqa: E402
from handplay import g1, g1_goals as gg, geom, scene, two_hand_objects as tho  # noqa: E402

W = {}


def init(reach_path, gap, body_gap, box_half=None, box_mass=None, g0_z=None, z_min=None, box_zone_w=None,
         ball_zone_w=None, vol_y=None, excl_y=0.0):
    """Per worker: the reach map, the pool, the scene at the pool's bounds and the arms' home pose."""
    reach = gg.Reach(reach_path)
    P = tho.pool(box_half=box_half, box_mass=box_mass)
    hy = float(vol_y) + 0.015 if (vol_y is not None and vol_y > 0) else reach.meta.get("half_y", g1.TABLE["half_y"])
    hx = reach.meta.get("half_x", g1.TABLE["half_x"])
    place = dict(table=dict(g1.TABLE, half_x=hx, half_y=hy))
    for k in ("robot_x", "robot_z", "lean", "mount_roll"):
        if k in reach.meta:
            place[k] = reach.meta[k]
    _, m = g1check.make(P, **place)
    d = mujoco.MjData(m)
    d.qpos[:] = geom.finger_pose0(m, [m.joint(j).name for j in range(m.njnt)], "sharpa")
    g1.home(m, d, g1.HOME)
    W.update(reach=reach, P=P, S=gg.sizes(P), m=m, q_home=d.qpos.copy(), gap=gap, body_gap=body_gap,
             g0_z=g0_z, z_min=z_min, box_zone_w=box_zone_w, ball_zone_w=ball_zone_w, vol_y=vol_y, excl_y=excl_y)


def robot_gap(mk, d, obj, ob, p, R):
    """The smallest distance (m) between the object at (p, R) and any robot shape, up to the object geoms' margin."""
    d.qpos[obj:obj + 3] = p
    d.qpos[obj + 3:obj + 7] = geom.mat_to_quat(R)
    mujoco.mj_forward(mk, d)
    gap = W["gap"]
    for c in d.contact[:d.ncon]:
        b1, b2 = mk.geom_bodyid[c.geom1], mk.geom_bodyid[c.geom2]
        if (b1 == ob) != (b2 == ob) and 0 not in (b1, b2):      # the object against a robot body (not the world)
            gap = min(gap, float(c.dist))
    return gap


def work(args):
    k, J, G, p_cross, cross_from, via_overlap, force_cross_at, seed, tries = args
    P, S, reach = W["P"], W["S"], W["reach"]
    kind = int(P["kind"][k])
    rng = np.random.RandomState(100003 * seed + k)
    mk = scene.p2p_model(W["m"], P, k)
    ob = mujoco.mj_name2id(mk, mujoco.mjtObj.mjOBJ_BODY, "obj")
    for g in range(mk.ngeom):
        if mk.geom_bodyid[g] == ob:
            mk.geom_margin[g] = W["gap"]
    d = mujoco.MjData(mk)
    d.qpos[:] = W["q_home"]
    mk_b = scene.p2p_model(W["m"], P, k)
    obj = mk.jnt_qposadr[mujoco.mj_name2id(mk, mujoco.mjtObj.mjOBJ_JOINT, "obj")]
    shp = gg.shape(P, k)
    bg = W["body_gap"]
    bd = gb.setup(mk_b, W["q_home"])                   # (its own model: the margins set above stay out)
    free = (lambda cp, cR: gb.dist(mk_b, *bd, cp, cR, bg + 0.01)[0] >= bg) if bg >= 0 else None
    pc = p_cross if tho.KINDS[kind] == "tool" else 0.0
    out = {key: [] for key in ("sp", "sq", "pos", "quat", "zone", "szone", "cross", "held", "ok", "gap")}
    thy = float(W["vol_y"]) + 0.015 if (W["vol_y"] is not None and W["vol_y"] > 0) else None
    for _ in range(J):
        best = None
        for _ in range(tries):
            p0, R0, ok = gg.start(reach, P, k, kind, rng, table_half_y=thy)
            gap = robot_gap(mk, d, obj, ob, p0, R0)
            if best is None or (ok and gap >= W["gap"]) or (ok, gap) > (best[2], best[3]):
                best = (p0, R0, ok, gap)
            if ok and gap >= W["gap"]:
                break
        p0, R0, ok, gap = best
        sz0 = gg.start_zone(reach, P, k, kind, p0, R0)
        kname = tho.KINDS[kind]
        zw = (W["box_zone_w"] if (W["box_zone_w"] is not None and kname == "bigbox")
              else W["ball_zone_w"] if (W["ball_zone_w"] is not None and kname == "ball") else None)
        gp, gR, z, cr, held = gg.chain(reach, kind, S[k], p0, R0, G, rng, p_cross=pc, table=shp, free=free,
                                       cross_from=cross_from, via_overlap=via_overlap,
                                       zone_w=zw, g0_z=W["g0_z"], z_min=W["z_min"],
                                       vol_y=W["vol_y"], excl_y=W["excl_y"], force_cross_at=force_cross_at,
                                       start_side=sz0)
        out["sp"].append(p0); out["sq"].append(geom.mat_to_quat(R0))
        out["pos"].append(gp); out["quat"].append(geom.mat_to_quat(gR))
        out["zone"].append(z); out["szone"].append(sz0)
        out["cross"].append(cr); out["held"].append(held); out["ok"].append(ok); out["gap"].append(gap)
    return k, {key: np.asarray(v) for key, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reach", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--chains", type=int, default=32)
    ap.add_argument("--eval", type=int, default=4)
    ap.add_argument("--goals", type=int, default=50)
    ap.add_argument("--p_cross", type=float, default=0.5)
    ap.add_argument("--cross_from", type=int, default=0, help="first goal index eligible for cross-zone draws (1: local Goal 0)")
    ap.add_argument("--force_cross_at", type=int, default=-1, help=">=0: force cross-zone trigger with p=1.0 at this goal index (e.g. 1)")
    ap.add_argument("--via_overlap", action="store_true", help="route cross-zone handovers through a central zone-3 midpoint")
    ap.add_argument("--g0_z", default="", help="Goal 0 height range 'lo,hi' (m), e.g. '0.16,0.34' to lift chains off table")
    ap.add_argument("--z_min", type=float, default=0.0, help=">0: minimum goal height floor (m), e.g. 0.12")
    ap.add_argument("--box_half", default="", help="bigbox half-extent range 'lo,hi' (m), e.g. '0.075,0.095' for 15-19 cm")
    ap.add_argument("--box_mass", default="", help="bigbox mass range 'lo,hi' (kg), e.g. '0.4,0.9'")
    ap.add_argument("--box_zone_w", default="", help="4 floats zone weights for bigbox, e.g. '0,0,0,1' for central overlap")
    ap.add_argument("--ball_zone_w", default="", help="4 floats zone weights for ball, e.g. '0,0,0,1' for central overlap")
    ap.add_argument("--vol_y", type=float, default=0.0, help=">0: goal volume half-width in y (m), e.g. 0.605 for 1.24m table")
    ap.add_argument("--excl_y", type=float, default=0.0, help=">0: min |y| (m) for cross-zone exclusive handover goals (e.g. 0.44, unreachable by opposite arm)")
    ap.add_argument("--gap", type=float, default=0.03, help="the start's least distance to any robot shape at home (m)")
    ap.add_argument("--body_gap", type=float, default=0.02, help="goals' least distance to the robot's fixed shapes "
                    "(m; negative: no test, as bank v1)")
    ap.add_argument("--tries", type=int, default=40, help="starts tried per chain for the gap")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="only the first n objects (a quick test)")
    a = ap.parse_args()
    assert 0 < a.eval < a.chains
    parse_pair = lambda s: [float(x) for x in s.split(",")] if s else None
    box_half = parse_pair(a.box_half)
    box_mass = parse_pair(a.box_mass)
    g0_z = parse_pair(a.g0_z)
    z_min = a.z_min if a.z_min > 0 else None
    box_zone_w = parse_pair(a.box_zone_w)
    ball_zone_w = parse_pair(a.ball_zone_w)
    vol_y = a.vol_y if a.vol_y > 0 else None
    P = tho.pool(box_half=box_half, box_mass=box_mass)
    N = len(P["mass"]) if not a.limit else a.limit
    t0 = time.time()
    jobs = [(k, a.chains, a.goals, a.p_cross, a.cross_from, a.via_overlap, a.force_cross_at, a.seed, a.tries) for k in range(N)]
    res = {}
    init(a.reach, a.gap, a.body_gap, box_half=box_half, box_mass=box_mass, g0_z=g0_z, z_min=z_min,
         box_zone_w=box_zone_w, ball_zone_w=ball_zone_w, vol_y=vol_y, excl_y=a.excl_y)
    print(f"scene and home pose ready {time.time() - t0:.0f} s", flush=True)
    with mp.get_context("fork").Pool(a.workers) as pool:
        for k, r in pool.imap_unordered(work, jobs):
            res[k] = r
            if len(res) % 50 == 0:
                print(f"{len(res)}/{N} objects {time.time() - t0:.0f} s", flush=True)
    st = lambda key: np.stack([res[k][key] for k in range(N)])
    settings = dict(vars(a), pool_seed=tho.SEED, counts=tho.DEFAULT_COUNTS, home=g1.HOME, **W["reach"].meta)
    if box_half is not None:
        settings["box_half"] = box_half
    if box_mass is not None:
        settings["box_mass"] = box_mass
    out = dict(start_pos=st("sp").astype(np.float32), start_quat=st("sq").astype(np.float32),
               pos=st("pos").astype(np.float32), quat=st("quat").astype(np.float32), zone=st("zone").astype(np.int8),
               start_zone=st("szone").astype(np.int8), cross=st("cross"), held=st("held"), start_ok=st("ok"),
               start_gap=st("gap").astype(np.float32), kind=P["kind"][:N].astype(np.int8),
               mass=P["mass"][:N].astype(np.float64), n_eval=np.int32(a.eval),
               settings=json.dumps(settings))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, **out)
    # per kind: starts by the rule and the gap, goals the hands can hold, zones, cross draws, handovers per chain
    zc = out["zone"].astype(int)
    hand = geom.count_handovers(out["start_zone"], zc)
    for i, name in enumerate(tho.KINDS):
        s = out["kind"] == i
        if not s.any():
            continue
        z = zc[s]
        print(name, json.dumps(dict(
            objects=int(s.sum()), start_ok=round(float(out["start_ok"][s].mean()), 4),
            start_gap_ok=round(float((out["start_gap"][s] >= a.gap).mean()), 4),
            start_gap_p10_cm=round(100 * float(np.percentile(out["start_gap"][s], 10)), 2),
            held=round(float(out["held"][s].mean()), 4), cross=round(float(out["cross"][s].mean()), 4),
            zone={n: round(float((z == j).mean()), 4) for j, n in enumerate(("none", "left_only", "right_only", "both"))},
            handovers_per_chain=round(float(hand[s].sum(-1).mean()), 2),
            goal_z_cm=[round(100 * float(np.percentile(out["pos"][s][..., 2], q)), 1) for q in (5, 50, 95)])), flush=True)
    print(f"G1BANK_DONE {N} objects x {a.chains} chains x {a.goals} goals in {time.time() - t0:.0f} s -> {a.out}",
          flush=True)


if __name__ == "__main__":
    main()
