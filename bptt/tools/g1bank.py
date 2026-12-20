"""Start poses and goal chains of two-hand play on the G1, per pool object (the env reads them: task.robot=g1,
task.g1_bank), from a reach map of tools/g1reach.py (MuJoCo C, a login node, no engine):

  python tools/g1bank.py --reach ../out/reach_main.npz --out handplay/data/g1_bank_v1.npz [--chains 32] [--eval 4]

For each object of the pool (two_hand_objects.pool(), its default mix) `chains` chains. Each starts on the table by
tools/g1goals.py's rule (balls and boxes: a pose both palms can hold; tools: one hand reaches the handle palm down and
the handle points to it) at least --gap from every robot shape with the arms at home (handplay.g1.HOME; the object's
own model, scene.p2p_model), then has --goals goals by handplay.g1goals.chain (tools: --p_cross of them in the other
hand's zone) whose object clears the table top by 5 mm and the robot's fixed shapes (pelvis, torso, head:
tools/g1bodycheck.py) by --body_gap. The last --eval chains of each object are the evaluator's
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
import g1bodycheck as gb  # noqa: E402
import g1check  # noqa: E402
import g1goals as gtool  # noqa: E402  (tools/g1goals.py: start(), quat())
from handplay import g1, g1goals as gg, scene, two_hand_objects as tho  # noqa: E402

W = {}


def init(reach_path, gap, body_gap):
    """Per worker: the reach map, the pool, the scene at the pool's bounds and the arms' home pose."""
    P = tho.pool()
    _, m = g1check.make(P)
    d = mujoco.MjData(m)
    g1.home(m, d, g1.HOME)
    W.update(reach=gg.Reach(reach_path), P=P, S=gg.sizes(P), m=m, q_home=d.qpos.copy(), gap=gap, body_gap=body_gap)


def robot_gap(mk, d, obj, ob, p, R):
    """The smallest distance (m) between the object at (p, R) and any robot shape, up to the object geoms' margin."""
    d.qpos[obj:obj + 3] = p
    d.qpos[obj + 3:obj + 7] = gtool.quat(R)
    mujoco.mj_forward(mk, d)
    gap = W["gap"]
    for c in d.contact[:d.ncon]:
        b1, b2 = mk.geom_bodyid[c.geom1], mk.geom_bodyid[c.geom2]
        if (b1 == ob) != (b2 == ob) and 0 not in (b1, b2):      # the object against a robot body (not the world)
            gap = min(gap, float(c.dist))
    return gap


def work(args):
    k, J, G, p_cross, seed, tries = args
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
    for _ in range(J):
        best = None
        for _ in range(tries):
            p0, R0, ok = gtool.start(reach, P, k, kind, rng)
            gap = robot_gap(mk, d, obj, ob, p0, R0)
            if best is None or (ok and gap >= W["gap"]) or (ok, gap) > (best[2], best[3]):
                best = (p0, R0, ok, gap)
            if ok and gap >= W["gap"]:
                break
        p0, R0, ok, gap = best
        gp, gR, z, cr, held = gg.chain(reach, kind, S[k], p0, R0, G, rng, p_cross=pc, table=shp, free=free)
        out["sp"].append(p0); out["sq"].append(gtool.quat(R0))
        out["pos"].append(gp); out["quat"].append(np.array([gtool.quat(R) for R in gR]))
        out["zone"].append(z); out["szone"].append(int(reach.zone(p0[None])[0]))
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
    ap.add_argument("--gap", type=float, default=0.03, help="the start's least distance to any robot shape at home (m)")
    ap.add_argument("--body_gap", type=float, default=0.02, help="goals' least distance to the robot's fixed shapes "
                    "(m; negative: no test, as bank v1)")
    ap.add_argument("--tries", type=int, default=40, help="starts tried per chain for the gap")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="only the first n objects (a quick test)")
    a = ap.parse_args()
    assert 0 < a.eval < a.chains
    P = tho.pool()
    N = len(P["mass"]) if not a.limit else a.limit
    t0 = time.time()
    jobs = [(k, a.chains, a.goals, a.p_cross, a.seed, a.tries) for k in range(N)]
    res = {}
    init(a.reach, a.gap, a.body_gap)                               # once, here: the forked workers inherit it
    print(f"scene and home pose ready {time.time() - t0:.0f} s", flush=True)
    with mp.get_context("fork").Pool(a.workers) as pool:
        for k, r in pool.imap_unordered(work, jobs):
            res[k] = r
            if len(res) % 50 == 0:
                print(f"{len(res)}/{N} objects {time.time() - t0:.0f} s", flush=True)
    st = lambda key: np.stack([res[k][key] for k in range(N)])
    out = dict(start_pos=st("sp").astype(np.float32), start_quat=st("sq").astype(np.float32),
               pos=st("pos").astype(np.float32), quat=st("quat").astype(np.float32), zone=st("zone").astype(np.int8),
               start_zone=st("szone").astype(np.int8), cross=st("cross"), held=st("held"), start_ok=st("ok"),
               start_gap=st("gap").astype(np.float32), kind=P["kind"][:N].astype(np.int8),
               mass=P["mass"][:N].astype(np.float64), n_eval=np.int32(a.eval),
               settings=json.dumps(dict(vars(a), pool_seed=tho.SEED, counts=tho.DEFAULT_COUNTS, home=g1.HOME)))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, **out)
    # per kind: starts by the rule and the gap, goals the hands can hold, zones, cross draws, handovers per chain
    zc = out["zone"].astype(int)
    prev = np.concatenate([out["start_zone"][..., None].astype(int), zc[..., :-1]], -1)
    hand = ((prev == 1) & (zc == 2)) | ((prev == 2) & (zc == 1))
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
