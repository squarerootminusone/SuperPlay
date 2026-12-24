"""How far each start and goal of a G1 goal bank (tools/build_g1_goal_bank.py) keeps its object from the robot's fixed shapes:
the geoms welded to the world that belong to the robot (pelvis, torso, head; the waist is locked), not the table, the
floor or the arms. MuJoCo C (mj_geomDistance over every robot geom and object geom pair whose bounding spheres come
within --near), a login node, no engine:

  python tools/check_g1_bank_clearance.py handplay/data/g1_bank_v1.npz OUT.npz [--near 0.05] [--workers 8]

Writes OUT.npz: goal_d (N, J, G) and start_d (N, J), the least signed distance (m, negative: inside; --near where no
pair came that close), and goal_geom / start_geom, the robot geom it was to (-1 none). Prints per object kind the share
of goals inside the robot and within 1 and 2 cm, of chains (training and the evaluator's) with a goal inside, the
geoms hit, and where those goals sit."""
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
import check_g1_scene as g1check  # noqa: E402
from handplay import g1, scene, two_hand_objects as tho  # noqa: E402

W = {}


def robot_fixed_geoms(m):
    """Geoms of the robot welded to the world (body weld id 0, not the world body), that collide or are drawn."""
    return [g for g in range(m.ngeom) if m.geom_bodyid[g] != 0 and m.body_weldid[m.geom_bodyid[g]] == 0
            and mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[g])) not in ("table", "floor")
            and m.geom_group[g] <= 3 and np.any(m.geom_size[g] > 0)]


def init(bank, near):
    z = np.load(bank)
    st = json.loads(str(z["settings"]))
    P = tho.pool(st["counts"], st["pool_seed"], box_half=st.get("box_half"), box_mass=st.get("box_mass"))
    vol_y = st.get("vol_y") or 0.0
    tbl = dict(g1.TABLE, half_y=float(vol_y) + 0.015) if vol_y > 0 else None
    _, m = g1check.make(P, table=tbl) if tbl is not None else g1check.make(P)
    d = mujoco.MjData(m)
    g1.home(m, d, g1.HOME)
    W.update(P=P, m=m, q=d.qpos.copy(), near=near, sp=z["start_pos"], sq=z["start_quat"], gp=z["pos"], gq=z["quat"])


def dist(mk, d, obj, og, rg, rpos, rr, orb, p, q, near):
    """Least signed distance of the object at (p (K, 3), q (K, 4) or rotation matrices (K, 3, 3)) to the robot geoms
    rg (up to near), and that geom (-1 none)."""
    out, which = np.full(len(p), near), np.full(len(p), -1)
    cand = np.linalg.norm(p[:, None] - rpos[None], axis=-1) - rr[None] - orb < near     # (K, R)
    fromto = np.zeros(6)
    for i in np.flatnonzero(cand.any(1)):
        d.qpos[obj:obj + 3] = p[i]
        if q.shape[-1] == 4:
            d.qpos[obj + 3:obj + 7] = q[i]
        else:
            mujoco.mju_mat2Quat(d.qpos[obj + 3:obj + 7], np.ascontiguousarray(q[i], np.float64).reshape(9))
        mujoco.mj_kinematics(mk, d)
        for j in np.flatnonzero(cand[i]):
            for g in og:
                v = mujoco.mj_geomDistance(mk, d, int(g), int(rg[j]), near, fromto)
                if v < out[i]:
                    out[i], which[i] = v, rg[j]
    return out, which


def setup(mk, q_home):
    """Object k's model mk at the arms' home: (data, object qpos address, object geoms, robot fixed geoms, their
    positions and bounding radii, the object's bounding radius about its centre)."""
    ob = mujoco.mj_name2id(mk, mujoco.mjtObj.mjOBJ_BODY, "obj")
    og = [g for g in range(mk.ngeom) if mk.geom_bodyid[g] == ob and (mk.geom_contype[g] or mk.geom_conaffinity[g])
          and np.any(mk.geom_size[g] > 0)]
    rg = np.asarray(robot_fixed_geoms(mk))
    d = mujoco.MjData(mk)
    d.qpos[:] = q_home
    mujoco.mj_kinematics(mk, d)
    rpos, rr = d.geom_xpos[rg].copy(), mk.geom_rbound[rg].copy()
    orb = max(np.linalg.norm(mk.geom_pos[g]) + mk.geom_rbound[g] for g in og)
    obj = mk.jnt_qposadr[mujoco.mj_name2id(mk, mujoco.mjtObj.mjOBJ_JOINT, "obj")]
    return d, obj, og, rg, rpos, rr, orb


def work(k):
    P, m = W["P"], W["m"]
    mk = scene.p2p_model(m, P, k)
    d, obj, og, rg, rpos, rr, orb = setup(mk, W["q"])
    J, G = W["gp"].shape[1:3]
    gd, gw = dist(mk, d, obj, og, rg, rpos, rr, orb, W["gp"][k].reshape(-1, 3).astype(np.float64),
                  W["gq"][k].reshape(-1, 4).astype(np.float64), W["near"])
    sd, sw = dist(mk, d, obj, og, rg, rpos, rr, orb, W["sp"][k].astype(np.float64), W["sq"][k].astype(np.float64),
                  W["near"])
    return k, gd.reshape(J, G), gw.reshape(J, G), sd, sw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bank")
    ap.add_argument("out")
    ap.add_argument("--near", type=float, default=0.05)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    t0 = time.time()
    init(a.bank, a.near)
    z = np.load(a.bank)
    N, J, G = z["pos"].shape[:3]
    n_eval = int(z["n_eval"])
    res = {}
    with mp.get_context("fork").Pool(a.workers) as pool:
        for r in pool.imap_unordered(work, range(N)):
            res[r[0]] = r[1:]
    gd = np.stack([res[k][0] for k in range(N)])
    gw = np.stack([res[k][1] for k in range(N)])
    sd = np.stack([res[k][2] for k in range(N)])
    sw = np.stack([res[k][3] for k in range(N)])
    np.savez_compressed(a.out, goal_d=gd.astype(np.float32), goal_geom=gw.astype(np.int16), start_d=sd.astype(np.float32),
                        start_geom=sw.astype(np.int16))
    m = W["m"]
    name = lambda g: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, int(g)) or (
        f"geom{g} on " + (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[g])) or "?"))
    print("robot fixed geoms:", [name(g) for g in robot_fixed_geoms(m)], flush=True)
    kind = z["kind"].astype(int)
    for i, kn in enumerate(tho.KINDS):
        s = kind == i
        if not s.any():
            continue
        d_, w_ = gd[s], gw[s]
        inside = d_ < 0
        hit, cnt = np.unique(w_[inside], return_counts=True)
        p = z["pos"][s][inside]
        print(kn, json.dumps(dict(
            goals=int(d_.size), inside=round(float(inside.mean()), 4), within_1cm=round(float((d_ < 0.01).mean()), 4),
            within_2cm=round(float((d_ < 0.02).mean()), 4),
            depth_cm_p50_p95_max=[round(-100 * float(np.percentile(d_[inside], q)), 1) for q in (50, 5, 0)] if inside.any() else None,
            chains_with_inside_train=round(float(inside[:, :J - n_eval].any(-1).mean()), 4),
            chains_with_inside_eval=round(float(inside[:, J - n_eval:].any(-1).mean()), 4),
            first_inside_goal_median=(float(np.median(np.argmax(inside, -1)[inside.any(-1)])) if inside.any() else None),
            geoms={name(g): int(c) for g, c in zip(hit, cnt)},
            inside_xyz_cm_p50=[round(100 * float(v), 1) for v in np.median(p, 0)] if len(p) else None,
            starts_inside=round(float((sd[s] < 0).mean()), 4))), flush=True)
    print(f"G1BODYCHECK_DONE {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
