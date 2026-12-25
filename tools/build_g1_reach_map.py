"""Reach maps of the G1's two hands over the table (MuJoCo C, a login node, no engine):

  python tools/build_g1_reach_map.py --out out/g1reach [--n 300000]

Per arm, n random joint configurations (uniform in the joint ranges; the other arm and the fingers at home). A sample
counts where the arm and hand clear the table and the torso (MuJoCo's collision with those shapes made to collide;
contacts deeper than 2 mm reject it). Its palm site goes into a 2 cm voxel of the region above the table, with the
direction the palm faces binned into the 26 directions of a cube's faces, edges and corners. A voxel's dexterity is the
number of directions the palm can face there; a hand reaches a voxel when its dexterity is at least --dex.

Writes <out>.npz (dex per side, the grid) and <out>.json: the grid, per z level the zones of the table area (left
only, right only, both, neither) and each zone's share, and the zones as voxel index lists for the page."""
import argparse
import json
import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import check_g1_scene as g1check  # noqa: E402
from handplay import g1, two_hand_objects as tho  # noqa: E402

DIRS = np.array([(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1) if (i, j, k) != (0, 0, 0)], float)
DIRS /= np.linalg.norm(DIRS, axis=1, keepdims=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=2000000)
    ap.add_argument("--dex", type=int, default=4)
    ap.add_argument("--vox", type=float, default=0.02)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--robot_x", type=float, default=g1.ROBOT_X)
    ap.add_argument("--robot_z", type=float, default=g1.ROBOT_Z)
    ap.add_argument("--half_x", type=float, default=g1.TABLE["half_x"])
    ap.add_argument("--half_y", type=float, default=g1.TABLE["half_y"])
    ap.add_argument("--lean", type=float, default=g1.LEAN)
    ap.add_argument("--mount_roll", type=float, default=g1.MOUNT_ROLL)
    ap.add_argument("--nocol", action="store_true", help="no collision filter (diagnosis)")
    ap.add_argument("--fingers", default="curled", choices=("curled", "open"),
                    help="finger pose during reach sampling: curled (geom.finger_pose0, matches G1Play) or open (all 0)")
    ap.add_argument("--nosym", action="store_true", help="disable exact L<->R mirror symmetrization of reach maps")
    a = ap.parse_args()
    table = dict(g1.TABLE, half_x=a.half_x, half_y=a.half_y)
    place = dict(table=table, robot_x=a.robot_x, robot_z=a.robot_z, lean=a.lean, mount_roll=a.mount_roll)
    P = tho.pool(dict(ball=1, bigbox=1, bar=1, tool=1))
    _, m = g1check.make(P, **place)
    d = mujoco.MjData(m)
    if a.fingers == "curled":
        from handplay import geom
        d.qpos[:] = geom.finger_pose0(m, [m.joint(j).name for j in range(m.njnt)], "sharpa")
    g1check.put_obj(m, d, [0.0, 3.0, -2.0])              # out of the way
    g1.home(m, d, {"left": [a.robot_x + 0.30, 0.15, 0.15], "right": [a.robot_x + 0.30, -0.15, 0.15]})
    q_home = d.qpos.copy()
    # collision copy: robot shapes of both arms touch the torso and the table, nothing else
    mc = mujoco.MjModel.from_xml_string(g1check.make(P, **place)[0])
    gb = mc.geom_bodyid
    tab = mujoco.mj_name2id(mc, mujoco.mjtObj.mjOBJ_GEOM, "table")
    names = [mc.body(b).name for b in range(mc.nbody)]
    side_of = np.array([g1._side(names[b]) or "" for b in gb])
    torso = np.array([(names[b] in ("world", "pelvis", "waist_yaw_link", "waist_roll_link", "torso_link")) and g != tab
                      and mc.geom_conaffinity[g] > 0 for g, b in enumerate(gb)])
    robot = np.array([s != "" and mc.geom_contype[g] > 0 for g, s in enumerate(side_of)])
    mc.geom_contype[:] = 0
    mc.geom_conaffinity[:] = 0
    mc.geom_contype[robot] = 1
    mc.geom_conaffinity[torso] = 1
    mc.geom_conaffinity[tab] = 1
    dc = mujoco.MjData(mc)
    dc.qpos[:] = q_home                                    # shape pairs already touching at home (the shoulders in
    mujoco.mj_kinematics(mc, dc)                           # the torso): ignored
    mujoco.mj_collision(mc, dc)
    skip = {tuple(sorted((int(dc.contact[c].geom1), int(dc.contact[c].geom2)))) for c in range(dc.ncon)
            if dc.contact[c].dist < -0.002}
    print("pairs touching at home (ignored):", [(mc.geom(g).name or g, mc.geom(h).name or h) for g, h in skip], flush=True)
    # per side: the palm site axis that is vertical with the palm down (y) and the sign that makes it the way the palm
    # faces (the left site's y points up, the mirrored right one's down)
    k_normal, sgn = {}, {}
    for side in g1.SIDES:
        R0 = g1.palm_down(side)
        k_normal[side] = int(np.argmax(np.abs(R0[2])))
        sgn[side] = -float(np.sign(R0[2, k_normal[side]]))
    lo = np.array([-0.30, -0.80, 0.0])
    hi = np.array([0.40, 0.80, 0.60])
    shape = np.ceil((hi - lo) / a.vox).astype(int)
    rs = np.random.RandomState(a.seed)
    occs, dex, bits, kept = {}, {}, {}, {}
    for side in g1.SIDES:
        jid = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in g1.arm_joints(side)]
        qa = np.array([m.jnt_qposadr[j] for j in jid])
        rng = m.jnt_range[jid]
        site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, g1.palm_site(side))
        occ = np.zeros(tuple(shape) + (len(DIRS),), bool)
        Q = rs.uniform(rng[:, 0], rng[:, 1], size=(a.n, 7))
        nk = 0
        for i in range(a.n):
            dc.qpos[:] = q_home
            dc.qpos[qa] = Q[i]
            mujoco.mj_kinematics(mc, dc)
            p = dc.site_xpos[site]
            v = np.floor((p - lo) / a.vox).astype(int)
            if (v < 0).any() or (v >= shape).any():
                continue
            bad = False
            if not a.nocol:
                mujoco.mj_collision(mc, dc)
            else:
                dc.ncon = 0
            for c in range(dc.ncon):
                ct = dc.contact[c]
                if ct.dist < -0.002 and tuple(sorted((int(ct.geom1), int(ct.geom2)))) not in skip:
                    bad = True
                    break
            if bad:
                continue
            nk += 1
            normal = sgn[side] * dc.site_xmat[site].reshape(3, 3)[:, k_normal[side]]     # the way the palm faces
            occ[v[0], v[1], v[2], int(np.argmax(DIRS @ normal))] = True
        occs[side] = occ
        kept[side] = nk
    if not a.nosym:
        # Exact bilateral y-reflection symmetrization (doubles effective density and removes L/R Monte Carlo holes)
        dir_mir = np.array([int(np.argmax(DIRS @ (d_ * np.array([1.0, -1.0, 1.0])))) for d_ in DIRS])
        sym_l = occs["left"] | occs["right"][:, ::-1, :, :][..., dir_mir]
        occs["left"] = sym_l
        occs["right"] = sym_l[:, ::-1, :, :][..., dir_mir]
    for side in g1.SIDES:
        occ = occs[side]
        dex[side] = occ.sum(-1).astype(np.int16)
        bits[side] = (occ.astype(np.int64) << np.arange(len(DIRS))).sum(-1).astype(np.int32)   # bit k: DIRS[k]
        print(side, "kept", kept[side], "of", a.n, "voxels reached", int((dex[side] >= a.dex).sum()), flush=True)
    np.savez_compressed(a.out + ".npz", left=dex["left"], right=dex["right"], bits_left=bits["left"],
                        bits_right=bits["right"], dirs=DIRS, lo=lo, hi=hi, vox=a.vox, robot_x=a.robot_x,
                        robot_z=a.robot_z, lean=a.lean, mount_roll=a.mount_roll, half_x=table["half_x"], half_y=table["half_y"])
    # zones over the table area per z level
    xs = lo[0] + a.vox * (np.arange(shape[0]) + 0.5)
    ys = lo[1] + a.vox * (np.arange(shape[1]) + 0.5)
    zs = lo[2] + a.vox * (np.arange(shape[2]) + 0.5)
    L, R = dex["left"] >= a.dex, dex["right"] >= a.dex
    zone = np.where(L & R, 3, np.where(L, 1, np.where(R, 2, 0))).astype(np.int8)    # 1 left only, 2 right only, 3 both
    on_table = (np.abs(xs)[:, None] <= table["half_x"]) & (np.abs(ys)[None, :] <= table["half_y"])
    levels = []
    for iz, z in enumerate(zs):
        zz = zone[:, :, iz]
        n = on_table.sum()
        levels.append(dict(z=round(float(z), 3), **{k: round(float(((zz == c) & on_table).sum()) / n, 3)
                                                     for c, k in ((1, "left_only"), (2, "right_only"), (3, "both"), (0, "none"))}))
    out = dict(lo=lo.tolist(), hi=hi.tolist(), vox=a.vox, shape=shape.tolist(), dex_min=a.dex, n=a.n, kept=kept,
               table=table, robot_x=a.robot_x, robot_z=a.robot_z, lean=a.lean, mount_roll=a.mount_roll, levels=levels, zone=zone.tolist(),
               dex_left=dex["left"].tolist(), dex_right=dex["right"].tolist())
    Path(a.out + ".json").write_text(json.dumps(out))
    for lv in levels:
        if lv["z"] <= 0.5 and round(lv["z"] * 100) % 4 == 1:
            print(lv, flush=True)
    # palm-down picks near the table top: the share of the table a palm facing down reaches at each low level
    kd = int(np.argmax(DIRS @ np.array([0.0, 0.0, -1.0])))
    for iz in range(min(5, len(zs))):
        dl = ((bits["left"][:, :, iz] >> kd) & 1).astype(bool) & on_table
        dr = ((bits["right"][:, :, iz] >> kd) & 1).astype(bool) & on_table
        n = on_table.sum()
        print(f"palm down at z={zs[iz]:.2f}: left {dl.sum() / n:.2f} right {dr.sum() / n:.2f} either {(dl | dr).sum() / n:.2f}",
              flush=True)
    print("G1REACH_DONE", flush=True)


if __name__ == "__main__":
    main()
