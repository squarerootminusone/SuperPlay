"""Prescribed-hand replay of a recorded grasp, for comparing contact models: the hand and arm follow the recording
(joint angles interpolated linearly between control steps), the tool moves freely under gravity and contact.

  python tools/handreplay.py CLIPREC K OUT T0:T1 [T0:T1 ...]

From a clip folder (subtype.py: record.npz, model_e<K>.mjb) writes OUT/handreplay.npz for other simulators
(tools/sdx_replay.py): every hand geom that can touch the tool, tessellated in its own frame, with its world pose every
BASE = 1/1500 s over each window; the tool's geoms (body frame), mass, centre of mass, inertia, and its recorded state at
each window start and every control step; the friction of each hand-tool pair. Then runs the same prescribed replay in
MuJoCo C under solver variants and prints, per window and variant, the tool's spin flipping per control step and per
substep, the hand-tool normal force (sum over contacts) flipping, p50, p95 and max, and how far the tool ends from the
recording; writes OUT/handreplay_mujoco.json with the per-step series.
"""
import json
import sys
from pathlib import Path

import mujoco
import numpy as np

BASE = 1.0 / 1500.0


def tess(m, g, n=24):
    """(V, F) of geom g in its own frame."""
    t, s = int(m.geom_type[g]), m.geom_size[g]
    T = mujoco.mjtGeom
    if t == T.mjGEOM_MESH:
        k = int(m.geom_dataid[g])
        v0, nv, f0, nf = m.mesh_vertadr[k], m.mesh_vertnum[k], m.mesh_faceadr[k], m.mesh_facenum[k]
        return m.mesh_vert[v0:v0 + nv].astype(np.float64), m.mesh_face[f0:f0 + nf].astype(np.int64)
    if t == T.mjGEOM_BOX:
        V = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float) * s[:3]
        F = np.array([[0, 2, 1], [1, 2, 3], [4, 5, 6], [5, 7, 6], [0, 1, 4], [1, 5, 4], [2, 6, 3], [3, 6, 7],
                      [0, 4, 2], [2, 4, 6], [1, 3, 5], [3, 7, 5]])
        return V, F
    # sphere, capsule, cylinder, ellipsoid: a UV sphere stretched or split along z
    r = s[0]
    half = s[1] if t in (T.mjGEOM_CAPSULE, T.mjGEOM_CYLINDER) else 0.0
    rings = n // 2
    V, F = [], []
    if t == T.mjGEOM_CYLINDER:
        for z in (-half, half):
            for j in range(n):
                a = 2 * np.pi * j / n
                V.append([r * np.cos(a), r * np.sin(a), z])
        V += [[0, 0, -half], [0, 0, half]]
        for j in range(n):
            a, b = j, (j + 1) % n
            F += [[a, b, n + a], [b, n + b, n + a], [2 * n, b, a], [2 * n + 1, n + a, n + b]]
        return np.array(V), np.array(F)
    for i in range(rings + 1):
        th = np.pi * i / rings
        z = r * np.cos(th)
        zz = z + (half if i <= rings // 2 else -half) if t == T.mjGEOM_CAPSULE else z
        for j in range(n):
            a = 2 * np.pi * j / n
            p = [r * np.sin(th) * np.cos(a), r * np.sin(th) * np.sin(a), zz]
            if t == T.mjGEOM_ELLIPSOID:
                p = [p[0] / r * s[0], p[1] / r * s[1], p[2] / r * s[2]]
            V.append(p)
    if t == T.mjGEOM_CAPSULE and rings % 2 == 1:
        pass
    for i in range(rings):
        for j in range(n):
            a, b = i * n + j, i * n + (j + 1) % n
            c, d = a + n, b + n
            F += [[a, c, b], [b, c, d]]
    V, F = np.array(V, float), np.array(F)
    # weld the pole rings
    key = np.round(V / 1e-9).astype(np.int64)
    _, idx, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    V, F = V[idx], inv.reshape(-1)[F]
    F = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])]
    return V, F


def main():
    rec, K, out = Path(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3])
    wins = [tuple(int(x) for x in w.split(":")) for w in sys.argv[4:]]
    out.mkdir(parents=True, exist_ok=True)
    z = np.load(rec / "record.npz")
    Q, V, C = z["qpos"][:, K].astype(np.float64), z["qvel"][:, K].astype(np.float64), z["ctrl"][:, K].astype(np.float64)
    m = mujoco.MjModel.from_binary_path(str(rec / f"model_e{K}.mjb"))
    d = mujoco.MjData(m)
    sub = int(round(0.02 / m.opt.timestep))
    ob = m.body("obj").id
    names = [m.body(i).name for i in range(m.nbody)]
    hand = {names.index("left_hand_C_MC")}
    for b in range(m.nbody):
        if int(m.body_parentid[b]) in hand:
            hand.add(b)
    og = [g for g in range(m.ngeom) if m.geom_bodyid[g] == ob and (m.geom_contype[g] or m.geom_conaffinity[g])]
    can = lambda g, h: (m.geom_contype[g] & m.geom_conaffinity[h]) or (m.geom_contype[h] & m.geom_conaffinity[g])
    hg = [g for g in range(m.ngeom) if m.geom_bodyid[g] in hand and any(can(g, h) for h in og)]
    jo = m.body_jntadr[ob]
    qa, va = m.jnt_qposadr[jo], m.jnt_dofadr[jo]
    rob_q = np.r_[0:qa, qa + 7:m.nq]                     # every coordinate but the tool's free joint
    rob_v = np.r_[0:va, va + 6:m.nv]
    gname = lambda g: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or f"geom{g}"
    print(f"model: timestep {m.opt.timestep * 1e3:.3f} ms x {sub}, impratio {m.opt.impratio:g}, cone {m.opt.cone}, "
          f"iterations {m.opt.iterations}; tool mass {m.body_mass[ob]:.4f} kg, geoms "
          + ", ".join(f"{gname(g)} type {m.geom_type[g]} size {np.round(m.geom_size[g], 4).tolist()} friction {m.geom_friction[g, 0]:g} "
                      f"solref {m.geom_solref[g].tolist()} solimp {np.round(m.geom_solimp[g], 4).tolist()}" for g in og), flush=True)
    print(f"hand geoms that can touch it: {len(hg)}: " + ", ".join(f"{gname(g)}({m.geom_type[g]})" for g in hg), flush=True)
    print(f"hand geom solref {m.geom_solref[hg[0]].tolist()} solimp {np.round(m.geom_solimp[hg[0]], 4).tolist()} friction {m.geom_friction[hg[0], 0]:g}")

    # geometry
    ex = {}
    for k, g in enumerate(hg):
        Vg, Fg = tess(m, g)
        ex[f"hand_V{k}"], ex[f"hand_F{k}"] = Vg, Fg
    for k, g in enumerate(og):
        Vg, Fg = tess(m, g)
        R = np.zeros(9); mujoco.mju_quat2Mat(R, m.geom_quat[g])
        ex[f"tool_V{k}"] = Vg @ R.reshape(3, 3).T + m.geom_pos[g]    # in the tool body's frame
        ex[f"tool_F{k}"] = Fg
        ex[f"tool_type{k}"] = np.array([m.geom_type[g]]); ex[f"tool_size{k}"] = m.geom_size[g].copy()
        ex[f"tool_pos{k}"] = m.geom_pos[g].copy(); ex[f"tool_quat{k}"] = m.geom_quat[g].copy()
    ex["n_hand"], ex["n_tool"] = np.array([len(hg)]), np.array([len(og)])
    ex["hand_names"] = np.array([gname(g) for g in hg])
    ex["tool_mass"] = np.array([m.body_mass[ob]]); ex["tool_ipos"] = m.body_ipos[ob].copy()
    ex["tool_iquat"] = m.body_iquat[ob].copy(); ex["tool_inertia"] = m.body_inertia[ob].copy()
    fr = []
    for g in hg:
        f = max(m.geom_friction[g, 0], max(m.geom_friction[h, 0] for h in og))
        fr.append(f)
    ex["friction"] = np.array(fr)
    ex["gravity"] = m.opt.gravity.copy()
    ex["windows"] = np.array(wins)

    def robot_q(tt):                                    # robot coordinates at a time in control steps (float)
        i = int(np.floor(tt)); a = tt - i
        q = Q[i].copy()
        q[rob_q] = (1 - a) * Q[i, rob_q] + a * Q[min(i + 1, len(Q) - 1), rob_q]
        return q

    for w, (t0, t1) in enumerate(wins):
        ns = int(round((t1 - t0) * 0.02 / BASE))
        P = np.zeros((ns + 1, len(hg), 3)); Rm = np.zeros((ns + 1, len(hg), 9))
        for k in range(ns + 1):
            d.qpos[:] = robot_q(t0 + k * BASE / 0.02)
            mujoco.mj_kinematics(m, d)
            P[k], Rm[k] = d.geom_xpos[hg], d.geom_xmat[hg]
        ex[f"w{w}_hand_pos"], ex[f"w{w}_hand_mat"] = P, Rm
        ex[f"w{w}_tool_q"], ex[f"w{w}_tool_v"] = Q[t0:t1 + 1, qa:qa + 7], V[t0:t1 + 1, va:va + 6]   # free joint: v ang in body frame
    np.savez_compressed(out / "handreplay.npz", **ex)
    print("wrote", out / "handreplay.npz", flush=True)

    f6 = np.zeros(6)
    hset, oset = set(hg), set(og)

    def hand_force(mm, dd):
        s = 0.0
        for c in range(dd.ncon):
            con = dd.contact[c]
            if con.efc_address < 0:
                continue
            if (con.geom1 in oset and con.geom2 in hset) or (con.geom2 in oset and con.geom1 in hset):
                mujoco.mj_contactForce(mm, dd, c, f6); s += abs(f6[0])
        return s

    saw = lambda D: float(-np.mean((D[1:] * D[:-1]).sum(-1)) / max(np.mean((D ** 2).sum(-1)), 1e-12))

    def world_w(q, v):                                  # free joint angular velocity to world
        R = np.zeros(9); mujoco.mju_quat2Mat(R, q[3:7]); return R.reshape(3, 3) @ v[3:6]

    res = {}
    for w, (t0, t1) in enumerate(wins):
        # the recording itself (closed loop) at control steps, forces recomputed converged
        rm = mujoco.MjModel.from_binary_path(str(rec / f"model_e{K}.mjb")); rm.opt.iterations, rm.opt.tolerance = 300, 1e-12
        rd = mujoco.MjData(rm)
        fr_, wr_ = [], []
        for t in range(t0, t1 + 1):
            rd.qpos[:], rd.qvel[:], rd.ctrl[:] = Q[t], V[t], C[min(t, len(C) - 1)]
            mujoco.mj_forward(rm, rd); fr_.append(hand_force(rm, rd)); wr_.append(world_w(Q[t, qa:qa + 7], V[t, va:va + 6]))
        fr_, wr_ = np.array(fr_), np.array(wr_)
        res[f"w{w}"] = {"recording": dict(force=fr_.tolist(), spin=wr_.tolist())}
        print(f"\nwindow {w}: steps {t0}-{t1} ({t0 * .02:.2f}-{t1 * .02:.2f} s). recording (closed loop): spin flip {saw(np.diff(wr_, axis=0)):.2f}, "
              f"force flip {saw(np.diff(fr_)[:, None]):.2f}, p50 {np.median(fr_):.1f} N, p95 {np.percentile(fr_, 95):.1f} N, max {fr_.max():.1f} N", flush=True)
        for name, dt, opt in [("as trained (6.67 ms, impratio 10)", m.opt.timestep, {}),
                              ("impratio 1", m.opt.timestep, dict(impratio=1.0)),
                              ("2 ms", 0.002, {}), ("1 ms", 0.001, {}), ("20 ms", 0.02, {}),
                              ("elliptic cone", m.opt.timestep, dict(cone=1))]:
            mm = mujoco.MjModel.from_binary_path(str(rec / f"model_e{K}.mjb"))
            mm.opt.timestep = dt
            for kk, vv in opt.items():
                setattr(mm.opt, kk, vv)
            dd = mujoco.MjData(mm)
            n_ = int(round(0.02 / dt))
            dd.qpos[:], dd.qvel[:] = Q[t0], V[t0]
            mujoco.mj_forward(mm, dd)
            F_, W_, Ws = [], [], []
            for t in range(t0, t1):
                for k in range(n_):
                    tt = t + (k + 1) / n_
                    q1 = robot_q(tt); q0 = robot_q(t + k / n_)
                    dd.qpos[rob_q] = q0[rob_q]
                    vr = np.zeros(mm.nv); mujoco.mj_differentiatePos(mm, vr, dt, q0, q1)
                    dd.qvel[rob_v] = vr[rob_v]
                    dd.ctrl[:] = C[t]
                    mujoco.mj_step(mm, dd)
                    Ws.append(world_w(dd.qpos[qa:qa + 7], dd.qvel[va:va + 6]))
                dd.qpos[rob_q] = robot_q(t + 1)[rob_q]
                mujoco.mj_forward(mm, dd)
                F_.append(hand_force(mm, dd)); W_.append(world_w(dd.qpos[qa:qa + 7], dd.qvel[va:va + 6]))
            F_, W_, Ws = np.array(F_), np.array(W_), np.array(Ws)
            off = np.linalg.norm(dd.qpos[qa:qa + 3] - Q[t1, qa:qa + 3]) * 100
            res[f"w{w}"][name] = dict(force=F_.tolist(), spin=W_.tolist(), off_cm=off)
            print(f"  MuJoCo C prescribed hand, {name:34s}: spin flip per step {saw(np.diff(W_, axis=0)):.2f}, per substep {saw(np.diff(Ws, axis=0)):.2f}; "
                  f"force flip {saw(np.diff(F_)[:, None]):.2f}, p50 {np.median(F_):.1f} N, p95 {np.percentile(F_, 95):.1f} N, max {F_.max():.1f} N; "
                  f"tool {off:.1f} cm off the recording at the end", flush=True)
    (out / "handreplay_mujoco.json").write_text(json.dumps(res))


if __name__ == "__main__":
    main()
