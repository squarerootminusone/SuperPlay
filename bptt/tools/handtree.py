"""Servoed-hand replay of a recorded grasp, for comparing contact models with the hand's own dynamics: the palm follows
the recording (the arm's joint angles interpolated linearly between control steps), the finger joints are driven by
their servos with the recorded targets, the tool moves freely.

  python tools/handtree.py CLIPREC K OUT T0:T1 [T0:T1 ...]

Writes OUT/handtree.npz for tools/sdx_hand.py: the hand's bodies parent-first (palm first) with their frames relative to
the parent, mass, centre of mass, inertia, hinge axis, range, armature, damping, the servo's kp, kv, force limit and
ctrl index, and every collision geom that can touch the tool tessellated in the body's frame; the tool's geoms (body
frame), mass, inertia; per window the palm's world pose every BASE = 1/1500 s, the servo targets per control step, the
finger angles and speeds and the tool state at the start and per control step. Then runs the same replay in MuJoCo C
under solver variants and prints the tool's spin flipping, the hand-tool normal force (sum over contacts) flipping,
change per control step p50 and p95, p50, max, and the tool's distance from the recording at the end.
"""
import sys
from pathlib import Path

import mujoco
import numpy as np

from handreplay import tess

BASE = 1.0 / 1500.0


def main():
    rec, K, out = Path(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3])
    wins = [tuple(int(x) for x in w.split(":")) for w in sys.argv[4:]]
    out.mkdir(parents=True, exist_ok=True)
    z = np.load(rec / "record.npz")
    Q, V, C = z["qpos"][:, K].astype(np.float64), z["qvel"][:, K].astype(np.float64), z["ctrl"][:, K].astype(np.float64)
    m = mujoco.MjModel.from_binary_path(str(rec / f"model_e{K}.mjb"))
    d = mujoco.MjData(m)
    ob = m.body("obj").id
    names = [m.body(i).name for i in range(m.nbody)]
    palm = names.index("left_hand_C_MC")
    hb = [palm]
    for b in range(m.nbody):
        if int(m.body_parentid[b]) in hb:
            hb.append(b)
    og = [g for g in range(m.ngeom) if m.geom_bodyid[g] == ob and (m.geom_contype[g] or m.geom_conaffinity[g])]
    can = lambda g, h: (m.geom_contype[g] & m.geom_conaffinity[h]) or (m.geom_contype[h] & m.geom_conaffinity[g])
    act_of = {int(m.actuator_trnid[a, 0]): a for a in range(m.nu)}
    ex = {"n_body": np.array([len(hb)])}
    fing_q, fing_v, fing_u = [], [], []
    gname = lambda g: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or f"geom{g}"
    for i, b in enumerate(hb):
        ex[f"b{i}_name"] = np.array([names[b]])
        ex[f"b{i}_parent"] = np.array([-1 if i == 0 else hb.index(int(m.body_parentid[b]))])
        ex[f"b{i}_pos"], ex[f"b{i}_quat"] = m.body_pos[b].copy(), m.body_quat[b].copy()
        ex[f"b{i}_mass"] = np.array([m.body_mass[b]]); ex[f"b{i}_ipos"] = m.body_ipos[b].copy()
        ex[f"b{i}_iquat"] = m.body_iquat[b].copy(); ex[f"b{i}_inertia"] = m.body_inertia[b].copy()
        ex[f"b{i}_gravcomp"] = np.array([m.body_gravcomp[b]])
        if i > 0:
            assert m.body_jntnum[b] == 1, (names[b], m.body_jntnum[b])
            j = m.body_jntadr[b]
            assert m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE
            ex[f"b{i}_axis"], ex[f"b{i}_jpos"] = m.jnt_axis[j].copy(), m.jnt_pos[j].copy()
            ex[f"b{i}_range"] = m.jnt_range[j].copy() if m.jnt_limited[j] else np.array([-1e3, 1e3])
            dof = m.jnt_dofadr[j]
            ex[f"b{i}_armature"] = np.array([m.dof_armature[dof]]); ex[f"b{i}_damping"] = np.array([m.dof_damping[dof]])
            ex[f"b{i}_frictionloss"] = np.array([m.dof_frictionloss[dof]])
            a = act_of[j]
            ex[f"b{i}_kp"] = np.array([m.actuator_gainprm[a, 0]]); ex[f"b{i}_kv"] = np.array([-m.actuator_biasprm[a, 2]])
            ex[f"b{i}_flim"] = m.actuator_forcerange[a].copy() if m.actuator_forcelimited[a] else np.array([-1e6, 1e6])
            fing_q.append(m.jnt_qposadr[j]); fing_v.append(dof); fing_u.append(a)
        gs = [g for g in range(m.ngeom) if m.geom_bodyid[g] == b and any(can(g, h) for h in og)]
        for k, g in enumerate(gs):
            Vg, Fg = tess(m, g)
            R = np.zeros(9); mujoco.mju_quat2Mat(R, m.geom_quat[g])
            ex[f"b{i}_g{k}_V"] = Vg @ R.reshape(3, 3).T + m.geom_pos[g]
            ex[f"b{i}_g{k}_F"] = Fg
            ex[f"b{i}_g{k}_mu"] = np.array([max(m.geom_friction[g, 0], max(m.geom_friction[h, 0] for h in og))])
        ex[f"b{i}_ngeom"] = np.array([len(gs)])
    for k, g in enumerate(og):
        Vg, Fg = tess(m, g)
        R = np.zeros(9); mujoco.mju_quat2Mat(R, m.geom_quat[g])
        ex[f"tool_V{k}"] = Vg @ R.reshape(3, 3).T + m.geom_pos[g]; ex[f"tool_F{k}"] = Fg
    ex["n_tool"] = np.array([len(og)])
    ex["tool_mass"] = np.array([m.body_mass[ob]]); ex["tool_ipos"] = m.body_ipos[ob].copy()
    ex["tool_iquat"] = m.body_iquat[ob].copy(); ex["tool_inertia"] = m.body_inertia[ob].copy()
    ex["gravity"] = m.opt.gravity.copy(); ex["windows"] = np.array(wins)
    fing_q, fing_v, fing_u = map(np.array, (fing_q, fing_v, fing_u))
    jo = m.body_jntadr[ob]; qa, va = m.jnt_qposadr[jo], m.jnt_dofadr[jo]
    arm_q = np.array(sorted(set(range(m.nq)) - set(fing_q.tolist()) - set(range(qa, qa + 7))))
    arm_v = np.array(sorted(set(range(m.nv)) - set(fing_v.tolist()) - set(range(va, va + 6))))
    print(f"hand: {len(hb)} bodies, {len(fing_q)} servoed joints, "
          f"{sum(int(ex[f'b{i}_ngeom'][0]) for i in range(len(hb)))} collision geoms; arm coordinates {len(arm_q)}; "
          f"kp {sorted(set(np.round([ex[f'b{i}_kp'][0] for i in range(1, len(hb))], 3).tolist()))}", flush=True)

    def arm_at(tt):
        i = int(np.floor(tt)); a = tt - i
        return (1 - a) * Q[i, arm_q] + a * Q[min(i + 1, len(Q) - 1), arm_q]

    for w, (t0, t1) in enumerate(wins):
        ns = int(round((t1 - t0) * 0.02 / BASE))
        P, R4 = np.zeros((ns + 1, 3)), np.zeros((ns + 1, 4))
        for k in range(ns + 1):
            d.qpos[:] = Q[t0]; d.qpos[arm_q] = arm_at(t0 + k * BASE / 0.02)
            mujoco.mj_kinematics(m, d)
            P[k], R4[k] = d.xpos[palm], d.xquat[palm]
        ex[f"w{w}_palm_pos"], ex[f"w{w}_palm_quat"] = P, R4
        ex[f"w{w}_ctrl"] = C[t0:t1, fing_u]
        ex[f"w{w}_fq"], ex[f"w{w}_fv"] = Q[t0:t1 + 1, fing_q], V[t0:t1 + 1, fing_v]
        ex[f"w{w}_tool_q"], ex[f"w{w}_tool_v"] = Q[t0:t1 + 1, qa:qa + 7], V[t0:t1 + 1, va:va + 6]
    np.savez_compressed(out / "handtree.npz", **ex)
    print("wrote", out / "handtree.npz", flush=True)

    hset = {g for g in range(m.ngeom) if m.geom_bodyid[g] in set(hb)}
    oset = set(og)
    f6 = np.zeros(6)

    def hand_force(mm, dd):
        s = 0.0
        for c in range(dd.ncon):
            con = dd.contact[c]
            if con.efc_address >= 0 and ((con.geom1 in oset and con.geom2 in hset) or (con.geom2 in oset and con.geom1 in hset)):
                mujoco.mj_contactForce(mm, dd, c, f6); s += abs(f6[0])
        return s

    saw = lambda D: float(-np.mean((D[1:] * D[:-1]).sum(-1)) / max(np.mean((D ** 2).sum(-1)), 1e-12))

    def wworld(q, v):
        R = np.zeros(9); mujoco.mju_quat2Mat(R, q[3:7]); return R.reshape(3, 3) @ v[3:6]

    for w, (t0, t1) in enumerate(wins):
        print(f"\nwindow {w}: steps {t0}-{t1} ({t0 * .02:.2f}-{t1 * .02:.2f} s)", flush=True)
        for name, dt, opt in [("closed loop as recorded (arm servoed)", None, {}),
                              ("as trained (6.67 ms, impratio 10)", m.opt.timestep, {}), ("impratio 1", m.opt.timestep, dict(impratio=1.0)),
                              ("3.33 ms", 0.02 / 6, {}), ("impratio 1, 3.33 ms", 0.02 / 6, dict(impratio=1.0)),
                              ("1 ms", 0.001, {}), ("20 ms", 0.02, {})]:
            mm = mujoco.MjModel.from_binary_path(str(rec / f"model_e{K}.mjb"))
            if dt is not None:
                mm.opt.timestep = dt
            for kk, vv in opt.items():
                setattr(mm.opt, kk, vv)
            dd = mujoco.MjData(mm)
            n_ = int(round(0.02 / mm.opt.timestep))
            dd.qpos[:], dd.qvel[:] = Q[t0], V[t0]
            mujoco.mj_forward(mm, dd)
            F_, W_ = [], []
            for t in range(t0, t1):
                dd.ctrl[:] = C[t]
                for k in range(n_):
                    if dt is not None:                  # the arm (so the palm) prescribed
                        q0, q1 = arm_at(t + k / n_), arm_at(t + (k + 1) / n_)
                        dd.qpos[arm_q] = q0; dd.qvel[arm_v] = (q1 - q0) / mm.opt.timestep
                    mujoco.mj_step(mm, dd)
                if dt is not None:
                    dd.qpos[arm_q] = arm_at(t + 1); mujoco.mj_forward(mm, dd)
                F_.append(hand_force(mm, dd)); W_.append(wworld(dd.qpos[qa:qa + 7], dd.qvel[va:va + 6]))
            F_, W_ = np.array(F_[3:]), np.array(W_[3:])
            dF = np.abs(np.diff(F_))
            off = np.linalg.norm(dd.qpos[qa:qa + 3] - Q[t1, qa:qa + 3]) * 100
            print(f"  MuJoCo C {name:38s}: spin flip {saw(np.diff(W_, axis=0)):5.2f}; force flip {saw(np.diff(F_)[:, None]):5.2f}, change p50 "
                  f"{np.median(dF):5.2f} p95 {np.percentile(dF, 95):5.1f} N, p50 {np.median(F_):5.1f} N, max {F_.max():5.1f} N; tool {off:4.1f} cm off",
                  flush=True)


if __name__ == "__main__":
    main()
