"""What the tool task asks of the arm, from recorded rollouts (bptt/tools/record.py): for every goal reached, the joint
motion that would carry the tool from where it is to the next goal with the grasp it has (inverse kinematics of the
palm, from the joint angles at that moment), and what the arm does today.
  python needs.py OUT.json REC [REC ...]      (MuJoCo, CPU)"""
import json
import sys
from pathlib import Path

import mujoco
import numpy as np

AJ = [f"joint{i}" for i in range(1, 8)]


def main():
    out = {}
    for rec in sys.argv[2:]:
        z = np.load(Path(rec) / "record.npz")
        m = mujoco.MjModel.from_binary_path(str(Path(rec) / "model.mjb"))
        d = mujoco.MjData(m)
        J = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in AJ]
        qa, va = m.jnt_qposadr[J], m.jnt_dofadr[J]
        rng = m.jnt_range[J]
        site, ob = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "grasp_site"), mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "obj")
        act = [i for i in range(m.nu) if int(m.actuator_trnid[i, 0]) in J]
        act.sort(key=lambda i: J.index(int(m.actuator_trnid[i, 0])))
        Q, V, C, G = z["qpos"], z["qvel"], z["ctrl"], z["goals"]
        gp, gR = z["goal_pos"], z["goal_R"].reshape(*z["goal_R"].shape[:2], 3, 3)
        rows = []
        T = min(C.shape[0], Q.shape[0] - 1, G.shape[0] - 1)
        for e in range(Q.shape[1]):
            for t in np.flatnonzero(np.diff(G[:T, e]) > 0):
                t = int(t) + 1
                d.qpos[:] = Q[t, e]
                mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)
                q0 = d.qpos[qa].copy()
                Ro, po = d.xmat[ob].reshape(3, 3).copy(), d.xpos[ob].copy()
                Rp, pp = d.site_xmat[site].reshape(3, 3).copy(), d.site_xpos[site].copy()
                Rn, pn = gR[min(t, gR.shape[0] - 1), e], gp[min(t, gp.shape[0] - 1), e]
                Rt, pt = Rn @ Ro.T @ Rp, pn + Rn @ Ro.T @ (pp - po)
                jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
                for it in range(60):
                    ep = pt - d.site_xpos[site]
                    q1, q2 = np.zeros(4), np.zeros(3)
                    mujoco.mju_mat2Quat(q1, (Rt @ d.site_xmat[site].reshape(3, 3).T).ravel())
                    mujoco.mju_quat2Vel(q2, q1, 1.0)
                    err = np.r_[ep, 0.3 * q2]
                    if np.linalg.norm(ep) < 2e-3 and np.linalg.norm(q2) < 2e-2:
                        break
                    mujoco.mj_jacSite(m, d, jp, jr, site)
                    A = np.r_[jp[:, va], 0.3 * jr[:, va]]
                    dq = A.T @ np.linalg.solve(A @ A.T + 1e-4 * np.eye(6), err)
                    dq *= min(1.0, 0.2 / max(np.abs(dq).max(), 1e-9))
                    d.qpos[qa] = np.clip(d.qpos[qa] + dq, rng[:, 0], rng[:, 1])
                    mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)
                ok = np.linalg.norm(ep) < 5e-3 and np.linalg.norm(q2) < 5e-2
                ang = np.arccos(np.clip((np.trace(Rn @ Ro.T) - 1) / 2, -1, 1))
                nxt = np.flatnonzero(G[t:T, e] > G[t, e])
                rows.append(np.r_[d.qpos[qa] - q0, ok, np.linalg.norm(pn - po), ang, (nxt[0] * 0.02 if len(nxt) else np.nan)])
        R = np.array(rows)
        ok = R[:, 7] > 0
        dq = np.abs(R[ok, :7])
        pc = lambda x: np.percentile(x, [50, 75, 90, 95], axis=0).round(3).tolist()
        cap = 0.003 * 50
        need = dq.max(1) / cap                         # seconds at today's cap, if the arm did all of it
        o = dict(goals=int(len(R)), reachable=float(ok.mean()), dq_50_75_90_95=pc(dq), dist=pc(R[:, 8]), angle_deg=pc(np.degrees(R[:, 9])),
                 interval_s=np.nanpercentile(R[:, 10], [25, 50, 75, 90]).tolist(), missed_next=float(np.isnan(R[:, 10]).mean()),
                 cap_time_s=pc(need), share_over_10s=float((need > 10).mean()), share_over_2s=float((need > 2).mean()))
        # what the arm does: speed, servo torque kp (u - q) - kd v, and the fingers' trailing error and torque share
        kp, kd, fl = m.actuator_gainprm[:, 0], -m.actuator_biasprm[:, 2], m.actuator_forcerange[:, 1]
        aq = [int(m.jnt_qposadr[m.actuator_trnid[i, 0]]) if m.actuator_trntype[i] == mujoco.mjtTrn.mjTRN_JOINT else -1 for i in range(m.nu)]
        av = [int(m.jnt_dofadr[m.actuator_trnid[i, 0]]) if m.actuator_trntype[i] == mujoco.mjtTrn.mjTRN_JOINT else -1 for i in range(m.nu)]
        n = min(C.shape[0], Q.shape[0] - 1)
        tau = kp[act] * (C[:n][:, :, act] - Q[:n][:, :, qa]) - kd[act] * V[:n][:, :, va]
        o["arm_speed_50_95_99"] = np.percentile(np.abs(V[:, :, va]), [50, 95, 99], axis=(0, 1)).round(3).tolist()
        o["arm_torque_50_95_99"] = np.percentile(np.abs(tau), [50, 95, 99], axis=(0, 1)).round(2).tolist()
        f = [i for i in range(m.nu) if i not in act and aq[i] >= 0]
        tf = kp[f] * (C[:n][:, :, f] - Q[:n][:, :, [aq[i] for i in f]]) - kd[f] * V[:n][:, :, [av[i] for i in f]]
        o["finger_names"] = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in f]
        o["finger_at_torque_limit"] = (np.abs(tf) > 0.98 * fl[f]).mean((0, 1)).round(3).tolist()
        o["finger_speed_95"] = np.percentile(np.abs(V[:, :, [av[i] for i in f]]), 95, axis=(0, 1)).round(2).tolist()
        # inertia and servo numbers of every joint over the recorded poses (diagonal of the mass matrix, others held)
        rs = np.random.default_rng(0)
        I, lam = [], []
        for _ in range(1500):
            t, e = rs.integers(n), rs.integers(Q.shape[1])
            d.qpos[:] = Q[t, e]; mujoco.mj_forward(m, d)
            M = np.zeros((m.nv, m.nv))
            mujoco.mj_fullM(m, d, M) if "dst" not in mujoco.mj_fullM.__doc__[:60] else mujoco.mj_fullM(m, M, d.qM)
            I.append(np.diag(M)[[av[i] for i in act + f]])
        I = np.array(I)
        P = np.percentile(I, [5, 50, 95], axis=0)
        names = AJ + o["finger_names"]
        o["servo"] = {nm: dict(kp=float(kp[i]), kd=float(kd[i]), I=P[:, k].round(6).tolist(), zeta=(kd[i] / (2 * np.sqrt(kp[i] * P[:, k]))).round(3).tolist(),
                               wn=np.sqrt(kp[i] / P[:, k]).round(1).tolist(), lag_s=round(float(kd[i] / kp[i]), 4)) for k, (nm, i) in enumerate(zip(names, act + f))}
        out[Path(rec).name] = o
        print(Path(rec).name, json.dumps({k: v for k, v in o.items() if k != "servo"}))
        print({k: (v["zeta"], v["wn"][1], v["lag_s"]) for k, v in o["servo"].items()})
    Path(sys.argv[1]).write_text(json.dumps(out))
    print("NEEDS_OK")


if __name__ == "__main__":
    main()
