"""Who turns the tool, the arm or the fingers: for every goal change in recorded rollouts (record.py), the rotation of
the tool in the world, of the palm in the world and of the tool in the palm; joint speeds, palm acceleration and how
episodes end. python howmoved.py OUT.json REC [REC ...]   (MuJoCo, CPU)"""
import json, sys
from pathlib import Path
import mujoco, numpy as np

out = {}
for rec in sys.argv[2:]:
    z = np.load(Path(rec) / "record.npz"); m = mujoco.MjModel.from_binary_path(str(Path(rec) / "model.mjb")); d = mujoco.MjData(m)
    J = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"joint{i}") for i in range(1, 8)]; va = m.jnt_dofadr[J]
    site, ob = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "grasp_site"), mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "obj")
    Q, V, G = z["qpos"], z["qvel"], z["goals"]; T, E = G.shape[0], G.shape[1]; dt = 0.02
    ang = lambda A, B: np.degrees(np.arccos(np.clip((np.trace(A.T @ B) - 1) / 2, -1, 1)))
    W, P, I, tm, acc, v95 = [], [], [], [], [], []
    for e in range(E):
        R, S, X = np.zeros((T, 3, 3)), np.zeros((T, 3, 3)), np.zeros((T, 3))
        for t in range(T):
            d.qpos[:] = Q[t, e]; mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)
            R[t], S[t], X[t] = d.xmat[ob].reshape(3, 3), d.site_xmat[site].reshape(3, 3), d.site_xpos[site]
        hit = np.flatnonzero(np.diff(G[:, e]) > 0) + 1
        for a, b in zip(hit[:-1], hit[1:]):
            W.append(ang(R[a], R[b])); P.append(ang(S[a], S[b])); I.append(ang(S[a].T @ R[a], S[b].T @ R[b])); tm.append((b - a) * dt)
        if len(hit):
            h = slice(hit[0], None); acc.append(np.linalg.norm(np.diff(X[h], 2, axis=0), axis=1) / dt ** 2); v95.append(np.abs(V[h, e][:, va]))
    acc, v95 = np.concatenate(acc), np.concatenate(v95)
    q = lambda x: [round(float(v), 2) for v in np.percentile(x, [50, 90])]
    meta = json.loads((Path(rec) / "record.json").read_text())
    out[Path(rec).name] = dict(goal_changes=len(W), tool_deg=q(W), palm_deg=q(P), tool_in_palm_deg=q(I), s_per_goal=q(tm), palm_acc=[round(float(v), 2) for v in np.percentile(acc, [50, 95, 99])],
                               arm_speed_99=np.percentile(v95, 99, axis=0).round(2).tolist(), arm_speed_max=v95.max(0).round(2).tolist(), goals_mean=meta["goals_mean"])
    print("HOWMOVED", Path(rec).name, json.dumps(out[Path(rec).name]), flush=True)
Path(sys.argv[1]).write_text(json.dumps(out))
