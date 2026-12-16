"""Can the arm reach the goals that episodes get stuck on? For the last, unmet goal of every recorded episode, and for a
sample of goals that were met, inverse kinematics of the palm inside the joint limits (many starts):
  held     with the grasp the hand has when the goal appears
  regrasp  with any of 144 grasps made from it: turned about the handle in 15 deg steps, slid by 4 cm, tool end to end
A pose counts by the task's own rule, the farthest keypoint within 1.5 x 2 cm of its goal (2.8 cm here, for margin), and the palm stays 3 cm above the table (z = 0). Contacts
are not checked, so "reachable" is an upper bound.   python reach.py OUT.json REC [REC ...]   (MuJoCo, CPU)"""
import json, sys
from multiprocessing import Pool
from pathlib import Path
import mujoco, numpy as np

def rx(a): c, s = np.cos(a), np.sin(a); return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
FLIP = np.diag([-1.0, -1.0, 1.0])
GR = [(rx(np.radians(k * 15)) @ f, np.array([sl, 0, 0])) for f in (np.eye(3), FLIP) for sl in (0, .04, -.04) for k in range(24)]

def load(rec):
    global m, d, qa, va, rng, site, ob, Z
    m = mujoco.MjModel.from_binary_path(str(Path(rec) / "model.mjb")); d = mujoco.MjData(m)
    J = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"joint{i}") for i in range(1, 8)]
    qa, va, rng = m.jnt_qposadr[J], m.jnt_dofadr[J], m.jnt_range[J]
    site, ob = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "grasp_site"), mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "obj")
    z = np.load(Path(rec) / "record.npz"); Z = {k: z[k] for k in ("qpos", "goals", "goal_pos", "goal_R", "kpts_e", "kpmax", "rot", "pos")}

def ik(Rt, pt, q0, K):
    jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv)); d.qpos[qa] = q0
    for _ in range(80):
        mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)
        ep, a, w = pt - d.site_xpos[site], np.zeros(4), np.zeros(3)
        mujoco.mju_mat2Quat(a, (Rt @ d.site_xmat[site].reshape(3, 3).T).ravel()); mujoco.mju_quat2Vel(w, a, 1.0)
        Kn = (K - pt) @ Rt @ d.site_xmat[site].reshape(3, 3).T + d.site_xpos[site]      # the goal keypoints K, carried by the palm's error
        if np.linalg.norm(Kn - K, axis=1).max() < 0.028 and d.site_xpos[site][2] > 0.03: return True
        if np.linalg.norm(ep) < 2e-3 and np.linalg.norm(w) < 0.02: return False
        mujoco.mj_jacSite(m, d, jp, jr, site); A = np.r_[jp[:, va], 0.3 * jr[:, va]]
        dq = A.T @ np.linalg.solve(A @ A.T + 1e-4 * np.eye(6), np.r_[ep, 0.3 * w]); dq *= min(1, 0.3 / max(np.abs(dq).max(), 1e-9))
        d.qpos[qa] = np.clip(d.qpos[qa] + dq, rng[:, 0], rng[:, 1])
    return False

def case(x):
    e, t, met = x; rs = np.random.default_rng(e * 100003 + t); d.qpos[:] = Z["qpos"][t, e]; q0 = d.qpos[qa].copy()
    mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)
    Ro, po, Rp, pp = d.xmat[ob].reshape(3, 3).copy(), d.xpos[ob].copy(), d.site_xmat[site].reshape(3, 3).copy(), d.site_xpos[site].copy()
    Rn, pn = Z["goal_R"][t, e].reshape(3, 3), Z["goal_pos"][t, e]; R0, p0 = Ro.T @ Rp, Ro.T @ (pp - po)
    S = [q0] + [rng[:, 0] + rs.random(7) * (rng[:, 1] - rng[:, 0]) for _ in range(25)]
    K = pn + Z["kpts_e"][e] @ Rn.T
    held = any(ik(Rn @ R0, pn + Rn @ p0, s, K) for s in S)
    n = sum(any(ik(Rn @ g @ R0, pn + Rn @ (g @ p0 + s), q, K) for q in S[:5]) for g, s in GR) if not met or e % 4 == 0 else -1
    f = min(len(Z["qpos"]) - 1, t + 500); d.qpos[:] = Z["qpos"][f, e]; mujoco.mj_kinematics(m, d); p = d.xpos[ob]; q = d.qpos[qa]
    R = d.xmat[ob].reshape(3, 3); ang = np.degrees(np.arccos(np.clip((np.trace(R.T @ Rn) - 1) / 2, -1, 1)))
    return dict(e=int(e), t=int(t), met=bool(met), held=bool(held), grasps=int(n), cm=float(100 * np.linalg.norm(p - pn)), deg=float(ang), z=float(p[2]),
                palm_cm=float(100 * np.linalg.norm(d.site_xpos[site] - p)), margin_deg=np.degrees(np.minimum(q - rng[:, 0], rng[:, 1] - q)).round(1).tolist(), elbow_deg=float(np.degrees(q[3])), goal=np.round(pn, 3).tolist())

if __name__ == "__main__":
    out = {}
    for rec in sys.argv[2:]:
        load(rec); G = Z["goals"].astype(int); T, E = G.shape; info = json.loads((Path(rec) / "record.json").read_text())["episodes"]; X = []; late = 0
        rs = np.random.default_rng(0)
        for e in range(E):
            h = np.flatnonzero(np.diff(G[:, e]) > 0) + 1
            if not len(h): continue
            gap = np.flatnonzero(np.diff(np.r_[h, T]) > 500)         # the first goal that takes over 10 s ends a training episode
            if not len(gap): continue
            k = gap[0]; X.append((e, h[k], False)); late += int(k + 1 < len(h))
            if k: X.append((e, h[rs.integers(k)], True))
        H = [(t, e) for e in range(E) for t in np.flatnonzero(np.diff(G[:, e]) > 0)]; I = tuple(np.array(H).T); pc = lambda v: np.percentile(v, [50, 90, 99, 100]).round(2).tolist()
        print("HIT", Path(rec).name, len(H), "deg", pc(np.degrees(Z["rot"][I])), "kpmax cm", pc(100 * Z["kpmax"][I]), "centre cm", pc(100 * Z["pos"][I]), "keypoints", Z["kpts_e"][0].round(4).tolist(), flush=True)
        with Pool(int(__import__("os").environ.get("REACH_CPUS", 6)), load, (rec,)) as P: R = P.map(case, X, chunksize=2)
        out[Path(rec).name] = R; U, M = [r for r in R if not r["met"]], [r for r in R if r["met"]]; m_ = lambda v: round(float(np.mean(v)), 3)
        drop = [r["z"] < 0.06 and r["palm_cm"] > 12 for r in U]
        print("REACH", Path(rec).name, json.dumps(dict(stuck=len(U), of=E, met_later=late, stuck_held=m_([r["held"] for r in U]), stuck_any=m_([r["held"] or r["grasps"] > 0 for r in U]), stuck_grasps=float(np.median([r["grasps"] for r in U])),
              met_n=len(M), met_held=m_([r["held"] for r in M]), met_any=m_([r["held"] or r["grasps"] > 0 for r in M if r["grasps"] >= 0]), met_grasps=float(np.median([r["grasps"] for r in M if r["grasps"] >= 0])),
              dropped=m_(drop), cm=np.percentile([r["cm"] for r in U], [25, 50, 75]).round(1).tolist(), deg=np.percentile([r["deg"] for r in U], [25, 50, 75]).round(0).tolist(),
              at_limit=m_([min(r["margin_deg"]) < 2 for r in U]), at_limit_joint=np.mean([np.array(r["margin_deg"]) < 2 for r in U], 0).round(2).tolist())), flush=True)
        for r in U:
            if info[r["e"]]["env"] in (0, 13, 187): print("CLIP", info[r["e"]]["env"], json.dumps(r), flush=True)
    Path(sys.argv[1]).write_text(json.dumps(out))
