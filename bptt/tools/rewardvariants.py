"""Do the reward variants make sense, in the stalls and in general? On recordings (tools/record.py) of the default, first
20 s, the pose part of each variant's reward (goal + bonus + far + near, plus rot where it has one; reach, lift and the
speed terms are the same in all) is computed in numpy for:
  default   the box keypoints of the goal test (task defaults)
  rot       + w_rot 1 x (1 - tanh(sin(angle/2) / sin(22.5 deg)))
  nearrot   + 30 x the step's change of g, g = exp(-((angle - 15) / 30)^2) beyond 15 deg (1 within) while the farthest box
            keypoint is in the zone (its per-step and scale numbers here count 30 x g, which a step is not paid)
  sphere6   goal, bonus and far on 6 keypoints at +-r on the tool axes, r = half the handle's length
  sphere12  those and 6 more at r / 2
Reported per variant:
  stalls / reached_40_70: at the last 3 s of each stall and at steps of reached attempts 40-70 deg off: the reward per
            step, what 1 deg more of the missing turn adds, what 1 cm straight towards the goal adds
  path:     from those states straight to the goal (position and the missing turn together, 24 points): share of paths on
            which the reward never drops by more than 0.01, and the worst drop
  scale:    mean pose reward per step over all recorded steps, and its spread across steps
  python tools/rewardvariants.py REC_DIR [REC_DIR ...]"""
import json
import math
import sys
from pathlib import Path

import mujoco
import numpy as np

KP = 0.75 * np.array([0.141, 0.03025, 0.0271]) * np.array([[1, 1, 1], [1, 1, -1], [-1, -1, 1], [-1, -1, -1]])
SPH = np.concatenate([np.eye(3), -np.eye(3)])
TOL, ROT_TOL = 0.02, 15.0


def quat_R(q):
    w, x, y, z = np.moveaxis(q / np.linalg.norm(q, axis=-1, keepdims=True), -1, 0)
    return np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w), 2 * (x * y + z * w), 1 - 2 * (x * x + z * z),
                     2 * (y * z - x * w), 2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1).reshape(q.shape[:-1] + (3, 3))


def rodrigues(ax, rad):
    t = np.asarray(rad)[..., None, None]
    K = np.zeros(ax.shape[:-1] + (3, 3))
    K[..., 0, 1], K[..., 0, 2], K[..., 1, 0], K[..., 1, 2], K[..., 2, 0], K[..., 2, 1] = -ax[..., 2], ax[..., 1], ax[..., 2], -ax[..., 0], -ax[..., 1], ax[..., 0]
    return np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * K @ K


def dists(p, R, gp, G, K):
    """(..., n) distances of keypoints K (..., n, 3) or (n, 3) to their goal places."""
    return np.linalg.norm((p - gp)[..., None, :] + np.einsum("...ij,...kj->...ki", R - G, np.broadcast_to(K, R.shape[:-2] + K.shape[-2:])), axis=-1)


def variants(p, R, gp, G, r):
    """{name: pose reward} at poses p (..., 3), R (..., 3, 3); r (...,) sphere radius."""
    db = dists(p, R, gp, G, KP)
    dmax, dkp = db.max(-1), db.mean(-1)
    tr = np.einsum("...ij,...ij->...", R, G)
    ang = np.degrees(np.arccos(np.clip((tr - 1) / 2, -1, 1)))
    kin = dmax <= 1.5 * TOL
    near = 30.0 * (kin & (ang <= ROT_TOL))
    lv = lambda d: 2 * (1 - np.tanh(d / 0.1)) + 1.5 * np.exp(-(d / 0.02) ** 2) + 2 * np.maximum(0.6 - d, 0)
    base = lv(dkp)
    sh = np.sqrt(np.maximum((3 - tr) / 4, 0) + 1e-6)
    # nearrot pays the step's change of g = kin x exp(-((angle - 15) / 30)^2); as a per-state quantity (paths, pulls,
    # the change from one state to the next) it adds 30 x g, whose differences are what a step is paid
    out = {"default": base + near, "rot": base + near + (1 - np.tanh(sh / math.sin(math.radians(22.5)))),
           "nearrot": base + near + 30.0 * kin * np.exp(-(np.maximum(ang - ROT_TOL, 0) / 30.0) ** 2)}
    for nm, K in (("sphere6", SPH), ("sphere12", np.concatenate([SPH, 0.5 * SPH]))):
        k = r[..., None, None] * K
        out[nm] = lv(dists(p, R, gp, G, k).mean(-1)) + near
    return out, ang


def one(d, scales):
    d = Path(d)
    z = np.load(d / "record.npz")
    meta = json.loads((d / "record.json").read_text())
    m = mujoco.MjModel.from_binary_path(str(d / "model.mjb"))
    jo = [j for j in range(m.njnt) if m.jnt_bodyid[j] == mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "obj")][0]
    qa, T = m.jnt_qposadr[jo], 1001
    q = z["qpos"][:T, :, qa:qa + 7].astype(float)
    G_, kpmax = z["goals"][:T], z["kpmax"][:T]
    p, R = q[..., :3], quat_R(q[..., 3:])
    gp, G = z["goal_pos"][:T].astype(float), z["goal_R"][:T].reshape(T, -1, 3, 3).astype(float)
    oid = np.array([e["oid"] for e in meta["episodes"]])
    r = np.broadcast_to(0.02 * scales[oid, 0], p.shape[:2])
    V, ang = variants(p, R, gp, G, r)
    # the missing turn as a world axis: G = rodrigues(axw, ang) @ R
    M = G @ np.swapaxes(R, -1, -2)
    v = np.stack([M[..., 2, 1] - M[..., 1, 2], M[..., 0, 2] - M[..., 2, 0], M[..., 1, 0] - M[..., 0, 1]], -1)
    axw = v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)
    # states: stall ends and reached steps at 40-70 deg (as tools/stallaxis.py)
    zo = p[..., 2] - p[0, :, 2]
    sel = {"stalls": [], "reached_40_70": []}
    for e in range(G_.shape[1]):
        ch = [t for t in range(1, T) if G_[t, e] > G_[t - 1, e]]
        low = np.flatnonzero(zo[:, e] < -0.05)
        end, last = T - 1, 0
        for t in ch + [2 * T]:
            if t - last >= 500:
                if last + 500 <= T - 1:
                    end = last + 500
                break
            last = t
        fall = int(low[0]) if len(low) and low[0] <= end else None
        for a, c in zip([0] + ch, ch + [None]):
            if c is not None and c <= end and (fall is None or c <= fall):
                sel["reached_40_70"] += [(t, e) for t in range(a + 1, c) if 40 <= ang[t, e] <= 70]
            elif c is None and end == last + 500 and (fall is None or fall > end) and a == last:
                sel["stalls"] += [(t, e) for t in range(a + 350, a + 500)]
    rng = np.random.default_rng(0)
    out = {"dir": d.name}
    for nm, idx in sel.items():
        idx = np.array(idx)
        if not len(idx):
            out[nm] = {"n": 0}
            continue
        if len(idx) > 4000:
            idx = idx[rng.choice(len(idx), 4000, replace=False)]
        t, e = idx[:, 0], idx[:, 1]
        P, Rr, GP, GG, rr, A, AX = p[t, e], R[t, e], gp[t, e], G[t, e], r[t, e], ang[t, e], axw[t, e]
        V0, _ = variants(P, Rr, GP, GG, rr)
        Vd, _ = variants(P, rodrigues(AX, np.radians(np.minimum(1.0, A))) @ Rr, GP, GG, rr)
        to = GP - P; dist = np.linalg.norm(to, axis=-1, keepdims=True)
        Vc, _ = variants(P + np.where(dist > 0.01, 0.01 * to / np.maximum(dist, 1e-9), to), Rr, GP, GG, rr)
        # straight paths to the goal: 24 points, position and the missing turn together
        us = np.linspace(0, 1, 24)
        path = {k: [] for k in V0}
        for u in us:
            Vu, _ = variants(P + u * to, rodrigues(AX, np.radians(u * A)) @ Rr, GP, GG, rr)
            for k in Vu:
                path[k].append(Vu[k])
        res = {"n": int(len(idx)), "angle": round(float(np.median(A)), 1), "radius_cm": round(float(100 * np.median(rr)), 1)}
        for k in V0:
            pk = np.stack(path[k], -1)
            drop = np.max(np.maximum.accumulate(pk, -1) - pk, -1)
            res[k] = {"per_step": round(float(np.median(V0[k])), 3), "per_deg": round(float(np.median(Vd[k] - V0[k])), 4),
                      "per_cm": round(float(np.median(Vc[k] - V0[k])), 4), "paths_rising": round(float((drop < 0.01).mean()), 3),
                      "worst_drop": round(float(drop.max()), 3), "goal_minus_here": round(float(np.median(pk[:, -1] - pk[:, 0])), 2)}
        out[nm] = res
    out["scale"] = {k: [round(float(v.mean()), 2), round(float(v.std()), 2)] for k, v in V.items()}
    out["scale"]["nearrot"] = out["scale"]["default"]           # a step is paid the change of 30 x g, which sums to nothing while holding
    return out


def hover():
    """Holding still at the goal position rolled a fixed angle about the long axis (r 6 cm): reward per step. A step of
    nearrot pays only the change of 30 x g, so holding earns what the default pays there."""
    gp, G = np.zeros((1, 3)), np.eye(3)[None]
    out = {}
    for deg in (10, 16, 25, 45, 60):
        R = rodrigues(np.array([[1.0, 0, 0]]), np.radians([deg])) @ G
        V, _ = variants(gp, R, gp, G, np.array([0.06]))
        out[f"{deg} deg"] = {k: round(float(v[0]), 2) for k, v in V.items() if k != "nearrot"}
    out["note"] = "nearrot holding = default holding"
    return out


if __name__ == "__main__":
    from handplay import p2p_objects
    P = p2p_objects.pool(per_type=100, cylinders=True, types=p2p_objects.P2P_TYPES)
    scales = np.asarray(P["scale"], float)
    print(json.dumps({"hover": hover()}), flush=True)
    for x in sys.argv[1:]:
        print(json.dumps(one(x, scales)), flush=True)
