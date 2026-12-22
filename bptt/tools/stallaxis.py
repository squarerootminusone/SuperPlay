"""Do stalls happen where the reward cannot rise? From recordings (tools/record.py) of chained goals, first 20 s, attempts
split as in tools/stat56.py: reached (a goal within 10 s), stall (10 s without one), fall (the tool 5 cm below the table).
For each state it computes the turn still missing (tool frame: x is the long axis of the reward's keypoint box) and the
default reward's slopes there: what 1 cm straight towards the goal and 1 deg of turn towards it add to one step's
reward (goal + bonus + far terms; the near payment is a step function with no slope).
  start      at the first step of each attempt: stall share by the long-axis share of the missing turn, in angle bins
  stalls     the last 3 s of each stall, against steps of reached attempts at the same angles (40-70 deg)
  python tools/stallaxis.py REC_DIR [REC_DIR ...]"""
import json
import sys
from pathlib import Path

import mujoco
import numpy as np


def quat_R(q):
    w, x, y, z = np.moveaxis(q / np.linalg.norm(q, axis=-1, keepdims=True), -1, 0)
    return np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w), 2 * (x * y + z * w), 1 - 2 * (x * x + z * z),
                     2 * (y * z - x * w), 2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1).reshape(q.shape[:-1] + (3, 3))


def axis_angle(M):
    a = np.arccos(np.clip((np.trace(M, axis1=-2, axis2=-1) - 1) / 2, -1, 1))
    v = np.stack([M[..., 2, 1] - M[..., 1, 2], M[..., 0, 2] - M[..., 2, 0], M[..., 1, 0] - M[..., 0, 1]], -1)
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, 1e-9), np.degrees(a)


def rodrigues(ax, deg):
    t = np.radians(deg)[..., None, None]
    K = np.zeros(ax.shape[:-1] + (3, 3))
    K[..., 0, 1], K[..., 0, 2], K[..., 1, 0], K[..., 1, 2], K[..., 2, 0], K[..., 2, 1] = -ax[..., 2], ax[..., 1], ax[..., 2], -ax[..., 0], -ax[..., 1], ax[..., 0]
    return np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * K @ K


def reward(dkp):
    return 2 * (1 - np.tanh(dkp / 0.1)) + 1.5 * np.exp(-(dkp / 0.02) ** 2) + 2 * np.maximum(0.6 - dkp, 0)


def dkp_of(p, R, gp, gR, kp):
    a = p[..., None, :] + np.einsum("...ij,kj->...ki", R, kp)
    b = gp[..., None, :] + np.einsum("...ij,kj->...ki", gR, kp)
    return np.linalg.norm(a - b, axis=-1).mean(-1)


def one(d):
    d = Path(d)
    z = np.load(d / "record.npz")
    m = mujoco.MjModel.from_binary_path(str(d / "model.mjb"))
    jo = [j for j in range(m.njnt) if m.jnt_bodyid[j] == mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "obj")][0]
    qa = m.jnt_qposadr[jo]
    T = 1001
    G, kp = z["goals"][:T], np.asarray(z["kpts"], float)            # each array read once: every z[...] decompresses it again
    km, kpm = z["kpmax"][:T], z["kp"][:T]
    p, R = z["qpos"][:T, :, qa:qa + 3].astype(float), quat_R(z["qpos"][:T, :, qa + 3:qa + 7].astype(float))
    gp, gR = z["goal_pos"][:T].astype(float), z["goal_R"][:T].reshape(T, -1, 3, 3).astype(float)
    ax, ang = axis_angle(np.swapaxes(R, -1, -2) @ gR)                  # missing turn in the tool frame
    long = np.abs(ax[..., 0])
    dk = dkp_of(p, R, gp, gR, kp)
    r0 = reward(dk)
    to = gp - p; dist = np.linalg.norm(to, axis=-1, keepdims=True)
    p1 = p + 0.01 * to / np.maximum(dist, 1e-9) * (dist > 0.01) + to * (dist <= 0.01)
    pull_cm = reward(dkp_of(p1, R, gp, gR, kp)) - r0                     # 1 cm towards the goal (or all of it if closer)
    axw = np.einsum("...ij,...j->...i", R, ax)                          # the same axis in the world
    R1 = rodrigues(axw, np.minimum(1.0, ang)) @ R
    pull_deg = reward(dkp_of(p, R1, gp, gR, kp)) - r0                    # 1 deg of the missing turn
    zo = p[..., 2] - p[0, :, 2]
    starts, stalls, reached_steps = [], [], []
    for e in range(G.shape[1]):
        ch = [t for t in range(1, T) if G[t, e] > G[t - 1, e]]
        low = np.flatnonzero(p[:, e, 2] - p[0, e, 2] < -0.05 - 0.0)
        end, last = T - 1, 0
        for t in ch + [2 * T]:
            if t - last >= 500:
                if last + 500 <= T - 1:
                    end = last + 500
                break
            last = t
        fall = int(low[0]) if len(low) and low[0] <= end else None
        for a, c in zip([0] + ch, ch + [None]):
            if a >= T - 1 or (fall is not None and a >= fall):
                break
            if c is not None and c <= end and (fall is None or c <= fall):
                kind = "reached"
            elif fall is not None and (c is None or c > fall) and fall - a < 500:
                kind = "fall"
            elif a + 500 <= T - 1:
                kind = "stall"
            else:
                continue                                                   # cut by the 20 s
            s0 = a + 1 if a > 0 else 25                                    # first step under the new goal (start: after 0.5 s of grasping)
            if s0 >= T:
                continue
            starts.append((kind, ang[s0, e], long[s0, e], 100 * dk[s0, e], pull_cm[s0, e], pull_deg[s0, e], zo[s0, e] > 0.1))
            if kind == "stall":
                w = slice(a + 350, a + 500)
                stalls.append((np.median(ang[w, e]), np.median(long[w, e]), np.median(100 * dk[w, e]), np.median(pull_cm[w, e]), np.median(pull_deg[w, e]),
                               np.median(km[w, e]) * 100))
            if kind == "reached":
                for t in range(a + 1, c):
                    if 40 <= ang[t, e] <= 70:
                        reached_steps.append((ang[t, e], long[t, e], 100 * dk[t, e], pull_cm[t, e], pull_deg[t, e], km[t, e] * 100))
    S = np.array([s[1:] for s in starts], float); K = np.array([s[0] for s in starts])
    out = {"dir": d.name, "check_dkp_vs_recorded_cm": round(float(100 * np.abs(dk[:-1] - kpm[:T - 1]).max()), 4), "attempts": len(K), "share": {k: round(float((K == k).mean()), 3) for k in ("reached", "stall", "fall")}}
    tab = []
    for lo, hi in ((0, 30), (30, 60), (60, 90), (90, 180)):
        sel = (S[:, 0] >= lo) & (S[:, 0] < hi) & S[:, 5].astype(bool)
        for nm, lsel in (("mostly long axis (>0.7)", S[:, 1] > 0.7), ("mixed (0.3-0.7)", (S[:, 1] >= 0.3) & (S[:, 1] <= 0.7)), ("mostly across (<0.3)", S[:, 1] < 0.3)):
            k = sel & lsel
            if k.sum() >= 5:
                tab.append({"angle": f"{lo}-{hi}", "turn": nm, "n": int(k.sum()), "stall": round(float((K[k] == "stall").mean()), 3),
                            "reached": round(float((K[k] == "reached").mean()), 3), "pull_deg": round(float(np.median(S[k, 4])), 4),
                            "pull_cm": round(float(np.median(S[k, 3])), 3)})
    out["start_by_axis"] = tab
    st, rs = np.array(stalls, float).reshape(-1, 6), np.array(reached_steps, float).reshape(-1, 6)
    q = lambda A, i: round(float(np.median(A[:, i])), 4) if len(A) else None
    names = ("angle", "long_share", "dkp_cm", "pull_cm", "pull_deg", "farthest_cm")
    out["stalls_last3s"] = {"n": len(st), **{n: q(st, i) for i, n in enumerate(names)}, "long_share>0.7": round(float((st[:, 1] > 0.7).mean()), 3) if len(st) else None}
    out["reached_40_70deg"] = {"n": len(rs), **{n: q(rs, i) for i, n in enumerate(names)}, "long_share>0.7": round(float((rs[:, 1] > 0.7).mean()), 3) if len(rs) else None}
    return out


if __name__ == "__main__":
    for x in sys.argv[1:]:
        print(json.dumps(one(x)), flush=True)
