"""Where are the stalls left? From recordings (tools/record.py) of chained goals, first 20 s, attempts split as in
tools/stat56.py (reached within 10 s / stall / fall). Each stall is described over its last 3 s:
  what is missing   angle ok (<= 15 deg) and farthest keypoint ok (<= 3 cm), and which tool axis the missing turn is about
                    (x long, y, z: the axis with the largest share)
  motion            median tool speed (cm/s) and turn rate (deg/s): still, or moving without getting there
  which goal        first of the episode or a later one; tool kind; goal height above the tool's start and horizontal
                    distance from it
Stall rate per attempt is also given by goal height, goal distance, start angle and tool kind, over all attempts.
  python tools/stallwhere.py REC_DIR [REC_DIR ...]   (one JSON line each)"""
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
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9), np.degrees(a)


def rate(kinds, x, edges):
    out = {}
    for lo, hi in zip(edges[:-1], edges[1:]):
        k = (x >= lo) & (x < hi)
        if k.sum() >= 20:
            out[f"{lo}-{hi}"] = [int(k.sum()), round(float((kinds[k] == "stall").mean()), 4)]
    return out


def one(d):
    d = Path(d)
    z = np.load(d / "record.npz")
    eps = json.loads((d / "record.json").read_text())["episodes"]
    m = mujoco.MjModel.from_binary_path(str(d / "model.mjb"))
    jo = [j for j in range(m.njnt) if m.jnt_bodyid[j] == mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "obj")][0]
    qa, T, dt = m.jnt_qposadr[jo], 1001, 0.02
    G, km = z["goals"][:T], z["kpmax"][:T]
    q = z["qpos"][:T, :, qa:qa + 7].astype(float)
    p, R = q[..., :3], quat_R(q[..., 3:])
    gp, gR = z["goal_pos"][:T].astype(float), z["goal_R"][:T].reshape(T, -1, 3, 3).astype(float)
    N = G.shape[1]
    assert len(eps) == N and all(e["k"] == i for i, e in enumerate(eps)), "episodes not in column order"
    kind_of = np.array([e["kind"] for e in eps])
    ax, ang = axis_angle(np.swapaxes(R, -1, -2) @ gR)                 # missing turn, tool frame
    v = np.zeros(p.shape[:2]); v[1:] = 100 * np.linalg.norm(p[1:] - p[:-1], axis=-1) / dt
    w = np.zeros(p.shape[:2]); w[1:] = axis_angle(np.swapaxes(R[:-1], -1, -2) @ R[1:])[1] / dt
    att, stalls = [], []
    for e in range(N):
        ch = [t for t in range(1, T) if G[t, e] > G[t - 1, e]]
        low = np.flatnonzero(p[:, e, 2] - p[0, e, 2] < -0.05)
        end, last = T - 1, 0
        for t in ch + [2 * T]:
            if t - last >= 500:
                if last + 500 <= T - 1:
                    end = last + 500
                break
            last = t
        fall = int(low[0]) if len(low) and low[0] <= end else None
        for i, (a, c) in enumerate(zip([0] + ch, ch + [None])):
            if a >= T - 1 or (fall is not None and a >= fall):
                break
            if c is not None and c <= end and (fall is None or c <= fall):
                k = "reached"
            elif fall is not None and (c is None or c > fall) and fall - a < 500:
                k = "fall"
            elif a + 500 <= T - 1:
                k = "stall"
            else:
                continue
            s0 = a + 1 if a > 0 else 25
            if s0 >= T:
                continue
            g = gp[s0, e] - p[0, e]
            att.append((k, 100 * g[2], 100 * np.linalg.norm(g[:2]), ang[s0, e], kind_of[e], i))
            if k == "stall":
                W = slice(a + 350, a + 500)
                sh = np.median(np.abs(ax[W, e]), 0)
                stalls.append(dict(angle=float(np.median(ang[W, e])), far=float(100 * np.median(km[W, e])),
                                   axis="xyz"[int(np.argmax(sh))], speed=float(np.median(v[W, e])), turn=float(np.median(w[W, e])),
                                   height=float(100 * (p[W, e, 2].mean() - p[0, e, 2])), first=i == 0, tool=kind_of[e],
                                   gz=float(100 * g[2]), gd=float(100 * np.linalg.norm(g[:2]))))
    K = np.array([a[0] for a in att]); A = np.array([a[1:4] for a in att], float); tools = np.array([a[4] for a in att])
    S = stalls
    cat = {}
    for s in S:
        aok, pok = s["angle"] <= 15, s["far"] <= 3
        c = ("angle and position ok" if aok and pok else "position only" if aok else
             f"angle only, about {s['axis']}" if pok else f"angle and position, about {s['axis']}")
        cat[c] = cat.get(c, 0) + 1
    med = lambda key, sel=lambda s: True: round(float(np.median([s[key] for s in S if sel(s)])), 1) if any(sel(s) for s in S) else None
    out = {"dir": d.name, "attempts": len(K), "stalls": len(S), "stall_rate": round(float((K == "stall").mean()), 4),
           "what_is_missing": dict(sorted(cat.items(), key=lambda x: -x[1])),
           "first_goal_share": round(float(np.mean([s["first"] for s in S])), 3) if S else None,
           "first_goal_share_of_attempts": round(float(np.mean([a[5] == 0 for a in att])), 3),
           "motion": {"speed_cm_s": med("speed"), "turn_deg_s": med("turn"), "still_share": round(float(np.mean([s["speed"] < 2 and s["turn"] < 10 for s in S])), 3) if S else None,
                      "height_cm": med("height")},
           "missing": {"angle": med("angle"), "farthest_cm": med("far")},
           "by_tool": {t: [int((tools == t).sum()), round(float((K[tools == t] == "stall").mean()), 4)] for t in sorted(set(tools))},
           "by_goal_height_cm": rate(K, A[:, 0], [-10, 10, 20, 30, 40, 60]),
           "by_goal_dist_cm": rate(K, A[:, 1], [0, 15, 25, 35, 50, 80]),
           "by_start_angle": rate(K, A[:, 2], [0, 30, 60, 90, 120, 181])}
    return out


if __name__ == "__main__":
    for x in sys.argv[1:]:
        print(json.dumps(one(x)), flush=True)
