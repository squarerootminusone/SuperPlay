"""Why do erasers, goals far off in angle and first goals stall? From recordings (tools/record.py) of chained goals, first
20 s, attempts split as in tools/stat56.py (reached within 10 s / stall / fall). Contacts and the palm frame come from
mj_fwdPosition of each env's own model (the recording's model.mjb with that env's pool object, scene.p2p_model) at the
recorded qpos.
Per attempt: tool kind, first goal or later, start angle (deg), the long-axis share of the missing turn at the start,
tool height above its start, outcome, time to reach; angle left after 1, 2, 5 and 10 s; how much of the turn so far
was made in the hand (tool against palm) and how much by the arm (palm in the world); fingertips on the tool 1 s
after the start; at stalls (last 3 s, 10 samples): missing angle and its axis in the tool frame, farthest keypoint,
fingertips on the tool, other hand links on it, tool on the table.
  python tools/stalldeep.py REC_DIR [REC_DIR ...]   (one JSON line each)"""
import json
import sys
from pathlib import Path

import mujoco
import numpy as np

TIPS = ("rh_ffdistal", "rh_mfdistal", "rh_rfdistal", "rh_lfdistal", "rh_thdistal")


def quat_R(q):
    w, x, y, z = np.moveaxis(q / np.linalg.norm(q, axis=-1, keepdims=True), -1, 0)
    return np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w), 2 * (x * y + z * w), 1 - 2 * (x * x + z * z),
                     2 * (y * z - x * w), 2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1).reshape(q.shape[:-1] + (3, 3))


def axis_angle(M):
    a = np.arccos(np.clip((np.trace(M, axis1=-2, axis2=-1) - 1) / 2, -1, 1))
    v = np.stack([M[..., 2, 1] - M[..., 1, 2], M[..., 0, 2] - M[..., 2, 0], M[..., 1, 0] - M[..., 0, 1]], -1)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9), np.degrees(a)


class Probe:
    """Contacts and the palm frame of one env at given recorded qpos rows."""
    def __init__(self, m):
        self.m = m
        self.d = mujoco.MjData(self.m)
        m = self.m
        bid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)
        self.obj = bid("obj")
        self.tips = [bid(n) for n in TIPS]
        names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or "" for b in range(m.nbody)]
        def chain(x):                                  # x and its ancestors, deepest first
            out = []
            while x > 0:
                out.append(x); x = m.body_parentid[x]
            return out
        common = set.intersection(*(set(chain(t)) for t in self.tips))
        self.palm = next(x for x in chain(self.tips[0]) if x in common)          # deepest common ancestor of the tips
        self.hand = {b for b, n in enumerate(names) if n.startswith("rh_")}
        self.table = {0} | {b for b, n in enumerate(names) if "table" in n}

    def at(self, q):
        m, d = self.m, self.d
        d.qpos[:] = q
        mujoco.mj_fwdPosition(m, d)
        tips, other, table = np.zeros(5, bool), False, False
        for c in d.contact[:d.ncon]:
            if c.dist > 0.002:
                continue
            b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            if self.obj not in (b1, b2):
                continue
            o = b2 if b1 == self.obj else b1
            if o in self.tips:
                tips[self.tips.index(o)] = True
            elif o in self.hand:
                other = True
            elif o in self.table:
                table = True
        return tips, other, table, d.xmat[self.palm].reshape(3, 3).copy()


def one(d):
    d = Path(d)
    z = np.load(d / "record.npz")
    meta = json.loads((d / "record.json").read_text())
    eps = meta["episodes"]
    m0 = mujoco.MjModel.from_binary_path(str(d / "model.mjb"))
    jo = [j for j in range(m0.njnt) if m0.jnt_bodyid[j] == mujoco.mj_name2id(m0, mujoco.mjtObj.mjOBJ_BODY, "obj")][0]
    qa, T = m0.jnt_qposadr[jo], 1001
    G, km = z["goals"][:T], z["kpmax"][:T]
    Q = z["qpos"][:T].astype(float)
    N = G.shape[1]
    assert len(eps) == N and all(e["k"] == i for i, e in enumerate(eps))
    tool = np.array([e["kind"] for e in eps])
    p, R = Q[..., qa:qa + 3], quat_R(Q[..., qa + 3:qa + 7])
    gR = z["goal_R"][:T].reshape(T, -1, 3, 3).astype(float)
    ax, ang = axis_angle(np.swapaxes(R, -1, -2) @ gR)
    zo = 100 * (p[..., 2] - p[0, :, 2])
    A, S = [], []
    from handplay import p2p_objects, scene
    P = p2p_objects.pool(per_type=100, cylinders=True, types=p2p_objects.P2P_TYPES)
    for e in range(N):
        pr = Probe(scene.p2p_model(m0, P, int(eps[e]["oid"])))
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
            stop = c if k == "reached" else (fall if k == "fall" else a + 500)
            left = [float(ang[min(s0 + n, T - 1), e]) if s0 + n < stop else (0.0 if k == "reached" else float("nan"))
                    for n in (50, 100, 250, 500)]
            # turn made so far, split into the palm's turn in the world and the tool's turn in the palm
            t1 = min(stop, T - 1)
            tips1, _, _, P0 = pr.at(Q[s0, e])
            _, _, _, P1 = pr.at(Q[t1, e])
            tipsA = pr.at(Q[min(s0 + 50, T - 1), e])[0]
            rel0, rel1 = P0.T @ R[s0, e], P1.T @ R[t1, e]
            inhand = axis_angle(rel0.T @ rel1)[1]
            palm = axis_angle(P0.T @ P1)[1]
            done = axis_angle(R[s0, e].T @ R[t1, e])[1]
            A.append(dict(kind=k, tool=str(tool[e]), first=i == 0, start=float(ang[s0, e]), long0=float(abs(ax[s0, e, 0])),
                          z0=float(zo[s0, e]), dur=float((c - a) * 0.02) if k == "reached" else None, left=left,
                          inhand=float(inhand), palm=float(palm), turned=float(done), tips1s=int(tipsA.sum())))
            if k == "stall":
                ts = np.linspace(a + 350, a + 499, 10).astype(int)
                pro = [pr.at(Q[t, e]) for t in ts]
                tipm = np.mean([x[0] for x in pro], 0)
                sh = np.median(np.abs(ax[a + 350:a + 500, e]), 0)
                S.append(dict(tool=str(tool[e]), first=i == 0, start=float(ang[s0, e]), angle=float(np.median(ang[a + 350:a + 500, e])),
                              axis=[round(float(x), 2) for x in sh], far=float(100 * np.median(km[a + 350:a + 500, e])),
                              z=float(np.median(zo[a + 350:a + 500, e])), tips=[round(float(x), 2) for x in tipm],
                              ntips=float(np.mean([x[0].sum() for x in pro])), other=float(np.mean([x[1] for x in pro])),
                              table=float(np.mean([x[2] for x in pro])), inhand=float(inhand), palm=float(palm), turned=float(done)))
    return dict(dir=d.name, attempts=A, stalls=S)


if __name__ == "__main__":
    for x in sys.argv[1:]:
        print(json.dumps(one(x)), flush=True)
