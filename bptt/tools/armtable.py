"""Does the arm hit the table in the episodes without a goal? From a recording (tools/record.py rollout), every control
step of every world in its first 20 s is put through MuJoCo C (mj_forward at the recorded qpos, the world's own
model_e<k>.mjb) and its touching contacts (dist <= 0) sorted into: arm link with the table, hand (palm or finger) with
the table, tool with the table. Arm bodies are the hand root's ancestors (base, link1-link7); hand bodies its subtree.
Episodes are scored by Play2Perfect's rule as in tools/stat56.py: an episode ends when the tool drops 5 cm below its
start height or 10 s pass without a goal; zero-goal episodes are those that end before their first goal.
Reports, for zero-goal and goal-reaching worlds: share with any arm-table contact (up to the episode's end and over the
whole 20 s), its first time, contact steps, deepest penetration, and the tool kind.
  python tools/armtable.py REC_DIR [--procs 64] [--hand left_hand_C_MC]"""
import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import mujoco
import numpy as np

G = {}


def bodies(m, hand):
    names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or "" for b in range(m.nbody)]
    h = names.index(hand)
    arm, b = set(), m.body_parentid[h]
    while b != 0:
        arm.add(b)
        b = m.body_parentid[b]
    hand_b = {b for b in range(m.nbody) if b == h or any(p == h for p in anc(m, b))}
    table_g = {g for g in range(m.ngeom) if m.geom_bodyid[g] == 0}
    return names, arm, hand_b, table_g


def anc(m, b):
    while b != 0:
        b = m.body_parentid[b]
        yield b


def scan(args):
    path, q, hand = args
    m = mujoco.MjModel.from_binary_path(path)
    d = mujoco.MjData(m)
    _, arm, hand_b, table_g = bodies(m, hand)
    obj = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "obj")
    out = np.zeros((len(q), 5), np.float32)          # arm-table, hand-table, tool-table, deepest arm-table pen (m), tool z
    for i, x in enumerate(q):
        d.qpos[:] = x
        mujoco.mj_forward(m, d)
        out[i, 4] = d.xpos[obj, 2]
        for c in range(d.ncon):
            con = d.contact[c]
            if con.dist > 0:
                continue
            g1, g2 = con.geom1, con.geom2
            if g1 in table_g:
                g1, g2 = g2, g1
            elif g2 not in table_g:
                continue
            b = m.geom_bodyid[g1]
            if b == obj:
                out[i, 2] = 1
            elif b in arm:
                out[i, 0] = 1
                out[i, 3] = max(out[i, 3], -con.dist)
            elif b in hand_b:
                out[i, 1] = 1
    return out


def p2p_end(goals, z, T):
    """Play2Perfect's rule (tools/stat56.py): end at a 5 cm drop or after 10 s (500 steps) without a goal."""
    ch = [t for t in range(1, T) if goals[t] > goals[t - 1]]
    end, last, kind = T - 1, 0, "running"
    for t in ch + [10 ** 9]:
        if t - last >= 500:
            if last + 500 <= T - 1:
                end, kind = last + 500, "timeout"
            break
        last = t
    low = np.flatnonzero(z < -.05)
    if len(low) and low[0] <= end:
        end, kind = int(low[0]), "fall"
    return end, kind, len([t for t in ch if t <= end])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rec")
    ap.add_argument("--procs", type=int, default=64)
    ap.add_argument("--hand", default="left_hand_C_MC")
    a = ap.parse_args()
    d = Path(a.rec)
    m = mujoco.MjModel.from_binary_path(str(d / "model.mjb"))
    names, arm, hand_b, table_g = bodies(m, a.hand)
    z = np.load(d / "record.npz")
    meta = json.loads((d / "record.json").read_text())
    eps, dt = meta["episodes"], meta["dt"]
    T = min(z["qpos"].shape[0], int(round(20 / dt)) + 1)
    q, goals = z["qpos"][:T], z["goals"][:T]
    N = q.shape[1]
    model = lambda e: str(d / f"model_e{eps[e]['env']}.mjb") if (d / f"model_e{eps[e]['env']}.mjb").exists() else str(d / "model.mjb")
    with Pool(a.procs) as P:
        res = P.map(scan, [(model(e), q[:, e].astype(np.float64), a.hand) for e in range(N)], chunksize=1)
    ends = []
    for e in range(N):
        zo = res[e][:, 4] - res[e][0, 4]
        ends.append(p2p_end(goals[:, e], zo, T))
    zero = np.array([g == 0 for _, _, g in ends])

    def row(e):
        r = res[e]
        end = ends[e][0]
        hit_ep = np.flatnonzero(r[:end + 1, 0])
        hit_20 = np.flatnonzero(r[:, 0])
        return dict(e=int(e), kind=eps[e]["kind"], end=ends[e][1], end_s=round(end * dt, 2), goals_p2p=ends[e][2],
                    goals_20s=int(goals[-1, e]), arm_ep=bool(len(hit_ep)), arm_20s=bool(len(hit_20)),
                    first_s=round(float(hit_20[0] * dt), 2) if len(hit_20) else None, arm_steps_ep=int(len(hit_ep)),
                    arm_steps_20s=int(len(hit_20)), pen_mm=round(float(1000 * r[:, 3].max()), 1),
                    hand_steps_ep=int(r[:end + 1, 1].sum()), tool_steps_ep=int(r[:end + 1, 2].sum()))

    def summ(sel, rows=True):
        rs = [row(e) for e in np.flatnonzero(sel)]
        n = max(len(rs), 1)
        o = dict(n=len(rs), arm_share_ep=round(sum(r["arm_ep"] for r in rs) / n, 3),
                 arm_share_20s=round(sum(r["arm_20s"] for r in rs) / n, 3),
                 hand_share_ep=round(sum(r["hand_steps_ep"] > 0 for r in rs) / n, 3))
        if rows:
            o["rows"] = rs
        return o
    out = {"dir": str(d), "update": meta.get("update"), "envs": N, "steps": T,
           "arm_bodies": [names[b] for b in sorted(arm)], "hand_bodies": len(hand_b), "table_geoms": len(table_g),
           "zero_goal_p2p": summ(zero), "goal_p2p": summ(~zero, rows=False),
           "zero_goal_20s_raw": summ(goals[-1] == 0, rows=False)}
    print(json.dumps(out))


if __name__ == "__main__":
    main()
