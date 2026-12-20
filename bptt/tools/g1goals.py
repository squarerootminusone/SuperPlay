"""Goal chains of two-hand play on the G1 (handplay.g1goals), drawn in numpy from a reach map, with statistics and a
JSON of sample chains for the task page:

  python tools/g1goals.py --reach out/reach_main.npz --out out/g1goals.json [--chains 200] [--p_cross 0.5]

Per object kind, `chains` objects of the pool (in turn), each from a start on the table: a pose the hands can hold
(ball, bigbox, bar) or, for a tool, a spot where one palm reaches its handle facing down 3 cm above it, only one hand
reaches, and the handle points back toward that hand (handplay.g1goals.handle_ok; so that the first cross-zone goal asks
for a handover). Then 50 goals: Play2Perfect's steps, and for tools with
probability p_cross a goal in the other hand's zone."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from handplay import g1, g1goals as gg, two_hand_objects as tho  # noqa: E402


def quat(R):
    """(w, x, y, z) of a rotation matrix."""
    w = np.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = np.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2
    y = np.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2
    z = np.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2
    x, y, z = np.copysign(x, R[2, 1] - R[1, 2]), np.copysign(y, R[0, 2] - R[2, 0]), np.copysign(z, R[1, 0] - R[0, 1])
    q = np.array([w, x, y, z])
    return q / np.linalg.norm(q)


def yaw_R(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def start(reach, P, k, kind, rng, tries=400):
    """A start pose on the table for object k (pos, R) and whether it satisfies the kind's rule."""
    sz = gg.sizes(P)[k]
    lo, hi = np.array(gg.VOL_LO[:2]), np.array(gg.VOL_HI[:2])
    down = np.array([0.0, 0.0, -1.0])
    best = None
    # the footprint stays on the table, 1.5 cm in from the rim: half extents in the table plane after the yaw
    half = np.array([P["box"][k][0] if not P["cyl"][k] else P["cyl_size"][k][1] + P["cyl_size"][k][0],
                     P["box"][k][1] if not P["cyl"][k] else P["cyl_size"][k][0]])
    reach_x = float(P["head_x"][k] + P["head"][k][0]) if P["head_on"][k] else 0.0
    half[0] = max(half[0], reach_x)
    room = np.array([g1.TABLE["half_x"], g1.TABLE["half_y"]]) - 0.015
    for _ in range(tries):
        yaw = rng.uniform(-np.pi, np.pi)
        R = yaw_R(yaw)
        ext = np.abs(R[:2, :2]) @ half
        if (ext >= room).any():
            continue
        xy = rng.uniform(-(room - ext), room - ext)
        p = np.array([xy[0], xy[1], float(P["rest_z"][k])])
        if kind == tho.KINDS.index("tool"):
            grip = p - gg.GRIP * sz[0] * sz[1] * R[:, 0]
            q = grip + np.array([0, 0, 0.03])
            lf = bool(reach.ok("left", q[None], down[None])[0])
            rt = bool(reach.ok("right", q[None], down[None])[0])
            side = "left" if lf else "right"            # exactly one hand reaches its handle palm down, and the
            good = lf != rt and bool(gg.handle_ok(side, grip[None], R[None], sz[1:2])[0])   # handle points to it
        else:
            good = bool(gg.holdable(reach, np.array([kind]), p[None], R[None], sz[None])[0])
        if good:
            return p, R, True
        best = best or (p, R)
    if best is None:
        return np.array([0.0, 0.0, float(P['rest_z'][k])]), yaw_R(0.0), False
    return best[0], best[1], False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reach", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--chains", type=int, default=200)
    ap.add_argument("--goals", type=int, default=50)
    ap.add_argument("--p_cross", type=float, default=0.5)
    ap.add_argument("--keep", type=int, default=6, help="sample chains per kind written to the JSON")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--zone_w", type=float, default=None,
                    help="balls and boxes: draw weight of the one-hand zones (default handplay.g1goals.ZONE_W)")
    a = ap.parse_args()
    reach = gg.Reach(a.reach)
    P = tho.pool()
    S = gg.sizes(P)
    rng = np.random.RandomState(a.seed)
    out = dict(reach=reach.meta, vol=[gg.VOL_LO, gg.VOL_HI], p_cross=a.p_cross, kinds={})
    for kind, name in enumerate(tho.KINDS):
        ks = np.flatnonzero(P["kind"] == kind)
        if not len(ks):                   # a kind the pool leaves out (bars by default)
            continue
        st = dict(handle_out=0, head_goals=0, starts_ok=0, goals=0, held=0, cross=0, zone=[0, 0, 0, 0], step_m=[], turn_deg=[], handover_goals=0)
        sample = []
        for c in range(a.chains):
            k = int(ks[c % len(ks)])
            p0, R0, ok = start(reach, P, k, kind, rng)
            st["starts_ok"] += ok
            pc = a.p_cross if name == "tool" else 0.0
            zw = None if a.zone_w is None or name == "tool" else (1.0, a.zone_w, a.zone_w, 1.0)
            gp, gR, z, cr, held = gg.chain(reach, kind, S[k], p0, R0, a.goals, rng, p_cross=pc, zone_w=zw)
            if name == "tool" and S[k][1] > 0.5:        # handle pointing away from the robot (from the pelvis)
                h = -gR[:, :, 0]
                st["handle_out"] += int((np.sum(h[:, :2] * (gp[:, :2] - [g1.ROBOT_X, 0.0]), 1) > 0).sum())
                st["head_goals"] += len(gp)
            st["goals"] += len(gp)
            st["held"] += int(held.sum())
            st["cross"] += int(cr.sum())
            for zz in z:
                st["zone"][zz] += 1
            prev_p, prev_R, prev_z = np.r_[[p0], gp[:-1]], np.r_[[R0], gR[:-1]], np.r_[[int(reach.zone(p0[None])[0])], z[:-1]]
            st["step_m"] += list(np.linalg.norm(gp - prev_p, axis=1))
            tr = np.einsum("nij,nij->n", gR, prev_R)
            st["turn_deg"] += list(np.degrees(np.arccos(np.clip((tr - 1) / 2, -1, 1))))
            st["handover_goals"] += int(((prev_z == 1) & (z == 2) | (prev_z == 2) & (z == 1)).sum())
            if c < a.keep:
                sample.append(dict(k=k, size=[round(float(x), 4) for x in S[k]], mass=round(float(P["mass"][k]), 3),
                                   start=dict(pos=[round(float(x), 4) for x in p0], quat=[round(float(x), 5) for x in quat(R0)], ok=ok),
                                   pos=np.round(gp, 4).tolist(), quat=[np.round(quat(R), 5).tolist() for R in gR],
                                   zone=z.tolist(), cross=cr.tolist(), held=held.tolist()))
        n = max(st["goals"], 1)
        summ = dict(chains=a.chains, starts_ok=st["starts_ok"] / a.chains, held=st["held"] / n, cross=st["cross"] / n,
                    zone={k: st["zone"][i] / n for i, k in enumerate(("none", "left_only", "right_only", "both"))},
                    handovers_per_chain=st["handover_goals"] / a.chains,
                    handle_out=st["handle_out"] / max(st["head_goals"], 1),
                    step_m=[round(float(np.percentile(st["step_m"], q)), 3) for q in (10, 50, 90)],
                    turn_deg=[round(float(np.percentile(st["turn_deg"], q)), 1) for q in (10, 50, 90)])
        out["kinds"][name] = dict(summary=summ, chains=sample)
        print(name, json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in summ.items()}), flush=True)
    Path(a.out).write_text(json.dumps(out))
    print("G1GOALS_DONE", flush=True)


if __name__ == "__main__":
    main()
