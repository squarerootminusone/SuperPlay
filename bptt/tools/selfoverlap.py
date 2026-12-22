"""How far the hand's own parts overlap in a recorded policy (the scene has self-collision off).

Turns on contacts between the hand's collision geoms in a copy of the model, replays each recorded frame's joint
angles (kinematics only, no stepping) and reads the depth of every hand-hand contact. Parent-child pairs are skipped
as MuJoCo skips them. Pairs that already touch in the open hand (all hand joints 0) are reported apart.

    python selfoverlap.py nm   REC_DIR            (tools/record.py output: record.npz + model_e<k>.mjb)
    python selfoverlap.py isaac CLIPS_DIR MODEL   (p2prender clips.npz/clips.json, joint angles by name; MODEL = one
                                                   of our Sharpa + iiwa .mjb files for the shapes)
    add --mesh to use the visual meshes (convex hulls) in place of the collision shapes (needs model_vis.mjb)
"""
import json
import sys
from pathlib import Path

import mujoco
import numpy as np

FINGERS = ("thumb", "index", "middle", "ring", "pinky")


def part(name):
    return next((f for f in FINGERS if f in name), "palm")


def prepare(m, mesh):
    """Model copy with hand-hand contacts on; returns (model, hand geom ids, hand joint ids)."""
    hj = [j for j in range(m.njnt) if mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j).startswith("left_")]
    hb = {m.jnt_bodyid[j] for j in hj}
    root = min(hb, key=lambda b: b)                      # the lowest-numbered jointed hand body's parent = the palm
    root = m.body_parentid[root]
    sub = {b for b in range(m.nbody) if _under(m, b, root)}
    if mesh:
        hg = [g for g in range(m.ngeom) if m.geom_bodyid[g] in sub and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH]
        off = [g for g in range(m.ngeom) if g not in set(hg)]
        m.geom_contype[off] = 0
        m.geom_conaffinity[off] = 0
    else:
        hg = [g for g in range(m.ngeom) if m.geom_bodyid[g] in sub and m.geom_contype[g]]
    m.geom_contype[hg] = 1
    m.geom_conaffinity[hg] = 1
    bs = np.unique(m.geom_bodyid[hg])                    # the broad phase also filters by the compiled body masks
    m.body_contype[bs] |= 1
    m.body_conaffinity[bs] |= 1
    m.geom_margin[hg] = 0
    m.geom_gap[hg] = 0
    m.opt.disableflags &= ~int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
    return m, np.array(hg), hj


def _under(m, b, root):
    while b > 0:
        if b == root:
            return True
        b = m.body_parentid[b]
    return False


def depths(m, d, hgs):
    """{(g1, g2): depth m} for hand-hand contacts at the current qpos."""
    mujoco.mj_fwdPosition(m, d)
    out = {}
    for c in d.contact[:d.ncon]:
        if c.geom1 in hgs and c.geom2 in hgs and c.dist < 0:
            k = (min(c.geom1, c.geom2), max(c.geom1, c.geom2))
            out[k] = max(out.get(k, 0.0), -c.dist)
    return out


def run(frames_by_ep, m, mesh):
    m, hg, hj = prepare(m, mesh)
    hgs = set(hg.tolist())
    d = mujoco.MjData(m)
    d.qpos[:] = m.qpos0
    for j in hj:                                         # open hand: 0, or the nearest end of the joint range
        d.qpos[m.jnt_qposadr[j]] = np.clip(0.0, *m.jnt_range[j]) if m.jnt_limited[j] else 0.0
    rest = depths(m, d, hgs)
    gname = lambda g: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g])
    rest_named = {f"{gname(a)} / {gname(b)}": v * 1e3 for (a, b), v in rest.items()}
    per_frame, per_ep, pairs = [], [], {}
    for k, setq in frames_by_ep:
        ep = []
        for f in setq(m, d):
            # a pair that already overlaps in the open hand counts only past its open-hand depth
            dd = {p: v - rest.get(p, 0.0) for p, v in depths(m, d, hgs).items()}
            dd = {p: v for p, v in dd.items() if v > 0}
            mx = max(dd.values(), default=0.0)
            ep.append(mx)
            fk = {}
            for p, v in dd.items():
                key = " / ".join(sorted((part(gname(p[0])), part(gname(p[1])))))
                fk[key] = max(fk.get(key, 0.0), v)
            for key, v in fk.items():                    # once per frame and pair of parts
                s = pairs.setdefault(key, [0, 0.0, 0.0])
                s[0] += 1
                s[1] += v
                s[2] = max(s[2], v)
        per_frame += ep
        ep = np.array(ep)
        per_ep.append(dict(k=k, frames=len(ep), share=float((ep > 0).mean()), mean_mm=float(ep.mean() * 1e3),
                           mean_when_mm=float(ep[ep > 0].mean() * 1e3) if (ep > 0).any() else 0.0,
                           max_mm=float(ep.max() * 1e3)))
    x = np.array(per_frame)
    on = x[x > 0]
    nf = len(x)
    summ = dict(frames=nf, episodes=len(per_ep), hand_geoms=len(hg), rest_pairs=rest_named,
                rest_max_mm=float(max(rest.values(), default=0) * 1e3),
                share_frames=float((x > 0).mean()), share_over_1mm=float((x > 1e-3).mean()),
                share_over_5mm=float((x > 5e-3).mean()),
                mean_deepest_mm=float(x.mean() * 1e3), mean_deepest_when_mm=float(on.mean() * 1e3) if len(on) else 0,
                median_deepest_when_mm=float(np.median(on) * 1e3) if len(on) else 0,
                p95_deepest_mm=float(np.percentile(x, 95) * 1e3), max_mm=float(x.max() * 1e3),
                pairs={k: dict(frames_share=v[0] / nf, mean_mm=v[1] / v[0] * 1e3, max_mm=v[2] * 1e3)
                       for k, v in sorted(pairs.items(), key=lambda kv: -kv[1][0])})
    return summ, per_ep


def main():
    mode, src = sys.argv[1], Path(sys.argv[2])
    mesh = "--mesh" in sys.argv
    if mode == "nm":
        z = np.load(src / "record.npz")
        qpos = z["qpos"]                                       # (frames, episodes, nq)
        mpath = src / ("model_vis.mjb" if mesh else "model_e0.mjb")
        m = mujoco.MjModel.from_binary_path(str(mpath))

        def gen(k):
            def setq(m, d):
                for f in range(qpos.shape[0]):
                    d.qpos[:] = qpos[f, k]
                    yield f
            return setq
        eps = [(k, gen(k)) for k in range(qpos.shape[1])]
    else:
        z = np.load(src / "clips.npz")
        names = json.loads((src / "clips.json").read_text())["joint_names"]
        m = mujoco.MjModel.from_binary_path(sys.argv[3])
        adr = [m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in names]
        assert min(adr) >= 0, "joint names differ"

        def gen(q):
            def setq(m, d):
                d.qpos[:] = m.qpos0
                for f in range(q.shape[0]):
                    d.qpos[adr] = q[f]
                    yield f
            return setq
        ks = sorted(int(k[1:-2]) for k in z.files if k.endswith("_q"))
        eps = [(k, gen(z[f"c{k}_q"])) for k in ks]
    summ, per_ep = run(eps, m, mesh)
    summ["mode"], summ["src"], summ["shapes"] = mode, str(src), "visual meshes (convex hulls)" if mesh else "collision"
    print(json.dumps(summ, indent=1))
    print(json.dumps(per_ep))


if __name__ == "__main__":
    main()
