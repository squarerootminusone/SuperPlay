"""How far the hand goes into the object and the table in a recording (tools/record.py output): its visual meshes
(convex hulls) and its collision shapes, per frame the deepest, with each episode's own object.

    python outpen.py REC_DIR [REC_DIR ...] [--every 3]
"""
import argparse
import dataclasses
import json
import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from handplay import scene  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("recs", nargs="+")
    ap.add_argument("--every", type=int, default=3)
    a = ap.parse_args()
    for r in a.recs:
        rec = Path(r)
        from nablapo.config import resolve
        from handplay.env import HandPlay
        rj = json.loads((rec / "record.json").read_text())
        cfg = resolve(Path(rj["run"]) / "config.resolved.toml").config
        sp = HandPlay(cfg.task)
        m0 = mujoco.MjModel.from_xml_string(sp.visual_xml())
        z = np.load(rec / "record.npz")
        Q = z["qpos"]
        res = {}
        for kind in ("mesh", "shape"):
            deep, where = [], []
            for k in range(Q.shape[1]):
                m = scene.p2p_model(m0, sp.pool, int(rj["episodes"][k]["oid"]))
                hand = np.array([mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g]).startswith("left_")
                                 for g in range(m.ngeom)])
                mesh = (m.geom_type == mujoco.mjtGeom.mjGEOM_MESH) & np.array(  # (the wrist mount is not the hand)
                    [m.geom_dataid[g] < 0 or mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_MESH, m.geom_dataid[g]) not in ("sharpa_mount",) and not mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_MESH, m.geom_dataid[g]).endswith("_hull")
                     for g in range(m.ngeom)])
                pick = hand & (mesh if kind == "mesh" else (~mesh & (m.geom_contype > 0)))
                world = np.zeros(m.ngeom, bool)
                for n in ("table", "obj_handle", "obj_hcyl", "obj_head"):
                    g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n)
                    if g >= 0 and (m.geom_contype[g] or m.geom_conaffinity[g]):
                        world[g] = True
                m.geom_contype[:] = 0
                m.geom_conaffinity[:] = 0
                m.geom_contype[pick] = 1
                m.geom_conaffinity[world] = 1
                m.geom_margin[:] = 0
                m.geom_gap[:] = 0
                m.body_contype[:] = 0
                m.body_conaffinity[:] = 0
                m.body_contype[np.unique(m.geom_bodyid[pick])] = 1
                m.body_conaffinity[np.unique(m.geom_bodyid[world])] = 1
                m.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_MIDPHASE)
                d = mujoco.MjData(m)
                for f in range(0, Q.shape[0], a.every):
                    d.qpos[:] = Q[f, k]
                    mujoco.mj_fwdPosition(m, d)
                    v, w = 0.0, None
                    for c in d.contact[:d.ncon]:
                        if pick[c.geom1] != pick[c.geom2] and (world[c.geom1] or world[c.geom2]) and c.dist < 0:
                            if -c.dist > v:
                                v, w = -c.dist, (c.geom1, c.geom2)
                    deep.append(v)
                    if w:
                        nm = lambda g: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or \
                            mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g])
                        where.append((v, k, f, nm(w[0]), nm(w[1])))
            x = np.array(deep)
            res[kind] = dict(frames=len(x), share=float((x > 5e-4).mean()), mean_mm=float(x.mean() * 1e3),
                             when_mm=float(x[x > 5e-4].mean() * 1e3) if (x > 5e-4).any() else 0.0,
                             p99_mm=float(np.percentile(x, 99) * 1e3), max_mm=float(x.max() * 1e3))
            where.sort(reverse=True)
            res[kind]["deepest"] = [(round(v * 1e3, 2), k, f, g1, g2) for v, k, f, g1, g2 in where[:4]]
        print(rec.name, json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
