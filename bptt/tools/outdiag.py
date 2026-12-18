"""Per hand body: how deep its visual mesh and its contact shapes go into the object and the table in a recording.
Mesh deep but shape shallow: the shapes do not cover the mesh; both deep: the contact gives (softness, impacts).

    python outdiag.py REC_DIR [--every 6]
"""
import argparse
import json
import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from handplay import scene  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rec")
    ap.add_argument("--every", type=int, default=6)
    a = ap.parse_args()
    rec = Path(a.rec)
    from nablapo.config import resolve
    from handplay.env import HandPlay
    rj = json.loads((rec / "record.json").read_text())
    cfg = resolve(Path(rj["run"]) / "config.resolved.toml").config
    sp = HandPlay(cfg.task)
    m0 = mujoco.MjModel.from_xml_string(sp.visual_xml())
    Q = np.load(rec / "record.npz")["qpos"]
    bname = lambda m, b: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b)
    stats, first = {}, []
    for k in range(Q.shape[1]):
        m = scene.p2p_model(m0, sp.pool, int(rj["episodes"][k]["oid"]))
        hand = np.array([bname(m, m.geom_bodyid[g]).startswith("left_") for g in range(m.ngeom)])
        mesh = (m.geom_type == mujoco.mjtGeom.mjGEOM_MESH) & np.array(
            [m.geom_dataid[g] < 0 or mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_MESH, m.geom_dataid[g]) not in ("sharpa_mount",) and not mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_MESH, m.geom_dataid[g]).endswith("_hull")
             for g in range(m.ngeom)])
        shape = hand & ~(m.geom_type == mujoco.mjtGeom.mjGEOM_MESH) & (m.geom_contype > 0)
        hm = hand & mesh
        world = np.zeros(m.ngeom, bool)
        for n in ("table", "obj_handle", "obj_hcyl", "obj_head"):
            g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n)
            if g >= 0 and (m.geom_contype[g] or m.geom_conaffinity[g]):
                world[g] = True
        pick = hm | shape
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
            dm, ds = {}, {}
            for c in d.contact[:d.ncon]:
                if c.dist >= 0:
                    continue
                g = c.geom1 if pick[c.geom1] else c.geom2
                b = bname(m, m.geom_bodyid[g]).replace("left_", "")
                tgt = dm if hm[g] else ds
                tgt[b] = max(tgt.get(b, 0.0), -c.dist)
            if f == 0 and dm:
                first.append((k, round(max(dm.values()) * 1e3, 2)))
            if f == 0:
                continue
            for b in set(dm) | set(ds):
                s = stats.setdefault(b, dict(n=0, mesh1=0, mesh_mm=[], shape_mm_when_mesh1=[]))
                s["n"] += 1
                if dm.get(b, 0) > 1e-3:
                    s["mesh1"] += 1
                    s["mesh_mm"].append(dm[b] * 1e3)
                    s["shape_mm_when_mesh1"].append(ds.get(b, 0.0) * 1e3)
    nfr = Q.shape[1] * len(range(a.every, Q.shape[0], a.every))
    rows = []
    for b, s in stats.items():
        if s["mesh1"]:
            rows.append((s["mesh1"] / nfr, b, float(np.mean(s["mesh_mm"])), float(np.percentile(s["mesh_mm"], 95)),
                         float(np.mean(s["shape_mm_when_mesh1"])),
                         float(np.mean(np.array(s["shape_mm_when_mesh1"]) < 0.3))))
    rows.sort(reverse=True)
    print(rec.name, "frames", nfr, "| episodes starting with the mesh inside (mm):", first)
    print(f"{'body':18s} {'frames mesh>1mm':>16s} {'mesh mm mean':>12s} {'p95':>6s} {'shape mm then':>13s} {'shape<0.3mm':>11s}")
    for r in rows[:14]:
        print(f"{r[1]:18s} {r[0]*100:15.2f}% {r[2]:12.2f} {r[3]:6.2f} {r[4]:13.2f} {r[5]*100:10.0f}%")


if __name__ == "__main__":
    main()
