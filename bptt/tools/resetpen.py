"""How often the task's reset (HandPlay.reset, CPU JAX) starts the hand inside the object: B resets, each checked in
MuJoCo C with its own object: the hand's contact shapes and its visual meshes against the object and the table.

    JAX_PLATFORMS=cpu python resetpen.py RUN_DIR [--B 2000]
"""
import argparse
import json
import sys
import types
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from handplay import scene  # noqa: E402


class Rnd:
    def __init__(self, seed):
        self.g = np.random.default_rng(seed)

    def uniform(self, shape, lo, hi):
        return self.g.uniform(lo, hi, shape).astype(np.float32)

    def normal(self, shape):
        return self.g.normal(size=shape).astype(np.float32)


def depths(m, d, q, hand, mesh, world):
    d.qpos[:] = q
    mujoco.mj_fwdPosition(m, d)
    dm = ds = 0.0
    who = None
    for c in d.contact[:d.ncon]:
        if c.dist >= 0 or hand[c.geom1] == hand[c.geom2] or not (world[c.geom1] or world[c.geom2]):
            continue
        g = c.geom1 if hand[c.geom1] else c.geom2
        if mesh[g]:
            if -c.dist > dm:
                dm, who = -c.dist, mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g])
        else:
            ds = max(ds, -c.dist)
    return dm, ds, who


def prep(m):
    bn = lambda g: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g])
    hand = np.array([bn(g).startswith("left_") for g in range(m.ngeom)])
    mesh = (m.geom_type == mujoco.mjtGeom.mjGEOM_MESH) & np.array(
        [m.geom_dataid[g] < 0 or mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_MESH, m.geom_dataid[g]) not in ("sharpa_mount",) and not mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_MESH, m.geom_dataid[g]).endswith("_hull")
         for g in range(m.ngeom)])
    shape = hand & ~(m.geom_type == mujoco.mjtGeom.mjGEOM_MESH) & (m.geom_contype > 0)
    world = np.zeros(m.ngeom, bool)
    for n in ("obj_handle", "obj_hcyl", "obj_head"):
        g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n)
        if g >= 0 and (m.geom_contype[g] or m.geom_conaffinity[g]):
            world[g] = True
    pick = (hand & mesh) | shape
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
    return hand & mesh, world


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--set", nargs="*", default=[], help="task overrides key=value")
    a = ap.parse_args()
    import dataclasses
    from nablapo.config import resolve
    from handplay.env import HandPlay
    cfg = resolve(Path(a.run) / "config.resolved.toml").config
    tc = cfg.task
    for kv in a.set:
        k, v = kv.split("=", 1)
        tc = dataclasses.replace(tc, **{k: type(getattr(tc, k))(v)})
    sp = HandPlay(tc)
    mt = mujoco.MjModel.from_xml_string(sp.source()[0])
    from nablaengine.envs import kin, ops
    env = types.SimpleNamespace(original=mt, nq=mt.nq, nv=mt.nv, nu=mt.nu, kin=kin.Kinematics(mt), o=ops.JaxOps())
    q, _, aux = sp.reset(env, Rnd(0), a.B)
    q, oid = np.asarray(q), np.asarray(aux["oid"]).astype(int)
    mv0 = mujoco.MjModel.from_xml_string(sp.visual_xml())
    cache, rows = {}, []
    for i in range(a.B):
        o = int(oid[i])
        if o not in cache:
            m = scene.p2p_model(mv0, sp.pool, o)
            hm, world = prep(m)
            hand = np.array([mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g]).startswith("left_")
                             for g in range(m.ngeom)])
            cache[o] = (m, mujoco.MjData(m), hand, hm, world)
        m, d, hand, hm, world = cache[o]
        dm, ds, who = depths(m, d, q[i], hand, hm, world)
        rows.append((dm, ds, who, o))
    dm = np.array([r[0] for r in rows])
    ds = np.array([r[1] for r in rows])
    whos = {}
    for r in rows:
        if r[0] > 5e-4:
            whos[r[2]] = whos.get(r[2], 0) + 1
    print(json.dumps(dict(B=a.B, objects=len(cache), mesh_in_share=float((dm > 5e-4).mean()),
                          mesh_in_mean_when_mm=float(dm[dm > 5e-4].mean() * 1e3) if (dm > 5e-4).any() else 0,
                          mesh_in_max_mm=float(dm.max() * 1e3), shape_in_share=float((ds > 5e-4).mean()),
                          shape_in_max_mm=float(ds.max() * 1e3),
                          bodies=dict(sorted(whos.items(), key=lambda kv: -kv[1])))))


if __name__ == "__main__":
    main()
