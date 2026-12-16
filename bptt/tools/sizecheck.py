"""Without the engine (a login node): are the copies of the scene that scene.sized_models makes for a list of box
sizes the models MuJoCo compiles for those boxes? Each box is dropped tilted onto the table in both models (the hand
at its start pose above it) and the object's position is compared; the mass constants are compared too.

  python tools/sizecheck.py 30x30x30+40x30x15+60x20x20 [--arm iiwa14]
  python tools/sizecheck.py p2p [--per 2] [--arm iiwa14]

p2p: Play2Perfect's objects (handplay.p2p_objects): for --per objects of every distribution, the copy scene.p2p_model
makes of the scene built at the pool's bounds against MuJoCo's own compile of a scene with exactly that object (its
geoms only, its inertial); same drop, same comparison.

The engine against these copies (one step in fp64 per distribution, floating hand and arm; gradients against finite
differences; a pass/fail verdict against MuJoCo's own floors) is tools/p2pcheck.py, which needs the engine (a GPU):

  DK_FP64=1 python tools/sizecheck.py p2p --engine out.json --cyl 1 --per 8 --grad 32 --grad_free --mjnative --tolfloor [--arm]
  (the same as python tools/p2pcheck.py out.json ...; --switch_off head is step 2's direct on/off test)
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def main():
    if len(sys.argv) > 2 and sys.argv[1] == "p2p" and sys.argv[2] == "--engine":
        # the engine against the per-world MuJoCo copies (one step in fp64 per distribution, gradients, the verdict):
        # tools/p2pcheck.py with the remaining arguments (needs the engine and a GPU)
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import p2pcheck
        sys.argv = [str(Path(p2pcheck.__file__))] + sys.argv[3:]
        return p2pcheck.main()
    ap = argparse.ArgumentParser()
    ap.add_argument("sizes")
    ap.add_argument("--arm", default="")
    ap.add_argument("--mass", type=float, default=0.1)
    ap.add_argument("--cone", default="pyramidal")
    ap.add_argument("--per", type=int, default=2)
    a = ap.parse_args()
    import mujoco
    from handplay import scene
    if a.sizes == "p2p":
        return p2p(a)
    sizes = scene.parse_sizes(a.sizes)
    base = mujoco.MjModel.from_xml_string(scene.compose(half=float(sizes.max()), mass=a.mass, arm=a.arm, cone=a.cone))
    L = scene.layout(base)
    q0 = scene.pose0(base, L)
    oq = L["obj_q"]
    for s, mk in zip(sizes, scene.sized_models(base, sizes, a.mass)):
        mn = mujoco.MjModel.from_xml_string(scene.compose(half=float(s[0]), half_y=float(s[1]), half_z=float(s[2]),
                                                          mass=a.mass, arm=a.arm, cone=a.cone))
        b = L["obj_body"]
        rows = []
        ds = []
        for m in (mk, mn):
            d = mujoco.MjData(m)
            d.qpos[:] = q0
            d.qpos[oq:oq + 3] = [0.02, -0.01, float(np.linalg.norm(s)) + 0.01]
            d.qpos[oq + 3:oq + 7] = [0.9238795, 0.2209424, 0.2209424, 0.2209424]
            if not L["arm"]:
                d.qpos[L["base_q"][2]] = 0.3
            d.ctrl[:] = np.clip(L["read"] @ d.qpos, m.actuator_ctrlrange[:, 0], m.actuator_ctrlrange[:, 1])
            ds.append((m, d))
        for t in range(1, 251):
            for m, d in ds:
                mujoco.mj_step(m, d)
            if t in (20, 60, 120, 250):
                rows.append({"step": t, "pos_diff_mm": float(1e3 * np.abs(ds[0][1].qpos[oq:oq + 3] - ds[1][1].qpos[oq:oq + 3]).max()),
                             "z_mm": round(1e3 * float(ds[0][1].qpos[oq + 2]), 2), "ncon": int(ds[0][1].ncon)})
        print(json.dumps({"size_mm": (1e3 * s).round(1).tolist(), "mass": [float(mk.body_mass[b]), float(mn.body_mass[b])],
                          "inertia_sorted": [np.sort(mk.body_inertia[b]).round(9).tolist(), np.sort(mn.body_inertia[b]).round(9).tolist()],
                          "body_invweight0": [mk.body_invweight0[b].round(4).tolist(), mn.body_invweight0[b].round(4).tolist()],
                          "native_iquat": mn.body_iquat[b].round(4).tolist(), "rows": rows}))
    return 0


def drop(models, L, q0, z0, arm):
    """The same tilted drop of the object in each model; object position difference (mm) of models[0] against
    models[1] at a few steps, and contact counts."""
    import mujoco
    oq = L["obj_q"]
    ds = []
    for m in models:
        d = mujoco.MjData(m)
        d.qpos[:] = q0
        d.qpos[oq:oq + 3] = [0.02, -0.01, z0]
        d.qpos[oq + 3:oq + 7] = [0.9238795, 0.2209424, 0.2209424, 0.2209424]
        if not arm:
            d.qpos[L["base_q"][2]] = 0.3
        d.ctrl[:] = np.clip(L["read"] @ d.qpos, m.actuator_ctrlrange[:, 0], m.actuator_ctrlrange[:, 1])
        ds.append((m, d))
    rows = []
    for t in range(1, 251):
        for m, d in ds:
            mujoco.mj_step(m, d)
        if t in (20, 60, 120, 250):
            rows.append({"step": t, "pos_diff_mm": float(1e3 * np.abs(ds[0][1].qpos[oq:oq + 3] - ds[1][1].qpos[oq:oq + 3]).max()),
                         "quat_diff": float(np.abs(np.abs(ds[0][1].qpos[oq + 3:oq + 7] @ ds[1][1].qpos[oq + 3:oq + 7]) - 1)),
                         "z_mm": round(1e3 * float(ds[0][1].qpos[oq + 2]), 2), "ncon": [int(ds[0][1].ncon), int(ds[1][1].ncon)]})
    return rows


def p2p(a):
    """scene.p2p_model's copies against MuJoCo's compile of each exact object (module docstring)."""
    import re
    import mujoco
    from handplay import p2p_objects, scene
    P = p2p_objects.pool()
    b = scene.p2p_bounds(P)
    kw = dict(arm=a.arm, cone=a.cone, mu=1.0)
    base = mujoco.MjModel.from_xml_string(scene.compose(shape="p2p", p2p=b, **kw))
    L = scene.layout(base)
    q0 = scene.pose0(base, L)
    worst = 0.0
    for d in np.unique(P["dist"]):
        for k in np.nonzero(P["dist"] == d)[0][:a.per]:
            mk = scene.p2p_model(base, P, int(k))
            # the exact object: a scene whose object body has only this object's geoms and its own inertial
            import xml.etree.ElementTree as ET
            root = ET.fromstring(scene.compose(shape="p2p", p2p=b, **kw))
            wb = root.find("worldbody")
            ob = [el for el in wb.findall("body") if el.get("name") == "obj"]
            assert len(ob) == 1
            att = 'condim="3" friction="1.0 0.005 0.0001" contype="2" conaffinity="1"'
            g = []
            if P["cyl"][k]:
                r, hl = P["cyl_size"][k]
                g.append(f'<geom name="obj_hcyl" type="cylinder" size="{r} {hl}" quat="{scene.LYING}" {att}/>')
            else:
                g.append(f'<geom name="obj_handle" type="box" size="{" ".join(map(str, P["box"][k]))}" {att}/>')
            if P["head_on"][k]:
                g.append(f'<geom name="obj_head" type="box" size="{" ".join(map(str, P["head"][k]))}" '
                         f'pos="{P["head_x"][k]} 0 0" {att}/>')
            I = P["inertia"][k]
            exact = (f'<body name="obj" pos="0 0 0.05"><freejoint name="obj"/><inertial pos="{P["com_x"][k]} 0 0" '
                     f'mass="{P["mass"][k]}" diaginertia="{I[0]} {I[1]} {I[2]}"/>' + "".join(g) + '</body>')
            wb.insert(list(wb).index(ob[0]), ET.fromstring(exact))
            wb.remove(ob[0])
            mn = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
            bo = L["obj_body"]
            rows = drop((mk, mn), L, q0, float(P["rest_z"][k]) + 0.06, bool(a.arm))
            worst = max(worst, max(r["pos_diff_mm"] for r in rows))
            print(json.dumps({"object": int(k), "dist": int(d), "cyl": bool(P["cyl"][k]), "head": bool(P["head_on"][k]),
                              "mass": [float(mk.body_mass[bo]), float(mn.body_mass[bo])],
                              "inertia": [mk.body_inertia[bo].round(9).tolist(), mn.body_inertia[bo].round(9).tolist()],
                              "ipos": [mk.body_ipos[bo].round(6).tolist(), mn.body_ipos[bo].round(6).tolist()],
                              "invweight0": [mk.body_invweight0[bo].round(4).tolist(), mn.body_invweight0[bo].round(4).tolist()],
                              "rows": rows}))
    print(json.dumps({"worst_pos_diff_mm": worst}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
