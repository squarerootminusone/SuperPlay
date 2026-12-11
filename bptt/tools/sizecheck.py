"""Without the engine (a login node): are the copies of the scene that scene.sized_models makes for a list of box
sizes the models MuJoCo compiles for those boxes? Each box is dropped tilted onto the table in both models (the hand
at its start pose above it) and the object's position is compared; the mass constants are compared too.

  python tools/sizecheck.py 30x30x30+40x30x15+60x20x20 [--arm iiwa14]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sizes")
    ap.add_argument("--arm", default="")
    ap.add_argument("--mass", type=float, default=0.1)
    ap.add_argument("--cone", default="pyramidal")
    a = ap.parse_args()
    import mujoco
    from handplay import scene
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


if __name__ == "__main__":
    sys.exit(main())
