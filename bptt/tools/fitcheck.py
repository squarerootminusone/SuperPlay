"""How far each hand link's visual mesh vertices lie outside its enclosing shape: the shapes in
assets/sharpa_self_shapes.json against fresh fits (selfgeom.fit, q 101 and 102). --write Q: write that fit to the json."""
import argparse
import json
import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from handplay import scene  # noqa: E402
import selfgeom  # noqa: E402


def outside(V, s):
    if s["type"] == "box":
        q = np.asarray(s["quat"], float)
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, q)
        P = (V - np.asarray(s["pos"])) @ R.reshape(3, 3)
        e = np.maximum(np.abs(P) - np.asarray(s["size"]), 0.0)
        return np.linalg.norm(e, axis=1)
    a, b = np.asarray(s["fromto"][:3]), np.asarray(s["fromto"][3:])
    ab = b - a
    u = np.clip(((V - a) @ ab) / max(ab @ ab, 1e-18), 0, 1)
    return np.maximum(np.linalg.norm(V - (a + u[:, None] * ab), axis=1) - s["size"][0], 0.0)


ap = argparse.ArgumentParser()
ap.add_argument("--write", type=int)
a = ap.parse_args()
cur = json.loads(scene.SHARPA_SELF_SHAPES.read_text())
m0 = mujoco.MjModel.from_xml_string(scene.compose(hand="sharpa", arm="iiwa14", arm_table=True, visual=True))
new = {101: {}, 102: {}}
print(f"{'link':16s} {'cur: out max/p99.9 mm':>22s} {'r/len':>10s} | {'101 out max':>11s} {'r/len':>10s} | {'102 out max':>11s} {'r/len':>10s}")
size = lambda s: (f"{s['size'][0]*1e3:.1f}/{np.linalg.norm(np.subtract(s['fromto'][3:], s['fromto'][:3]))*1e3:.1f}"
                  if s["type"] == "capsule" else "box " + "/".join(f"{x*1e3:.0f}" for x in s["size"]))
for b in selfgeom.hand_bodies(m0):
    n = mujoco.mj_id2name(m0, mujoco.mjtObj.mjOBJ_BODY, b)
    if n not in cur["shapes"]:
        continue
    V = selfgeom.body_verts(m0, b)
    c = cur["shapes"][n]
    kind = c["type"]
    o = outside(V, c)
    row = f"{n.replace('left_', ''):16s} {o.max()*1e3:10.2f} / {np.percentile(o, 99.9)*1e3:6.2f} {size(c):>10s}"
    for q in (101, 102):
        f = {k: (np.asarray(v).tolist() if not isinstance(v, str) else v) for k, v in selfgeom.fit(V, kind, q).items()}
        new[q][n] = f
        row += f" | {outside(V, f).max()*1e3:11.2f} {size(f):>10s}"
    print(row)
if a.write:
    cur["shapes"] = new[a.write]
    cur["note"] += f"; refit: tools/selfgeom.fit q{a.write}: enclosing, exact end caps"
    scene.SHARPA_SELF_SHAPES.write_text(json.dumps(cur, indent=1))
    print("wrote", scene.SHARPA_SELF_SHAPES)
