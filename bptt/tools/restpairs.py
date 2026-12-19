"""Explicit hand-hand pairs that touch in the open hand (all hand joints at 0, or the nearest end of their range)."""
import dataclasses
import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from handplay import scene  # noqa: E402

for mode, shapes in (("env", "fit"), ("env", "enclose")):
    m = mujoco.MjModel.from_xml_string(scene.compose(hand="sharpa", arm="iiwa14", arm_table=True, self_pairs=mode,
                                                     hand_shapes=shapes))
    d = mujoco.MjData(m)
    d.qpos[:] = m.qpos0
    for j in range(m.njnt):
        if mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j).startswith("left_"):
            d.qpos[m.jnt_qposadr[j]] = np.clip(0.0, *m.jnt_range[j]) if m.jnt_limited[j] else 0.0
    mujoco.mj_forward(m, d)
    n = lambda g: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g)
    touch = [(n(m.pair_geom1[p]), n(m.pair_geom2[p])) for p in range(m.npair)]
    hit = [(n(c.geom1), n(c.geom2), round(c.dist * 1e3, 2)) for c in d.contact[:d.ncon]
           if (n(c.geom1), n(c.geom2)) in touch or (n(c.geom2), n(c.geom1)) in touch]
    print(mode, shapes, "pairs", m.npair, "touching in the open hand:", hit)
