"""Step 2's check on a p2pcheck --dump: the engine's contacts (every substep's last table, all states) on object geoms
switched off in their world (contype and conaffinity 0 in the world's MuJoCo copy) must be none.

  python tools/offcheck.py DUMP_DIR [out.json]
"""
import json
import sys
from pathlib import Path

import mujoco
import numpy as np

d = Path(sys.argv[1])
S = np.load(d / "states.npz")
pn = json.loads((d / "pairs.json").read_text())["pnames"]
cpair = np.asarray(S["cpair"])                    # (steps, worlds, maxcon): pair index, -1 empty
W = cpair.shape[1]
obj_names = ("obj_handle", "obj_hcyl", "obj_head")
rows, off_hits, on_counts = [], 0, {g: 0 for g in obj_names}
off_worlds = {g: 0 for g in obj_names}
for i in range(W):
    m = mujoco.MjModel.from_binary_path(str(d / f"w{i}.mjb"))
    off = set()
    for g in obj_names:
        gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, g)
        if gid >= 0 and m.geom_contype[gid] == 0 and m.geom_conaffinity[gid] == 0:
            off.add(g)
            off_worlds[g] += 1
    p = cpair[:, i].ravel()
    p = p[p >= 0]
    names = [tuple(pn[int(k)]) for k in p]
    hits = sum(1 for a, b in names if a in off or b in off)
    off_hits += hits
    for a, b in names:
        for g in obj_names:
            if g in (a, b) and g not in off:
                on_counts[g] += 1
    rows.append({"world": i, "off": sorted(off), "contacts": len(names), "on_switched_off": hits})
out = {"worlds": W, "states": int(cpair.shape[0]), "worlds_with_geom_off": off_worlds,
       "contacts_on_switched_off_geoms": off_hits, "contacts_on_switched_on_object_geoms": on_counts,
       "pass": off_hits == 0}
print(json.dumps(out))
if len(sys.argv) > 2:
    Path(sys.argv[2]).write_text(json.dumps(out | {"rows": rows}, indent=1))
