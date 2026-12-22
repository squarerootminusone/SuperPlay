"""Cut a recording (tools/record.py rollout) to the first 4 starts of each tool type and the first T steps, renumbered
0..23, as clipstype.sbatch picks the 10 h policies' clips for the bench page. The per-episode models model_e<k>.mjb must
exist (tools/epmodels.py REC 256).
  python tools/subtype.py REC OUT T"""
import json
import shutil
import sys
from pathlib import Path

import mujoco
import numpy as np

rec, out, T = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)
z = np.load(rec / "record.npz"); meta = json.loads((rec / "record.json").read_text()); full = int(meta["steps"])
kinds = [e["kind"] for e in meta["episodes"]]
pick = sorted(sum([[i for i, k in enumerate(kinds) if k == t][:4]
                   for t in ("hammer", "screwdriver", "marker", "spatula", "eraser", "brush")], []))
d = {}
for k in z.files:
    v = z[k]
    d[k] = v[pick] if k in ("kpts_e", "env") else v if k == "kpts" else v[:T + 1 if v.shape[0] == full + 1 else T][:, pick]
np.savez_compressed(out / "record.npz", **d)
m = mujoco.MjModel.from_binary_path(str(rec / "model.mjb"))
o = int([m.jnt_qposadr[j] for j in range(m.njnt) if m.jnt_type[j] == 0][0])
eps = []
for j, i in enumerate(pick):
    e = dict(meta["episodes"][i], k=j); g = d["goals"][:, j]; zz = d["qpos"][:, j, o + 2]
    e.update(goals=int(g[-1]), success=bool(g[-1] > 0), lifted=bool(zz.max() > zz[0] + 0.029),
             first_success_step=int(np.argmax(g > 0)) if g[-1] > 0 else None)
    shutil.copy(rec / f"model_e{i}.mjb", out / f"model_e{j}.mjb")
    eps.append(e)
meta["episodes"], meta["steps"] = eps, T
(out / "record.json").write_text(json.dumps(meta))
for f in ("model.mjb", "model_vis.mjb"):
    shutil.copy(rec / f, out / f)
print("PICK", pick)
print("KINDS", [e["kind"] for e in eps])
print("GOALS", [e["goals"] for e in eps])
