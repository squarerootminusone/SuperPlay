"""Episodes of a recording (tools/record.py rollout) in the folder layout of tools/render.py render, without a new
rollout: python tools/recclips.py REC OUT E [E ...]. The object models are rebuilt from the pool by object id."""
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import mujoco
from nablapo.config import resolve

from handplay import p2p_objects, scene

rec, out, idx = Path(sys.argv[1]), Path(sys.argv[2]), [int(x) for x in sys.argv[3:]]
out.mkdir(parents=True, exist_ok=True)
z, meta = np.load(rec / "record.npz"), json.loads((rec / "record.json").read_text())
c = resolve(Path(meta["run"]) / "config.resolved.toml").config.task
P = p2p_objects.pool(per_type=c.obj_per_type, cylinders=c.obj_cyl,
                     types=p2p_objects.TYPES if c.obj_cuboids else p2p_objects.P2P_TYPES)
m = mujoco.MjModel.from_binary_path(str(rec / "model.mjb"))
shutil.copy(rec / "model.mjb", out)
shutil.copy(rec / "model_vis.mjb", out)
eps = []
for i, e in enumerate(idx):
    ep = meta["episodes"][e]
    assert ep["env"] == e
    mujoco.mj_saveModel(scene.p2p_model(m, P, ep["oid"]), str(out / f"model_e{i}.mjb"), None)
    eps.append(ep)
np.savez(out / "rollout.npz", q=z["qpos"][:, idx], succ=z["succ"][1:, idx], goal_pos=z["goal_pos"][0, idx],
         goal_R=z["goal_R"][0, idx], kp=np.asarray(z["kpts_e"][idx], np.float64), dt=meta["dt"])
(out / "clips.json").write_text(json.dumps(eps, indent=1))
print("CLIPS_OK", [(e["env"], e["kind"], e["success"]) for e in eps], flush=True)
