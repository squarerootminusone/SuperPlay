"""Rebuild the per-episode physics models (model_e<k>.mjb) of a recording whose models were deleted (absabl.sbatch
removes them to save space), for the first N episodes, from the recording's model.mjb and the episodes' pool objects.
  python tools/epmodels.py REC_DIR N"""
import json
import sys
from pathlib import Path

import mujoco

from handplay import p2p_objects, scene

d, n = Path(sys.argv[1]), int(sys.argv[2])
m = mujoco.MjModel.from_binary_path(str(d / "model.mjb"))
P = p2p_objects.pool(per_type=100, cylinders=True, types=p2p_objects.P2P_TYPES)
for e in json.loads((d / "record.json").read_text())["episodes"][:n]:
    mujoco.mj_saveModel(scene.p2p_model(m, P, int(e["oid"])), str(d / f"model_e{e['k']}.mjb"), None)
print("EPMODELS", n)
