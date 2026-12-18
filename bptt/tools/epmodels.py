"""Rebuild the per-episode physics models (model_e<k>.mjb) of a recording whose models were deleted (absabl.sbatch
removes them to save space), for the first N episodes, from the recording's model.mjb and the episodes' pool objects.
The pool is built from the run's own task settings, as handplay.env.HandPlay builds it (object types, cylinders, per
type, real masses, mass scale), so masses and inertias match what the run trained on.
  python tools/epmodels.py REC_DIR N"""
import json
import sys
from pathlib import Path

import mujoco

from handplay import p2p_objects, scene
from nablapo.config import resolve

d, n = Path(sys.argv[1]), int(sys.argv[2])
meta = json.loads((d / "record.json").read_text())
cfg = resolve(Path(meta["run"]) / "config.resolved.toml").config.task
P = p2p_objects.pool(per_type=cfg.obj_per_type, cylinders=cfg.obj_cyl,
                     types=p2p_objects.TYPES if cfg.obj_cuboids else p2p_objects.P2P_TYPES)
if getattr(cfg, "obj_mass", "p2p") == "real":
    p2p_objects.real_mass(P)
if cfg.obj_mass_scale != 1.0:
    for k in ("mass", "inertia"):
        P[k] = P[k] * cfg.obj_mass_scale
m = mujoco.MjModel.from_binary_path(str(d / "model.mjb"))
for e in meta["episodes"][:n]:
    mujoco.mj_saveModel(scene.p2p_model(m, P, int(e["oid"])), str(d / f"model_e{e['k']}.mjb"), None)
print("EPMODELS", n, "obj_mass", getattr(cfg, "obj_mass", "p2p"), "scale", cfg.obj_mass_scale)
