"""One frame from each of a render directory's models, to tell GL problems from render.py's: GL BACKEND DIR."""
import sys
from pathlib import Path

import mujoco
import numpy as np

d = Path(sys.argv[1])
out = []
for name in sys.argv[2:] or ("model.mjb", "model_e0.mjb"):
    m = mujoco.MjModel.from_binary_path(str(d / name))
    m.vis.global_.offheight, m.vis.global_.offwidth = 240, 320
    r = mujoco.Renderer(m, 240, 320)
    dd = mujoco.MjData(m)
    mujoco.mj_forward(m, dd)
    r.update_scene(dd)
    img = r.render()
    out.append(img)
    print(name, "mean", float(img.mean()), "std", float(img.std()), "unique colours", len(np.unique(img.reshape(-1, 3), axis=0)),
          flush=True)
np.save(d / "gltest.npy", np.stack(out))
