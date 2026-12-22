"""Pictures of a recording (tools/record.py output) at its frames of deepest hand self-overlap (visual meshes, P2P's
filter left out), two directions each, with each episode's own object.

    MUJOCO_GL=osmesa python recrender.py REC_DIR OUT_DIR [--frames 4] [--every 5]
"""
import argparse
import dataclasses
import json
import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from handplay import scene  # noqa: E402
import selfgeom  # noqa: E402
from selfgeom_stats import P2P_FILTER  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rec")
    ap.add_argument("out")
    ap.add_argument("--frames", type=int, default=4)
    ap.add_argument("--every", type=int, default=5)
    a = ap.parse_args()
    rec, out = Path(a.rec), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    from nablapo.config import resolve
    from handplay.env import HandPlay
    rj = json.loads((rec / "record.json").read_text())
    cfg = resolve(Path(rj["run"]) / "config.resolved.toml").config
    sp = HandPlay(dataclasses.replace(cfg.task))
    mv0 = mujoco.MjModel.from_xml_string(sp.visual_xml())
    Q = np.load(rec / "record.npz")["qpos"]
    ms, _ = selfgeom.build([])
    ds = mujoco.MjData(ms)
    sb = [mujoco.mj_id2name(ms, mujoco.mjtObj.mjOBJ_BODY, b) for b in range(ms.nbody)]
    filt = {tuple(sorted(p)) for p in P2P_FILTER}
    jm = [(mv0.jnt_qposadr[j], ms.jnt_qposadr[mujoco.mj_name2id(ms, mujoco.mjtObj.mjOBJ_JOINT, n)])
          for j in range(mv0.njnt) if (n := mujoco.mj_id2name(mv0, mujoco.mjtObj.mjOBJ_JOINT, j)).startswith(("left_", "iiwa14"))]
    src, dst = map(list, zip(*jm))
    cand = []
    for k in range(Q.shape[1]):
        for f in range(0, Q.shape[0], a.every):
            ds.qpos[:] = ms.qpos0
            ds.qpos[dst] = Q[f, k, src]
            ov = selfgeom.overlaps(ms, ds)
            v = [(val, sb[b1], sb[b2]) for (b1, b2, s), val in ov.items()
                 if s == "mesh" and tuple(sorted((sb[b1], sb[b2]))) not in filt]
            if v:
                cand.append((max(v), k, f))
    cand.sort(reverse=True)
    picks, seen = [], set()
    for (v, b1, b2), k, f in cand:                      # the deepest, one per episode
        if k not in seen:
            picks.append((v, b1, b2, k, f))
            seen.add(k)
        if len(picks) == a.frames:
            break
    r = mujoco.Renderer(mv0, 400, 400)
    info = []
    for v, b1, b2, k, f in picks:
        mv = scene.p2p_model(mv0, sp.pool, int(rj["episodes"][k]["oid"]))
        d = mujoco.MjData(mv)
        d.qpos[:] = Q[f, k]
        mujoco.mj_forward(mv, d)
        palm = d.site_xpos[mujoco.mj_name2id(mv, mujoco.mjtObj.mjOBJ_SITE, "grasp_site")]
        imgs = []
        for az in (60.0, 200.0):
            cam = mujoco.MjvCamera()
            cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = palm, 0.22, az, -25.0
            r.update_scene(d, camera=cam)
            imgs.append(r.render())
        import imageio.v3 as iio
        iio.imwrite(out / f"e{k}_f{f}.png", np.concatenate(imgs, 1))
        info.append(dict(episode=k, frame=f, deepest_mm=round(v * 1e3, 2), pair=f"{b1}/{b2}"))
    (out / "frames.json").write_text(json.dumps(dict(rec=str(rec), candidates=len(cand), picks=info), indent=1))
    print(json.dumps(info))


if __name__ == "__main__":
    main()
