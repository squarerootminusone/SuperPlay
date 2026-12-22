"""Pictures of the replayed hand (tools/selfreplay.py's open-loop replay) with and without the self pairs: the frames
where the hand overlaps itself most without pairs, each mode side by side, from two directions.

    MUJOCO_GL=osmesa python selfrender.py REC_DIR OUT_DIR --episode K [--modes '' env@0.002] [--frames 3] [--steps 500]
"""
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
import selfreplay  # noqa: E402
from selfgeom_stats import P2P_FILTER  # noqa: E402


def run(rec, mode, k, T):
    rj = json.loads((rec / "record.json").read_text())
    z = np.load(rec / "record.npz")
    mode, _, mg = mode.partition("@")
    import dataclasses
    from nablapo.config import resolve
    from handplay.env import HandPlay
    cfg = resolve(Path(rj["run"]) / "config.resolved.toml").config
    sp = HandPlay(dataclasses.replace(cfg.task, self_pairs=mode, self_margin=float(mg or 0)))
    oid = int(rj["episodes"][k]["oid"])
    m = scene.p2p_model(mujoco.MjModel.from_xml_string(sp.source()[0]), sp.pool, oid)
    mv = scene.p2p_model(mujoco.MjModel.from_xml_string(sp.visual_xml()), sp.pool, oid)
    sub = int(round(sp.cfg.control_dt / sp.cfg.timestep))
    d = mujoco.MjData(m)
    d.qpos[:], d.qvel[:] = z["qpos"][0, k], z["qvel"][0, k]
    Q = []
    for f in range(T):
        d.ctrl[:] = z["ctrl"][f, k]
        for _ in range(sub):
            mujoco.mj_step(m, d)
        Q.append(d.qpos.copy())
    return np.array(Q), mv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rec")
    ap.add_argument("out")
    ap.add_argument("--episode", type=int, default=0)
    ap.add_argument("--modes", nargs="+", default=["", "env@0.002"])
    ap.add_argument("--frames", type=int, default=3)
    ap.add_argument("--steps", type=int, default=500)
    a = ap.parse_args()
    rec, out = Path(a.rec), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    runs = {md: run(rec, md, a.episode, a.steps) for md in a.modes}
    ms, _ = selfgeom.build([])
    ds = mujoco.MjData(ms)
    sb = [mujoco.mj_id2name(ms, mujoco.mjtObj.mjOBJ_BODY, b) for b in range(ms.nbody)]
    filt = {tuple(sorted(p)) for p in P2P_FILTER}

    def deepest(m, q):
        ds.qpos[:] = ms.qpos0
        for j in range(m.njnt):
            n = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j)
            if n.startswith(("left_", "iiwa14")):
                ds.qpos[ms.jnt_qposadr[mujoco.mj_name2id(ms, mujoco.mjtObj.mjOBJ_JOINT, n)]] = q[m.jnt_qposadr[j]]
        ov = selfgeom.overlaps(ms, ds)
        return max((v for (b1, b2, s), v in ov.items() if s == "mesh" and tuple(sorted((sb[b1], sb[b2]))) not in filt),
                   default=0.0)
    Q0, mv0 = runs[a.modes[0]]
    dep0 = np.array([deepest(mv0, q) for q in Q0])
    picks = []
    for f in np.argsort(-dep0):                          # the deepest frames, at least 25 steps apart
        if all(abs(f - p) >= 25 for p in picks):
            picks.append(int(f))
        if len(picks) == a.frames:
            break
    r = mujoco.Renderer(mv0, 480, 480)
    info = []
    for f in picks:
        row = []
        for md in a.modes:
            Q, mv = runs[md]
            d = mujoco.MjData(mv)
            d.qpos[:] = Q[f]
            mujoco.mj_forward(mv, d)
            palm = d.site_xpos[mujoco.mj_name2id(mv, mujoco.mjtObj.mjOBJ_SITE, "grasp_site")]
            imgs = []
            for az in (60.0, 200.0):
                cam = mujoco.MjvCamera()
                cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = palm, 0.22, az, -25.0
                r.update_scene(d, camera=cam)
                imgs.append(r.render())
            row.append(np.concatenate(imgs, 0))
            info.append(dict(frame=f, mode=md or "none", deepest_mm=round(deepest(mv, Q[f]) * 1e3, 2)))
        import imageio.v3 as iio
        iio.imwrite(out / f"ep{a.episode}_f{f}.png", np.concatenate(row, 1))
    (out / f"ep{a.episode}.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info))


if __name__ == "__main__":
    main()
