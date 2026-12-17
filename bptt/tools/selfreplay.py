"""Replay a recorded policy's servo targets open loop in MuJoCo C with and without hand-hand contact pairs, and
measure how far the hand's visual meshes overlap (tools/selfgeom.py's mesh set, P2P's filter left out).

    python selfreplay.py REC_DIR OUT.json [--modes '' p2p] [--episodes 0 1 ...] [--steps 1000] [--iterations 10]

REC_DIR: tools/record.py output (record.npz, record.json naming the run, whose config.resolved.toml gives the scene).
Without pairs the replay follows the recording for a while (the engine and MuJoCo C agree to their floor), so the
"" mode's overlap is the recording's; with pairs the targets are the same and the contacts hold the fingers apart.
"""
import argparse
import json
import sys
import tomllib
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from handplay import p2p_objects, scene  # noqa: E402
import selfgeom  # noqa: E402
from selfgeom_stats import P2P_FILTER  # noqa: E402


def scene_xml(t, self_pairs):
    pool = p2p_objects.pool(per_type=t["obj_per_type"], cylinders=t["obj_cyl"],
                            types=p2p_objects.TYPES if t["obj_cuboids"] else p2p_objects.P2P_TYPES)
    b = dict(scene.p2p_bounds(pool), capsule=t["obj_capsule"])
    kw = dict(timestep=t["timestep"], mass=t["mass"], mu=t["mu"], self_collide=t["self_collide"], self_pairs=self_pairs,
              obj_first=t["obj_first"], arm=t["arm"], arm_x=t["arm_x"], arm_z=t["arm_z"], cone=t["cone"],
              obj_solimp=t["obj_solimp"] + (";" + t["obj_solref"] if t.get("obj_solref") else ""), hand=t["hand"],
              arm_table=t["arm_table"], nativeccd=t["nativeccd"], half=t["half"], shape="p2p", p2p=b)
    return scene.compose(**kw), pool


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rec")
    ap.add_argument("out")
    ap.add_argument("--modes", nargs="+", default=["", "p2p"])
    ap.add_argument("--episodes", type=int, nargs="+")
    ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--iterations", type=int, default=10)
    a = ap.parse_args()
    rec = Path(a.rec)
    rj = json.loads((rec / "record.json").read_text())
    cfg = tomllib.loads((Path(rj["run"]) / "config.resolved.toml").read_text())
    t = cfg["task"]
    z = np.load(rec / "record.npz")
    Q, V, C = z["qpos"], z["qvel"], z["ctrl"]
    T = min(a.steps or C.shape[0], C.shape[0])
    eps = a.episodes if a.episodes is not None else list(range(Q.shape[1]))
    sub = int(round(rj["dt"] / t["timestep"]))
    # the scoring model: visual meshes on their own contact bit
    ms, _ = selfgeom.build([])
    ds = mujoco.MjData(ms)
    sb = [mujoco.mj_id2name(ms, mujoco.mjtObj.mjOBJ_BODY, b) for b in range(ms.nbody)]
    filt = {tuple(sorted(p)) for p in P2P_FILTER}
    out = {"rec": str(rec), "steps": T, "substeps": sub, "iterations": a.iterations, "modes": {}}
    for mode in a.modes:
        xml, pool = scene_xml(t, mode)
        m0 = mujoco.MjModel.from_xml_string(xml)
        m0.opt.iterations = a.iterations
        pairs = int(m0.npair)
        jmap = [(m0.jnt_qposadr[j], ms.jnt_qposadr[mujoco.mj_name2id(ms, mujoco.mjtObj.mjOBJ_JOINT,
                 mujoco.mj_id2name(m0, mujoco.mjtObj.mjOBJ_JOINT, j))]) for j in range(m0.njnt)
                if mujoco.mj_id2name(m0, mujoco.mjtObj.mjOBJ_JOINT, j).startswith(("left_", "iiwa14"))]
        src, dst = map(list, zip(*jmap))
        hand_q = [s for s, _ in jmap if mujoco.mj_id2name(m0, mujoco.mjtObj.mjOBJ_JOINT,
                                                          int(np.flatnonzero(m0.jnt_qposadr == s)[0])).startswith("left_")]
        res = []
        for k in eps:
            m = _episode_model(m0, pool, rj["episodes"][k]["oid"])
            d = mujoco.MjData(m)
            d.qpos[:] = Q[0, k]
            d.qvel[:] = V[0, k]
            mujoco.mj_forward(m, d)
            deep, frames_on, self_n, self_f, qerr = [], 0, [], [], []
            for f in range(T):
                d.ctrl[:] = C[f, k]
                for _ in range(sub):
                    mujoco.mj_step(m, d)
                # hand-hand contacts and their normal forces (explicit pairs only)
                n_s, f_s = 0, 0.0
                for i in range(d.ncon):
                    c = d.contact[i]
                    if c.exclude == 0 and c.efc_address >= 0 and _hand(m, c.geom1) and _hand(m, c.geom2):
                        n_s += 1
                        fr = np.zeros(6)
                        mujoco.mj_contactForce(m, d, i, fr)
                        f_s += fr[0]
                self_n.append(n_s)
                self_f.append(f_s)
                qerr.append(float(np.abs(d.qpos[hand_q] - Q[f + 1, k, hand_q]).max()))
                ds.qpos[:] = ms.qpos0
                ds.qpos[dst] = d.qpos[src]
                ov = selfgeom.overlaps(ms, ds)
                dm = max((v for (b1, b2, s), v in ov.items()
                          if s == "mesh" and tuple(sorted((sb[b1], sb[b2]))) not in filt), default=0.0)
                deep.append(dm)
            deep = np.array(deep)
            res.append(dict(k=k, kind=rj["episodes"][k]["kind"], share=float((deep > 5e-4).mean()),
                            mean_mm=float(deep.mean() * 1e3), when_mm=float(deep[deep > 5e-4].mean() * 1e3) if (deep > 5e-4).any() else 0.0,
                            max_mm=float(deep.max() * 1e3), self_contacts=float(np.mean(self_n)),
                            self_force_n=float(np.mean(self_f)), hand_q_dev_med=float(np.median(qerr)),
                            obj_z_end=float(d.qpos[_objz(m)]), rec_obj_z_end=float(Q[T, k, _objz(m)]),
                            finite=bool(np.isfinite(d.qpos).all())))
            print(mode or "none", res[-1], flush=True)
        agg = {key: float(np.mean([r[key] for r in res])) for key in ("share", "mean_mm", "max_mm", "self_contacts",
                                                                      "self_force_n", "hand_q_dev_med")}
        out["modes"][mode or "none"] = dict(pairs=pairs, mean=agg, episodes=res)
        print("MODE", mode or "none", "pairs", pairs, agg, flush=True)
    Path(a.out).write_text(json.dumps(out, indent=1))


def _episode_model(m0, pool, oid):
    return scene.p2p_model(m0, pool, int(oid))


def _hand(m, g):
    return mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g]).startswith("left_")


def _objz(m):
    return int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "obj")]) + 2


if __name__ == "__main__":
    main()
