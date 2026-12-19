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
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from handplay import p2p_objects, scene  # noqa: E402
import selfgeom  # noqa: E402
from selfgeom_stats import P2P_FILTER  # noqa: E402


def scene_xml(run, self_pairs, margin=0.0, extra=()):
    """The training scene (handplay.env.HandPlay: composed, then its table and arm servo edits) with self_pairs."""
    import dataclasses
    from nablapo.config import resolve
    from handplay.env import HandPlay
    cfg = resolve(Path(run) / "config.resolved.toml").config
    tcfg = dataclasses.replace(cfg.task, self_pairs=self_pairs, self_margin=margin, **dict(extra))
    sp = HandPlay(tcfg)
    return sp.source()[0], sp.pool, tcfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rec")
    ap.add_argument("out")
    ap.add_argument("--modes", nargs="+", default=["", "p2p"])
    ap.add_argument("--episodes", type=int, nargs="+")
    ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--iterations", type=int, default=0, help="0: the scene's (50)")
    a = ap.parse_args()
    rec = Path(a.rec)
    rj = json.loads((rec / "record.json").read_text())
    z = np.load(rec / "record.npz")
    Q, V, C = z["qpos"], z["qvel"], z["ctrl"]
    T = min(a.steps or C.shape[0], C.shape[0])
    eps = a.episodes if a.episodes is not None else list(range(Q.shape[1]))
    sub = None
    # the scoring model: visual meshes on their own contact bit
    ms, _ = selfgeom.build([])
    ds = mujoco.MjData(ms)
    sb = [mujoco.mj_id2name(ms, mujoco.mjtObj.mjOBJ_BODY, b) for b in range(ms.nbody)]
    filt = {tuple(sorted(p)) for p in P2P_FILTER}
    out = {"rec": str(rec), "steps": T, "substeps": sub, "iterations": a.iterations, "modes": {}}
    for mode in a.modes:
        name = mode
        mode, *ov = mode.split(";")                    # "env@0.0015;hand_shapes=enclose;hand_solimp=0.95,0.999,0.001"
        mode, _, mg = mode.partition("@")              # "env@0.0015": pairs env with that margin
        xml, pool, tcfg = scene_xml(rj["run"], mode, float(mg or 0), [o.split("=", 1) for o in ov])
        sub = int(round(tcfg.control_dt / tcfg.timestep))
        out["substeps"] = sub
        m0 = mujoco.MjModel.from_xml_string(xml)
        if a.iterations:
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
            deep, frames_on, self_n, self_f, qerr, outp = [], 0, [], [], [], []
            pairc = {}
            for f in range(T):
                d.ctrl[:] = C[f, k]                       # the recorded servo commands (arm feed-forward included)
                for _ in range(sub):
                    mujoco.mj_step(m, d)
                # hand-hand contacts and their normal forces (explicit pairs only)
                n_s, f_s, pen = 0, 0.0, 0.0
                for i in range(d.ncon):
                    c = d.contact[i]
                    h1, h2 = _hand(m, c.geom1), _hand(m, c.geom2)
                    if h1 != h2:                               # hand shape into the object or the table
                        pen = max(pen, -c.dist)
                    if c.exclude == 0 and c.efc_address >= 0 and _hand(m, c.geom1) and _hand(m, c.geom2):
                        n_s += 1
                        fr = np.zeros(6)
                        mujoco.mj_contactForce(m, d, i, fr)
                        f_s += fr[0]
                outp.append(pen)
                self_n.append(n_s)
                self_f.append(f_s)
                qerr.append(float(np.abs(d.qpos[hand_q] - Q[f + 1, k, hand_q]).max()))
                ds.qpos[:] = ms.qpos0
                ds.qpos[dst] = d.qpos[src]
                ov = selfgeom.overlaps(ms, ds)
                mo = {tuple(sorted((sb[b1], sb[b2]))): v for (b1, b2, s), v in ov.items()
                      if s == "mesh" and tuple(sorted((sb[b1], sb[b2]))) not in filt}
                dm = max(mo.values(), default=0.0)
                for pr, v in mo.items():
                    if v > 5e-4:
                        c_ = pairc.setdefault(" / ".join(x.replace("left_", "") for x in pr), [0, 0.0])
                        c_[0] += 1
                        c_[1] += v
                deep.append(dm)
            deep = np.array(deep)
            res.append(dict(k=k, kind=rj["episodes"][k]["kind"], share=float((deep > 5e-4).mean()),
                            mean_mm=float(deep.mean() * 1e3), when_mm=float(deep[deep > 5e-4].mean() * 1e3) if (deep > 5e-4).any() else 0.0,
                            max_mm=float(deep.max() * 1e3), self_contacts=float(np.mean(self_n)),
                            self_force_n=float(np.mean(self_f)), hand_q_dev_med=float(np.median(qerr)),
                            obj_z_end=float(d.qpos[_objz(m)]), rec_obj_z_end=float(Q[T, k, _objz(m)]),
                            finite=bool(np.isfinite(d.qpos).all()),
                            out_pen_mean_mm=float(np.mean(outp) * 1e3), out_pen_p99_mm=float(np.percentile(outp, 99) * 1e3),
                            pairs={p_: [c_[0], c_[1] / c_[0] * 1e3] for p_, c_ in pairc.items()}))
            print(name or "none", res[-1], flush=True)
        agg = {key: float(np.mean([r[key] for r in res])) for key in ("share", "mean_mm", "max_mm", "self_contacts",
                                                                      "self_force_n", "hand_q_dev_med", "out_pen_mean_mm",
                                                                      "out_pen_p99_mm")}
        tot = {}
        for r in res:
            for p_, (n_, mm) in r["pairs"].items():
                t_ = tot.setdefault(p_, [0, 0.0])
                t_[0] += n_
                t_[1] += n_ * mm
        agg["pairs"] = {p_: [round(t_[0] / (T * len(res)), 4), round(t_[1] / t_[0], 2)]
                        for p_, t_ in sorted(tot.items(), key=lambda kv: -kv[1][0])[:15]}
        out["modes"][name or "none"] = dict(pairs=pairs, mean=agg, episodes=res)
        print("MODE", name or "none", "pairs", pairs, agg, flush=True)
    Path(a.out).write_text(json.dumps(out, indent=1))


def _episode_model(m0, pool, oid):
    return scene.p2p_model(m0, pool, int(oid))


def _hand(m, g):
    return mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g]).startswith("left_")


def _objz(m):
    return int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "obj")]) + 2


if __name__ == "__main__":
    main()
