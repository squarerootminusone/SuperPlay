"""The hand's contacts with the object and the table in a recording, in the training scene (MuJoCo C, mj_forward at
the recorded state and command): depth, table or object, closing speed and normal force. Deep contacts that close fast
are impacts (one control step's travel), slow ones a squeeze (the contact's give under load).

    python worldpen.py REC_DIR [--every 3]
"""
import argparse
import dataclasses
import json
import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from handplay import scene  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rec")
    ap.add_argument("--every", type=int, default=3)
    a = ap.parse_args()
    rec = Path(a.rec)
    from nablapo.config import resolve
    from handplay.env import HandPlay
    rj = json.loads((rec / "record.json").read_text())
    cfg = resolve(Path(rj["run"]) / "config.resolved.toml").config
    sp = HandPlay(cfg.task)
    m0 = mujoco.MjModel.from_xml_string(sp.source()[0])
    z = np.load(rec / "record.npz")
    Q, V, C = z["qpos"], z["qvel"], z["ctrl"]
    T = min(C.shape[0], Q.shape[0] - 1)
    rows = []                                           # (depth, table, closing speed, force, body)
    frames = 0
    deep_frame = []
    for k in range(Q.shape[1]):
        m = scene.p2p_model(m0, sp.pool, int(rj["episodes"][k]["oid"]))
        d = mujoco.MjData(m)
        bn = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g]) for g in range(m.ngeom)]
        hand = np.array([b.startswith("left_") for b in bn])
        table = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "table")
        for f in range(a.every, T, a.every):
            d.qpos[:], d.qvel[:], d.ctrl[:] = Q[f, k], V[f, k], C[f, k]
            mujoco.mj_forward(m, d)
            frames += 1
            dmax = 0.0
            for i in range(d.ncon):
                c = d.contact[i]
                if hand[c.geom1] == hand[c.geom2] or c.dist >= 0 or c.efc_address < 0:
                    continue
                g = c.geom1 if hand[c.geom1] else c.geom2
                fr = np.zeros(6)
                mujoco.mj_contactForce(m, d, i, fr)
                rows.append((-c.dist, table in (c.geom1, c.geom2), -float(d.efc_vel[c.efc_address]), fr[0],
                             bn[g].replace("left_", "")))
                dmax = max(dmax, -c.dist)
            deep_frame.append(dmax)
    D = np.array([r[0] for r in rows])
    tab = np.array([r[1] for r in rows])
    vel = np.array([r[2] for r in rows])
    F = np.array([r[3] for r in rows])
    x = np.array(deep_frame)
    out = dict(frames=frames, frame_share_05=float((x > 5e-4).mean()), frame_mean_mm=float(x.mean() * 1e3),
               frame_p99_mm=float(np.percentile(x, 99) * 1e3), contacts=len(rows))
    for nm, sel in (("object", ~tab), ("table", tab)):
        if sel.any():
            dd = D[sel]
            deep = sel & (D > 1.5e-3)
            out[nm] = dict(contacts=int(sel.sum()), depth_mean_mm=float(dd.mean() * 1e3),
                           depth_p99_mm=float(np.percentile(dd, 99) * 1e3),
                           deep_1p5mm=int(deep.sum()),
                           deep_closing_fast_share=float((vel[deep] > 0.05).mean()) if deep.any() else None,
                           deep_closing_speed_med=float(np.median(vel[deep])) if deep.any() else None,
                           deep_force_med_n=float(np.median(F[deep])) if deep.any() else None,
                           shallow_force_med_n=float(np.median(F[sel & (D < 5e-4)])) if (sel & (D < 5e-4)).any() else None)
            bod = {}
            for r, s in zip(rows, deep):
                if s:
                    bod[r[4]] = bod.get(r[4], 0) + 1
            out[nm]["deep_bodies"] = dict(sorted(bod.items(), key=lambda kv: -kv[1])[:6])
    print(rec.name, json.dumps(out))


if __name__ == "__main__":
    main()
