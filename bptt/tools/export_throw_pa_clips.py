"""Export throw/catch rollout.npz + model_vis.mjb folders into a PhysicalAnalysis clip folder + interactive HTML viewer.

Usage:
  uv run --with mujoco --with mcap --with zstandard --with /Users/paulmist/Documents/source/physical-analysis \
    python bptt/tools/export_throw_pa_clips.py --out videos/pa_clips
"""
import argparse
import json
import shutil
from pathlib import Path

import mujoco
import numpy as np
import physical_analysis as pa
from physical_analysis import sources

TIGHT = dict(iterations=150, ls_iterations=50, tolerance=1e-10)


def _body_subtree(m, root_name):
    r = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, root_name)
    if r < 0:
        return set()
    out = {r}
    for b in range(m.nbody):
        if int(m.body_parentid[b]) in out:
            out.add(b)
    return out


def export_run(idx, src_dir, rec_id, label, group, desc, max_steps=300, every=1):
    src = Path(src_dir)
    z = np.load(src / "rollout.npz")
    info = json.loads((src / "summary.json").read_text())
    mv = mujoco.MjModel.from_binary_path(str(src / "model_vis.mjb"))
    mp_path = src / "model_phys.mjb"
    mp = mujoco.MjModel.from_binary_path(str(mp_path)) if mp_path.exists() else mv
    for k, v in TIGHT.items():
        setattr(mp.opt, k, v)

    ob = mujoco.mj_name2id(mp, mujoco.mjtObj.mjOBJ_BODY, "obj")
    oq = int(mp.jnt_qposadr[mujoco.mj_name2id(mp, mujoco.mjtObj.mjOBJ_JOINT, "obj")])
    ov = int(mp.jnt_dofadr[mujoco.mj_name2id(mp, mujoco.mjtObj.mjOBJ_JOINT, "obj")])
    left_b = _body_subtree(mp, "left_hand_C_MC")
    right_b = _body_subtree(mp, "right_hand_C_MC")
    wall_gid = mujoco.mj_name2id(mp, mujoco.mjtObj.mjOBJ_GEOM, "wall")

    # Ensure tennis ball is optic yellow in visual scene
    oid_v = mujoco.mj_name2id(mv, mujoco.mjtObj.mjOBJ_GEOM, "obj")
    if oid_v >= 0:
        mv.geom_rgba[oid_v] = [0.85, 0.94, 0.18, 1.0]

    b, ex = pa.scene_from_mujoco(mv, contact_model=mp, object_body="obj")
    rec = idx.recording(rec_id, label, scene=idx.add_scene(b.glb(ex)), group=group, desc=desc)

    q_all = z["q"]  # (T+1, K, nq)
    qv_all = z["qvel"] if "qvel" in z else None
    ctrl_all = z["ctrl"] if "ctrl" in z else None
    phase_all = z["phase"]
    goals_all = z["goals"]
    alive_all = z["alive"]
    dt = float(z["dt"])
    d = mujoco.MjData(mp)
    f6 = np.zeros(6)

    robot = info.get("robot", "iiwa")
    task_name = info.get("goals", "toss")
    n_eps = q_all.shape[1]
    T_cap = min(q_all.shape[0] - 1, max_steps if task_name in ("toss", "wall", "juggle") else q_all.shape[0] - 1)

    for k in range(n_eps):
        ep = info["episodes"][k] if k < len(info.get("episodes", [])) else {}
        catches = int(round(float(ep.get("catches", goals_all[-1, k]))))
        apex_cm = float(ep.get("max_apex_cm", 0.0))
        whits = int(round(float(ep.get("wall_hits", 0.0))))
        dropped = bool(ep.get("dropped_table", False))
        ok = (not dropped) and (catches >= 1 or bool(ep.get("succ", 0) > 0.5))
        tag_parts = []
        if catches > 0:
            tag_parts.append(f"{catches} catch{'es' if catches != 1 else ''}")
        if whits > 0:
            tag_parts.append(f"{whits} wall")
        if apex_cm > 1.0:
            tag_parts.append(f"{apex_cm:.0f} cm")
        tag = ", ".join(tag_parts) or ("ok" if ok else "drop")

        meta = dict(
            robot=robot, task=task_name, catches=catches, wall_hits=whits,
            max_apex_cm=round(apex_cm, 1), dropped=dropped, update=int(info.get("update", 0)),
        )
        wr = rec.writer(
            f"ep{k}", dt=dt * every, kinematics=ex["kinematics"], contact_source="mujoco",
            ok=ok, tag=tag, label=f"{label} — ep {k} ({tag})", meta=meta,
            series=["goals", "ball_z_cm", "ball_x_cm", "ball_speed", "hand_force_N", "phase", "wall_contact"],
        )
        for t in range(0, T_cap, every):
            qt = q_all[t, k].astype(np.float64)
            d.qpos[:] = qt
            if qv_all is not None:
                d.qvel[:] = qv_all[t, k].astype(np.float64)
            else:
                q_next = q_all[min(t + 1, T_cap), k].astype(np.float64)
                mujoco.mj_differentiatePos(mp, d.qvel, dt, qt, q_next)
            if ctrl_all is not None:
                d.ctrl[:] = ctrl_all[t, k].astype(np.float64)
            else:
                # Hold actuator targets at current joint position for contact-force evaluation
                for i in range(mp.nu):
                    if int(mp.actuator_trntype[i]) == int(mujoco.mjtTrn.mjTRN_JOINT):
                        d.ctrl[i] = qt[int(mp.jnt_qposadr[int(mp.actuator_trnid[i, 0])])]
            mujoco.mj_forward(mp, d)

            hforce = 0.0
            wcon = 0.0
            for ci in range(d.ncon):
                con = d.contact[ci]
                b1, b2 = int(mp.geom_bodyid[con.geom1]), int(mp.geom_bodyid[con.geom2])
                if ob in (b1, b2):
                    other = b2 if b1 == ob else b1
                    if other in left_b or other in right_b:
                        mujoco.mj_contactForce(mp, d, ci, f6)
                        hforce += max(float(f6[0]), 0.0)
                    if wall_gid >= 0 and (con.geom1 == wall_gid or con.geom2 == wall_gid):
                        wcon = 1.0

            bpos = qt[oq:oq + 3]
            bspd = float(np.linalg.norm(d.qvel[ov:ov + 3]))
            wr.frame(
                qpos=qt.astype(np.float32),
                contacts=sources.from_mujoco(mp, d),
                scalars={
                    "goals": float(goals_all[t, k]),
                    "ball_z_cm": float(bpos[2] * 100.0),
                    "ball_x_cm": float(bpos[0] * 100.0),
                    "ball_speed": bspd,
                    "hand_force_N": hforce,
                    "phase": float(phase_all[t, k]),
                    "wall_contact": wcon,
                },
            )
            if not bool(alive_all[t, k]) and t > 10:
                break
        st = wr.close()
        print(f"  [{rec_id}/ep{k}] frames={st['frames']} bytes={st['bytes']//1024}kB tag={tag}", flush=True)


def write_page(out_dir, pa_js_src):
    out = Path(out_dir)
    shutil.copy2(pa_js_src, out / "physical-analysis.js")
    html = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>NablaEngine Throw / Catch — Physical Analysis</title>
<style>
  html, body { margin: 0; padding: 0; height: 100%; background: #0e1117; color: #eef2f7; font-family: -apple-system, BlinkMacSystemFont, "Inter", sans-serif; }
  #clips { min-height: 100vh; }
</style>
</head>
<body>
<div id="clips"></div>
<script src="physical-analysis.js"></script>
<script>
window._paHandle = PhysicalAnalysis.mount(document.getElementById("clips"), {
  index: "clips/index.json",
  grid: { tiles: 8, caption: "{label}" },
  filters: [
    { kind: "choice", field: "robot" },
    { kind: "choice", field: "task" },
    { kind: "range", field: "catches" },
  ],
  inspector: {
    objectView: true,
    panels: [
      { kind: "timeseries", series: ["ball_z_cm", "ball_x_cm"], title: "Ball trajectory (cm)" },
      { kind: "timeseries", series: ["ball_speed", "hand_force_N"], title: "Ball speed (m/s) & hand normal force (N)" },
      { kind: "timeseries", series: ["goals", "phase", "wall_contact"], title: "Task state & catches" },
    ],
  },
});
</script>
</body>
</html>
"""
    (out / "index.html").write_text(html)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rollouts", default="/Users/paulmist/Documents/source/play2perfect-throw/videos/rollouts")
    ap.add_argument("--out", default="/Users/paulmist/Documents/source/play2perfect-throw/videos/pa_viewer")
    ap.add_argument("--pa-js", default="/Users/paulmist/Documents/source/physical-analysis/viewer/dist/physical-analysis.js")
    ap.add_argument("--every", type=int, default=1)
    a = ap.parse_args()

    out = Path(a.out)
    clips = out / "clips"
    if clips.exists():
        shutil.rmtree(clips)
    clips.mkdir(parents=True, exist_ok=True)
    idx = pa.Index(clips)
    rroot = Path(a.rollouts)

    specs = [
        ("g1-videos-v2/g1_juggle_v2", "g1_juggle_v2", "G1 Juggle v2 (14x L<->R)", "Unitree G1 v2", "Continuous L<->R juggling (100%, 14.1x chained, 14.8 cm apex, 0% drop, 1.1 N, torso_col)"),
        ("g1-videos-v2/g1_wall_070",  "g1_wall_070",  "G1 Wall 70 cm (far)",      "Unitree G1 v2", "Far-wall rebound (wall_x=0.70 m, 33 cm past max reach, 100%, 4.2x chained, 1.6 N, torso_col)"),
        ("g1-videos-v2/g1_wall_090",  "g1_wall_090",  "G1 Wall 90 cm",            "Unitree G1 v2", "Far-wall throw (wall_x=0.90 m, 53 cm past max reach, 100% wall hits, torso_col)"),
        ("g1-videos-v2/g1_wall_115",  "g1_wall_115",  "G1 Wall 115 cm",           "Unitree G1 v2", "Far-wall throw (wall_x=1.15 m, 78 cm past max reach, 81% wall hits, torso_col)"),
        ("g1-videos-v1/g1_catch",     "g1_catch",     "G1 Catch",                 "Unitree G1 v1", "Two-hand incoming ball catch (100%, 0.63 N)"),
        ("g1-videos-v1/g1_toss",      "g1_toss",      "G1 Toss",                  "Unitree G1 v1", "Vertical toss & catch (13.5x chained, 2.1 N)"),
        ("g1-videos-v1/g1_juggle",    "g1_juggle",    "G1 Juggle v1 (old)",       "Unitree G1 v1", "v1 baseline: 1x L->R transfer (superseded by G1 Juggle v2)"),
        ("g1-videos-v1/g1_wall",      "g1_wall",      "G1 Wall 40 cm (old)",      "Unitree G1 v1", "v1 baseline: wall_x=0.40 m (superseded by G1 Wall 70 cm)"),
        ("throw-videos/catch_hard",   "iiwa_catch",   "iiwa Catch Hard",          "KUKA iiwa 14",  "Single-hand catch (±15 cm, <=4.2 m/s, 99.6%, 0.6 N)"),
        ("throw-videos-v4/toss_v4_s0",   "iiwa_toss_h32",  "iiwa Toss H=32",      "KUKA iiwa 14",  "Bent-arm toss v4 (H=32, 19.1x chained, 35 cm)"),
        ("throw-videos-v4/toss_v4_h48",  "iiwa_toss_h48",  "iiwa Toss H=48",      "KUKA iiwa 14",  "Bent-arm toss v4 (H=48, 15.6x chained, 2.4 N)"),
        ("throw-videos-v4/toss_v4_h64",  "iiwa_toss_h64",  "iiwa Toss H=64",      "KUKA iiwa 14",  "Bent-arm toss v4 (H=64, 12.7x chained, 2.1 N)"),
        ("throw-videos-v4/toss_v4_high", "iiwa_toss_high", "iiwa High Toss",      "KUKA iiwa 14",  "High-arc toss v4 (H=32, 48 cm apex)"),
    ]
    for rel, rid, label, grp, desc in specs:
        d = rroot / rel
        if (d / "rollout.npz").exists() and (d / "model_vis.mjb").exists():
            export_run(idx, d, rid, label, grp, desc, every=a.every)
    idx.write()
    write_page(out, a.pa_js)
    print("PA_EXPORT_DONE:", out)


if __name__ == "__main__":
    main()
