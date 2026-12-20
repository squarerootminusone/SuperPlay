"""Clips of the soft objects for Physical Analysis (squarerootminusone/PhysicalAnalysis; needs it, mcap and zstandard
on PYTHONPATH).

  python tools/soft_clips.py rig OUT
      the squeeze rig (tools/soft_squeeze.py, MuJoCo C with the engine's soft spring emulated) on the fitted toilet
      roll and squash ball at the bench's two speeds (bench/reference.json), 50 Hz, with the plate force
  python tools/soft_clips.py p2p REC OUT --id ID --label LABEL
      a tools/record.py rollout folder REC: the drawing model, qpos per control step, and each contact's force
      (mj_forward at qpos, qvel, ctrl with a converged solver, as record.py export)
Both add to OUT/index.json.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

# the fits that pass the bench (memo, 20 Dec): rig flags and parameters
FITS = {
    "tproll": dict(label="Toilet roll", contact="", face_up=False,
                   params="n_circ=10,seg_r=0.01315,mu=1.2,floss=0.001,fric_d=0.999,k=76.1505,c=0.04537,k3=2.18348e7,"
                          "eta=0.95,k_nb=58.0312"),
    "stressball": dict(label="Squash ball", contact="0.95,0.99,0.001;0.0134,1", face_up=True,
                       params="radius=0.02,mass=0.024,core=0.003,core_hit=0,out=0.003,floss=0.001,k_vol=0,spoke=0.005,"
                              "travel=0.016,fric_d=0.999,k=2234.52,c=0.422359,k3=1.15366e7,eta=0.416251,"
                              "armature=0.029082,mu=1.0"),
}
TIGHT = dict(iterations=300, ls_iterations=100, tolerance=1e-12, ls_tolerance=1e-4)


def soft_squish_mm(m, d):
    """How far the most-pushed soft slide joint is in, mm (0 at rest)."""
    import mujoco
    q = [d.qpos[m.jnt_qposadr[j]] for j in range(m.njnt)
         if (m.joint(j).name or "").startswith("soft_") and m.jnt_type[j] == mujoco.mjtJoint.mjJNT_SLIDE]
    return float(-1e3 * min(q)) if q else 0.0


def rig(a):
    import mujoco
    import physical_analysis as pa
    from physical_analysis import sources
    import soft_squeeze
    from handplay import soft_objects
    ref = json.loads((Path(__file__).resolve().parent.parent / "bench/reference.json").read_text())
    idx = pa.Index(a.out)
    h = 1 / 150
    stride = 3                                           # 50 Hz
    for kind, f in FITS.items():
        soft_squeeze.TIMESTEP, soft_squeeze.OBJ_CONTACT = h, f["contact"]
        soft_squeeze.BALL_FACE_UP, soft_squeeze.BALL_HOLD = f["face_up"], False
        p = soft_objects.params(kind, f["params"])
        rec = None
        xml, _ = soft_squeeze.squeeze_xml(kind, p, h)      # the scene's kinematics, from the rig's model
        kin = pa.scene_from_mujoco(mujoco.MjModel.from_xml_string(xml), object_body="obj")[1]["kinematics"]
        for t in ref["objects"][kind]["squeeze"]:
            depth, v = max(x for x, _ in t["down"]), t["speed_mm_s"]
            st = dict(w=None, k=0, z_on=None)

            def on_step(m, d, ph, bot, fp):
                nonlocal rec
                if st["w"] is None:
                    if rec is None:
                        b, ex = pa.scene_from_mujoco(m, object_body="obj",
                                                     keep=lambda g: m.geom_type[g] != mujoco.mjtGeom.mjGEOM_PLANE)
                        b.add_geom(0, int(mujoco.mjtGeom.mjGEOM_BOX), (0.07, 0.07, 0.002), (0, 0, -0.002),
                                   rgba=(0.85, 0.85, 0.82, 1), name="table")
                        rec = idx.recording(f"rig_{kind}", f"{f['label']}, squeeze rig", scene=idx.add_scene(b.glb(ex)),
                                            group="Squeeze rig",
                                            desc="A plate presses the object at the bench's speed to the reference "
                                                 "depth, holds 1 s and lifts; MuJoCo C at P2P's 6.67 ms step.")
                    st["w"] = rec.writer(f"{kind}_{v:g}", dt=h * stride, ok=True, tag=f"{v:g} mm/s",
                                         label=f"{f['label']}, {v:g} mm/s to {depth:g} mm",
                                         meta=dict(object=f["label"], setting="squeeze rig", speed_mm_s=float(v),
                                                   depth_mm=float(depth)),
                                         kinematics=kin, contact_source="mujoco")
                if st["z_on"] is None and fp > 0.02:
                    st["z_on"] = bot
                if st["k"] % stride == 0:
                    st["w"].frame(qpos=d.qpos.copy(), contacts=sources.from_mujoco(m, d),
                                  scalars={"plate_force_N": fp,
                                           "deflection_mm": 1e3 * (st["z_on"] - bot) if st["z_on"] is not None else 0.0,
                                           "squish_mm": soft_squish_mm(m, d)})
                st["k"] += 1
            r = soft_squeeze.run(kind, p, depth / 1e3, v / 1e3, on_step=on_step)
            st["w"].close()
            print("RIG", kind, v, r.get("peak_N"), r.get("loop_mJ"), flush=True)
    idx.write()


def p2p(a):
    import mujoco
    import physical_analysis as pa
    rec_dir = Path(a.rec)
    z = dict(np.load(rec_dir / "record.npz"))
    meta = json.loads((rec_dir / "record.json").read_text())
    m0 = mujoco.MjModel.from_binary_path(str(rec_dir / "model.mjb"))
    mv = mujoco.MjModel.from_binary_path(str(rec_dir / "model_vis.mjb"))
    idx = pa.Index(a.out)
    b, ex = pa.scene_from_mujoco(mv, contact_model=m0, object_body="obj")
    rec = idx.recording(a.id, a.label, scene=idx.add_scene(b.glb(ex)), group="P2P",
                        desc=f"Policy rollouts on P2P's scene (Sharpa on the arm), {a.label.lower()}; the actor after "
                             f"a {a.trained}, deterministic.")
    E, T1 = z["qpos"].shape[1], z["qpos"].shape[0]
    names = meta["term_names"]
    for e in range(E):
        ep = meta["episodes"][e]
        pe = rec_dir / f"model_e{e}.mjb"
        m = mujoco.MjModel.from_binary_path(str(pe if pe.exists() else rec_dir / "model.mjb"))
        for k, v in TIGHT.items():
            setattr(m.opt, k, v)
        d = mujoco.MjData(m)
        # the first a.seconds, and a clip around the drop when the object leaves the hand (keypoints over 30 cm off
        # the goal after the first success) later than that
        dt = meta["dt"]
        n0 = min(T1, int(round(a.seconds / dt)))
        fs = int(np.argmax(z["succ"][:, e] > 0)) if (z["succ"][:, e] > 0).any() else 0
        far = np.flatnonzero(z["kp"][:, e] > 0.3)
        far = far[far > fs]
        drop = int(far[0]) if len(far) else None
        tail = int(0.3 / dt)                             # clips end 0.3 s after the drop (the object falls past the table)
        if drop is not None and drop < n0:
            clips = [(f"ep{e}", 0, min(T1, drop + tail), f"first {drop * dt:.0f} s, to the drop")]
        else:
            clips = [(f"ep{e}", 0, n0, f"first {a.seconds:g} s")]
            if drop is not None:
                clips.append((f"ep{e}_drop", max(0, drop - int(8 / dt)), min(T1, drop + tail), f"the drop at {drop * dt:.0f} s"))
        for name, t0, t1, what in clips:
            p2p_clip(m, d, z, e, ep, rec, ex, name, t0, t1, what, a.label, names, dt)
        print("P2P", a.id, e, ep["success"], drop, flush=True)
    idx.write()


def p2p_clip(m, d, z, e, ep, rec, ex, name, t0, t1, what, label, names, dt):
    import mujoco
    from physical_analysis import sources
    w = rec.writer(name, dt=dt, ok=bool(ep["success"]), tag=f"world {ep['env']}",
                   label=f"{label}, world {ep['env']}, {what}",
                   meta=dict(object=label, setting="P2P", world=int(ep["env"]), success=bool(ep["success"]),
                             start_s=round(t0 * dt, 2)),
                   kinematics=ex["kinematics"], contact_source="mujoco")
    for t in range(t0, t1):
        d.qpos[:], d.qvel[:] = z["qpos"][t, e], z["qvel"][t, e]
        live = t < z["ctrl"].shape[0] and np.isfinite(z["ctrl"][t, e]).all()
        if live:
            d.ctrl[:] = z["ctrl"][t, e]
        mujoco.mj_forward(m, d)
        sc = dict(kp_cm=100 * float(z["kp"][t, e]), pos_cm=100 * float(z["pos"][t, e]),
                  succ=float(z["succ"][t, e]), squish_mm=soft_squish_mm(m, d))
        if t < z["rew"].shape[0]:
            sc["reward"] = float(z["rew"][t, e])
            sc.update({f"terms.{n}": float(z["terms"][t, e, i]) for i, n in enumerate(names)})
        w.frame(qpos=z["qpos"][t, e].astype(np.float64), contacts=sources.from_mujoco(m, d, zero_forces=not live),
                scalars=sc)
    w.close()


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("rig")
    r.add_argument("out")
    q = sp.add_parser("p2p")
    q.add_argument("rec")
    q.add_argument("out")
    q.add_argument("--id", required=True)
    q.add_argument("--label", required=True)
    q.add_argument("--trained", default="2.4-minute training smoke")
    q.add_argument("--seconds", type=float, default=30.0, help="length of each episode's first clip")
    a = ap.parse_args()
    {"rig": rig, "p2p": p2p}[a.cmd](a)


if __name__ == "__main__":
    main()
