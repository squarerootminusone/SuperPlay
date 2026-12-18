"""Draw the released Play2Perfect play policy's recorded failures (play2perfect-repro tools/p2pclips.py; copied from play2perfect-adapt) with MuJoCo.

    MUJOCO_GL=egl python tools/p2prender.py CLIPS_DIR RUN OUT [--size 480 640] [--view 120 -20 0.45]

CLIPS_DIR holds clips.npz / clips.json from PhysX. RUN is any run of ours with the Sharpa on the KUKA iiwa 14 (its
config gives the drawing model: handplay's visual scene with Play2Perfect's own link meshes). The recorded joint
angles are set by joint name. The object, goal marker and table are added as bodies with their exported meshes
(no collisions), placed by the recorded poses moved into our frame through the robot root: T_ours = B_ours B_isaac^-1
T_isaac (B: the arm's base link). Our own cube is hidden. One mp4 and one contact sheet per clip, the camera on the
object's mean position, the view as our clips (render.py). Writes OUT/p2p_<k>.mp4, OUT/p2p_sheet_<k>.png.
"""
import argparse
import json
import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
COL = dict(object=(0.15, 0.4, 0.85, 1.0), goal=(0.95, 0.95, 0.95, 0.35), table=(0.55, 0.45, 0.35, 1.0))
G_ROBOT, G_OBJ, G_TABLE = -1, -5, -6                     # contact "geoms" of PhysX contacts (scene.json obj_geoms = [G_OBJ])


def qmat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def mquat(R):
    import mujoco
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, R.reshape(-1))
    return q


def physx_contacts(rows, Rt, pt):
    """record.py's contact rows (N, 10: point, normal, world force, separation) and geom pairs (N, 2) of PhysX contact
    rows (p2pclips.py --contacts, one per touching pair averaged over a control step: link (-1 the table), partner (0 a
    link on the object, 1 the object on the table), point 3, normal 3 (along the normal force on the object), normal
    force, separation, friction 3 on the object, count) in our frame. The force stored is the normal plus the friction
    force on the object; replay.js shows forces on the object and flips the stored one when g1 is the object, so for the
    table pair (g1 = object) it is stored negated."""
    C = np.zeros((len(rows), 10), np.float32)
    G = np.zeros((len(rows), 2), np.int32)
    for i, r in enumerate(rows):
        partner, p_, n_, fn, sep, fr = int(r[1]), r[2:5], r[5:8], float(r[8]), float(r[9]), r[10:13]
        n_w, f = Rt @ n_, Rt @ (fn * n_ + fr)
        if partner == 0:                                 # a link on the object
            g = (G_ROBOT, G_OBJ)
        else:                                            # the object on the table
            g, f = (G_OBJ, G_TABLE), -f
        C[i, :3], C[i, 3:6], C[i, 6:9], C[i, 9] = Rt @ p_ + pt, n_w, f, sep
        G[i] = g
    return C, G


def write_replay(rp, m, c, cl, poses, gpose, meta, goals=None, cons=None):
    """One clip in record.py's replay layout: the robot as scene.json/scene.bin (the same for every clip), the clip's
    object, goal and table as extra_geoms of ep<c>.json, body poses per frame in ep<c>.bin, no contacts (PhysX did
    not record them), or PhysX's contacts (cons: per frame record.py's (contact rows, geom pairs))."""
    import mujoco
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from record import scene_geoms
    rp.mkdir(parents=True, exist_ok=True)
    moc = {b for b in range(m.nbody) if m.body_mocapid[b] >= 0}
    if not (rp / "scene.json").exists():
        geoms, meshes, blob, _ = scene_geoms(m, keep=lambda g: m.geom_bodyid[g] not in moc)
        (rp / "scene.bin").write_bytes(blob)
        names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or "" for b in range(m.nbody)]
        (rp / "scene.json").write_text(json.dumps(dict(nbody=int(m.nbody), bodies=names, geoms=geoms, meshes=meshes,
                                                       obj_size=None, kpts=[], geom_names=[], obj_body="p2p_object",
                                                       obj_geoms=[G_OBJ])))
    elif cons is not None:                               # a scene.json from an export without contacts: mark the object
        sj = json.loads((rp / "scene.json").read_text())
        if sj.get("obj_geoms") != [G_OBJ]:
            sj["obj_geoms"] = [G_OBJ]
            (rp / "scene.json").write_text(json.dumps(sj))
    extra, _, _, _ = scene_geoms(m, keep=lambda g: m.geom_bodyid[g] in moc)
    P = np.stack(poses)
    T = len(P)
    rot, pos = [], []
    for gp, gq, op, oq in gpose:
        Rg, Ro = qmat(gq), qmat(oq)
        rot.append(float(np.degrees(np.arccos(np.clip((np.trace(Ro @ Rg.T) - 1) / 2, -1, 1)))))
        pos.append(float(100 * np.linalg.norm(op - gp)))
    if cons is not None:
        CC = np.concatenate([x[0] for x in cons]) if cons else np.zeros((0, 10), np.float32)
        GG = np.concatenate([x[1] for x in cons]) if cons else np.zeros((0, 2), np.int32)
        S = np.cumsum([0] + [len(x[0]) for x in cons]).astype(np.int32)
    else:
        CC, GG, S = np.zeros((0, 10), np.float32), np.zeros((0, 2), np.int32), np.zeros(T + 1, np.int32)
    parts = [P.tobytes(), CC.astype(np.float32).tobytes(), GG.astype(np.int32).tobytes(), S.tobytes()]
    offs = np.cumsum([0] + [len(x) for x in parts]).tolist()
    (rp / f"ep{c}.bin").write_bytes(b"".join(parts))
    dt = float(meta["control_dt"]) * 2                    # the clips keep every other control step
    nul = [None] * T
    g = [int(x) for x in goals[:T]] if goals is not None else None
    info = dict(k=c, env=cl["env"], success=bool(g and g[-1] > 0), positions_only=cons is None, frames=T, every=2, dt=dt,
                goals=g, kind=cl.get("kind"), tool=cl.get("tool"),
                offsets=dict(poses=offs[0], contacts=offs[1], cgeoms=offs[2], cstart=offs[3]), ncontacts=int(len(CC)),
                rot_deg=[round(x, 2) for x in rot], kp_cm=nul, pos_cm=[round(x, 2) for x in pos], succ=[0] * T,
                goal_pos=[[round(float(x), 5) for x in g[0]] for g in gpose],
                goal_R=[[round(float(x), 5) for x in qmat(g[1]).reshape(-1)] for g in gpose],
                reward=nul, terms={}, act_rms=nul, extra_geoms=extra, physx=True)
    (rp / f"ep{c}.json").write_text(json.dumps(info))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clips")
    ap.add_argument("run")
    ap.add_argument("out")
    ap.add_argument("--size", type=int, nargs=2, default=[480, 640])
    ap.add_argument("--view", type=float, nargs=3, default=[120.0, -25.0, 0.8])
    ap.add_argument("--replay", default="", help="also write the clips for the replay viewer (record.py's export "
                    "layout) into this folder; the objects of each clip go in its episode file (extra_geoms)")
    ap.add_argument("--no-video", action="store_true", help="only the replay files (with --replay), no mp4 or sheet")
    ap.add_argument("--base", default="", help="our arm base body name (default: the root body of the arm joints)")
    a = ap.parse_args()
    imageio = None if a.no_video else __import__("imageio")   # (not in every environment; videos only)
    import mujoco
    from nablapo.config import resolve
    from handplay.env import HandPlay
    cd, out = Path(a.clips), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((cd / "clips.json").read_text())
    z = np.load(cd / "clips.npz")
    names = meta["joint_names"]
    xml = HandPlay(resolve(Path(a.run) / "config.resolved.toml").config.task).visual_xml()
    root = ET.fromstring(xml)
    m0 = mujoco.MjModel.from_xml_string(xml)
    # our joints by name, and the arm's base body
    jn = {mujoco.mj_id2name(m0, mujoco.mjtObj.mjOBJ_JOINT, j): j for j in range(m0.njnt)}
    alias = lambda nm: f"joint{nm.rsplit('_', 1)[1]}" if nm.startswith("iiwa14_joint_") else nm   # their arm joints
    match = {i: jn[alias(nm)] for i, nm in enumerate(names) if alias(nm) in jn}
    miss = [nm for nm in names if alias(nm) not in jn]
    print(f"joints: {len(match)} of {len(names)} matched by name; unmatched {miss[:12]}; ours {list(jn)[:40]}", flush=True)
    if not match:
        raise SystemExit("no joint names in common")
    if a.base:
        base = mujoco.mj_name2id(m0, mujoco.mjtObj.mjOBJ_BODY, a.base)
    else:
        b = m0.jnt_bodyid[min(match.values(), key=lambda j: m0.jnt_qposadr[j])]
        while m0.body_parentid[b] != 0 and m0.body_jntnum[m0.body_parentid[b]] > 0:
            b = m0.body_parentid[b]
        base = m0.body_parentid[b] if m0.body_jntnum[b] > 0 else b
    print(f"arm base body: {mujoco.mj_id2name(m0, mujoco.mjtObj.mjOBJ_BODY, base)}", flush=True)
    for g in root.iter("geom"):                      # hide our cube
        if g.get("name") == "obj" or (g.get("class") or "").startswith("obj"):
            g.set("rgba", "0 0 0 0")
    wbody = root.find("worldbody")                   # our own table and props: theirs is drawn instead (floor kept)
    for g in wbody.findall("geom"):
        if g.get("type") != "plane":
            g.set("rgba", "0 0 0 0")
    for b in root.iter("body"):
        if b.get("name") == "obj":
            for g in b.iter("geom"):
                g.set("rgba", "0 0 0 0")
    for c, cl in enumerate(meta["clips"]):
        r = ET.fromstring(ET.tostring(root))
        asset, wb = r.find("asset"), r.find("worldbody")
        if asset is None:
            asset = ET.SubElement(r, "asset")
        parts = []                                   # (part, geom attributes)
        for part in ("object", "goal", "table"):
            for k, info in enumerate(cl["meshes"][part]["shapes"]):
                if info.get("purpose") in ("proxy", "guide"):
                    continue
                M = z[f"c{c}_{part}{k}_M"]
                A = M[:3, :3].T                           # USD row vectors: p_root = p M; here p_root = A p + t
                t = M[3, :3]
                sc = np.linalg.norm(A, axis=0)
                R = A / sc
                rgba = COL[part]
                at = dict(pos=" ".join(f"{x:.6g}" for x in t), quat=" ".join(f"{x:.6g}" for x in mquat(R)))
                kind = info["kind"]
                if kind == "Mesh" and f"c{c}_{part}{k}_v" in z.files:
                    v, f = z[f"c{c}_{part}{k}_v"], z[f"c{c}_{part}{k}_f"]   # already in the prim's frame
                    nm = f"p2p_{part}{k}"
                    ET.SubElement(asset, "mesh", name=nm, vertex=" ".join(f"{x:.6g}" for x in v.reshape(-1)),
                                  face=" ".join(str(int(x)) for x in f.reshape(-1)))
                    parts.append((part, dict(type="mesh", mesh=nm)))
                elif kind == "Cube":
                    h = 0.5 * info["size"] * sc
                    parts.append((part, dict(type="box", size=" ".join(f"{x:.6g}" for x in h), **at)))
                elif kind in ("Capsule", "Cylinder"):
                    ax = "XYZ".index(info.get("axis", "Z"))
                    other = [i for i in range(3) if i != ax]
                    rad = info["radius"] * float(np.mean(sc[other]))
                    hl = 0.5 * info["height"] * sc[ax]
                    Rz = np.eye(3)                        # the MuJoCo shape's z onto the USD axis
                    if ax == 0:
                        Rz = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]], float)
                    elif ax == 1:
                        Rz = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)
                    at["quat"] = " ".join(f"{x:.6g}" for x in mquat(R @ Rz))
                    parts.append((part, dict(type=kind.lower(), size=f"{rad:.6g} {hl:.6g}", **at)))
                elif kind == "Sphere":
                    parts.append((part, dict(type="sphere", size=f"{info['radius'] * float(sc.mean()):.6g}", **at)))
        bodies = {}
        for part in ("object", "goal", "table"):
            body = ET.SubElement(wb, "body", name=f"p2p_{part}", mocap="true")
            for p_, at in parts:
                if p_ == part:
                    ET.SubElement(body, "geom", contype="0", conaffinity="0", group="0",
                                  rgba=" ".join(str(x) for x in COL[part]), **at)
            bodies[part] = body
        m = mujoco.MjModel.from_xml_string(ET.tostring(r, encoding="unicode"))
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        q = z[f"c{c}_q"]
        palm = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "link7")   # their palm is merged into link 7

        def pose_at(t):                                   # our model at frame t: joints set, kinematics done
            for i, j in match.items():
                d.qpos[m.jnt_qposadr[j]] = q[t, i]
            mujoco.mj_kinematics(m, d)
            return (d.xpos[base].copy(), d.xmat[base].reshape(3, 3).copy(), d.xpos[palm].copy(),
                    d.xmat[palm].reshape(3, 3).copy())
        T_ = len(q)
        bp = z[f"c{c}_bp"].astype(np.float64) if f"c{c}_bp" in z.files else None   # (T, 2, 7): their link 0, palm
        if bp is not None:
            Bo_p, Bo_R, _, _ = pose_at(0)
            A_R = Bo_R @ qmat(bp[0, 0, 3:]).T             # their world -> ours, through the arm's base link
            A_p = Bo_p - A_R @ bp[0, 0, :3]
            err = []
            for t in range(T_):                           # the palms should then agree at every frame
                _, _, Po, _ = pose_at(t)
                err.append(np.linalg.norm(Po - (A_R @ bp[t, 1, :3] + A_p)))
            err = np.asarray(err)
            per_frame = err.max() > 0.01
            print(f"clip {c}: link-7 mismatch after aligning on the base link: median {100 * np.median(err):.2f} cm, "
                  f"max {100 * err.max():.2f} cm" + (" -> aligning on the palm at every frame" if per_frame else ""), flush=True)
        else:
            per_frame = False
            root_ = z[f"c{c}_root"]
            Bo_p, Bo_R, _, _ = pose_at(0)
            A_R = Bo_R @ qmat(root_[3:7].astype(np.float64)).T
            A_p = Bo_p - A_R @ root_[:3].astype(np.float64)

        def align(t):
            if not per_frame:
                return A_R, A_p
            _, _, Po, PoR = pose_at(t)
            R_ = PoR @ qmat(bp[t, 1, 3:]).T
            return R_, Po - R_ @ bp[t, 1, :3]
        mid = {part: m.body_mocapid[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"p2p_{part}")] for part in bodies}
        key = dict(object="op", goal="gp", table="tp")
        rd = None if a.no_video else mujoco.Renderer(m, height=a.size[0], width=a.size[1])
        cam = mujoco.MjvCamera()
        cam.azimuth, cam.elevation, cam.distance = a.view
        R0_, p0_ = align(0)
        cam.lookat[:] = R0_ @ z[f"c{c}_op"][:, :3].astype(np.float64).mean(0) + p0_
        frames, poses, gpose = [], [], []
        con_rows = z[f"c{c}_con"] if f"c{c}_con" in z.files else None
        cons = [] if con_rows is not None else None
        for t in range(T_):
            Rt, pt = align(t)
            if con_rows is not None:
                cs = z[f"c{c}_cstart"]
                cons.append(physx_contacts(con_rows[cs[t]:cs[t + 1]].astype(np.float64), Rt, pt))
            pose_at(t)
            for part, k_ in key.items():
                x = z[f"c{c}_{k_}"][t].astype(np.float64)
                d.mocap_pos[mid[part]] = Rt @ x[:3] + pt
                d.mocap_quat[mid[part]] = mquat(Rt @ qmat(x[3:7]))
            mujoco.mj_forward(m, d)
            if a.replay:
                poses.append(np.concatenate([d.xpos, d.xquat], -1).astype(np.float32))
                gpose.append((d.mocap_pos[mid["goal"]].copy(), d.mocap_quat[mid["goal"]].copy(),
                              d.mocap_pos[mid["object"]].copy(), d.mocap_quat[mid["object"]].copy()))
            if rd is None:
                continue
            rd.update_scene(d, camera=cam)
            if t == 0:
                rd.render(); rd.render()                  # (the first EGL frames can be garbage)
            frames.append(rd.render().copy())
        if rd is not None:
            rd.close()
        if a.replay:
            write_replay(Path(a.replay), m, c, cl, poses, gpose, meta,
                         z[f"c{c}_succ"] if f"c{c}_succ" in z.files else None, cons)
            if cons is not None:
                ob = [x[0][x[1][:, 1] == G_OBJ] for x in cons]
                fnv = [float(np.abs((x[:, 6:9] * x[:, 3:6]).sum(-1)).sum()) for x in ob]
                print(f"CONTACTS clip {c}: {sum(len(x[0]) for x in cons)} rows, on the object per frame median "
                      f"{np.median([len(x) for x in ob]):.0f}, normal force on the object per frame median {np.median(fnv):.2f} N "
                      f"max {max(fnv):.2f} N", flush=True)
        if frames:
            imageio.mimwrite(out / f"p2p_{c}.mp4", frames, fps=cl["fps"], quality=8, macro_block_size=1)
            idx = np.linspace(0, len(frames) - 1, 6).astype(int)
            imageio.imwrite(out / f"p2p_sheet_{c}.png", np.concatenate([frames[i][::2, ::2] for i in idx], 1))
        print(f"CLIP {c} {cl['kind']} env {cl['env']} {T_} frames, shapes {[(p_, at["type"]) for p_, at in parts]}", flush=True)
    print("P2P_RENDER_OK", flush=True)


if __name__ == "__main__":
    sys.exit(main())
