"""Self-collision shapes for the Sharpa hand, scored against its visual meshes on recorded frames (no stepping).

Builds the drawing scene (visual meshes) with several shape sets on the hand bodies, each on its own contact bit so
sets never touch each other:
  mesh   the visual meshes (MuJoCo collides their convex hulls): the reference
  cur    the collision shapes the scene uses now (tools/sharpa_mjcf.py: bounding box / capsule of each link)
  q<P>   shapes fitted to the visual meshes: a capsule per phalanx and thumb metacarpal with the P-th percentile of the
         vertices' distance from the axis as radius, a box for palm and pinky metacarpal from the (100-P)/2 .. (100+P)/2
         percentiles along the principal axes
Then replays recorded joint angles (tools/record.py's record.npz, p2prender's clips.npz) and stores every hand-hand
overlap (frame, body1, body2, set, depth). Analysis: tools/selfgeom_stats.py.

    python selfgeom.py OUT.npz --nm REC_DIR --isaac CLIPS_DIR [--every 2] [--q 80 90 100] [--write-shapes OUT.json]
"""
import argparse
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from handplay import scene  # noqa: E402

BOX = ("left_hand_C_MC", "left_pinky_MC")
NO_COLLIDE = ("CMC_VL", "MCP_VL")
BIT = {"mesh": 4, "cur": 2}


def hand_bodies(m):
    return [b for b in range(m.nbody) if mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b).startswith("left_")]


def body_verts(m, b):
    """Vertices of the visual meshes of body b, in the body frame."""
    out = []
    for g in range(m.ngeom):
        if m.geom_bodyid[g] != b or m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        k = m.geom_dataid[g]
        mn = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_MESH, k)
        if mn == "sharpa_mount" or mn.endswith("_hull"):   # the wrist adapter (fingers never get there); convex hulls
            continue
        V = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]]
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, m.geom_quat[g])
        out.append(V @ R.reshape(3, 3).T + m.geom_pos[g])
    return np.concatenate(out) if out else None


def fit(V, kind, q):
    c0 = V.mean(0)
    _, _, Wt = np.linalg.svd(V - c0, full_matrices=False)
    U = Wt.T
    if np.linalg.det(U) < 0:
        U[:, 2] *= -1
    P = (V - c0) @ U
    enc = q > 100
    if enc:                     # enclosing: all but the outermost 0.5% of the vertices (101), or all of them (102)
        q = 100.0 if q >= 102 else 99.5
    if kind == "box":
        lo, hi = np.percentile(P, (100 - q) / 2, 0), np.percentile(P, (100 + q) / 2, 0)
        R = U
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, R.ravel())
        return dict(type="box", size=0.5 * (hi - lo), pos=c0 + U @ (0.5 * (hi + lo)), quat=quat)
    t = P[:, 0]
    # the axis through the cross-sections' centres: a line fitted to the (y, z) centre along t
    A = np.stack([t, np.ones_like(t)], 1)
    cy, cz = (np.linalg.lstsq(A, P[:, k], rcond=None)[0] for k in (1, 2))
    rho = np.hypot(P[:, 1] - (cy[0] * t + cy[1]), P[:, 2] - (cz[0] * t + cz[1]))
    r = float(np.percentile(rho, q))
    t0, t1 = t.min() + r, t.max() - r
    if enc:                     # end caps that reach every kept vertex: a capsule end at t.max() - r leaves a blunt
        keep = rho <= r + 1e-12     # link's rim outside its hemisphere, by up to (sqrt 2 - 1) r
        h = np.sqrt(np.maximum(r * r - rho[keep] ** 2, 0.0))
        t0, t1 = float((t[keep] + h).min()), float((t[keep] - h).max())
        if t1 < t0:                 # one point reaches them all: any s in [t1, t0]
            c = 0.5 * (t0 + t1)
            t0, t1 = c - 1e-4, c + 1e-4
    elif t1 - t0 < 2e-4:                                # a ball-like link: a short capsule
        c = 0.5 * (t.min() + t.max())
        t0, t1 = c - 1e-4, c + 1e-4
    ends = [c0 + U @ np.array([s, cy[0] * s + cy[1], cz[0] * s + cz[1]]) for s in (t0, t1)]
    return dict(type="capsule", size=np.array([r]), fromto=np.concatenate(ends))


def fmt(x):
    return " ".join(f"{v:.6g}" for v in np.ravel(x))


def build(qs):
    xml = scene.compose(hand="sharpa", arm="iiwa14", arm_table=True, visual=True, self_collide=False)
    m0 = mujoco.MjModel.from_xml_string(xml)
    hb = hand_bodies(m0)
    names = {b: mujoco.mj_id2name(m0, mujoco.mjtObj.mjOBJ_BODY, b) for b in hb}
    shapes = {f"q{q}": {} for q in qs}
    for b in hb:
        n = names[b]
        V = body_verts(m0, b)
        if V is None or (any(s in n for s in NO_COLLIDE) and n != "left_thumb_MCP_VL"):
            continue
        for q in qs:
            shapes[f"q{q}"][n] = fit(V, "box" if n in BOX else "capsule", q)
    root = ET.fromstring(xml)
    for i, q in enumerate(qs):
        BIT[f"q{q}"] = 8 << i
    for el in root.iter("body"):
        n = el.get("name", "")
        hand = n.startswith("left_")
        for g in list(el.findall("geom")):
            if hand and g.get("type") == "mesh" or (hand and g.get("class") == "sharpa_visual"):
                g.set("contype", str(BIT["mesh"]))
                g.set("conaffinity", str(BIT["mesh"]))
            elif hand and g.get("name", "").endswith("_c"):
                g.set("contype", str(BIT["cur"]))
                g.set("conaffinity", str(BIT["cur"]))
            else:
                g.set("contype", "0")
                g.set("conaffinity", "0")
            g.set("margin", "0")
            g.set("gap", "0")
        if hand:
            for key, sh in shapes.items():
                s = sh.get(n)
                if s is None:
                    continue
                a = dict(name=f"{n}_{key}", type=s["type"], size=fmt(s["size"]), contype=str(BIT[key]),
                         conaffinity=str(BIT[key]), group="5", margin="0", gap="0", mass="0")
                if s["type"] == "box":
                    a.update(pos=fmt(s["pos"]), quat=fmt(s["quat"]))
                else:
                    a.update(fromto=fmt(s["fromto"]))
                ET.SubElement(el, "geom", **a)
    for el in root.iter():                              # geom defaults that set contype would otherwise leak
        if el.tag == "geom" and el.get("contype") is None:
            el.set("contype", "0")
            el.set("conaffinity", "0")
    opt = root.find("option")
    flag = opt.find("flag") if opt is not None else None
    if flag is not None:
        flag.set("contact", "enable")
    m = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    m.opt.disableflags &= ~int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
    return m, shapes


def setname(m, g):
    t = int(m.geom_contype[g])
    return next(k for k, v in BIT.items() if v == t)


def overlaps(m, d):
    mujoco.mj_fwdPosition(m, d)
    out = {}
    for c in d.contact[:d.ncon]:
        if c.dist >= 0:
            continue
        b1, b2 = sorted((int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])))
        k = (b1, b2, setname(m, c.geom1))
        out[k] = max(out.get(k, 0.0), -c.dist)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--nm")
    ap.add_argument("--isaac")
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--q", type=int, nargs="+", default=[80, 90, 100])
    ap.add_argument("--write-shapes")
    a = ap.parse_args()
    m, shapes = build(a.q)
    d = mujoco.MjData(m)
    jid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)
    rows = []                                           # (source 0 rest/1 nm/2 isaac, episode, frame, b1, b2, set, depth)
    sets = list(BIT)

    def push(src, ep, f, ov):
        for (b1, b2, s), v in ov.items():
            rows.append((src, ep, f, b1, b2, sets.index(s), v))

    d.qpos[:] = m.qpos0
    for j in range(m.njnt):
        if mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j).startswith("left_"):
            d.qpos[m.jnt_qposadr[j]] = np.clip(0.0, *m.jnt_range[j]) if m.jnt_limited[j] else 0.0
    push(0, 0, 0, overlaps(m, d))
    nframes = {}
    if a.nm:
        src = Path(a.nm)
        z = np.load(src / "record.npz")
        me = mujoco.MjModel.from_binary_path(str(src / "model_e0.mjb"))
        pairs = []
        for j in range(me.njnt):
            n = mujoco.mj_id2name(me, mujoco.mjtObj.mjOBJ_JOINT, j)
            if n.startswith(("left_", "iiwa14")) and jid(n) >= 0:
                pairs.append((me.jnt_qposadr[j], m.jnt_qposadr[jid(n)]))
        s_, t_ = map(list, zip(*pairs))
        Q = z["qpos"]
        for k in range(Q.shape[1]):
            for f in range(0, Q.shape[0], a.every):
                d.qpos[:] = m.qpos0
                d.qpos[t_] = Q[f, k, s_]
                push(1, k, f, overlaps(m, d))
        nframes["nm"] = Q.shape[1] * len(range(0, Q.shape[0], a.every))
    if a.isaac:
        src = Path(a.isaac)
        z = np.load(src / "clips.npz")
        names = json.loads((src / "clips.json").read_text())["joint_names"]
        adr = [m.jnt_qposadr[jid(n)] for n in names]
        ks = sorted(int(k[1:-2]) for k in z.files if k.endswith("_q"))
        n = 0
        for k in ks:
            q = z[f"c{k}_q"]
            for f in range(0, q.shape[0], a.every):
                d.qpos[:] = m.qpos0
                d.qpos[adr] = q[f]
                push(2, k, f, overlaps(m, d))
                n += 1
        nframes["isaac"] = n
    bn = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) for b in range(m.nbody)]
    np.savez(a.out, rows=np.array(rows, dtype=np.float64), sets=np.array(sets), bodies=np.array(bn),
             nframes=json.dumps(nframes))
    if a.write_shapes:
        Path(a.write_shapes).write_text(json.dumps({k: {n: {kk: (np.asarray(vv).tolist() if kk != "type" else vv)
                                                            for kk, vv in s.items()} for n, s in sh.items()}
                                                    for k, sh in shapes.items()}, indent=1))
    print("frames", nframes, "rows", len(rows), "sets", sets)


if __name__ == "__main__":
    main()
