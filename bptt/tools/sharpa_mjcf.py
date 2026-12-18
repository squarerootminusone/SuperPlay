"""The left Sharpa hand of Play2Perfect (assets/urdf/kuka_sharpa_description, iiwa14_left_sharpa_adjusted_restricted)
as MJCF for the engine: handplay/assets/sharpa_left_hand.xml, plus its visual meshes and the arm's in
handplay/assets/sharpa/ (drawing only).

  python tools/sharpa_mjcf.py URDF_DIR [--out handplay/assets]

What changes against the URDF:
- the hand only (from left_hand_C_MC down); fixed links (elastomer pads, fingertip frames) are fused into their
  distal phalanx, masses and inertias combined;
- every collision mesh becomes one primitive fitted to its vertices in the principal axes: the palm and the pinky
  metacarpal a box, the thumb metacarpal and every phalanx a capsule (the distal one fitted to phalanx and pad
  together); the small knuckle links (CMC_VL, MCP_VL, mass 1e-6) do not collide;
- one position servo per joint with Play2Perfect's gains (stiffness, damping, armature of robots.KUKA_SHARPA), the
  URDF's effort limits as force ranges and its joint ranges as control ranges;
- grasp_site in the palm: Play2Perfect's palm centre (0, -0.02, 0.16 in iiwa14_link_7), with z along the fingers
  and -y the palm's outward normal (the side the fingers curl to), as the Shadow's grasp_site.
It also checks that the URDF's arm frames are Menagerie's iiwa 14 frames (so the hand mounts on Menagerie's link7
as on the URDF's) and prints the fitted primitives.
"""
import argparse
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
ROOT = "left_hand_C_MC"
BOX = ("left_hand_C_MC", "left_pinky_MC")
SLAB = {"PP": 0.5, "MP": 0.75, "DP": 0.75}              # the side slabs' share of the enclosing box's height, per phalanx
ENCLOSE_ALSO = ("left_thumb_MCP_VL",)                 # a knuckle link without a collision shape that the thumb's pairs need
NO_COLLIDE = ("left_thumb_CMC_VL", "left_thumb_MCP_VL", "left_index_MCP_VL", "left_middle_MCP_VL",
              "left_ring_MCP_VL", "left_pinky_MCP_VL")
# robots.KUKA_SHARPA: stiffness (Nm/rad), damping (Nm s/rad), armature (kg m^2)
KP = {"left_1_thumb_CMC_FE": 6.95, "left_thumb_CMC_AA": 13.2, "left_thumb_MCP_FE": 4.76, "left_thumb_MCP_AA": 6.62,
      "left_thumb_IP": 0.9, "left_5_pinky_CMC": 1.38}
KV = {"left_1_thumb_CMC_FE": 0.28676845, "left_thumb_CMC_AA": 0.40845109, "left_thumb_MCP_FE": 0.20394083,
      "left_thumb_MCP_AA": 0.24044435, "left_thumb_IP": 0.04190723, "left_5_pinky_CMC": 0.02782345}
ARM = {"left_1_thumb_CMC_FE": 0.0032, "left_thumb_CMC_AA": 0.0032, "left_thumb_MCP_FE": 0.00265,
       "left_thumb_MCP_AA": 0.00265, "left_thumb_IP": 0.0006, "left_5_pinky_CMC": 0.00012}
for f in ("index", "middle", "ring", "pinky"):
    n = {"index": "2", "middle": "3", "ring": "4", "pinky": "5"}[f]
    fe = f"left_{n}_{f}_MCP_FE" if f != "pinky" else "left_pinky_MCP_FE"
    KP.update({fe: 4.76, f"left_{f}_MCP_AA": 6.62, f"left_{f}_PIP": 0.9, f"left_{f}_DIP": 0.9})
    KV.update({fe: 0.2085923, f"left_{f}_MCP_AA": 0.2459553, f"left_{f}_PIP": 0.04243184, f"left_{f}_DIP": 0.0350446})
    ARM.update({fe: 0.00265, f"left_{f}_MCP_AA": 0.00265, f"left_{f}_PIP": 0.0006, f"left_{f}_DIP": 0.00042})
# the mount in iiwa14_link_7: joint_ee (z 0.045), iiwa14_sharpa (yaw 0.261799), sharpa_mount_joint (z 0.05, yaw -pi/2)
P2P_PALM_LINK7 = np.array([0.0, -0.02, 0.16])


def rpy_mat(rpy):
    r, p, y = rpy
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def mat_quat(R):
    import mujoco
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, np.float64).reshape(9))
    return q


def origin(el):
    o = el.find("origin") if el is not None else None
    xyz = np.array([float(v) for v in (o.get("xyz", "0 0 0") if o is not None else "0 0 0").split()])
    rpy = np.array([float(v) for v in (o.get("rpy", "0 0 0") if o is not None else "0 0 0").split()])
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = rpy_mat(rpy), xyz
    return T


def read_stl(path):
    b = Path(path).read_bytes()
    if b[:5] == b"solid" and b"facet" in b[:400]:
        v = [list(map(float, ln.split()[1:4])) for ln in b.decode(errors="ignore").splitlines() if ln.strip().startswith("vertex")]
        return np.array(v)
    n = int(np.frombuffer(b[80:84], np.uint32)[0])
    rec = np.frombuffer(b[84:84 + 50 * n], dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))
    return rec["v"].reshape(-1, 3).astype(np.float64)


def write_stl(path, V):
    """Binary STL of the triangles V (3T, 3) (MuJoCo reads binary STL only)."""
    tri = np.asarray(V, np.float32).reshape(-1, 3, 3)
    rec = np.zeros(len(tri), dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))
    rec["v"] = tri
    Path(path).write_bytes(b"\0" * 80 + np.uint32(len(tri)).tobytes() + rec.tobytes())


def fit(V, kind):
    """A box or capsule around the points V (N, 3): principal axes, extents from min to max along each."""
    c0 = V.mean(0)
    _, _, Wt = np.linalg.svd(V - c0, full_matrices=False)
    U = Wt.T
    if np.linalg.det(U) < 0:
        U[:, 2] *= -1
    P = (V - c0) @ U
    lo, hi = P.min(0), P.max(0)
    half, ctr = 0.5 * (hi - lo), c0 + U @ (0.5 * (hi + lo))
    if kind == "box":
        return dict(type="box", size=half, pos=ctr, quat=mat_quat(U))
    r = 0.5 * (half[1] + half[2])
    hl = max(half[0] - r, 1e-3)
    return dict(type="capsule", size=np.array([r]), fromto=np.concatenate([ctr - U[:, 0] * hl, ctr + U[:, 0] * hl]))


def fit_enclose(V, kind):
    """A box or capsule that encloses every point of V (N, 3) (the visual meshes): principal axes; a capsule's radius is
    the largest distance from the axis line through the cross-sections' centres, its ends where the hemispheres just
    reach every point (an end at the extreme point minus the radius would leave a blunt link's rim outside)."""
    c0 = V.mean(0)
    _, _, Wt = np.linalg.svd(V - c0, full_matrices=False)
    U = Wt.T
    if np.linalg.det(U) < 0:
        U[:, 2] *= -1
    P = (V - c0) @ U
    if kind == "box":
        lo, hi = P.min(0), P.max(0)
        return dict(type="box", size=0.5 * (hi - lo), pos=c0 + U @ (0.5 * (hi + lo)), quat=mat_quat(U))
    t = P[:, 0]
    A = np.stack([t, np.ones_like(t)], 1)
    cy, cz = (np.linalg.lstsq(A, P[:, k], rcond=None)[0] for k in (1, 2))
    rho = np.hypot(P[:, 1] - (cy[0] * t + cy[1]), P[:, 2] - (cz[0] * t + cz[1]))
    r = float(rho.max())
    h = np.sqrt(np.maximum(r * r - rho ** 2, 0.0))
    t0, t1 = float((t + h).min()), float((t - h).max())
    if t1 < t0:                                         # one point reaches them all
        c = 0.5 * (t0 + t1)
        t0, t1 = c - 1e-4, c + 1e-4
    ends = [c0 + U @ np.array([x, cy[0] * x + cy[1], cz[0] * x + cz[1]]) for x in (t0, t1)]
    return dict(type="capsule", size=np.array([r]), fromto=np.concatenate(ends))


def fmt(x):
    return " ".join(f"{v:.6g}" for v in np.ravel(x))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("urdf_dir")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "handplay" / "assets"))
    a = ap.parse_args()
    import mujoco
    src = Path(a.urdf_dir)
    urdf = ET.parse(src / "iiwa14_left_sharpa_adjusted_restricted.urdf").getroot()
    links = {l.get("name"): l for l in urdf.findall("link")}
    joints = {j.find("child").get("link"): j for j in urdf.findall("joint")}
    kids = {}
    for j in urdf.findall("joint"):
        kids.setdefault(j.find("parent").get("link"), []).append(j.find("child").get("link"))
    out = Path(a.out)
    mdir = out / "sharpa"
    mdir.mkdir(parents=True, exist_ok=True)
    report = {}

    def fused(name, T):
        """(link, transform in the moving body) for name and its fixed descendants."""
        res = [(name, T)]
        for c in kids.get(name, []):
            if joints[c].get("type") == "fixed":
                res += fused(c, T @ origin(joints[c]))
        return res

    def inertial(group):
        M, mc, parts = 0.0, np.zeros(3), []
        for ln, T in group:
            el = links[ln].find("inertial")
            if el is None:
                continue
            m = float(el.find("mass").get("value"))
            Ti = T @ origin(el)
            i = el.find("inertia")
            Il = np.array([[float(i.get("ixx")), float(i.get("ixy")), float(i.get("ixz"))],
                           [float(i.get("ixy")), float(i.get("iyy")), float(i.get("iyz"))],
                           [float(i.get("ixz")), float(i.get("iyz")), float(i.get("izz"))]])
            parts.append((m, Ti[:3, 3], Ti[:3, :3] @ Il @ Ti[:3, :3].T))
            M += m
            mc += m * Ti[:3, 3]
        c = mc / M
        I = np.zeros((3, 3))
        for m, p, Ib in parts:
            d = p - c
            I += Ib + m * (d @ d * np.eye(3) - np.outer(d, d))
        I = 0.5 * (I + I.T)
        w = np.linalg.eigvalsh(I)
        if w.min() < 1e-9:                             # the massless knuckle links: a tiny isotropic inertia
            I = I + (1e-9 - min(w.min(), 0)) * np.eye(3)
        return M, c, I

    meshes = set()
    enclose = []

    def body(name, T_parent, parent_el):
        group = fused(name, np.eye(4))
        el = ET.SubElement(parent_el, "body", name=name, pos=fmt(T_parent[:3, 3]), quat=fmt(mat_quat(T_parent[:3, :3])))
        j = joints.get(name)
        if j is not None and j.get("type") == "revolute" and name != ROOT:
            jn = j.get("name")
            lim = j.find("limit")
            lo, hi = float(lim.get("lower")), float(lim.get("upper"))
            ET.SubElement(el, "joint", name=jn, axis=j.find("axis").get("xyz"), range=f"{lo} {hi}",
                          armature=str(ARM[jn]), damping="0", frictionloss="0")
            act.append(ET.Element("position", name=f"a_{jn}", joint=jn, kp=str(KP[jn]), kv=str(KV[jn]),
                                  ctrlrange=f"{lo} {hi}", forcerange=f"-{lim.get('effort')} {lim.get('effort')}"))
        M, c, I = inertial(group)
        ET.SubElement(el, "inertial", pos=fmt(c), mass=f"{M:.6g}",
                      fullinertia=fmt([I[0, 0], I[1, 1], I[2, 2], I[0, 1], I[0, 2], I[1, 2]]))
        # visual meshes (group 2, no contacts); collision: one primitive per moving body
        V = []
        for ln, T in group:
            for v in links[ln].findall("visual"):
                f = v.find("geometry/mesh").get("filename").split("/")[-1]
                meshes.add(f)
                Tv = T @ origin(v)
                ET.SubElement(el, "geom", **{"class": "sharpa_visual"}, mesh=Path(f).stem,
                              pos=fmt(Tv[:3, 3]), quat=fmt(mat_quat(Tv[:3, :3])))
            for cl in links[ln].findall("collision"):
                f = cl.find("geometry/mesh").get("filename").split("/")[-1]
                Tc = T @ origin(cl)
                pts = read_stl(src / "left_sharpa_meshes" / f)
                V.append(pts @ Tc[:3, :3].T + Tc[:3, 3])
        if V and name not in NO_COLLIDE:
            g = fit(np.concatenate(V), "box" if name in BOX else "capsule")
            attrs = {"name": f"{name}_c", "class": "sharpa_collision", "type": g["type"], "size": fmt(g["size"])}
            if g["type"] == "box":
                attrs.update(pos=fmt(g["pos"]), quat=fmt(g["quat"]))
            else:
                attrs.update(fromto=fmt(g["fromto"]))
            ET.SubElement(el, "geom", **attrs)
            report[name] = {k: np.round(v, 4).tolist() for k, v in g.items() if k != "type"} | {"type": g["type"]}
        if name not in NO_COLLIDE or name in ENCLOSE_ALSO:
            enclose.append((name, el))                 # its enclosing shape: fitted once the meshes are compiled
        for c in kids.get(name, []):
            jc = joints[c]
            if jc.get("type") == "revolute":
                body(c, origin(jc), el)
            else:                                      # fixed: fused above; its revolute descendants hang below it
                Tf = origin(jc)
                for cc in kids.get(c, []):
                    if joints[cc].get("type") == "revolute":
                        body(cc, Tf @ origin(joints[cc]), el)
        return el

    root = ET.Element("mujoco", model="sharpa_left_hand")
    ET.SubElement(root, "compiler", angle="radian", meshdir="sharpa", autolimits="true")
    ET.SubElement(root, "option", cone="elliptic", impratio="10")
    dft = ET.SubElement(ET.SubElement(root, "default"), "default", **{"class": "sharpa"})
    ET.SubElement(ET.SubElement(dft, "default", **{"class": "sharpa_visual"}), "geom", type="mesh", contype="0",
                  conaffinity="0", group="2", rgba="0.82 0.82 0.85 1")
    ET.SubElement(ET.SubElement(dft, "default", **{"class": "sharpa_collision"}), "geom", group="3", condim="3",
                  friction="1 0.005 0.0001", solimp="0.5 0.99 0.0001", solref="0.005 1")
    ET.SubElement(ET.SubElement(dft, "default", **{"class": "sharpa_enclose"}), "geom", contype="0", conaffinity="0",
                  group="4", condim="3", friction="1 0.005 0.0001", solimp="0.5 0.99 0.0001", solref="0.005 1",
                  rgba="0.9 0.3 0.3 0.3")
    asset = ET.SubElement(root, "asset")
    wb = ET.SubElement(root, "worldbody")
    act = ET.Element("actuator")
    palm = body(ROOT, np.eye(4), wb)
    palm.set("childclass", "sharpa")
    root.append(act)
    for f in sorted(meshes):
        ET.SubElement(asset, "mesh", name=Path(f).stem, file=Path(f).stem + ".stl")
        write_stl(mdir / (Path(f).stem + ".stl"), read_stl(src / "left_sharpa_meshes" / f))
    # the mount between the flange and the palm (visual only; the URDF gives it no shape): in the palm frame
    Vm = read_stl(src / "sharpa_mount.stl")
    scale = 1e-3 if np.abs(Vm).max() > 1.0 else 1.0    # millimetres or metres
    write_stl(mdir / "sharpa_mount.stl", Vm * scale)
    ET.SubElement(asset, "mesh", name="sharpa_mount", file="sharpa_mount.stl")
    ET.SubElement(palm, "geom", **{"class": "sharpa_visual"}, mesh="sharpa_mount", pos="0 0 -0.05",
                  quat=fmt(mat_quat(rpy_mat([0, 0, 1.5708]))), rgba="0.3 0.3 0.32 1")
    report["mount_bbox"] = dict(lo=np.round(Vm.min(0) * scale, 4).tolist(), hi=np.round(Vm.max(0) * scale, 4).tolist(),
                                type="mesh")
    for i in range(8):                                 # the arm's visual meshes, in the URDF's link frames
        write_stl(mdir / f"iiwa_link_{i}.stl", read_stl(src / "new_iiwa14_meshes" / "visual" / f"link_{i}.stl"))

    xml_path = out / "sharpa_left_hand.xml"
    xml_path.write_text(ET.tostring(root, encoding="unicode"))
    m = mujoco.MjModel.from_xml_path(str(xml_path))
    # the shapes that enclose each link's visual meshes (<body>_e: self-contact pairs, task.hand_shapes=enclose; in no
    # contact here), fitted to the vertices of the compiled meshes (those that are drawn and collided), the mount left out
    for name, el in enclose:
        b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, name)
        Vb = []
        for g in range(m.ngeom):
            k = m.geom_dataid[g]
            if m.geom_bodyid[g] != b or m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH or \
                    mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_MESH, k) == "sharpa_mount":
                continue
            R = np.zeros(9)
            mujoco.mju_quat2Mat(R, m.geom_quat[g])
            Vb.append(m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]] @ R.reshape(3, 3).T + m.geom_pos[g])
        g = fit_enclose(np.concatenate(Vb).astype(np.float64), "box" if name in BOX else "capsule")
        attrs = {"name": f"{name}_e", "class": "sharpa_enclose", "type": g["type"], "size": fmt(g["size"])}
        attrs.update(dict(pos=fmt(g["pos"]), quat=fmt(g["quat"])) if g["type"] == "box" else dict(fromto=fmt(g["fromto"])))
        last = max(i for i, c in enumerate(el) if c.tag == "geom")
        el.insert(last + 1, ET.Element("geom", **attrs))
    # side slabs (<body>_s, class sharpa_self: the self-contact pairs of side-by-side fingers): each finger phalanx's
    # enclosing box at a share of its height (SLAB), exact across the finger's width, so that neighbours that sit 1-2 mm
    # apart in the open hand do not touch there (the full box's and an enclosing capsule's rims would)
    ET.SubElement(ET.SubElement(dft, "default", **{"class": "sharpa_self"}), "geom", type="box", contype="0",
                  conaffinity="0", group="4", condim="3", friction="1 0.005 0.0001", solimp="0.5 0.99 0.0001",
                  solref="0.005 1", rgba="0.3 0.5 0.9 0.3")
    for f in ("index", "middle", "ring", "pinky"):
        for p, share in SLAB.items():
            name = f"left_{f}_{p}"
            b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, name)
            Vb = []
            for g in range(m.ngeom):
                k = m.geom_dataid[g]
                if m.geom_bodyid[g] != b or m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
                    continue
                R = np.zeros(9)
                mujoco.mju_quat2Mat(R, m.geom_quat[g])
                Vb.append(m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]] @ R.reshape(3, 3).T + m.geom_pos[g])
            g = fit_enclose(np.concatenate(Vb).astype(np.float64), "box")
            size = np.array(g["size"], float)
            size[1 + int(np.argmax(size[1:]))] *= share          # the height: the larger of the two minor axes
            el = next(e for e in root.iter("body") if e.get("name") == name)
            last = max(i for i, c in enumerate(el) if c.tag == "geom")
            el.insert(last + 1, ET.Element("geom", **{"name": f"{name}_s", "class": "sharpa_self", "size": fmt(size),
                                                      "pos": fmt(g["pos"]), "quat": fmt(g["quat"])}))

    # trimmed shapes for the pairs whose links sit within a millimetre or two in the open hand (class sharpa_self):
    # the index, middle and ring proximal phalanges' fitted capsules 0.25 mm thinner (<body>_p); the palm's surface
    # next to the pinky's knuckle (<palm>_k: the box around the palm's vertices within 18 mm of the knuckle, its
    # knuckle side pulled back 2 mm) and the knuckle's enclosing capsule (<pinky_MCP_VL>_v); the ring's knuckle's
    # enclosing capsule 0.6 mm thinner (<ring_MCP_VL>_v), against the pinky's metacarpal
    def add(name, attrs):
        el = next(e for e in root.iter("body") if e.get("name") == name)
        last = max(i for i, c in enumerate(el) if c.tag == "geom")
        el.insert(last + 1, ET.Element("geom", **{"class": "sharpa_self", **attrs}))

    def verts(name):
        b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, name)
        Vb = []
        for g in range(m.ngeom):
            k = m.geom_dataid[g]
            if m.geom_bodyid[g] != b or m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH or \
                    mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_MESH, k) == "sharpa_mount":
                continue
            R = np.zeros(9)
            mujoco.mju_quat2Mat(R, m.geom_quat[g])
            Vb.append(m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]] @ R.reshape(3, 3).T + m.geom_pos[g])
        return np.concatenate(Vb).astype(np.float64)
    for f in ("index", "middle", "ring"):
        name = f"left_{f}_PP"
        c = next(g for g in next(e for e in root.iter("body") if e.get("name") == name).findall("geom")
                 if g.get("name") == f"{name}_c")
        add(name, {"name": f"{name}_p", "type": "capsule", "size": fmt([float(c.get("size")) - 0.25e-3]),
                   "fromto": c.get("fromto")})
    dk = mujoco.MjData(m)
    mujoco.mj_forward(m, dk)
    bk, bp = (mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n) for n in ("left_pinky_MCP_VL", ROOT))
    Vk = verts("left_pinky_MCP_VL") @ dk.xmat[bk].reshape(3, 3).T + dk.xpos[bk]
    Vp = verts(ROOT)
    Vpw = Vp @ dk.xmat[bp].reshape(3, 3).T + dk.xpos[bp]
    near = np.array([np.linalg.norm(Vk - v, axis=1).min() for v in Vpw]) < 18e-3
    g = fit_enclose(Vp[near], "box")
    Rb = np.zeros(9)
    mujoco.mju_quat2Mat(Rb, np.asarray(g["quat"], float))
    Rb = Rb.reshape(3, 3)
    kc = dk.xmat[bp].reshape(3, 3).T @ (dk.xpos[bk] - dk.xpos[bp])
    off = Rb.T @ (kc - g["pos"])
    ax = int(np.argmax(np.abs(off) / g["size"]))
    size, pos = np.array(g["size"], float), np.array(g["pos"], float)
    size[ax] -= 1e-3
    pos -= Rb[:, ax] * np.sign(off[ax]) * 1e-3
    add(ROOT, {"name": f"{ROOT}_k", "type": "box", "size": fmt(size), "pos": fmt(pos), "quat": fmt(g["quat"])})
    for name, trim in (("left_pinky_MCP_VL", 0.0), ("left_ring_MCP_VL", 0.6e-3)):
        g = fit_enclose(verts(name), "capsule")
        add(name, {"name": f"{name}_v", "type": "capsule", "size": fmt([g["size"][0] - trim]), "fromto": fmt(g["fromto"])})
    xml_path.write_text(ET.tostring(root, encoding="unicode"))
    m = mujoco.MjModel.from_xml_path(str(xml_path))
    d = mujoco.MjData(m)
    bid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)
    jq = lambda n: int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)])
    fingers = ("index", "middle", "ring", "pinky")
    off = np.array([0.02, 0.002, 0.0])                 # robots.KUKA_SHARPA.fingertip_offset, in the DP frame

    def tips():
        mujoco.mj_kinematics(m, d)
        return np.array([d.xpos[bid(f"left_{f}_DP")] + d.xmat[bid(f"left_{f}_DP")].reshape(3, 3) @ off for f in fingers])
    d.qpos[:] = 0
    t0 = tips()
    pp = np.array([d.xpos[bid(f"left_{f}_PP")] for f in fingers])
    z = t0.mean(0) - pp.mean(0)
    z /= np.linalg.norm(z)
    for f, n in zip(fingers, "2345"):
        d.qpos[jq(f"left_{n}_{f}_MCP_FE" if f != "pinky" else "left_pinky_MCP_FE")] = 1.2
        d.qpos[jq(f"left_{f}_PIP")] = 1.0
    curl = (tips() - t0).mean(0)
    nrm = curl - (curl @ z) * z
    nrm /= np.linalg.norm(nrm)
    y = -nrm
    x = np.cross(y, z)
    Rs = np.stack([x, y, z], 1)
    def tz(v):
        T = np.eye(4)
        T[2, 3] = v
        return T
    def rz(a):
        T = np.eye(4)
        T[:3, :3] = rpy_mat([0, 0, a])
        return T
    mount = tz(0.045) @ rz(0.261799) @ tz(0.05) @ rz(-1.5708)          # palm frame in iiwa14_link_7
    p_site = (np.linalg.inv(mount) @ np.append(P2P_PALM_LINK7, 1.0))[:3]
    ET.SubElement(palm, "site", name="grasp_site", pos=fmt(p_site), quat=fmt(mat_quat(Rs)), group="4", size="0.01")
    xml_path.write_text(ET.tostring(root, encoding="unicode"))
    # floating mount: the site's axes as the Shadow's grasp_site has them (fingers along +x, palm down)
    R_target = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    meta = dict(root=ROOT, tips=[f"left_{f}_DP" for f in fingers] + ["left_thumb_DP"], tip_offset=off.tolist(),
                mount_pos=fmt(mount[:3, 3]), mount_quat=fmt(mat_quat(mount[:3, :3])),
                floating_quat=fmt(mat_quat(R_target @ Rs.T)))
    (out / "sharpa_left_hand.json").write_text(json.dumps(meta, indent=1))
    m = mujoco.MjModel.from_xml_path(str(xml_path))
    # the URDF's arm frames against Menagerie's iiwa 14 (the hand is mounted on Menagerie's link7)
    from handplay import scene
    aroot = ET.parse(scene.ARM_XML).getroot()
    for el in aroot.findall("asset"):
        aroot.remove(el)
    for b in aroot.iter("body"):
        for g in list(b.findall("geom")):
            if g.get("class") == "visual":
                b.remove(g)
    ma = mujoco.MjModel.from_xml_string(ET.tostring(aroot, encoding="unicode"))
    da = mujoco.MjData(ma)
    names = [f"iiwa14_link_{i}" for i in range(8)]
    rng = np.random.default_rng(0)
    worst_p = worst_r = 0.0
    for _ in range(20):
        qa = rng.uniform(-1.5, 1.5, 7)
        T = np.eye(4)
        for i in range(1, 8):
            jn = joints[names[i]]
            Rj = np.eye(4)
            Rj[:3, :3] = rpy_mat([0, 0, 0])
            ax = np.array([float(v) for v in jn.find("axis").get("xyz").split()])
            import scipy.spatial.transform as sst
            Rj[:3, :3] = sst.Rotation.from_rotvec(ax * qa[i - 1]).as_matrix()
            T = T @ origin(jn) @ Rj
        da.qpos[:7] = qa
        mujoco.mj_kinematics(ma, da)
        b7 = mujoco.mj_name2id(ma, mujoco.mjtObj.mjOBJ_BODY, "link7")
        worst_p = max(worst_p, float(np.linalg.norm(da.xpos[b7] - T[:3, 3])))
        Rm = da.xmat[b7].reshape(3, 3)
        worst_r = max(worst_r, float(np.arccos(np.clip((np.trace(Rm.T @ T[:3, :3]) - 1) / 2, -1, 1))))
    rec = dict(nq=m.nq, nu=m.nu, nbody=m.nbody, ngeom=m.ngeom, mass=round(float(m.body_subtreemass[1]), 4),
               site=np.round(p_site, 4).tolist(), site_axes=np.round(Rs, 3).tolist(),
               link7_vs_menagerie=dict(pos_m=worst_p, rot_rad=worst_r), meta=meta, primitives=report)
    print(json.dumps(rec, indent=1))


if __name__ == "__main__":
    main()
