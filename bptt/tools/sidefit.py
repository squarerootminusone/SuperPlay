"""Candidate shapes for the hand-hand overlaps left with self_pairs=env: side-by-side fingers (their pairs use the fitted
<body>_c capsules, which the meshes overhang) and the palm against the pinky's knuckle link (no shape at all). For each
candidate pair: its distance in the open hand (all hand joints 0, and the task's start pose), and over a recording's
frames whether it catches the mesh overlaps (mesh deeper than 0.5 mm) and how often it touches with the meshes apart.

    python sidefit.py REC_DIR [--every 3]
"""
import argparse
import itertools
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from handplay import scene  # noqa: E402
import selfgeom  # noqa: E402

F = ("index", "middle", "ring", "pinky")
PH = ("PP", "MP", "DP")
L = lambda f, p: f"left_{f}_{p}"
HULLS = ()                                             # maxhullvert of hull candidates (measured 18 Dec: too slow)
SLABS = ()                                    # slab boxes: the enclosing box at this share of its height


def fm(x):
    return " ".join(f"{v:.6g}" for v in np.ravel(x))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rec")
    ap.add_argument("--every", type=int, default=3)
    a = ap.parse_args()
    xml = scene.compose(hand="sharpa", arm="iiwa14", arm_table=True, visual=True, self_pairs="env", hand_shapes="enclose")
    m0 = mujoco.MjModel.from_xml_string(xml)
    bid = lambda n: mujoco.mj_name2id(m0, mujoco.mjtObj.mjOBJ_BODY, n)
    fits = {}
    for f in F:
        for p in PH:
            fits[(L(f, p), "b")] = selfgeom.fit(selfgeom.body_verts(m0, bid(L(f, p))), "box", 102)
    for f in F:
        for p in PH:
            bx = fits[(L(f, p), "b")]
            R = np.zeros(9)
            mujoco.mju_quat2Mat(R, np.asarray(bx["quat"], float))
            R = R.reshape(3, 3)
            h = np.asarray(bx["size"], float)
            # the finger's width: the box axis most nearly along the joint axis of its MCP abduction is not known here;
            # the narrower of the two minor axes is the width (fingers are taller than wide), the other the height
            k = 1 + int(np.argmax(h[1:]))              # the height axis
            for sf in SLABS:
                hs = h.copy()
                hs[k] *= sf
                fits[(L(f, p), f"s{int(sf * 100)}")] = dict(type="box", size=hs, pos=bx["pos"], quat=bx["quat"])
    CONF = {"mA": {"PP": (0.5, 1.0), "MP": (0.75, 1.0), "DP": (0.75, 1.0)},
            "mB": {"PP": (0.5, 0.7), "MP": (0.75, 1.0), "DP": (0.75, 1.0)},
            "mC": {"PP": (0.45, 0.55), "MP": (0.75, 1.0), "DP": (0.75, 1.0)}}
    for f in F:
        for p in PH:
            bx = fits[(L(f, p), "b")]
            R = np.zeros(9)
            mujoco.mju_quat2Mat(R, np.asarray(bx["quat"], float))
            R = R.reshape(3, 3)
            h = np.asarray(bx["size"], float)
            k = 1 + int(np.argmax(h[1:]))              # the height axis (the larger minor one)
            ch = {"PP": "MP", "MP": "DP"}.get(p)        # the distal direction: towards the child body
            sgn = 1.0
            if ch:
                sgn = float(np.sign(R[:, 0] @ (m0.body_pos[bid(L(f, ch))] - np.asarray(bx["pos"]))) or 1.0)
            for cname, conf in CONF.items():
                fh, fl = conf[p]
                hs = h.copy()
                hs[k] *= fh
                hs[0] *= fl
                pos = np.asarray(bx["pos"], float) + R[:, 0] * sgn * h[0] * (1 - fl)
                fits[(L(f, p), cname)] = dict(type="box", size=hs, pos=pos, quat=bx["quat"])
    fits[("left_pinky_MCP_VL", "e")] = selfgeom.fit(selfgeom.body_verts(m0, bid("left_pinky_MCP_VL")), "capsule", 102)
    fits[("left_pinky_MCP_VL", "b")] = selfgeom.fit(selfgeom.body_verts(m0, bid("left_pinky_MCP_VL")), "box", 102)
    d0 = mujoco.MjData(m0)
    mujoco.mj_forward(m0, d0)
    bk, bp = bid("left_pinky_MCP_VL"), bid("left_hand_C_MC")
    Vk = selfgeom.body_verts(m0, bk) @ d0.xmat[bk].reshape(3, 3).T + d0.xpos[bk]
    Vp = selfgeom.body_verts(m0, bp)
    Vpw = Vp @ d0.xmat[bp].reshape(3, 3).T + d0.xpos[bp]
    from numpy.linalg import norm
    dk = np.array([norm(Vk - v, axis=1).min() for v in Vpw])
    # trimmed shapes for the pairs that sit close in the open hand: proximal phalanges side by side (their fitted
    # capsules, thinner), the palm against the pinky's knuckle (a local palm box, its knuckle side pulled back), the
    # pinky's metacarpal against the ring's knuckle
    for f in F:
        c_ = next(g for g in range(m0.ngeom) if mujoco.mj_id2name(m0, mujoco.mjtObj.mjOBJ_GEOM, g) == L(f, "PP") + "_c")
        a_, b_ = m0.geom_pos[c_].copy(), None
        R = m0.geom_xmat[c_] if False else None
        q = m0.geom_quat[c_]
        Rm = np.zeros(9)
        mujoco.mju_quat2Mat(Rm, q)
        ax = Rm.reshape(3, 3)[:, 2] * m0.geom_size[c_][1]
        for dr in (0.25, 0.4):
            fits[(L(f, "PP"), f"p{int(dr * 100)}")] = dict(type="capsule", size=np.array([m0.geom_size[c_][0] - dr * 1e-3]),
                                                           fromto=np.concatenate([a_ - ax, a_ + ax]))
    fits[("left_ring_MCP_VL", "e")] = selfgeom.fit(selfgeom.body_verts(m0, bid("left_ring_MCP_VL")), "capsule", 102)
    fits[("left_pinky_MC", "b")] = selfgeom.fit(selfgeom.body_verts(m0, bid("left_pinky_MC")), "box", 102)
    for R_ in (8, 12, 18):                             # the palm's surface next to the knuckle: its vertices within R_ mm
        sel = dk < R_ * 1e-3
        if sel.sum() >= 8:
            bx = selfgeom.fit(Vp[sel], "box", 102)
            fits[("left_hand_C_MC", f"k{R_}")] = bx
            Rb = np.zeros(9)
            mujoco.mju_quat2Mat(Rb, np.asarray(bx["quat"], float))
            Rb = Rb.reshape(3, 3)
            kc = np.linalg.inv(d0.xmat[bp].reshape(3, 3)) @ (d0.xpos[bk] - d0.xpos[bp])   # the knuckle in the palm frame
            off = Rb.T @ (kc - np.asarray(bx["pos"], float))
            ax_ = int(np.argmax(np.abs(off) / np.asarray(bx["size"], float)))             # the face towards the knuckle
            for sh in (1.6, 2.0):
                sz, ps = np.array(bx["size"], float), np.array(bx["pos"], float)
                sz[ax_] -= sh * 0.5e-3
                ps -= Rb[:, ax_] * np.sign(off[ax_]) * sh * 0.5e-3
                fits[("left_hand_C_MC", f"k{R_}t{int(sh * 10)}")] = dict(type="box", size=sz, pos=ps, quat=bx["quat"])
    HB = [L(f, p) for f in F for p in PH] + ["left_pinky_MCP_VL", "left_hand_C_MC"]
    root = ET.fromstring(xml)
    asset = root.find("asset")
    for b in HB:                                       # convex hulls of each link's visual meshes (vertex-only meshes)
        V = selfgeom.body_verts(m0, bid(b))
        for nv in HULLS:
            ET.SubElement(asset, "mesh", name=f"{b}_hm{nv}", vertex=fm(V), **({"maxhullvert": str(nv)} if nv else {}))
    for el in root.iter("body"):
        if el.get("name") in HB:
            for nv in HULLS:
                ET.SubElement(el, "geom", name=f"{el.get('name')}_h{nv}", type="mesh", mesh=f"{el.get('name')}_hm{nv}",
                              contype="0", conaffinity="0", group="5", mass="0")
        for (b, k), s in fits.items():
            if el.get("name") == b:
                at = dict(name=f"{b}_{k}", type=s["type"], size=fm(s["size"]), contype="0", conaffinity="0", group="5",
                          mass="0")
                at.update(dict(pos=fm(s["pos"]), quat=fm(s["quat"])) if s["type"] == "box" else dict(fromto=fm(s["fromto"])))
                ET.SubElement(el, "geom", **at)
    m = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    # distances near zero: native CCD (the scene turns it off for the engine's build; libccd's MPR would measure hulls
    # inflated by distmax) and a small distmax (the box colliders report distmax beyond their margin)
    m.opt.disableflags &= ~int(mujoco.mjtDisableBit.mjDSBL_NATIVECCD)
    d = mujoco.MjData(m)
    gid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n)
    meshes = {}
    for g in range(m.ngeom):
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            b = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g])
            mn = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_MESH, m.geom_dataid[g])
            if mn != "sharpa_mount" and "_hm" not in mn and not mn.endswith("_hull"):
                meshes.setdefault(b, []).append(g)
    cands = {}                                         # name: (body1, body2, geom1, geom2)
    for f1, f2 in (("index", "middle"), ("middle", "ring"), ("ring", "pinky")):
        for p1, p2 in itertools.product(PH, PH):
            b1, b2 = L(f1, p1), L(f2, p2)
            cands[f"{f1}_{p1}/{f2}_{p2} box"] = (b1, b2, gid(b1 + "_b"), gid(b2 + "_b"))
            cands[f"{f1}_{p1}/{f2}_{p2} cur"] = (b1, b2, gid(b1 + "_c"), gid(b2 + "_c"))
            for sf in SLABS:
                t = f"s{int(sf * 100)}"
                cands[f"{f1}_{p1}/{f2}_{p2} {t}"] = (b1, b2, gid(b1 + "_" + t), gid(b2 + "_" + t))
            cands[f"{f1}_{p1}/{f2}_{p2} enc"] = (b1, b2, gid(b1 + "_e"), gid(b2 + "_e"))
            for cname in ("mA",):
                cands[f"{f1}_{p1}/{f2}_{p2} {cname}"] = (b1, b2, gid(b1 + "_" + cname), gid(b2 + "_" + cname))
            for nv in HULLS:
                cands[f"{f1}_{p1}/{f2}_{p2} hull{nv}"] = (b1, b2, gid(b1 + f"_h{nv}"), gid(b2 + f"_h{nv}"))
    cands["palm/pinky_MCP_VL penc"] = ("left_hand_C_MC", "left_pinky_MCP_VL", gid("left_hand_C_MC_e"), gid("left_pinky_MCP_VL_e"))
    for f1, f2 in (("index", "middle"), ("middle", "ring"), ("ring", "pinky")):
        for dr in (25, 40):
            cands[f"{f1}_PP/{f2}_PP p{dr}"] = (L(f1, "PP"), L(f2, "PP"), gid(L(f1, "PP") + f"_p{dr}"), gid(L(f2, "PP") + f"_p{dr}"))
        cands[f"{f1}_PP/{f2}_PP cur"] = (L(f1, "PP"), L(f2, "PP"), gid(L(f1, "PP") + "_c"), gid(L(f2, "PP") + "_c"))
    cands["pinky_MC/ring_MCP_VL eb"] = ("left_pinky_MC", "left_ring_MCP_VL", gid("left_pinky_MC_e"), gid("left_ring_MCP_VL_e"))
    cands["pinky_MC/ring_MCP_VL bb"] = ("left_pinky_MC", "left_ring_MCP_VL", gid("left_pinky_MC_b"), gid("left_ring_MCP_VL_e"))
    cands["pinky_MC/ring_MCP_VL cc"] = ("left_pinky_MC", "left_ring_MCP_VL", gid("left_pinky_MC_c"), gid("left_ring_MCP_VL_e"))
    for R_ in (8, 12, 18):
        for sh in (16, 20):
            if gid(f"left_hand_C_MC_k{R_}t{sh}") >= 0:
                cands[f"palmk{R_}t{sh}/pinky_MCP_VLe pk{R_}t{sh}"] = ("left_hand_C_MC", "left_pinky_MCP_VL",
                                                                     gid(f"left_hand_C_MC_k{R_}t{sh}"), gid("left_pinky_MCP_VL_e"))
        if gid(f"left_hand_C_MC_k{R_}") >= 0:
            for kk in ("e", "b"):
                cands[f"palmk{R_}/pinky_MCP_VL{kk} pk{R_}{kk}"] = ("left_hand_C_MC", "left_pinky_MCP_VL",
                                                                gid(f"left_hand_C_MC_k{R_}"), gid(f"left_pinky_MCP_VL_{kk}"))
    for nv in HULLS:
        cands[f"palm/pinky_MCP_VL hull{nv}"] = ("left_hand_C_MC", "left_pinky_MCP_VL", gid(f"left_hand_C_MC_h{nv}"),
                                               gid(f"left_pinky_MCP_VL_h{nv}"))
    for nv in HULLS:
        print("hull", nv, "vertices", {b.replace("left_", ""): int(m.mesh_graph[m.mesh_graphadr[mujoco.mj_name2id(
            m, mujoco.mjtObj.mjOBJ_MESH, f"{b}_hm{nv}")]]) for b in ("left_index_PP", "left_index_DP", "left_hand_C_MC")})
    fr = np.zeros(6)
    DMAX = 0.003                                       # distances reported up to 3 mm (beyond: 3 mm)
    gd = lambda g1, g2: mujoco.mj_geomDistance(m, d, g1, g2, DMAX, fr)
    md = lambda b1, b2: min(mujoco.mj_geomDistance(m, d, x, y, DMAX, fr) for x in meshes[b1] for y in meshes[b2])
    hand_j = [j for j in range(m.njnt) if mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j).startswith("left_")]
    rest = {}
    for pose in ("zero", "start"):
        d.qpos[:] = m.qpos0
        for j in hand_j:
            n = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j)
            v = 0.0
            if pose == "start" and n.endswith("_MCP_FE") and "thumb" not in n:
                v = 0.3
            if pose == "start" and n == "left_1_thumb_CMC_FE":
                v = 0.6
            d.qpos[m.jnt_qposadr[j]] = np.clip(v, *m.jnt_range[j]) if m.jnt_limited[j] else v
        mujoco.mj_forward(m, d)
        for k, (b1, b2, g1, g2) in cands.items():
            rest.setdefault(k, {})[pose] = round(gd(g1, g2) * 1e3, 2)
            rest[k][pose + "_mesh"] = round(md(b1, b2) * 1e3, 2)
    # the recording
    rec = Path(a.rec)
    Q = np.load(rec / "record.npz")["qpos"]
    rj = json.loads((rec / "record.json").read_text())
    from nablapo.config import resolve
    from handplay.env import HandPlay
    cfg = resolve(Path(rj["run"]) / "config.resolved.toml").config
    mt = mujoco.MjModel.from_xml_string(HandPlay(cfg.task).source()[0])
    jm = [(mt.jnt_qposadr[j], m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)]) for j in range(mt.njnt)
          if (n := mujoco.mj_id2name(mt, mujoco.mjtObj.mjOBJ_JOINT, j)).startswith(("left_", "iiwa14"))]
    src, dst = map(list, zip(*jm))
    st = {k: dict(mesh_ov=0, caught=0, false_touch=0, depth_when_ov=[]) for k in cands}
    nfr = 0
    for k_ in range(Q.shape[1]):
        for f in range(0, Q.shape[0], a.every):
            d.qpos[:] = m.qpos0
            d.qpos[dst] = Q[f, k_, src]
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            nfr += 1
            for k, (b1, b2, g1, g2) in cands.items():
                s_ = gd(g1, g2)
                if s_ >= DMAX:
                    continue
                mdist = md(b1, b2)
                if mdist < -5e-4:
                    st[k]["mesh_ov"] += 1
                    st[k]["caught"] += s_ < 0
                    st[k]["depth_when_ov"].append(-mdist * 1e3)
                elif s_ < 0 and mdist > 1e-3:
                    st[k]["false_touch"] += 1
    rows = []
    for k, v in st.items():
        if v["mesh_ov"] or v["false_touch"] or rest[k]["zero"] <= 0 or rest[k]["start"] <= 0:
            rows.append((k, rest[k], v["mesh_ov"], v["caught"], v["false_touch"],
                         round(max(v["depth_when_ov"]), 2) if v["depth_when_ov"] else 0))
    rows.sort(key=lambda r: -r[2])
    kinds = sorted({k.split()[-1] for k in cands})
    for kd in kinds:
        ks = [k for k in cands if k.endswith(" " + kd)]
        if not ks:
            continue
        ov = sum(st[k]["mesh_ov"] for k in ks)
        print(f"KIND {kd:8s} pairs {len(ks):3d} touching at rest {sum(min(rest[k]['zero'], rest[k]['start']) <= 0 for k in ks):3d} "
              f"(min {min(min(rest[k]['zero'], rest[k]['start']) for k in ks):.2f} mm) | mesh overlaps {ov} caught "
              f"{sum(st[k]['caught'] for k in ks)} | touch with meshes >1 mm apart {sum(st[k]['false_touch'] for k in ks)}")
    print("frames", nfr)
    for r in rows:
        print(f"{r[0]:28s} rest(zero/start; mesh) {r[1]['zero']:6.2f}/{r[1]['start']:6.2f}; {r[1]['zero_mesh']:6.2f}/{r[1]['start_mesh']:6.2f} "
              f"| mesh overlap {r[2]:5d}  caught {r[3]:5d}  touch with meshes >1mm apart {r[4]:5d}  max {r[5]} mm")


if __name__ == "__main__":
    main()
