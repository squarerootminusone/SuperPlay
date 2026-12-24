"""Sharpa left-hand MJCF composition, enclosing-mesh shapes, and explicit self-contact pairs."""
import json
import xml.etree.ElementTree as ET
from pathlib import Path

from . import geom

SHARPA_XML = Path(__file__).parent / "assets" / "sharpa_left_hand.xml"
SHARPA_META = Path(__file__).parent / "assets" / "sharpa_left_hand.json"
MESH_DIR = Path(__file__).parent / "assets" / "sharpa"


def _sharpa_mod(root):
    """Diagnostics only (the gradient check's bisection of the Sharpa model): HP_SHARPA_MOD, comma separated: nokv (the
    hand servos without velocity gain), noforce (without force limits), armature=X and damping=X (every hand joint).
    The integrator is set later: HP_SHARPA_MOD=euler there. Unset: the model as published."""
    import os
    mods = [x for x in os.environ.get("HP_SHARPA_MOD", "").split(",") if x]
    for m in mods:
        k, _, v = m.partition("=")
        for el in root.iter():
            if k == "nokv" and el.tag == "position":
                el.attrib.pop("kv", None)
            elif k == "noforce" and el.tag == "position":
                el.attrib.pop("forcerange", None)
                el.set("forcelimited", "false")
            elif k in ("armature", "damping") and el.tag == "joint":
                el.set(k, v)


# Hand-hand contacts of the Sharpa (task.self_pairs), as explicit pairs of its collision shapes, so that only the pairs
# that can meet are tested (self_collide=True instead turns on all 126 pairs, including ones that overlap in the open
# hand). Chosen from the visual meshes' overlaps on recorded frames of both policies (tools/selfgeom.py): the ring
# and pinky crossing, the thumb through the four fingers, thumb and fingertips into the palm and the pinky metacarpal.
# Left out: the pairs Play2Perfect filters (palm-thumb metacarpal, palm-proximal phalanges, pinky MC-pinky PP, thumb
# MC-thumb PP: they touch across the two-joint knuckles), jointed pairs, and the side-by-side index-middle and
# middle-ring pairs (their side-to-side joints move +-2 deg; meshes overlap there by at most 2.4 mm).
# Frictionless (condim 1): one constraint row per contact, and fingers slide past each other. self_margin: the pairs'
# contact margin; MuJoCo holds the shapes about that far apart, so soft-contact sag does not show as overlap.
SELF_PAIR_ATTR = dict(condim="1", solref="0.005 1", solimp="0.5 0.99 0.0001", margin="0", gap="0")




def sharpa_enclosing():
    """The shapes that enclose each Sharpa link's visual meshes: the <body>_e geoms of sharpa_left_hand.xml (class
    sharpa_enclose, fitted by tools/build_sharpa_assets.py), {body: dict(type, size, pos and quat | fromto)} in the body frame."""
    import xml.etree.ElementTree as ET
    out = {}
    for b in ET.parse(SHARPA_XML).getroot().iter("body"):
        for g in b.findall("geom"):
            if g.get("class") == "sharpa_enclose":
                v = lambda k: [float(x) for x in g.get(k).split()]
                out[b.get("name")] = dict(type=g.get("type"), size=v("size"),
                                          **(dict(pos=v("pos"), quat=v("quat")) if g.get("type") == "box"
                                             else dict(fromto=v("fromto"))))
    return out


def sharpa_self_pairs(mode):
    """(geom1, geom2) names of the hand-hand pairs. p2p: the fitted collision shapes (<body>_c), ring against pinky and
    the thumb against the rest. env: side-by-side fingers (every phalanx against the neighbour's but the proximal pair)
    by their side slabs (<body>_s), the proximal pairs, the palm against the pinky's knuckle and the pinky's metacarpal
    against the ring's knuckle by trimmed shapes (<body>_p, _k, _v, _c), the thumb (with its knuckle link) against the fingers,
    the palm and the pinky's metacarpal, and the fingers' MP and DP against the palm, by the shapes that enclose each
    link's visual meshes (<body>_e); both in sharpa_left_hand.xml."""
    assert mode in ("p2p", "env"), f"self_pairs={mode!r}: 'p2p' or 'env'"
    L = lambda f, p: f"left_{f}_{p}"
    F, PH = ("index", "middle", "ring", "pinky"), ("PP", "MP", "DP")
    c, e = (lambda b: f"{b}_c"), ((lambda b: f"{b}_e") if mode == "env" else (lambda b: f"{b}_c"))
    thumb = ("MC", "PP", "DP") + (("MCP_VL",) if mode == "env" else ())
    if mode == "env":    # side-by-side fingers, every phalanx against every phalanx of the neighbour but the proximal
        # pair, by their side slabs (<body>_s: the enclosing box at part of its height; the proximal phalanges sit
        # 1.7-2.2 mm apart in the open hand, where every box or capsule that encloses them already touches)
        s_ = lambda b: f"{b}_s"
        out = [(s_(L(f1, a)), s_(L(f2, b))) for f1, f2 in (("index", "middle"), ("middle", "ring"), ("ring", "pinky"))
               for a in PH for b in PH if (a, b) != ("PP", "PP")]
        # the pairs that sit within a millimetre or two in the open hand, by trimmed shapes (build_sharpa_assets.py): the
        # proximal phalanges side by side, the palm against the pinky's knuckle, the pinky's metacarpal against the
        # ring's knuckle
        out += [(L("index", "PP") + "_p", L("middle", "PP") + "_p"), (L("middle", "PP") + "_p", L("ring", "PP") + "_p"),
                (L("ring", "PP") + "_c", L("pinky", "PP") + "_c"), ("left_hand_C_MC_k", "left_pinky_MCP_VL_v"),
                ("left_pinky_MC_c", "left_ring_MCP_VL_v")]
    else:
        out = [(c(L("ring", a)), c(L("pinky", b))) for a in PH for b in PH]
    out += [(e(L("thumb", t)), e(L(f, p))) for t in thumb for f in F for p in PH]
    out += [(e(L("thumb", t)), e(x)) for t in ("PP", "DP") for x in ("left_hand_C_MC", "left_pinky_MC")]
    out += [(e(L(f, p)), e("left_hand_C_MC")) for f in F for p in ("MP", "DP")]
    out += [(e(L(f, p)), e("left_pinky_MC")) for f in ("ring", "pinky") for p in ("MP", "DP")]
    return out


def _compose_sharpa(half, mass, mu, timestep, iterations, self_collide, kp_lin, kv_lin, kp_rot, kv_rot, lin_range,
                    rot_range, obj_first, shape, half_y, half_z, arm, arm_x, arm_z, cone, obj_solimp, arm_table, visual,
                    p2p=None, nativeccd=False, self_pairs="", self_margin=0.0, hand_shapes="fit", hand_contact="",
                    self_contact="", hand_margin=0.0, hand_pad=0.0, lpeg=None):
    meta = json.loads(SHARPA_META.read_text())
    root = ET.parse(SHARPA_XML).getroot()
    _sharpa_mod(root)
    comp = root.find("compiler")
    comp.attrib.pop("meshdir", None)
    opt = root.find("option")
    opt.set("timestep", str(timestep))
    import os
    opt.set("integrator", "Euler" if "euler" in os.environ.get("HP_SHARPA_MOD", "").split(",") else "implicitfast")
    opt.set("iterations", str(iterations))
    opt.set("cone", cone)
    opt.set("ls_iterations", "20")
    if not nativeccd:
        ET.SubElement(opt, "flag", nativeccd="disable")
    asset = root.find("asset")
    for el in asset.findall("mesh"):
        if el.get("file") is None:                     # a convex hull given by its points (<body>_hull): kept
            continue
        if visual:
            el.set("file", str(MESH_DIR / el.get("file")))
        else:                                          # the visual meshes: drawing only
            asset.remove(el)
    if len(asset) == 0:
        root.remove(asset)
    wb = root.find("worldbody")
    hand = wb.find("body")
    assert hand.get("name") == meta["root"]
    for body in hand.iter("body"):
        for g in list(body.findall("geom")):
            if g.get("class") == "sharpa_visual":
                if not visual:
                    body.remove(g)
                continue
            if g.get("class") in ("sharpa_enclose", "sharpa_self"):   # in no contact (but the explicit pairs) unless
                continue                                               # hand_shapes=enclose (below: the enclosing ones)
            g.set("contype", "1")                     # hand: collides with the object and the table
            g.set("conaffinity", "1" if self_collide else "0")
            g.set("rgba", "0.85 0.6 0.35 1")
            g.set("group", "3" if visual else "0")
    assert hand_shapes in ("fit", "enclose"), f"hand_shapes={hand_shapes!r}: 'fit' or 'enclose'"
    # shapes that enclose each link's visual meshes (<body>_e, class sharpa_enclose: in no contact). Unused (no env
    # pairs, hand_shapes=fit), they and their class leave the model, so it stays the model without them. hand_shapes=
    # enclose: they are the hand's contact shapes with the object and the table (the fitted <body>_c then touch nothing
    # but the explicit side-by-side pairs); fit: they serve only the self pairs
    enc = hand_shapes == "enclose"
    if self_pairs == "env" or enc:
        for body in hand.iter("body"):
            for g in body.findall("geom"):
                if g.get("class") == "sharpa_enclose" and enc:
                    g.attrib.update({"contype": "1", "conaffinity": "1" if self_collide else "0",
                                     "group": "3" if visual else "0", "rgba": "0.85 0.6 0.35 1"})
                elif g.get("name") == f"{body.get('name')}_c" and enc:
                    g.attrib.update(contype="0", conaffinity="0", group="4")
    else:
        for body in hand.iter("body"):
            for g in body.findall("geom"):
                if g.get("class") == "sharpa_enclose":
                    body.remove(g)
        for d in root.iter("default"):
            for k in list(d):
                if k.tag == "default" and k.get("class") == "sharpa_enclose":
                    d.remove(k)
    if self_pairs != "env":     # the side slabs (<body>_s, class sharpa_self) serve only the env pairs
        for body in hand.iter("body"):
            for g in body.findall("geom"):
                if g.get("class") == "sharpa_self":
                    body.remove(g)
        for d in root.iter("default"):
            for k in list(d):
                if k.tag == "default" and k.get("class") == "sharpa_self":
                    d.remove(k)
    if hand_pad > 0:            # the hand's contacts with the object and the table by copies of the enclosing shapes
        assert enc, "hand_pad needs hand_shapes=enclose"    # hand_pad (m) larger all round (<body>_w); the explicit self
        for body in hand.iter("body"):                      # pairs keep <body>_e, which then touch nothing else
            for g in list(body.findall("geom")):
                if g.get("class") != "sharpa_enclose":
                    continue
                w = ET.Element("geom", dict(g.attrib))
                w.set("name", g.get("name")[:-2] + "_w")
                sz = [float(x) for x in g.get("size").split()]
                if g.get("type") == "box":
                    sz = [x + hand_pad for x in sz]
                else:
                    assert g.get("type") in ("capsule", "sphere"), g.get("type")
                    sz[0] += hand_pad
                w.set("size", " ".join(f"{x:.6g}" for x in sz))
                g.attrib.update(contype="0", conaffinity="0", group="4")
                body.insert(list(body).index(g) + 1, w)
    if hand_margin > 0:         # the hand's contacts with the object and the table start hand_margin (m) before touch: the
        for g in hand.iter("geom"):     # soft contact's give happens in that gap, not in the shapes (that enclose the meshes)
            if g.get("contype") == "1":
                g.set("margin", f"{hand_margin:g}")
    if hand_contact:            # every contact of the hand (with the object and the table) takes the hand's solimp/solref
        si, _, sr = hand_contact.partition(";")
        for g in hand.iter("geom"):
            g.set("priority", "2")
            if si:
                g.set("solimp", si.replace(",", " "))
            if sr:
                g.set("solref", sr.replace(",", " "))
    if self_pairs:
        con = root.find("contact")
        if con is None:
            con = ET.SubElement(root, "contact")
        for g1, g2 in sharpa_self_pairs(self_pairs):
            at = SELF_PAIR_ATTR | dict(margin=f"{self_margin:g}")
            si, _, sr = self_contact.partition(";")
            at.update({k: v.replace(",", " ") for k, v in (("solimp", si), ("solref", sr)) if v})
            ET.SubElement(con, "pair", geom1=g1, geom2=g2, **at)
    # The engine reads its tendon-actuator table without checking that there is one: with no tendon actuator (the
    # Sharpa has none, the Shadow four) k_post reads address 0 (round a16, compute-sanitizer). A fixed tendon on an
    # inert pad joint with one weak servo avoids it; env.py gives that servo no action (dscale 0). Ported from 70d7a3f.
    ten = root.find("tendon")
    if ten is None:
        ten = ET.SubElement(root, "tendon")
    fx = ET.SubElement(ten, "fixed", name="pad_t")
    ET.SubElement(fx, "joint", joint="pad0", coef="1")
    ET.SubElement(root.find("actuator"), "position", name="pad_ta", tendon="pad_t", kp="1", ctrlrange="-0.001 0.001")
    wb.remove(hand)
    # Inert slide joints (no shape, no force, gravity compensated) bring the model to 36 DoF, as every Shadow scene
    # (the size tested to run). The first carries that tendon. layout() leaves them out of the policy's inputs.
    nv = 22 + (7 if arm else 6) + 6
    for k in range(max(1, 36 - nv)):
        b = ET.SubElement(wb, "body", name=f"pad{k}", pos=f"0 0 {-0.5 - 0.1 * k}", gravcomp="1")
        ET.SubElement(b, "joint", name=f"pad{k}", type="slide", axis="0 0 1", damping="1", armature="0.01")
        ET.SubElement(b, "inertial", pos="0 0 0", mass="0.01", diaginertia="1e-5 1e-5 1e-5")
    from .scene import _finish
    return _finish(root, wb, hand, (meta["mount_pos"], meta["mount_quat"]), meta["floating_quat"], mu, kp_lin, kv_lin,
                   kp_rot, kv_rot, lin_range, rot_range, obj_first, shape, half, half_y, half_z, mass, arm, arm_x,
                   arm_z, obj_solimp, arm_table, visual, p2p, lpeg)
