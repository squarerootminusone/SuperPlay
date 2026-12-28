"""Sharpa left-hand MJCF composition, enclosing-mesh shapes, and explicit self-contact pairs."""
import json
import xml.etree.ElementTree as ET
from pathlib import Path

from . import geom

ASSETS_DIR = Path(__file__).parent / "assets"
SHARPA_XML = ASSETS_DIR / "sharpa_left_hand.xml"
SHARPA_META = ASSETS_DIR / "sharpa_left_hand.json"
MESH_DIR = ASSETS_DIR / "sharpa"
MULTI_HANDS = ("sharpa", "sharpa_w02", "dex5s", "dex5_1")


def hand_files(hand="sharpa"):
    """(xml_path, meta_path, mesh_dir) for any canonical left hand (sharpa, sharpa_w02, dex5s, dex5_1)."""
    if hand == "sharpa":
        return SHARPA_XML, SHARPA_META, MESH_DIR
    assert hand in MULTI_HANDS, f"unknown hand {hand!r} (expected one of {MULTI_HANDS})"
    return ASSETS_DIR / f"{hand}_left_hand.xml", ASSETS_DIR / f"{hand}_left_hand.json", ASSETS_DIR / hand


def hand_meta(hand="sharpa"):
    _, meta_path, _ = hand_files(hand)
    return json.loads(meta_path.read_text())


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




def sharpa_enclosing(hand="sharpa"):
    """The shapes that enclose each link's visual meshes: the <body>_e geoms of <hand>_left_hand.xml."""
    import xml.etree.ElementTree as ET
    xml_path, _, _ = hand_files(hand)
    out = {}
    for b in ET.parse(xml_path).getroot().iter("body"):
        for g in b.findall("geom"):
            if g.get("class") == "sharpa_enclose":
                v = lambda k: [float(x) for x in g.get(k).split()]
                out[b.get("name")] = dict(type=g.get("type"), size=v("size"),
                                          **(dict(pos=v("pos"), quat=v("quat")) if g.get("type") == "box"
                                             else dict(fromto=v("fromto"))))
    return out


def sharpa_self_pairs(mode, hand="sharpa"):
    """(geom1, geom2) names of the hand-hand self-contact pairs."""
    assert mode in ("p2p", "env"), f"self_pairs={mode!r}: 'p2p' or 'env'"
    if hand != "sharpa":
        pairs = hand_meta(hand).get("self_pairs", [])
        return [(a, b) for a, b in pairs]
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


TIGHT = ("tight1", "tight2", "tight2c", "tight3", "exact")     # hand_shapes read from <hand>_shapes.json (tools/hand_shapes)


def tight_shapes(hand):
    """<hand>_shapes.json: levels {name: {body: [primitives]}} fitted to the links' touchable surface, and the body pairs
    of the self-contacts (more than 1 mm apart in the open hand and at pose0 with the tight1 shapes)."""
    return json.loads((ASSETS_DIR / f"{hand}_shapes.json").read_text())


def add_surfaces(root, hand, level):
    """The files of a level's smooth surfaces (shapes with a "surface" entry: a link in <hand>_surfaces<grid>.npz) as the custom texts
    NablaEngine reads (nablaengine.contact.shapes.surface); the right hand takes the left one's mirror image."""
    names = {g.get("name") for g in root.iter("geom")}
    for body, ps in tight_shapes(hand)["levels"][level].items():
        for i, p in enumerate(ps):
            left = f"{body}_t{i}"
            for n, f in ((left, 1), ("right_" + left.removeprefix("left_"), -1)) if "surface" in p else ():
                if n in names:
                    cu = root.find("custom")
                    cu = ET.SubElement(root, "custom") if cu is None else cu
                    ET.SubElement(cu, "text", name=f"nablaengine_surface_{n}", data=f"{ASSETS_DIR / f'{hand}_surfaces{p.get("grid", "")}.npz'} {p['surface']} {f}")


def tip_capsules(hand, body):
    """[(both ends and the middle of the axis (3, 3), radius)] of a link's capsules of level tight2c in its frame, mirrored in y
    on the right hand (as add_surfaces)."""
    import mujoco
    import numpy as np
    out, f = [], np.array([1, -1 if body.startswith("right_") else 1, 1])
    for p in tight_shapes(hand)["levels"]["tight2c"]["left_" + body.removeprefix("left_").removeprefix("right_")]:
        assert p["type"] == "capsule", f"{body}: {p['type']}"
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, np.array(p["quat"], float))
        ax = R.reshape(3, 3)[:, 2] * p["size"][1]
        out.append((np.stack([np.array(p["pos"]) + k * ax for k in (-1, 0, 1)]) * f, p["size"][0]))
    return out


def with_surfaces(xml, hand, level):
    """add_surfaces on MJCF text (unchanged where the level has none)."""
    if level not in TIGHT or not any("surface" in p for ps in tight_shapes(hand)["levels"][level].values() for p in ps):
        return xml
    import importlib.util
    assert importlib.util.find_spec("nablaengine.contact.shapes.surface"), (
        f"task.hand_shapes={level} needs NablaEngine 1.0.5+m38: this one would collide the boxes around the surfaces instead "
        "(task.hand_shapes=tight2c works with every engine)")
    root = ET.fromstring(xml)
    add_surfaces(root, hand, level)
    return ET.tostring(root, encoding="unicode")


def _add_tight(hand, s):
    """Replaces the hand's contact shapes by the fitted ones of level s.hand_shapes, and returns its self-contact pairs.

    <body>_t<i>: the shapes that touch the object and the table. With more than one shape per link and s.hand_proxy,
    <body>_x (the link's one tight1 shape) takes the contacts between links and, through g1.build, those with the other
    hand and the torso: their pair count then stays that of one shape per link instead of growing with its square."""
    d = tight_shapes(s.hand)
    fine, one = d["levels"][s.hand_shapes], d["levels"]["tight1"]
    proxy = s.hand_proxy and s.hand_shapes != "tight1"
    bodies = {b.get("name"): b for b in hand.iter("body")}

    def add(name, suffix, p, on):
        num = lambda v: " ".join(f"{x:.6g}" for x in v)
        ET.SubElement(bodies[name], "geom", **{"name": name + suffix, "class": "sharpa_collision", "type": p["type"],
                      "size": num(p["size"]), "pos": num(p["pos"]), "quat": num(p["quat"]), "contype": "1" if on else "0",
                      "conaffinity": "0", "rgba": "0.85 0.6 0.35 1", "group": "4" if not on else "3" if s.visual else "0"})
    for b in bodies.values():
        for g in list(b.findall("geom")):
            if g.get("class") in ("sharpa_enclose", "sharpa_self", "sharpa_collision"):
                b.remove(g)
    for name, ps in fine.items():
        for i, p in enumerate(ps):
            add(name, f"_t{i}", p, True)
        if proxy and name in one:
            add(name, "_x", one[name][0], False)
    names = lambda b: [b + "_x"] if proxy and not s.hand_fine else [f"{b}_t{i}" for i in range(len(fine[b]))]
    return [(x, y) for a, b in d["self_pairs"] for x in names(a) for y in names(b)]


def _compose_sharpa(s):
    xml_path, meta_path, mesh_dir = hand_files(s.hand)
    meta = json.loads(meta_path.read_text())
    root = ET.parse(xml_path).getroot()
    _sharpa_mod(root)
    comp = root.find("compiler")
    comp.attrib.pop("meshdir", None)
    opt = root.find("option")
    opt.set("timestep", str(s.timestep))
    import os
    opt.set("integrator", "Euler" if "euler" in os.environ.get("HP_SHARPA_MOD", "").split(",") else "implicitfast")
    opt.set("iterations", str(s.iterations))
    opt.set("cone", s.cone)
    opt.set("ls_iterations", "20")
    if not s.nativeccd:
        ET.SubElement(opt, "flag", nativeccd="disable")
    asset = root.find("asset")
    for el in asset.findall("mesh"):
        if el.get("file") is None:                     # a convex hull given by its points (<body>_hull): kept
            continue
        if s.visual:
            el.set("file", str(mesh_dir / el.get("file")))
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
                if not s.visual:
                    body.remove(g)
                continue
            if g.get("class") in ("sharpa_enclose", "sharpa_self"):   # in no contact (but the explicit pairs) unless
                continue                                               # hand_shapes=enclose (below: the enclosing ones)
            g.set("contype", "1")                     # hand: collides with the object and the table
            g.set("conaffinity", "1" if s.self_collide else "0")
            g.set("rgba", "0.85 0.6 0.35 1")
            g.set("group", "3" if s.visual else "0")
    assert s.hand_shapes in ("fit", "enclose") + TIGHT, f"hand_shapes={s.hand_shapes!r}"
    enc = s.hand_shapes == "enclose"
    tight = s.hand_shapes in TIGHT
    tight_pairs = _add_tight(hand, s) if tight else None
    if tight:
        pass
    elif s.self_pairs == "env" or enc:
        for body in hand.iter("body"):
            for g in body.findall("geom"):
                if g.get("class") == "sharpa_enclose" and enc:
                    g.attrib.update({"contype": "1", "conaffinity": "1" if s.self_collide else "0",
                                     "group": "3" if s.visual else "0", "rgba": "0.85 0.6 0.35 1"})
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
    if s.self_pairs != "env" or tight:     # the side slabs (<body>_s, class sharpa_self) serve only the env pairs
        for body in hand.iter("body"):
            for g in body.findall("geom"):
                if g.get("class") == "sharpa_self":
                    body.remove(g)
        for d in root.iter("default"):
            for k in list(d):
                if k.tag == "default" and k.get("class") == "sharpa_self":
                    d.remove(k)
    if s.hand_pad > 0:
        raise ValueError(
            f"hand_pad={s.hand_pad} is FORBIDDEN — seriously consider what you're even doing before inflating "
            "hand collision shapes larger than the actual visual model."
        )
    if s.hand_margin > 0:         # the hand's contacts with the object and the table start hand_margin (m) before touch
        for g in hand.iter("geom"):
            if g.get("contype") == "1":
                g.set("margin", f"{s.hand_margin:g}")
    if s.hand_contact:            # every contact of the hand (with the object and the table) takes the hand's solimp/solref
        si, _, sr = s.hand_contact.partition(";")
        for g in hand.iter("geom"):
            g.set("priority", "2")
            if si:
                g.set("solimp", si.replace(",", " "))
            if sr:
                g.set("solref", sr.replace(",", " "))
    if s.self_pairs:
        con = root.find("contact")
        if con is None:
            con = ET.SubElement(root, "contact")
        for g1, g2 in tight_pairs if tight else sharpa_self_pairs(s.self_pairs, hand=s.hand):
            at = SELF_PAIR_ATTR | dict(margin=f"{s.self_margin:g}")
            si, _, sr = s.self_contact.partition(";")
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
    nv = 22 + (7 if s.arm else 6) + 6
    for k in range(max(1, 36 - nv)):
        b = ET.SubElement(wb, "body", name=f"pad{k}", pos=f"0 0 {-0.5 - 0.1 * k}", gravcomp="1")
        ET.SubElement(b, "joint", name=f"pad{k}", type="slide", axis="0 0 1", damping="1", armature="0.01")
        ET.SubElement(b, "inertial", pos="0 0 0", mass="0.01", diaginertia="1e-5 1e-5 1e-5")
    from .scene import _finish
    xml = _finish(root, wb, hand, (meta["mount_pos"], meta["mount_quat"]), meta["floating_quat"], s)
    return with_surfaces(xml, s.hand, s.hand_shapes)
