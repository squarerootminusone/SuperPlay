"""MuJoCo XML object, pool, L-peg, socket, and rebound-wall builders for SuperPlay scenes."""
import xml.etree.ElementTree as ET

import numpy as np

from . import geom

LYING = "0.70710678 0 0.70710678 0"     # geom frame with its z axis along the body's x axis
SHAPES = ("box", "sphere", "capsule", "cylinder", "roll", "p2p", "lpeg")


def obj_geom(shape, half, half_y=0.0, half_z=0.0):
    """The object's geom attributes and the height of its centre when it rests on the table. box: half extents
    (half, half_y, half_z); sphere: radius half; capsule: radius half, lying along x with a cylinder part of half
    length half_z; cylinder: radius half and half height half_z, standing; roll: the same cylinder lying along x.
    A zero half_y or half_z means half."""
    hy, hz = half_y or half, half_z or half
    assert shape in SHAPES, shape
    if shape == "box":
        return f'type="box" size="{half} {hy} {hz}"', hz
    if shape == "sphere":
        return f'type="sphere" size="{half}"', half
    if shape == "capsule":
        return f'type="capsule" size="{half} {hz}" quat="{LYING}"', half
    if shape == "cylinder":
        return f'type="cylinder" size="{half} {hz}"', hz
    return f'type="cylinder" size="{half} {hz}" quat="{LYING}"', half


def parse_sizes(text):
    """Box half extents of several objects, "30x30x30+40x30x15" (mm, one object per '+'), as (K, 3) in metres."""
    s = np.array([[float(v) for v in t.split("x")] for t in text.split("+")], np.float32) * 1e-3
    assert s.ndim == 2 and s.shape[1] == 3 and (s > 0).all(), text
    return s


def box_inertia(mass, size):
    """Principal moments of a uniform box of half extents size (..., 3) about its centre, in its own axes."""
    x, y, z = size[..., 0] ** 2, size[..., 1] ** 2, size[..., 2] ** 2
    return mass / 3.0 * np.stack([y + z, x + z, x + y], -1)


def sized_models(m, sizes, mass, inertia=True):
    """Copies of the compiled scene whose object box has each of the half extents sizes (K, 3), with the box's own
    inertia (inertia=False: the scene's) and MuJoCo's derived constants (the models MuJoCo C steps for the worlds of
    a build with per-world sizes). The scene must have been compiled with a cube, so that the object's inertial
    frame is its body frame."""
    import copy
    import mujoco
    g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "obj")
    b = int(m.geom_bodyid[g])
    assert np.allclose(m.body_iquat[b], [1, 0, 0, 0]) and np.allclose(m.body_ipos[b], 0)
    out = []
    for s in np.asarray(sizes, np.float64):
        mk = copy.deepcopy(m)
        mk.geom_size[g] = s
        mk.geom_rbound[g] = float(np.linalg.norm(s))
        mk.geom_aabb[g] = np.concatenate([np.zeros(3), s])
        if inertia:
            mk.body_mass[b] = mass
            mk.body_inertia[b] = box_inertia(mass, s)
        mujoco.mj_setConst(mk, mujoco.MjData(mk))
        out.append(mk)
    return out


P2P_GEOMS = ("obj_handle", "obj_hcyl", "obj_head")   # handle cuboid, handle cylinder (lying along x), head cuboid
# the build's centre of mass along x: off the body origin, so that MuJoCo does not compile the body as "simple"
# (sameframe), which forbids changing body_ipos per world copy; the engine's per-world offset is relative to it
P2P_IPOS0 = 1e-3


def p2p_bounds(P):
    """The largest sizes of a Play2Perfect pool (handplay.p2p_objects.pool): handle box half extents, handle cylinder
    radius and half length (None without cylinder handles), head half extents, the largest head centre, the largest
    mass (for the build model's inertial)."""
    cyl = P["cyl_size"][P["cyl"]].max(0) if P["cyl"].any() else None
    box = P["box"][~P["cyl"]].max(0) if (~P["cyl"]).any() else np.full(3, 0.01)
    head = P["head"][P["head_on"]].max(0) if P["head_on"].any() else np.full(3, 0.01)
    return dict(box=tuple(float(x) for x in box), cyl=None if cyl is None else tuple(float(x) for x in cyl),
                head=tuple(float(x) for x in head), head_x=float(P["head_x"].max()), mass=float(P["mass"].max()))


def p2p_geoms(bounds):
    """The object geom names of a scene built with these bounds, in the engine's per-world block order."""
    return tuple(g for g in P2P_GEOMS if g != "obj_hcyl" or bounds["cyl"] is not None)


def lpeg_boxes(la, w, lb, h, grow=0.0):
    """The L-peg's two boxes in its body frame: [(centre, half extents)], the long arm along x (full length la, width
    w) centred on the origin and the short arm sticking out lb along +y at its +x end, both of height h. grow widens
    every box by this much on each side in x and y (the socket's hole at clearance grow)."""
    return [((0.0, 0.0, 0.0), (la / 2 + grow, w / 2 + grow, h / 2)),
            ((la / 2 - w / 2, w / 2 + lb / 2, 0.0), (w / 2 + grow, lb / 2 + grow, h / 2))]


def lpeg_body(lp, mass, mu, obj_solimp=""):
    """The L-peg body (two boxes, lpeg_boxes; mass split by volume) standing on the table, as the cube's."""
    att = f'condim="3" friction="{mu} 0.005 0.0001" contype="2" conaffinity="1"' + obj_contact(obj_solimp)
    boxes = lpeg_boxes(lp["la"], lp["w"], lp["lb"], lp["h"])
    vol = [8 * hx * hy * hz for _, (hx, hy, hz) in boxes]
    g = "".join(f'<geom name="{n}" type="box" size="{hx} {hy} {hz}" pos="{cx} {cy} {cz}" mass="{mass * v / sum(vol)}" '
                f'{att} rgba="0.2 0.5 0.85 1"/>'
                for n, ((cx, cy, cz), (hx, hy, hz)), v in zip(("obj", "obj_b"), boxes, vol))
    return f'<body name="obj" pos="0 0 {lp["h"] / 2}"><freejoint name="obj"/>{g}</body>'


def socket_boxes(lp, clear, depth, wall):
    """The socket for the L-peg standing at the origin (identity orientation): the solid around an L-shaped hole that is
    the peg's footprint widened by clear on every side, depth high on the table, walls wall thick, as five boxes
    [(centre, half extents)]: four walls round the hole's bounding box and the block in the L's notch."""
    la, w, lb, c, t = lp["la"], lp["w"], lp["lb"], clear, wall
    xlo, xhi, ylo, yhi = -la / 2 - c, la / 2 + c, -w / 2 - c, w / 2 + lb + c
    rects = [(xlo - t, xhi + t, ylo - t, ylo), (xlo - t, xhi + t, yhi, yhi + t), (xlo - t, xlo, ylo, yhi),
             (xhi, xhi + t, ylo, yhi), (xlo, la / 2 - w - c, w / 2 + c, yhi)]
    return [(((x0 + x1) / 2, (y0 + y1) / 2, depth / 2), ((x1 - x0) / 2, (y1 - y0) / 2, depth / 2))
            for x0, x1, y0, y1 in rects]


def add_socket(xml, lp, clear, depth, wall, at, mu, arm_table=False):
    """The scene's MJCF text with the socket (socket_boxes) at `at` (x, y) on the table: static boxes named socket0..4
    that collide with the hand and the object as the table does."""
    root = ET.fromstring(xml)
    wb = root.find("worldbody")
    i = list(wb).index(next(g for g in wb.iter("geom") if g.get("name") == "table"))
    for k, ((cx, cy, cz), (hx, hy, hz)) in enumerate(socket_boxes(lp, clear, depth, wall)):
        wb.insert(i + 1 + k, ET.fromstring(
            f'<geom name="socket{k}" type="box" size="{hx} {hy} {hz}" pos="{cx + at[0]} {cy + at[1]} {cz}" '
            f'friction="{mu} 0.005 0.0001" contype="0" conaffinity="{7 if arm_table else 3}" rgba="0.45 0.5 0.55 1"/>'))
    return ET.tostring(root, encoding="unicode")


def lively_solref(e, tc=0.012):
    """MuJoCo direct solref string (-stiffness, -damping) for restitution e and contact duration tc (s)."""
    z = -np.log(e) / np.hypot(np.pi, np.log(e))
    w = np.pi / tc / np.sqrt(1.0 - z * z)
    return f"{-w * w:.6g} {-2.0 * z * w:.6g}"


def add_wall(xml, wall_x, e=0.75, tc=0.012, mu=0.6, arm_table=False):
    """Add a vertical rebound wall whose front face lies at x = wall_x (priority 2 so wall-ball uses lively bounce
    while hand-ball keeps the object's soft-onset contact)."""
    root = ET.fromstring(xml)
    wb = root.find("worldbody")
    i = list(wb).index(next(g for g in wb.iter("geom") if g.get("name") == "table"))
    sr = lively_solref(e, tc)
    wb.insert(i + 1, ET.fromstring(
        f'<geom name="wall" type="box" size="0.05 0.6 0.6" pos="{wall_x + 0.05:.6g} 0 0.6" '
        f'friction="{mu} 0.005 0.0001" contype="0" conaffinity="{7 if arm_table else 3}" '
        f'priority="2" solimp="0 0.99 0.003 0.5 2" solref="{sr}" rgba="0.35 0.45 0.6 0.6"/>'))
    return ET.tostring(root, encoding="unicode")


def obj_contact(spec):
    """The object geoms' contact attributes from "SOLIMP[;SOLREF[;SOLMIX]]" (HandplayConfig.obj_solimp, obj_solref and
    obj_solmix, joined by env.py): priority 1, so that every contact of the object takes them, the hand's and the
    table's alike (friction and condim too); with SOLMIX, solmix instead (solref/solimp mixed SOLMIX : 1 towards the
    object's, friction and condim by the equal-priority rule)."""
    if not spec:
        return ""
    si, _, rest = spec.partition(";")
    sr, _, sm = rest.partition(";")
    return ((f' solmix="{sm}"' if sm else ' priority="1"') + (f' solimp="{si.replace(",", " ")}"' if si else "")
            + (f' solref="{sr.replace(",", " ")}"' if sr else ""))


def p2p_body(b, mu, obj_solimp=""):
    """The handle-and-head object body at the bounds' sizes: explicit inertial at (P2P_IPOS0, 0, 0) in the body's axes
    (identity orientation, as the engine's per-world inertia needs), every geom colliding with the hand and the table (as the cube)."""
    att = f'condim="3" friction="{mu} 0.005 0.0001" contype="2" conaffinity="1"' + obj_contact(obj_solimp)
    hz = max(b["box"][2], b["head"][2], b["cyl"][0] if b["cyl"] else 0.0)
    g = [f'<geom name="obj_handle" type="box" size="{b["box"][0]} {b["box"][1]} {b["box"][2]}" {att} '
         'rgba="0.55 0.27 0.07 1"/>']
    if b["cyl"] is not None:
        # capsule (bounds["capsule"]): Play2Perfect's own collision shape for these handles; the same radius and
        # half length (of the cylindrical part), as the Isaac Sim URDF importer makes from the cylinder
        typ = "capsule" if b.get("capsule") else "cylinder"
        g.append(f'<geom name="obj_hcyl" type="{typ}" size="{b["cyl"][0]} {b["cyl"][1]}" quat="{LYING}" {att} '
                 'rgba="0.55 0.27 0.07 1"/>')
    g.append(f'<geom name="obj_head" type="box" size="{b["head"][0]} {b["head"][1]} {b["head"][2]}" '
             f'pos="{b["head_x"]} 0 0" {att} rgba="0.5 0.5 0.5 1"/>')
    m = b["mass"]
    return (f'<body name="obj" pos="0 0 {hz}"><freejoint name="obj"/>'
            f'<inertial pos="{P2P_IPOS0} 0 0" mass="{m}" diaginertia="{m * 1e-3} {m * 1e-3} {m * 1e-3}"/>' + "".join(g) + '</body>')


def p2p_block(P, geoms, dtype=np.float32):
    """Per pool object, the engine's object_size block (N, 7 K) for the scene's object geoms (size, centre, on)
    and the body_inertial row (N, 7): mass, principal moments, centre-of-mass offset from the build's
    (com_x - P2P_IPOS0, 0, 0)."""
    if "tool_rows" in P:      # real tools (real_tools.swap)
        return P["tool_rows"].astype(dtype), P["tool_inert"].astype(dtype)
    N = len(P["mass"])
    blk = []
    for gname in geoms:
        if gname == "obj_handle":
            size, pos, on = P["box"], np.zeros((N, 3)), ~P["cyl"]
        elif gname == "obj_hcyl":
            size = np.concatenate([P["cyl_size"], np.zeros((N, 1))], 1)
            pos, on = np.zeros((N, 3)), P["cyl"]
        else:
            size, on = P["head"], P["head_on"]
            pos = np.stack([P["head_x"], np.zeros(N), np.zeros(N)], 1)
        blk.append((size, pos, on))
    mx = {g: (s[o].max(0) if o.any() else None) for g, (s, _, o) in zip(geoms, blk)}
    rows = []
    for gname, (size, pos, on) in zip(geoms, blk):
        # a geom that is off keeps the largest size (inside the build's bounds) and centre 0
        fill = mx[gname] if mx[gname] is not None else np.full(3, 0.01)
        size = np.where(on[:, None], size, fill[None])
        pos = np.where(on[:, None], pos, 0.0)
        rows.append(np.concatenate([size, pos, on[:, None].astype(np.float64)], 1))
    inert = np.concatenate([P["mass"][:, None], P["inertia"], P["com_x"][:, None] - P2P_IPOS0, np.zeros((N, 2))], 1)
    return np.concatenate(rows, 1).astype(dtype), inert.astype(dtype)


def p2p_model(m, P, k):
    """A copy of the compiled p2p scene (built at the pool's bounds) with pool object k: its geom sizes and head centre,
    the geoms it lacks switched off (contype and conaffinity 0), its mass, moments and centre of mass, and MuJoCo's
    derived constants (the model MuJoCo C steps for a world with object k)."""
    import copy
    import mujoco
    gid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n)
    b = int(m.geom_bodyid[gid("obj_handle")])
    mk = copy.deepcopy(m)

    def put(g, size, half, pos, on):
        mk.geom_size[g] = size
        mk.geom_rbound[g] = float(np.linalg.norm(half))
        mk.geom_aabb[g] = np.concatenate([np.zeros(3), half])
        mk.geom_pos[g] = pos
        if not on:
            mk.geom_contype[g] = mk.geom_conaffinity[g] = 0
    put(gid("obj_handle"), P["box"][k], P["box"][k], [0, 0, 0], not P["cyl"][k])
    if gid("obj_hcyl") >= 0:
        r, hl = P["cyl_size"][k]
        cap = m.geom_type[gid("obj_hcyl")] == mujoco.mjtGeom.mjGEOM_CAPSULE
        put(gid("obj_hcyl"), [r, hl, 0.0], [r, r, hl + r if cap else hl], [0, 0, 0], bool(P["cyl"][k]))
    else:
        assert not P["cyl"][k], "a cylinder-handle object in a scene without the cylinder geom"
    put(gid("obj_head"), P["head"][k], P["head"][k], [P["head_x"][k], 0, 0], bool(P["head_on"][k]))
    mk.body_mass[b] = P["mass"][k]
    mk.body_inertia[b] = P["inertia"][k]
    mk.body_ipos[b] = [P["com_x"][k], 0, 0]
    mk.body_iquat[b] = [1, 0, 0, 0]
    # the body's BVH (bvh_aabb) was compiled with the build's geoms (the head at head_x_max): MuJoCo's midphase would
    # prune this object's real head contacts with multi-geom bodies (the palm); all geom pairs are tested instead
    mk.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_MIDPHASE)
    # MuJoCo C with its native CCD (its default): the scene disables it for the engine's build (box-box by separating
    # axes, which C's native box-box matches), but C would then collide the cylinder pairs with libccd, while the
    # engine uses native CCD for them (objcheck23/25: with native CCD on, C matches the engine to its own floor)
    mk.opt.disableflags &= ~int(mujoco.mjtDisableBit.mjDSBL_NATIVECCD)
    mujoco.mj_setConst(mk, mujoco.MjData(mk))
    return mk
