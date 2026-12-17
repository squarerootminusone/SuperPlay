"""Play2Perfect's procedural objects (upstream kushal2000/play2perfect f67ef45, isaacsimenvs/tasks/play/utils:
object_size_distributions.py and generate_objects.py), rebuilt without URDF files.

Each object is one rigid body: a handle along x (a cuboid, or a cylinder lying along x) with, for every type but the
eraser, a cuboid head at its +x end (centre handle_length / 2 + head_x / 2). Handle and head have their own
densities, so the centre of mass sits off the handle centre, on the x axis. Mass and inertia follow upstream's
formulas exactly, including its capsule approximation for cylinder handles. The pool is upstream's: numpy seed 42,
100 objects per distribution in the order of the 12 distributions, densities drawn before scales, then shuffled, so
that object k is upstream's pool entry k and env i gets entry i % len(pool).

Lengths here are full lengths (as upstream's), the arrays below half extents (as MuJoCo's).
"""
import math

import numpy as np

LOW = (300.0, 600.0)       # 3D-printed parts, kg/m^3
HIGH = (800.0, 2000.0)     # hammer and screwdriver heads
OBJECT_BASE_SIZE = 0.04    # upstream's normaliser of the object scale (observation and keypoints)
SEED = 42
P2P_TYPES = ("hammer", "screwdriver", "marker", "spatula", "eraser", "brush")
TYPES = P2P_TYPES + ("cuboid",)  # cuboid: not upstream's; plain boxes, added only on request (pool(types=TYPES))
CUBOID_MASS = 0.1                # kg, every cuboid (as the 1,200 random cuboids of the first one-hour runs)

# (type, handle min, handle max, head min, head max, head density); cuboid handles have three lengths (x, y, z),
# cylinder handles two (length, diameter); heads are cuboids (x, y, z); every handle has the low density
DISTRIBUTIONS = (
    ("hammer", (0.15, 0.02, 0.015), (0.30, 0.04, 0.03), (0.02, 0.05, 0.02), (0.06, 0.12, 0.06), HIGH),
    ("hammer", (0.15, 0.015), (0.30, 0.03), (0.02, 0.05, 0.02), (0.06, 0.12, 0.06), HIGH),
    ("screwdriver", (0.07, 0.025, 0.025), (0.12, 0.04, 0.04), (0.07, 0.01, 0.01), (0.15, 0.015, 0.015), HIGH),
    ("screwdriver", (0.07, 0.025), (0.12, 0.04), (0.07, 0.01, 0.01), (0.15, 0.015, 0.015), HIGH),
    ("marker", (0.075, 0.015), (0.15, 0.03), (0.01, 0.005, 0.005), (0.03, 0.01, 0.01), LOW),
    ("spatula", (0.1, 0.0125, 0.006), (0.2, 0.025, 0.025), (0.05, 0.03, 0.01), (0.15, 0.07, 0.03), LOW),
    ("spatula", (0.1, 0.0125), (0.2, 0.025), (0.05, 0.03, 0.01), (0.15, 0.07, 0.03), LOW),
    ("eraser", (0.07, 0.02, 0.02), (0.15, 0.07, 0.07), None, None, None),
    ("brush", (0.05, 0.01, 0.01), (0.2, 0.04, 0.03), (0.05, 0.03, 0.03), (0.12, 0.05, 0.08), LOW),
    ("brush", (0.05, 0.01), (0.2, 0.03), (0.05, 0.03, 0.03), (0.12, 0.05, 0.08), LOW),
    ("brush", (0.05, 0.01, 0.01), (0.2, 0.04, 0.03), (0.05, 0.05, 0.02), (0.12, 0.12, 0.04), LOW),
    ("brush", (0.05, 0.01), (0.2, 0.03), (0.05, 0.05, 0.02), (0.12, 0.12, 0.04), LOW),
    # not upstream's: plain cuboids, full lengths 30-80 mm (half extents 15-40 mm), no head, CUBOID_MASS each (the
    # handle density drawn as for the others, then replaced, so that both sides draw the same numbers)
    ("cuboid", (0.03, 0.03, 0.03), (0.08, 0.08, 0.08), None, None, None),
)


# Real tools' masses, kg, (lightest, heaviest) per type (task.obj_mass=real), from retail and maker listings, 17 Dec 2026.
# Upstream's densities (3D-printed handles, heads at most 2,000 kg/m^3) make its hammers 69-539 g (median 225).
# Hammers: an 8 oz head is 227 g, a 16 oz all-steel Estwing E3-16C 0.70-0.77 kg in all; ours have 15-30 cm handles.
# Screwdrivers: PH2 x 150 mm 90 g (Stanley 65-524, Wera 350) to 103 g (Wiha 27758), 6 in. Klein 113-159 g; stubby less.
# Markers: Sharpie fine and ultra fine 9 g, Expo 12 g, Sharpie Magnum 50 g (ours are up to 3 cm thick, Magnum-like).
# Spatulas: nylon 10-90 g, OXO steel turners 91-200 g. Erasers: rubber blocks 19-23 g (Pink Pearl large), wooden
# whiteboard erasers 67-103 g (Legamaster, Sigel 13 x 6 x 2 cm); ours reach 15 x 7 x 7 cm, larger than any listed.
# Brushes: 2 in. paint brushes 68-113 g (Purdy), scrub brushes 60-181 g (OXO heavy duty).
REAL_MASS = dict(hammer=(0.35, 0.85), screwdriver=(0.04, 0.20), marker=(0.008, 0.050), spatula=(0.02, 0.20),
                 eraser=(0.02, 0.15), brush=(0.03, 0.20))


def real_mass(p):
    """In place: each object's mass from REAL_MASS by its rank within its type (the lightest of upstream's gets the
    lightest real mass, geometric in between), its moments of inertia times the same factor (centre of mass and shape
    unchanged). Cuboids keep theirs."""
    for name, (lo, hi) in REAL_MASS.items():
        idx = np.flatnonzero(p["type"] == TYPES.index(name))
        if len(idx) == 0:
            continue
        q = np.empty(len(idx))
        q[np.argsort(p["mass"][idx], kind="stable")] = np.arange(len(idx)) / max(len(idx) - 1, 1)
        f = lo * (hi / lo) ** q / p["mass"][idx]
        p["mass"][idx] = p["mass"][idx] * f
        p["inertia"][idx] = p["inertia"][idx] * f[:, None]
    return p


def mass_inertia(scale, density):
    """Upstream's _compute_mass_and_inertia: (m, ixx, iyy, izz) of a cuboid (lx, ly, lz), or of a cylinder (length h,
    diameter d) as a capsule (cylinder plus two hemispheres) with its axis along z."""
    if len(scale) == 3:
        lx, ly, lz = scale
        m = lx * ly * lz * density
        return m, m * (ly * ly + lz * lz) / 12, m * (lx * lx + lz * lz) / 12, m * (lx * lx + ly * ly) / 12
    h, d = scale
    r = d / 2
    m_c = density * math.pi * r * r * h
    m_h = density * (2 / 3) * math.pi * r ** 3
    i_axis = 0.5 * m_c * r * r + 2 * (2 / 5) * m_h * r * r
    d_com = h / 2 + 3 * r / 8
    i_perp = m_c * (3 * r * r + h * h) / 12 + 2 * ((83 / 320) * m_h * r * r + m_h * d_com * d_com)
    return m_c + 2 * m_h, i_perp, i_perp, i_axis


def build_object(handle, head, d_handle, d_head):
    """One object's record (upstream's generate_handle_head_urdf): handle and head shapes, MuJoCo half sizes, head
    centre, mass, principal moments about the centre of mass (axes = body axes) and its offset along x."""
    cyl = len(handle) == 2
    if cyl:                                       # rotated so that its axis is x: ixx <-> izz
        m1, iz1, iy1, ix1 = mass_inertia(handle, d_handle)
        hsize = (handle[1] / 2, handle[0] / 2, 0.0)          # radius, half length
    else:
        m1, ix1, iy1, iz1 = mass_inertia(handle, d_handle)
        hsize = tuple(x / 2 for x in handle)
    rec = dict(cyl=cyl, handle=hsize, head=None, head_x=0.0)
    if head is None:
        rec.update(mass=m1, inertia=(ix1, iy1, iz1), com_x=0.0)
        return rec
    m2, ix2, iy2, iz2 = mass_inertia(head, d_head)
    x_off = handle[0] / 2 + head[0] / 2
    M = m1 + m2
    cx = m2 * x_off / M
    rec.update(head=tuple(x / 2 for x in head), head_x=x_off, mass=M, com_x=cx,
               inertia=(ix1 + ix2, iy1 + m1 * cx * cx + iy2 + m2 * (x_off - cx) ** 2,
                        iz1 + m1 * cx * cx + iz2 + m2 * (x_off - cx) ** 2))
    return rec


def pool(per_type=100, seed=SEED, shuffle=True, types=P2P_TYPES, cylinders=True):
    """Upstream's object pool as arrays (N objects). cylinders=False drops the cylinder-handle objects after the
    draw (the remaining entries keep upstream's values and order)."""
    rs = np.random.RandomState(seed)               # np.random.seed + np.random.uniform, as upstream
    recs = []
    for k, (typ, hmin, hmax, emin, emax, edens) in enumerate(DISTRIBUTIONS):
        if typ not in types:
            continue
        dh = rs.uniform(*LOW, size=per_type)
        de = rs.uniform(*edens, size=per_type) if edens else None
        sh = rs.uniform(hmin, hmax, size=(per_type, len(hmin)))
        se = rs.uniform(emin, emax, size=(per_type, len(emin))) if emin else None
        if typ == "cuboid":
            dh = CUBOID_MASS / np.prod(sh, axis=1)
        for i in range(per_type):
            r = build_object(tuple(sh[i]), None if se is None else tuple(se[i]), float(dh[i]),
                             None if de is None else float(de[i]))
            full = tuple(sh[i]) if len(hmin) == 3 else (sh[i][0], sh[i][1], sh[i][1])
            r.update(dist=k, type=TYPES.index(typ), scale=tuple(x / OBJECT_BASE_SIZE for x in full))
            recs.append(r)
    if shuffle:
        idx = np.arange(len(recs))
        rs.shuffle(idx)
        recs = [recs[i] for i in idx]
    if not cylinders:
        recs = [r for r in recs if not r["cyl"]]
    return arrays(recs)


def arrays(recs):
    """Records to arrays: cyl (N,) bool; box (N, 3) handle half extents (zeros for cylinder handles); cyl_size (N, 2)
    radius and half length (zeros for cuboid handles); head (N, 3) half extents (zeros without a head); head_on (N,)
    bool; head_x (N,); mass (N,); inertia (N, 3); com_x (N,); dist, type (N,) int; scale (N, 3) upstream's
    normalised object scale (handle full lengths / 0.04; a cylinder as length, diameter, diameter); rest_z (N,) the
    body centre's height when the object lies on the table."""
    N = len(recs)
    out = dict(cyl=np.array([r["cyl"] for r in recs], bool), box=np.zeros((N, 3)), cyl_size=np.zeros((N, 2)),
               head=np.zeros((N, 3)), head_on=np.array([r["head"] is not None for r in recs], bool),
               head_x=np.array([r["head_x"] for r in recs]), mass=np.array([r["mass"] for r in recs]),
               inertia=np.array([r["inertia"] for r in recs]), com_x=np.array([r["com_x"] for r in recs]),
               dist=np.array([r["dist"] for r in recs], np.int32), type=np.array([r["type"] for r in recs], np.int32),
               scale=np.array([r["scale"] for r in recs]))
    for i, r in enumerate(recs):
        if r["cyl"]:
            out["cyl_size"][i] = r["handle"][:2]
        else:
            out["box"][i] = r["handle"]
        if r["head"] is not None:
            out["head"][i] = r["head"]
    low = np.where(out["cyl"], out["cyl_size"][:, 0], out["box"][:, 2])
    out["rest_z"] = np.maximum(low, out["head"][:, 2])
    return out


def describe(P):
    """Counts and ranges, for logs."""
    L = np.where(P["cyl"], 2 * P["cyl_size"][:, 1], 2 * P["box"][:, 0]) + 2 * P["head"][:, 0]
    return {"objects": int(len(P["mass"])), "cylinder_handles": int(P["cyl"].sum()), "with_head": int(P["head_on"].sum()),
            "mass_g": [round(1e3 * float(P["mass"].min()), 1), round(1e3 * float(P["mass"].max()), 1)],
            "length_cm": [round(100 * float(L.min()), 1), round(100 * float(L.max()), 1)],
            "per_type": {t: int((P["type"] == k).sum()) for k, t in enumerate(TYPES)}}
