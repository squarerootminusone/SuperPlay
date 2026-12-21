"""Deformable objects built from rigid bodies, joints and springs (task.soft): a squishy toilet roll, a stress ball and a
wooden spatula with a rubber blade. Each is a free root body `obj` (the core: its pose is the object's pose for goals,
rewards and observations) with child bodies on one slide or hinge joint each, named soft_*, which no actuator drives.

Everything here is MuJoCo's own passive physics, so MuJoCo C and the engine simulate the same model:
- joint stiffness and damping: the material's spring and its viscous loss;
- joint frictionloss: a dry loss, which gives a hysteresis loop and a dent that stays after a squeeze (set);
- joint limits with their own solref: the stiffening once the paper or foam is compressed far enough;
- fixed tendons with stiffness: coupling between neighbouring segments (ovalisation of the roll) and, on the sum of
  every spoke's displacement, a resistance to volume change (a squeezed ball bulges elsewhere).
Siblings do not collide with each other (contype 2, conaffinity 1, like the rigid object); a child never collides with
its parent (MuJoCo's parent filter). Armature on the soft joints keeps the light segments' spring frequency well below
the 150 Hz step (explicit springs under implicitfast).

The parameters are starting values to be fitted to bench measurements (the memo "Deformable fingertips and objects in
NablaEngine", calibration tests 5-7): override any of them with task.soft_params "name=value,...". Units: m, kg, N/m,
N s/m, N, N m/rad.
"""
import math

import numpy as np

SOFT = ("tproll", "stressball", "spatula", "smoothball", "smoothroll")
# eta (roll, ball): friction loss proportional to each soft joint's spring force, frictionloss = floss + eta k |q|: a
# Coulomb slider pressed by the spring itself (a wedge damper), the rate-independent loss of foam and paper (loop
# fraction 2 eta / (1 + eta)). Only tools/soft_squeeze.py applies it so far (it sets dof_frictionloss before each
# step). k3 (roll, ball): a hardening spring, force k q + k3 q^3 (the rig adds k3 q^3 as an applied force), and eta
# then scales the whole spring force. In P2P both go to the soft joints' user words, which NablaEngine reads with
# DK_SOFT_JOINT=1 (feat/soft-joint; the bound from the substep's start position, as the rig).

DEFAULTS = {
    # toilet roll standing on its end: outer radius, core (cardboard tube) radius, height, total mass
    "tproll": dict(r_out=0.055, r_core=0.021, height=0.10, mass=0.13, n_circ=8, n_axial=1, seg_r=0.019,
                   k=400.0, c=2.0, floss=0.3, travel=0.02, out=0.003, limit_tc=0.01, k_nb=200.0, k_sum=50.0,
                   armature=0.02, mu=0.6, eta=0.0, limit_w=0.0, fric_d=0.0, k3=0.0),
    # foam stress ball: radius, mass, 12 spokes along an icosahedron's vertices; core_hit 0: the core sphere does not
    # collide (the spokes cover it even at full travel); measured only 0.6% faster at 2,048 worlds, so it stays on
    "stressball": dict(radius=0.035, mass=0.04, core=0.012, spoke=0.016, k=150.0, c=0.5, floss=0.02,
                       travel=0.012, out=0.004, limit_tc=0.01, k_vol=20.0, armature=0.02, mu=0.8, core_hit=1, eta=0.0,
                       limit_w=0.0, fric_d=0.0, k3=0.0, spoke_tc=0.0,
                       swing=0.0, swing_c=0.002, swing_range=0.5),
    # swing > 0: each spoke also swings about two tangential hinges at its base (stiffness swing N m/rad, damping
    # swing_c, range +-swing_range rad), so the equator can bulge as the ball flattens: 36 bodies instead of 12
    # wooden spatula: handle half extents (x along the handle), mass; a rubber blade of n_blade hinged plates
    # the dent-plus-modes objects (NablaEngine forest_engine.dent, branch feat/dent-modes; bptt/deform's FE reference):
    # a smooth rigid sphere / cylinder, `modes` whole-body mode dofs (slides the engine gives zero axes, their shapes in
    # the contact rows) and a soft law per contact, F = a delta^p by the partner's radius (LAWS). Ball: breathing k0
    # (rubber + air) and quadrupole k2 stiffness, armature 0.12 kg (the modal mass, mass / 4 pi = 1.9 g, let the
    # contact solve push the modes instead of the ball, which then bounced 4 mm on the table at rest; NablaEngine's
    # dent.check wants at least 6 / (4 pi) x the mass; armature / c = 14 us, far below the step), damping c and the wedge
    # friction eta fitted to Lewis's slow and fast plate loops (deform/out/ball_rig_fit.json) with the flat law's bend
    # over past d1 to d^qx (NablaEngine's dent_bend: without it the plates' force at 15 mm is 66% high); margin the reach within
    # which a contact the modes may close is reported. Roll: the ring's two n = 2 modes along the whole length (NablaEngine
    # dent_modes kind 2; modes=0: none, the local law carries everything): a squeeze across flattens it along the squeeze
    # and widens it across, k2 per mode and the bore's amplitude `bore` from the FE (deform/roll_modes.py: 12 mm of
    # plates, 55 N, widen the roll 2 x 2.33 mm; the plates push along their normal), damping c (c / k2 = 21 ms), armature 5x the floor (the mass); the side law by
    # the contact's normal: the end face's law within 45 deg of the axis, else the side's (each for the partner's radius,
    # refitted to what the modes leave; a flat: three points along the line); tube=1: the hollow cylinder's exact
    # contact for the fingers' capsules (NablaEngine's dent_tube, bore r_in; else MuJoCo's CCD on a solid cylinder), and
    # the hollow roll's inertia.
    "smoothball": dict(radius=0.02, mass=0.024, modes=6, k0=85131.0, k2=14263.6, c=8831.0, armature=0.12,
                       floss=0.001, eta=0.504, k3=0.0, mu=1.0, margin=0.002, laws=1, d1=0.00317, qx=0.5798),
    "smoothroll": dict(r_out=0.055, r_in=0.021, height=0.10, mass=0.13, modes=2, k0=0.0, k2=47358.0, c=1000.0,
                       armature=0.65, floss=0.0, eta=0.0, k3=0.0, mu=0.6, margin=0.003, laws=1, tube=1, bore=0.908),
    "spatula": dict(handle_x=0.11, handle_y=0.012, handle_z=0.004, mass=0.045, blade_x=0.035, blade_y=0.024,
                    blade_z=0.0025, blade_mass=0.012, n_blade=2, k_bend=0.4, c_bend=0.004, travel=0.6,
                    armature=0.0005, mu=0.5, mu_blade=1.0),
}


def params(kind, text=""):
    """The kind's parameters with task.soft_params ("name=value,...") applied."""
    assert kind in SOFT, kind
    p = dict(DEFAULTS[kind])
    for item in filter(None, (s.strip() for s in text.replace(";", ",").split(","))):
        k, v = item.split("=")
        k = k.strip()
        assert k in p, f"task.soft_params: {kind} has no parameter {k!r} (it has {sorted(p)})"
        p[k] = type(p[k])(float(v)) if not isinstance(p[k], int) else int(float(v))
    return p


def rest_z(kind, p):
    """Height of the core's origin when the object rests on the table."""
    if kind in ("tproll", "smoothroll"):
        return p["height"] / 2
    if kind in ("stressball", "smoothball"):
        return p["radius"]
    return p["handle_z"]


def half_sizes(kind, p):
    """(half x, half y, half z) of the object's bounding box at rest, for keypoints and workspace tests."""
    if kind in ("tproll", "smoothroll"):
        return p["r_out"], p["r_out"], p["height"] / 2
    if kind in ("stressball", "smoothball"):
        return (p["radius"],) * 3
    return p["handle_x"] + p["n_blade"] * p["blade_x"], max(p["handle_y"], p["blade_y"]), p["handle_z"]


# the per-contact laws (partner radius m, 0 flat; a; p): deform/out/ball_t45_local.json via deform.ball_law (ball),
# deform/out/roll_Et12_laws.json (roll: the curved side's, LAWS; the end face's, LAWS_END, picked per contact by its
# normal; a flat partner: a 0.5 m sphere's)
LAWS = {"smoothball": ((0.0075, 3.841e4, 1.291), (0.0095, 5.029e4, 1.318), (0.0, 7.878e5, 1.623)),
        "smoothroll": ((0.0075, 4831.2, 1.3562), (0.0095, 8464.0, 1.4205), (0.0, 2.2738e5, 1.6415))}
# the roll with its ring modes: the side laws on what the modes leave, a flat's over the engine's three points along the
# line (deform/out/roll_Et12_modes.json)
LAWS_ROLL_MODES = ((0.0075, 5345.0, 1.3674), (0.0095, 9782.0, 1.4375), (0.0, 4.589e4, 1.3999))
LAWS_END = {"smoothroll": ((0.0075, 17441.9, 1.3350), (0.0095, 29998.9, 1.3948), (0.0, 3.4715e8, 1.8973))}


def custom_xml(kind, p):
    """The object's <numeric> elements for NablaEngine's forest_engine.dent ("" for the other kinds): the modes' kind
    and the contact laws, on the geom obj."""
    if kind not in LAWS:
        return ""
    out = ""
    if kind == "smoothball" and int(p["modes"]) > 0:
        out += '<numeric name="dent_modes:obj" data="1"/>'
    if kind == "smoothroll" and int(p["modes"]) > 0:
        out += f'<numeric name="dent_modes:obj" data="2 {p["bore"]}"/>'
    if int(p.get("laws", 0)):
        side = LAWS_ROLL_MODES if kind == "smoothroll" and int(p["modes"]) > 0 else LAWS[kind]
        out += f'<numeric name="dent_law:obj" data="{" ".join(f"{r} {a} {q}" for r, a, q in side)}"/>'
        if p.get("d1", 0.0) > 0:      # the flat law's bend over (deform/out/ball_rig_fit.json: Lewis's plates)
            out += f'<numeric name="dent_bend:obj" data="{p["d1"]} {p["qx"]}"/>'
        if kind in LAWS_END:
            out += f'<numeric name="dent_law_end:obj" data="{" ".join(f"{r} {a} {q}" for r, a, q in LAWS_END[kind])}"/>'
    if kind == "smoothroll" and int(p.get("tube", 0)):
        out += f'<numeric name="dent_tube:obj" data="{p["r_in"]}"/>'
    return out


def _contact(mu, extra=""):
    return f'condim="3" friction="{mu} 0.005 0.0001" contype="2" conaffinity="1"{extra}'


SIZE_USER = '<size nuser_jnt="2"/>'   # the joints' user words k3, eta (NablaEngine's DK_SOFT_JOINT)


def needs_user(p):
    """Whether the object's soft joints carry user words (k3 or eta set, or dent modes): the model then needs SIZE_USER."""
    return p.get("k3", 0.0) > 0 or p.get("eta", 0.0) > 0 or (p.get("modes", 0) > 0 and "k0" in p)


def _user(p):
    """The soft joints' user attribute "k3 eta" (NablaEngine DK_SOFT_JOINT; MuJoCo C ignores it, the rig emulates it)."""
    return f' user="{p.get("k3", 0.0)} {p.get("eta", 0.0)}"' if needs_user(p) else ""


def _limit(p):
    w = p.get("limit_w", 0.0)      # > 0: the stop engages over this width (solimplimit 0 -> 0.95), a progressive spring
    fd = p.get("fric_d", 0.0)      # > 0: a stiff friction-loss constraint (solimpfriction d), near-Coulomb at low speed
    return (f'limited="true" solreflimit="{p["limit_tc"]} 1"' + (f' solimplimit="0 0.95 {w}"' if w > 0 else "")
            + (f' solimpfriction="{fd} {fd} 0.001"' if fd > 0 else ""))


def body_xml(kind, p, obj_solimp_attr=""):
    """MJCF of the object body (root `obj` at its rest height) and the tendon block (or "")."""
    z0 = rest_z(kind, p)
    if kind == "tproll":
        return _tproll(p, z0, obj_solimp_attr)
    if kind == "stressball":
        return _stressball(p, z0, obj_solimp_attr)
    if kind in ("smoothball", "smoothroll"):
        return _smooth(kind, p, z0, obj_solimp_attr)
    return _spatula(p, z0, obj_solimp_attr)


def _smooth(kind, p, z0, sa):
    """Free root obj -> soft_m0 -> ... -> soft_m{K-1}, one slide each (NablaEngine's dent layout: it zeroes their axes,
    so they move nothing and their shapes enter the contact rows), the geom obj and the mass on the last body. The
    slides carry the mode springs: the ball's m0 breathing (k0), m1..m5 the quadrupoles (k2); the roll's m0, m1 the
    ring's cos 2 theta and sin 2 theta (k2); DK_SOFT_JOINT's user words (eta, k3; implicit springs) and frictionloss
    floss."""
    att = _contact(p["mu"], sa)
    mg = f' margin="{p["margin"]}"' if p.get("margin", 0) > 0 else ""
    if kind == "smoothball":
        g = (f'<geom name="obj" type="sphere" size="{p["radius"]}" mass="{p["mass"]:.6f}" {att}{mg} '
             f'rgba="0.95 0.8 0.2 1"/>')
    else:   # the hollow roll's inertia (the geom's would be a solid cylinder's): its own inertial element
        ro, ri, hh, mm = p["r_out"], p["r_in"], p["height"], p["mass"]
        izz, ixx = 0.5 * mm * (ro * ro + ri * ri), mm * (3 * (ro * ro + ri * ri) + hh * hh) / 12
        g = (f'<inertial pos="0 0 0" mass="{mm:.6f}" diaginertia="{ixx:.6e} {ixx:.6e} {izz:.6e}"/>'
             f'<geom name="obj" type="cylinder" size="{ro} {hh / 2}" mass="0" {att}{mg} rgba="0.93 0.92 0.88 1"/>')
    K = int(p["modes"])
    if K == 0:
        return f'<body name="obj" pos="0 0 {z0}"><freejoint name="obj"/>{g}</body>', ""
    assert (kind, K) in (("smoothball", 6), ("smoothroll", 2)), "modes: the ball's 6, the roll's 2 or none"
    tiny = '<inertial pos="0 0 0" mass="1e-6" diaginertia="1e-12 1e-12 1e-12"/>'
    k3 = p["k3"] if p["k3"] > 0 or p["eta"] > 0 else 1e-6     # (a soft dof: the engine's implicit spring)
    kk = lambda i: p["k0"] if i == 0 and kind == "smoothball" else p["k2"]
    jnt = lambda i: (f'<joint name="soft_m{i}" type="slide" axis="0 0 1" stiffness="{kk(i)}" '
                     f'damping="{p["c"]}" armature="{p["armature"]}" frictionloss="{p["floss"]}" '
                     f'range="-0.01 0.01" limited="true" user="{k3} {p["eta"]}"/>')
    inner = g
    for i in reversed(range(K)):
        inner = f'<body name="soft_m{i}">{"" if i == K - 1 else tiny}{jnt(i)}{inner}</body>'
    return f'<body name="obj" pos="0 0 {z0}"><freejoint name="obj"/>{tiny}{inner}</body>', ""


def _tproll(p, z0, sa):
    nc, na = int(p["n_circ"]), int(p["n_axial"])
    n = nc * na
    seg_mass = 0.85 * p["mass"] / n
    core_mass = p["mass"] - seg_mass * n
    hz = p["height"] / 2 / na
    # each segment a capsule along the roll's axis, touching the outer surface: n_circ of radius seg_r close the ring
    # when n_circ seg_r >= pi (r_out - seg_r) (capsule pairs are much cheaper than box pairs for the engine)
    sr = p["seg_r"]
    rc = p["r_out"] - sr
    joint = (f'type="slide" stiffness="{p["k"]}" damping="{p["c"]}" frictionloss="{p["floss"]}" '
             f'armature="{p["armature"]}" range="{-p["travel"]} {p["out"]}" {_limit(p)}{_user(p)}')
    att = _contact(p["mu"], sa)
    segs, names = [], []
    for a in range(na):
        zc = -p["height"] / 2 + (2 * a + 1) * hz
        for i in range(nc):
            t = 2 * math.pi * i / nc
            cx, cy = rc * math.cos(t), rc * math.sin(t)
            q = (math.cos(t / 2), 0.0, 0.0, math.sin(t / 2))
            nm = f"soft_r{a}_{i}"
            names.append(nm)
            segs.append(f'<body name="{nm}" pos="{cx:.6f} {cy:.6f} {zc:.6f}" quat="{q[0]:.8f} 0 0 {q[3]:.8f}">'
                        f'<joint name="{nm}" axis="1 0 0" {joint}/>'
                        f'<geom name="{nm}" type="capsule" size="{sr} {max(hz - sr, 1e-3):.6f}" mass="{seg_mass:.6f}" '
                        f'{att} rgba="0.96 0.96 0.93 1"/></body>')
    # the cardboard core lies inside the ring of segments: it carries mass but does not collide (a cylinder's pairs go
    # through GJK/EPA in the engine, the dearest narrow phase; the ring's capsules give the roll's whole surface)
    core = (f'<geom name="obj" type="cylinder" size="{p["r_core"]} {p["height"] / 2}" mass="{core_mass:.6f}" '
            f'contype="0" conaffinity="0" rgba="0.75 0.6 0.4 1"/>')
    body = f'<body name="obj" pos="0 0 {z0}"><freejoint name="obj"/>{core}{"".join(segs)}</body>'
    ten = []
    for a in range(na):
        ring = [f"soft_r{a}_{i}" for i in range(nc)]
        for i in range(nc):
            j1, j2 = ring[i], ring[(i + 1) % nc]
            ten.append(f'<fixed name="soft_nb{a}_{i}" stiffness="{p["k_nb"]}" springlength="0">'
                       f'<joint joint="{j1}" coef="1"/><joint joint="{j2}" coef="-1"/></fixed>')
    if p["k_sum"] > 0:
        ten.append(f'<fixed name="soft_sum" stiffness="{p["k_sum"]}" springlength="0">'
                   + "".join(f'<joint joint="{nm}" coef="1"/>' for nm in names) + "</fixed>")
    return body, "".join(ten)


def _icosahedron():
    g = (1 + 5 ** 0.5) / 2
    v = []
    for s1 in (-1, 1):
        for s2 in (-1, 1):
            v += [(0, s1, s2 * g), (s1, s2 * g, 0), (s2 * g, 0, s1)]
    v = np.array(v, float)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def _quat_x_to(d):
    """Quaternion (w, x, y, z) turning the x axis onto unit vector d."""
    x = np.array([1.0, 0.0, 0.0])
    c = float(np.dot(x, d))
    if c < -1 + 1e-9:
        return (0.0, 0.0, 0.0, 1.0)
    ax = np.cross(x, d)
    w = 1 + c
    q = np.array([w, *ax])
    return tuple(q / np.linalg.norm(q))


def _stressball(p, z0, sa):
    dirs = _icosahedron()
    n = len(dirs)
    spoke_mass = 0.8 * p["mass"] / n
    core_mass = p["mass"] - spoke_mass * n
    rc = p["radius"] - p["spoke"]
    joint = (f'type="slide" stiffness="{p["k"]}" damping="{p["c"]}" frictionloss="{p["floss"]}" '
             f'armature="{p["armature"]}" range="{-p["travel"]} {p["out"]}" {_limit(p)}{_user(p)}')
    att = _contact(p["mu"], sa)
    # spoke_tc > 0: the spokes' contacts get solref (spoke_tc, 1), a softer foam surface (rig only so far)
    satt = _contact(p["mu"], sa + (f' solref="{p["spoke_tc"]} 1"' if p.get("spoke_tc", 0) > 0 else ""))
    spokes, names = [], []
    for i, d in enumerate(dirs):
        q = _quat_x_to(d)
        nm = f"soft_s{i}"
        names.append(nm)
        pos = f'pos="{rc * d[0]:.6f} {rc * d[1]:.6f} {rc * d[2]:.6f}" quat="{q[0]:.8f} {q[1]:.8f} {q[2]:.8f} {q[3]:.8f}"'
        leaf = (f'<joint name="{nm}" axis="1 0 0" {joint}/>'
                f'<geom name="{nm}" type="sphere" size="{p["spoke"]}" mass="{spoke_mass:.6f}" {satt} '
                f'rgba="0.95 0.45 0.2 1"/>')
        if p.get("swing", 0) > 0:     # two tangential swing hinges (one joint per body), then the radial slide
            sw = (f'type="hinge" stiffness="{p["swing"]}" damping="{p["swing_c"]}" armature="{p["armature"]}" '
                  f'range="{-p["swing_range"]} {p["swing_range"]}" limited="true"')
            ine = f'<inertial pos="0 0 0" mass="{0.05 * spoke_mass:.6g}" diaginertia="1e-8 1e-8 1e-8"/>'
            spokes.append(f'<body name="{nm}_wa" {pos}>{ine}<joint name="soft_wa{i}" axis="0 1 0" {sw}/>'
                          f'<body name="{nm}_wb">{ine}<joint name="soft_wb{i}" axis="0 0 1" {sw}/>'
                          f'<body name="{nm}">{leaf}</body></body></body>')
        else:
            spokes.append(f'<body name="{nm}" {pos}>{leaf}</body>')
    catt = att if p["core_hit"] else att.replace('contype="2" conaffinity="1"', 'contype="0" conaffinity="0"')
    core = (f'<geom name="obj" type="sphere" size="{p["core"]}" mass="{core_mass:.6f}" {catt} '
            f'rgba="0.95 0.45 0.2 1"/>')
    body = f'<body name="obj" pos="0 0 {z0}"><freejoint name="obj"/>{core}{"".join(spokes)}</body>'   # 12 children
    ten = (f'<fixed name="soft_vol" stiffness="{p["k_vol"]}" springlength="0">'
           + "".join(f'<joint joint="{nm}" coef="1"/>' for nm in names) + "</fixed>") if p["k_vol"] > 0 else ""
    return body, ten


def _spatula(p, z0, sa):
    att = _contact(p["mu"], sa)
    attb = _contact(p["mu_blade"], sa)
    nb = int(p["n_blade"])
    bm = p["blade_mass"] / nb
    joint = (f'type="hinge" axis="0 1 0" stiffness="{p["k_bend"]}" damping="{p["c_bend"]}" '
             f'armature="{p["armature"]}" range="{-p["travel"]} {p["travel"]}" {_limit(dict(limit_tc=0.01))}')
    inner = ""
    for i in reversed(range(nb)):
        nm = f"soft_b{i}"
        x = p["handle_x"] if i == 0 else 2 * p["blade_x"]
        inner = (f'<body name="{nm}" pos="{x} 0 0"><joint name="{nm}" pos="0 0 0" {joint}/>'
                 f'<geom name="{nm}" type="box" size="{p["blade_x"]} {p["blade_y"]} {p["blade_z"]}" '
                 f'pos="{p["blade_x"]} 0 0" mass="{bm:.6f}" {attb} rgba="0.85 0.2 0.25 1"/>{inner}</body>')
    handle = (f'<geom name="obj" type="box" size="{p["handle_x"]} {p["handle_y"]} {p["handle_z"]}" mass="{p["mass"]}" '
              f'{att} rgba="0.8 0.65 0.45 1"/>')
    body = f'<body name="obj" pos="0 0 {z0}"><freejoint name="obj"/>{handle}{inner}</body>'
    return body, ""


def stability(m, h):
    """The soft joints' fastest spring mode times the step h (MuJoCo applies joint and tendon stiffness explicitly; above
    about 2 the step blows up, and keep it under 1.5 for margin): sqrt of the largest generalized eigenvalue of
    K = diag(joint stiffness) + sum over fixed tendons of k_t c c^T against the joint-space inertia M at qpos0, both
    restricted to the soft_* dofs. A joint with k3 / eta (user words) is implicit in the engine (DK_SOFT_JOINT): its own
    spring is left out, its tendons are not. Returns (omega h, the dofs' names)."""
    import mujoco
    j = [i for i in range(m.njnt) if (m.joint(i).name or "").startswith("soft_")]
    if not j:
        return 0.0, []
    dof = [int(m.jnt_dofadr[i]) for i in j]
    pos = {d: k for k, d in enumerate(dof)}
    def k_tan(i):    # a joint with user words k3 / eta has an implicit spring in the engine (DK_SOFT_JOINT): not counted
        u = m.jnt_user[i, :2] if m.nuser_jnt >= 2 else np.zeros(2)
        return 0.0 if (u != 0).any() else float(m.jnt_stiffness[i])
    K = np.diag([k_tan(i) for i in j])
    for t in range(m.ntendon):
        if m.tendon_stiffness[t] <= 0:
            continue
        c = np.zeros(len(dof))
        for w in range(m.tendon_adr[t], m.tendon_adr[t] + m.tendon_num[t]):
            if int(m.wrap_type[w]) == int(mujoco.mjtWrap.mjWRAP_JOINT):
                d = int(m.jnt_dofadr[m.wrap_objid[w]])
                if d in pos:
                    c[pos[d]] += float(m.wrap_prm[w])
        K += float(m.tendon_stiffness[t]) * np.outer(c, c)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    M = np.zeros((m.nv, m.nv))
    try:
        mujoco.mj_fullM(m, M, d.qM)                    # MuJoCo up to 3.x
    except (TypeError, AttributeError):
        mujoco.mj_fullM(m, d, M)                       # newer: (model, data, dst)
    Ms = M[np.ix_(dof, dof)]
    w2 = np.linalg.eigvals(np.linalg.solve(Ms, K)).real.max()
    return float(np.sqrt(max(w2, 0.0)) * h), [m.joint(i).name for i in j]
