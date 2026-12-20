"""Clips of the dent objects (smoothball, smoothroll: NablaEngine forest_engine.dent) for Physical Analysis
(squarerootminusone/PhysicalAnalysis; needs it, mcap and zstandard on PYTHONPATH), with what a page needs to draw their
deformation: the object as a dense mesh in its geom's frame (float positions, for an objectShader hook) and dent.json
(per recording: the object's body and geom, its size, the modes' qpos addresses and each contact geom's radius; a dent
follows its partner's shape, a sphere of that radius or, for 0, a plane).

  python tools/dent_clips.py rig KIND OUT             (on the GPU; DK_SOFT_JOINT=1 for the ball)
      the object on a box table under a small plate on a slide, pressed at the bench's two speeds (one world each) to
      the bench depth (the ball to its 15 mm gate), held 1 s and lifted; P2P's step, contact settings and iterations.
      The plate is heavy and gravity-compensated and follows its path exactly (its slide set every step): a stiff press
  python tools/dent_clips.py p2p REC OUT --id ID --label LABEL
      a tools/record.py rollout folder made with --engine_contacts: the engine's own contacts per control step
  python tools/dent_clips.py merge OUT IN [IN ...]
      one clip folder from several (recordings, scenes, episodes, dent.json)
"""
import argparse
import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
SPHERE, CAPSULE, CYLINDER, MESH = 2, 3, 5, 7          # mjtGeom
H = 1 / 150                                           # P2P's step
SOLIMP, SOLREF, ITERS = "0.95,0.99,0.001", "0.0134,1", 10
REF_KIND = {"smoothball": "stressball", "smoothroll": "tproll"}
LABEL = {"smoothball": "Squash ball", "smoothroll": "Toilet roll"}
Y00, C1, C20 = 0.28209479177387814, 1.0925484305920792, 0.31539156525252005


def sh(e):
    """The dent modes' real harmonics at unit vectors e (..., 3): Y00, xy, yz, Y20, xz, x^2 - y^2 (forest_engine.dent)."""
    x, y, z = e[..., 0], e[..., 1], e[..., 2]
    return np.stack([np.full_like(x, Y00), C1 * x * y, C1 * y * z, C20 * (3 * z * z - 1), C1 * x * z,
                     0.5 * C1 * (x * x - y * y)], -1)


def icosphere(r, level=5):
    t = (1 + 5 ** 0.5) / 2
    v = [np.array(p, float) / np.linalg.norm(p) for p in
         [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t), (t, 0, -1),
          (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]]
    f = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6),
         (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7),
         (9, 8, 1)]
    for _ in range(level):
        mid, nf = {}, []

        def m(a, b):
            k = (min(a, b), max(a, b))
            if k not in mid:
                p = v[a] + v[b]
                v.append(p / np.linalg.norm(p))
                mid[k] = len(v) - 1
            return mid[k]
        for a, b, c in f:
            ab, bc, ca = m(a, b), m(b, c), m(c, a)
            nf += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        f = nf
    return r * np.array(v), np.array(f)


def tube(R, h, rin, nth=240, nz=61, nzb=27, nr=17):
    """A hollow cylinder (axis z, |z| <= h, rin <= rho <= R) as four patches (outer side, bore, two end faces) with the
    same azimuths, so that their shared rims move together under any deformation of the points."""
    th = np.linspace(0, 2 * np.pi, nth, endpoint=False)
    c, s = np.cos(th), np.sin(th)
    V, F, base = [], [], 0

    def patch(rho, z, flip):
        nonlocal base
        P = np.stack([rho[:, None] * c, rho[:, None] * s, np.broadcast_to(z[:, None], (len(rho), nth))], -1)
        i, j = np.meshgrid(np.arange(len(rho) - 1), np.arange(nth), indexing="ij")
        a, b = base + i * nth + j, base + i * nth + (j + 1) % nth
        cc, d = b + nth, a + nth
        t = np.concatenate([np.stack([a, b, cc], -1).reshape(-1, 3), np.stack([a, cc, d], -1).reshape(-1, 3)])
        F.append(t[:, ::-1] if flip else t)
        V.append(P.reshape(-1, 3))
        base += P.shape[0] * nth
    zz, zb, rr = np.linspace(-h, h, nz), np.linspace(-h, h, nzb), np.linspace(rin, R, nr)
    patch(np.full(nz, R), zz, False)                  # outer side, normal +rho
    if rin > 0:
        patch(np.full(nzb, rin), zb, True)            # bore, normal -rho
    patch(rr, np.full(nr, h), True)                   # top, +z
    patch(rr, np.full(nr, -h), False)                 # bottom, -z
    return np.concatenate(V), np.concatenate(F)


def dent_scene(mv, mc, obj="obj", keep=None, extra=None):
    """The scene (Builder, extras) of drawing model mv with contacts in contact model mc's geom ids, the object geom
    `obj` drawn as a dense mesh, and the page's dent info. The modes' slides get zero axes in a copy of mv (as the
    engine's): the kinematics keep the object rigid, the page adds the modes' shape from their qpos."""
    import copy
    import mujoco
    import physical_analysis as pa
    mv = copy.deepcopy(mv)
    modes = [j for j in range(mv.njnt) if (mv.joint(j).name or "").startswith("soft_m")
             and mv.jnt_type[j] == mujoco.mjtJoint.mjJNT_SLIDE]
    for j in modes:
        mv.jnt_axis[j] = 0.0
    g = mv.geom(obj).id
    body = int(mv.geom_bodyid[g])
    bname = mv.body(body).name
    kp = keep or (lambda k: True)
    b, ex = pa.scene_from_mujoco(mv, contact_model=mc, object_body=bname, keep=lambda k: k != g and kp(k))
    R, hh = float(mv.geom_size[g][0]), float(mv.geom_size[g][1])
    if mv.geom_type[g] == SPHERE:
        v, f = icosphere(R)
        info = dict(kind="sphere", R=R)
    else:
        assert mv.geom_type[g] == CYLINDER, "dent_scene: a sphere or a cylinder"
        rin, bore = 0.0, 1.0
        for i in range(mc.nnumeric):
            if mc.numeric(i).name == f"dent_tube:{obj}":
                rin = float(mc.numeric(i).data[0])
            if mc.numeric(i).name == f"dent_modes:{obj}" and len(mc.numeric(i).data) > 1:
                bore = float(mc.numeric(i).data[1])
        v, f = tube(R, hh, rin)
        info = dict(kind="tube", R=R, h=hh, rin=rin, bore=bore)
    mi = b.add_mesh(v, f, quantize=False)
    b.add_geom(body, MESH, pos=mv.geom_pos[g], quat=mv.geom_quat[g], rgba=mv.geom_rgba[g], name=obj, mesh=mi)
    partner = [float(mc.geom_size[k][0]) if mc.geom_type[k] in (SPHERE, CAPSULE) else 0.0 for k in range(mc.ngeom)]
    info.update(body=body, gpos=[float(x) for x in mv.geom_pos[g]], gquat=[float(x) for x in mv.geom_quat[g]],
                obj=int(mc.geom(obj).id), modes=[int(mv.jnt_qposadr[j]) for j in modes], partner=partner, **(extra or {}))
    return b, ex, info


class Pose:
    """The object geom's world pose and the modes from qpos (MuJoCo kinematics of the contact model, modes' axes 0)."""

    def __init__(self, mc, obj="obj"):
        import copy
        import mujoco
        self.m = copy.deepcopy(mc)
        self.modes = [j for j in range(self.m.njnt) if (self.m.joint(j).name or "").startswith("soft_m")]
        for j in self.modes:
            self.m.jnt_axis[j] = 0.0
        self.qa = [int(self.m.jnt_qposadr[j]) for j in self.modes]
        self.d, self.g = mujoco.MjData(self.m), self.m.geom(obj).id
        self.tube = int(self.m.geom_type[self.g]) == CYLINDER
        self.bore = 1.0
        for i in range(self.m.nnumeric):
            if self.m.numeric(i).name == f"dent_modes:{obj}" and len(self.m.numeric(i).data) > 1:
                self.bore = float(self.m.numeric(i).data[1])

    def __call__(self, q):
        import mujoco
        self.d.qpos[:] = q
        mujoco.mj_kinematics(self.m, self.d)
        return self.d.geom_xpos[self.g].copy(), self.d.geom_xmat[self.g].reshape(3, 3).copy(), q[self.qa]

    def u(self, q, pts, nrm=None):
        """The modes' outward displacement at world points pts (n, 3), m: a sphere's sum_k q_k Y_k(e); a tube's ring,
        W (q_c cos 2 theta + q_s sin 2 theta), W from the outward normals nrm (n, 3) as forest_engine.dent's kind 2."""
        x, Rm, qm = self(q)
        if not len(qm) or not len(pts):
            return np.zeros(len(pts))
        P = (np.asarray(pts) - x) @ Rm
        if self.tube:
            rho = np.maximum(np.hypot(P[:, 0], P[:, 1]), 1e-12)
            nl = np.asarray(nrm) @ Rm
            nr = (nl[:, 0] * P[:, 0] + nl[:, 1] * P[:, 1]) / rho
            W = nr * np.where(nr >= 0, 1.0, self.bore)
            return W * ((P[:, 0] ** 2 - P[:, 1] ** 2) / rho ** 2 * qm[0] + 2 * P[:, 0] * P[:, 1] / rho ** 2 * qm[1])
        e = P / np.maximum(np.linalg.norm(P, axis=1, keepdims=True), 1e-12)
        return sh(e)[:, :len(qm)] @ qm


def object_scalars(pose, q, con, obj):
    """The deepest dent (the engine's contact depth, already after the modes) and, with modes, the ball's outward
    displacement at the poles and on the equator of the geom's frame, the roll's ring amplitudes and its widening
    across the squeeze (2 sqrt(q_c^2 + q_s^2): as much narrower along it), mm."""
    on = (con.geoms == obj).any(1)
    out = dict(dent_mm=0.0)
    if on.any():
        out["dent_mm"] = float(1e3 * max(0.0, np.max(-con.dist[on])))
    _, _, qm = pose(q)
    if len(qm) and pose.tube:
        out.update({"modes.cos2_mm": float(1e3 * qm[0]), "modes.sin2_mm": float(1e3 * qm[1]),
                    "modes.widen_mm": float(2e3 * np.hypot(qm[0], qm[1]))})
    elif len(qm):
        Y = sh(np.array([[0, 0, 1.0], [1.0, 0, 0], [0, 1.0, 0]]))[:, :len(qm)] @ qm
        out.update({"modes.pole_mm": float(1e3 * Y[0]), "modes.equator_x_mm": float(1e3 * Y[1]),
                    "modes.equator_y_mm": float(1e3 * Y[2])})
    return out


def table_contacts(con, k, pair_geoms):
    """Contacts (physical_analysis) of row k of an engine contact table (numpy dict of (rows, maxcon[, 3]))."""
    from physical_analysis.episode import Contacts
    ok = con["pair"][k] >= 0
    pg = np.asarray(pair_geoms, np.int64)
    pr = con["pair"][k][ok].astype(np.int64)
    f = con["force"][k][ok] if "force" in con else con["force_normal"][k][ok][:, None] * con["normal"][k][ok]
    return Contacts(con["pos"][k][ok], con["normal"][k][ok], pg[pr], con["dist"][k][ok], f)


def rig(a):
    import os
    import jax
    import mujoco
    import physical_analysis as pa
    from handplay import scene, soft_objects
    if os.environ.get("DK_FP64") == "1":
        jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from nablaengine import engines, jax_ffi
    from nablaengine.envs import convert
    from nablaengine.forest_engine import dent
    from nablaengine.forest_engine.step import pair_order
    kind = a.kind
    p = soft_objects.params(kind, a.params)
    ref = json.loads((Path(__file__).resolve().parent.parent / "bench/reference.json").read_text())["objects"][REF_KIND[kind]]
    gate = 15.0 if kind == "smoothball" else 1e9      # the ball's force gate (bench/reference.json squeeze gate_mm)
    runs = [(float(t["speed_mm_s"]), float(min(max(x for x, _ in t["down"]), gate))) for t in ref["squeeze"]]
    body, tendons = soft_objects.body_xml(kind, p, scene.obj_contact(f"{SOLIMP};{SOLREF}"))
    if kind == "smoothroll":                          # on its side, axis along y (squeezed across, as a hand does)
        body = re.sub(r'<body name="obj" pos="[^"]*"', f'<body name="obj" pos="0 0 {p["r_out"]}" quat="0.70710678 0.70710678 0 0"',
                      body, 1)
        top, plate = 2 * p["r_out"], (0.035, 0.062)
    else:
        top, plate = 2 * p["radius"], (0.03, 0.03)
    hz, gap = 0.004, 0.003
    zp0 = top + gap + hz
    xml = f"""<mujoco><compiler angle="radian"/>{soft_objects.SIZE_USER if soft_objects.needs_user(p) else ""}
<option timestep="{H}" integrator="implicitfast" cone="pyramidal"/><custom>{soft_objects.custom_xml(kind, p)}</custom>
<worldbody><geom name="table" type="box" size="0.15 0.15 0.02" pos="0 0 -0.02" friction="0.5 0.005 0.0001" contype="0"
 conaffinity="2" rgba="0.86 0.86 0.83 1"/>
{body}
<body name="plate" pos="0 0 {zp0}" gravcomp="1"><joint name="plate" type="slide" axis="0 0 1"/>
<geom name="plate" type="box" size="{plate[0]} {plate[1]} {hz}" mass="50" contype="1" conaffinity="2"
 friction="0.5 0.005 0.0001" rgba="0.52 0.58 0.68 0.9"/></body></worldbody>
{f"<tendon>{tendons}</tendon>" if tendons else ""}</mujoco>"""
    mc = mujoco.MjModel.from_xml_string(xml)
    m = convert.to_engine(xml, {}).model
    dent.prepare(m)
    engines.prefer_forest(m)
    jax_ffi.init(model=m, foot_pairs=[], contact_forces=True)
    RD = jax_ffi.real_dtype()
    assert (m.nq, m.nv) == (mc.nq, mc.nv)
    pair_geoms = [[mc.geom(m.geom(g).name).id for g in pair_order(m, int(m.pair_geom1[k]), int(m.pair_geom2[k]))]
                  for k in range(m.npair)]
    pg_plate, obj = mc.geom("plate").id, mc.geom("obj").id
    iq, iv = int(mc.jnt_qposadr[mc.joint("plate").id]), int(mc.jnt_dofadr[mc.joint("plate").id])
    # the plate's slide per step: settle 0.5 s, down 3 mm + depth at the speed, hold 1 s, up, rest 0.5 s
    paths, n_of = [], []
    for v, depth in runs:
        v, d = v / 1e3, depth / 1e3
        n1, n2, n3 = int(0.5 / H), int(round((gap + d) / v / H)), int(1.0 / H)
        z = np.concatenate([np.zeros(n1), -np.arange(1, n2 + 1) * v * H, np.full(n3, -n2 * v * H),
                            -n2 * v * H + np.arange(1, n2 + 1) * v * H, np.zeros(int(0.5 / H))])
        paths.append(z)
        n_of.append(len(z))
    N, B = max(n_of), len(runs)
    Z = np.stack([np.pad(z, (0, N - len(z)), constant_values=0.0) for z in paths], 1)   # (N, B)
    Vz = np.vstack([np.diff(Z, axis=0) / H, np.zeros((1, B))])
    q = np.tile(m.qpos0, (B, 1))
    v = np.zeros((B, m.nv))
    w = jnp.zeros((B, jax_ffi.warm_words()), RD)
    fr = jnp.ones((B,), RD)
    com = jnp.zeros((B, jax_ffi._com_words()), RD)
    ctrl = jnp.zeros((B, max(m.nu, 0)), RD)
    step = jax.jit(lambda q, v, w: jax_ffi.step(q, v, w, ctrl, fr, com, iterations=ITERS, substeps=1, contacts=True))
    idx = pa.Index(a.out)
    b, ex, info = dent_scene(mc, mc, keep=lambda k: True)
    rid = f"rig_{kind}"
    rec = idx.recording(rid, f"{LABEL[kind]}, squeeze rig", scene=idx.add_scene(b.glb(ex)), group="Squeeze rig",
                        desc="A plate presses the object at the bench's speed to the bench depth, holds 1 s and lifts; "
                             "NablaEngine at P2P's 6.67 ms step.")
    kin = ex["kinematics"]
    pose = Pose(mc)
    stride = 3                                        # 50 Hz
    W = [rec.writer(f"{kind}_{vv:g}", dt=H * stride, ok=True, tag=f"{vv:g} mm/s",
                    label=f"{LABEL[kind]}, {vv:g} mm/s to {dd:g} mm",
                    meta=dict(object=LABEL[kind], setting="squeeze rig", speed_mm_s=vv, depth_mm=dd),
                    kinematics=kin, contact_source="nablaengine") for vv, dd in runs]
    z_on, peak = [None] * B, [0.0] * B
    for t in range(N):
        q[:, iq], v[:, iv] = Z[t], Vz[t]
        qd, vd, w, ctab = step(jnp.asarray(q, RD), jnp.asarray(v, RD), w)
        con = {k: np.asarray(x) for k, x in jax_ffi.contact_table(ctab).items()}
        q, v = np.asarray(qd, np.float64), np.asarray(vd, np.float64)
        for i in range(B):
            if t >= n_of[i]:
                continue
            c = table_contacts(con, i, pair_geoms)
            fp = float(np.abs(np.sum((c.force * c.normal)[(c.geoms == pg_plate).any(1)]))) if len(c.dist) else 0.0
            peak[i] = max(peak[i], fp)
            if z_on[i] is None and fp > 0.02:
                z_on[i] = Z[t, i]
            if t % stride == 0:
                sc = dict(plate_force_N=fp, plate_mm=-1e3 * Z[t, i],
                          deflection_mm=1e3 * (z_on[i] - Z[t, i]) if z_on[i] is not None else 0.0)
                sc.update(object_scalars(pose, q[i], c, obj))
                W[i].frame(qpos=q[i].copy(), contacts=c, scalars=sc)
    for i, x in enumerate(W):
        x.close()
        print("RIG", kind, runs[i], "peak N", round(peak[i], 3), flush=True)
    idx.write()
    write_dent(a.out, {rid: info})


def settle(a):
    """The object alone on the table (box or plane) for a.seconds from its rest pose: height, the table contacts' depth
    and force every 0.1 s (a check that it comes to rest)."""
    import os
    import jax
    import mujoco
    from handplay import scene, soft_objects
    if os.environ.get("DK_FP64") == "1":
        jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from nablaengine import engines, jax_ffi
    from nablaengine.envs import convert
    from nablaengine.forest_engine import dent
    kind = a.kind
    p = soft_objects.params(kind, a.params)
    body, tendons = soft_objects.body_xml(kind, p, scene.obj_contact(f"{a.solimp};{a.solref}"))
    tab = ('<geom name="table" type="box" size="0.15 0.15 0.02" pos="0 0 -0.02"' if a.table == "box" else
           '<geom name="table" type="plane" size="1 1 0.05"')
    xml = f"""<mujoco><compiler angle="radian"/>{soft_objects.SIZE_USER if soft_objects.needs_user(p) else ""}
<option timestep="{a.h}" integrator="implicitfast" cone="pyramidal"/><custom>{soft_objects.custom_xml(kind, p)}</custom>
<worldbody>{tab} friction="0.5 0.005 0.0001" contype="0" conaffinity="2"/>{body}</worldbody>
{f"<tendon>{tendons}</tendon>" if tendons else ""}</mujoco>"""
    m = convert.to_engine(xml, {}).model
    dent.prepare(m)
    engines.prefer_forest(m)
    jax_ffi.init(model=m, foot_pairs=[], contact_forces=True)
    RD = jax_ffi.real_dtype()
    q, v = jnp.asarray(m.qpos0[None], RD), jnp.zeros((1, m.nv), RD)
    w = jnp.zeros((1, jax_ffi.warm_words()), RD)
    fr, com = jnp.ones((1,), RD), jnp.zeros((1, jax_ffi._com_words()), RD)
    ctrl = jnp.zeros((1, max(m.nu, 0)), RD)
    step = jax.jit(lambda q, v, w: jax_ffi.step(q, v, w, ctrl, fr, com, iterations=ITERS, substeps=1, contacts=True))
    n, every, zs = int(a.seconds / a.h), max(1, int(round(0.1 / a.h))), []
    for t in range(n):
        q, v, w, ctab = step(q, v, w)
        zs.append(float(q[0, 2]))
        if t % every == 0 or t < 6:
            c = {k: np.asarray(x)[0] for k, x in jax_ffi.contact_table(ctab).items()}
            ok = c["pair"] >= 0
            print(f"t {(t + 1) * a.h:.3f} z mm {1e3 * float(q[0, 2]):.3f} vz {float(v[0, 2]):+.4f} con "
                  f"{[(round(1e3 * float(d), 3), round(float(f), 3)) for d, f in zip(c['dist'][ok], c['force_normal'][ok])]}",
                  flush=True)
    z = np.asarray(zs[len(zs) // 2:])
    print("SETTLE", kind, a.params or "-", a.table, "last half z mm min %.3f max %.3f" % (1e3 * z.min(), 1e3 * z.max()), flush=True)


def write_dent(out, d):
    p = Path(out) / "dent.json"
    cur = json.loads(p.read_text()) if p.exists() else {}
    cur.update(d)
    p.write_text(json.dumps(cur))


def p2p(a):
    import mujoco
    import physical_analysis as pa
    rec_dir = Path(a.rec)
    z = dict(np.load(rec_dir / "record.npz"))
    meta = json.loads((rec_dir / "record.json").read_text())
    m0 = mujoco.MjModel.from_binary_path(str(rec_dir / "model.mjb"))
    mv = mujoco.MjModel.from_binary_path(str(rec_dir / "model_vis.mjb"))
    idx = pa.Index(a.out)
    b, ex, info = dent_scene(mv, m0)
    rec = idx.recording(a.id, a.label, scene=idx.add_scene(b.glb(ex)), group="P2P",
                        desc=f"Policy rollouts on P2P's scene (Sharpa on the arm), {a.label.lower()}; the actor after "
                             f"a {a.trained}, deterministic; NablaEngine's own contacts.")
    pair_geoms = [[m0.geom(n).id if n else i for n, i in zip(nn, ii)]
                  for nn, ii in zip(meta["engine_pairs"], meta["engine_pair_ids"])]
    con = {k[4:]: z[k] for k in z if k.startswith("con_")}
    starts = con.pop("start")
    obj, pose = m0.geom("obj").id, Pose(m0)
    E, T1 = z["qpos"].shape[1], z["qpos"].shape[0]
    names, dt = meta["term_names"], meta["dt"]
    n0 = min(T1, int(round(a.seconds / dt)))
    for e in range(E):
        ep = meta["episodes"][e]
        w = rec.writer(f"ep{e}", dt=dt, ok=bool(ep["success"]), tag=f"world {ep['env']}",
                       label=f"{a.label}, world {ep['env']}, first {n0 * dt:.0f} s",
                       meta=dict(object=a.label, setting="P2P", world=int(ep["env"]), success=bool(ep["success"]),
                                 goals=int(ep["goals"])),
                       kinematics=ex["kinematics"], contact_source="nablaengine")
        for t in range(n0):
            r = t * E + e
            if t < T1 - 1:
                sl = slice(starts[r], starts[r + 1])
                c = table_contacts({k: v[sl][None] for k, v in con.items()}, 0, pair_geoms)
            else:
                from physical_analysis.episode import Contacts
                c = Contacts(np.zeros((0, 3)), np.zeros((0, 3)), np.zeros((0, 2), int), np.zeros(0), np.zeros((0, 3)))
            q = z["qpos"][t, e].astype(np.float64)
            sc = dict(kp_cm=100 * float(z["kp"][t, e]), pos_cm=100 * float(z["pos"][t, e]), succ=float(z["succ"][t, e]),
                      goals=float(z["goals"][t, e]))
            if t < z["rew"].shape[0]:
                sc["reward"] = float(z["rew"][t, e])
                sc.update({f"terms.{n}": float(z["terms"][t, e, i]) for i, n in enumerate(names)})
            sc.update(object_scalars(pose, q, c, obj))
            w.frame(qpos=q, contacts=c, scalars=sc)
        w.close()
        print("P2P", a.id, e, ep["success"], ep["goals"], flush=True)
    idx.write()
    write_dent(a.out, {a.id: info})


def merge(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    recs, dents = [], {}
    for src in map(Path, a.inputs):
        doc = json.loads((src / "index.json").read_text())
        for r in doc["recordings"]:
            recs.append(r)
        for sub in src.iterdir():
            if sub.is_dir():
                shutil.copytree(sub, out / sub.name, dirs_exist_ok=True)
        if (src / "dent.json").exists():
            dents.update(json.loads((src / "dent.json").read_text()))
        fmt = doc["format"]
    (out / "index.json").write_text(json.dumps(dict(format=fmt, version=1, recordings=recs), indent=1))
    (out / "dent.json").write_text(json.dumps(dents))
    print("merged", len(recs), "recordings", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("rig")
    r.add_argument("kind", choices=sorted(REF_KIND))
    r.add_argument("out")
    r.add_argument("--params", default="", help="task.soft_params style overrides")
    q = sp.add_parser("p2p")
    q.add_argument("rec")
    q.add_argument("out")
    q.add_argument("--id", required=True)
    q.add_argument("--label", required=True)
    q.add_argument("--trained", default="2.4-minute training smoke")
    q.add_argument("--seconds", type=float, default=20.0, help="length of each episode's clip")
    t = sp.add_parser("settle")
    t.add_argument("kind", choices=sorted(REF_KIND))
    t.add_argument("--params", default="")
    t.add_argument("--table", default="box", choices=("box", "plane"))
    t.add_argument("--h", type=float, default=H)
    t.add_argument("--seconds", type=float, default=2.0)
    t.add_argument("--solimp", default=SOLIMP)
    t.add_argument("--solref", default=SOLREF)
    g = sp.add_parser("merge")
    g.add_argument("out")
    g.add_argument("inputs", nargs="+")
    a = ap.parse_args()
    {"rig": rig, "p2p": p2p, "merge": merge, "settle": settle}[a.cmd](a)


if __name__ == "__main__":
    main()
