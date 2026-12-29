"""Shared geometry, MuJoCo model inspection, XML patching, and SO(3) utilities for handplay and its tools.

Consolidates helpers that were previously duplicated across env.py, g1_play.py, scene.py, task.py, g1_goals.py, and
tools/. Uses scipy.spatial.transform.Rotation and xml.etree.ElementTree in place of handrolled NumPy quaternion
formulas and regex XML edits.
"""
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation


# ------------------------------------------------------------------ SO(3) / quaternion helpers (w, x, y, z convention)

def mat_to_quat(R):
    """Rotation matrix (..., 3, 3) -> unit quaternion (..., 4) in MuJoCo (w, x, y, z) order, w >= 0."""
    R = np.asarray(R, dtype=np.float64)
    lead = R.shape[:-2]
    q_xyzw = Rotation.from_matrix(R.reshape(-1, 3, 3)).as_quat().reshape(lead + (4,))
    q = np.concatenate([q_xyzw[..., 3:4], q_xyzw[..., :3]], axis=-1)
    return q * np.where(q[..., :1] < 0, -1.0, 1.0)


def quat_to_mat(q):
    """Quaternion (..., 4) in MuJoCo (w, x, y, z) order -> rotation matrix (..., 3, 3)."""
    q = np.asarray(q, dtype=np.float64)
    lead = q.shape[:-1]
    q_xyzw = np.concatenate([q[..., 1:4], q[..., :1]], axis=-1).reshape(-1, 4)
    return Rotation.from_quat(q_xyzw).as_matrix().reshape(lead + (3, 3))


def quat_mul(a, b):
    """Hamilton product of quaternions (..., 4) in (w, x, y, z) order."""
    a, b = np.broadcast_arrays(np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64))
    lead = a.shape[:-1]
    ra = Rotation.from_quat(np.concatenate([a[..., 1:4], a[..., :1]], axis=-1).reshape(-1, 4))
    rb = Rotation.from_quat(np.concatenate([b[..., 1:4], b[..., :1]], axis=-1).reshape(-1, 4))
    q_xyzw = (ra * rb).as_quat().reshape(lead + (4,))
    return np.concatenate([q_xyzw[..., 3:4], q_xyzw[..., :3]], axis=-1)


def rot_angle(R1, R2=None):
    """Geodesic rotation angle (rad) of R1 (or between R1 and R2), shape (...,)."""
    R1 = np.asarray(R1, dtype=np.float64)
    if R2 is not None:
        R2 = np.asarray(R2, dtype=np.float64)
        R1 = np.swapaxes(R1, -1, -2) @ R2
    lead = R1.shape[:-2]
    mag = Rotation.from_matrix(R1.reshape(-1, 3, 3)).magnitude()
    return float(mag[0]) if not lead else mag.reshape(lead)


def quat_angle(qa, qb):
    """Geodesic angle (rad) between unit quaternions qa, qb (..., 4) in any consistent component order."""
    qa, qb = np.asarray(qa, dtype=np.float64), np.asarray(qb, dtype=np.float64)
    na = np.linalg.norm(qa, axis=-1)
    nb = np.linalg.norm(qb, axis=-1)
    dot = np.abs(np.sum(qa * qb, axis=-1)) / np.maximum(na * nb, 1e-12)
    return 2.0 * np.arccos(np.clip(dot, -1.0, 1.0))


def rodrigues(axis, angle):
    """Rotation matrix (..., 3, 3) of angle (...,) rad about axis (..., 3)."""
    axis = np.asarray(axis, dtype=np.float64)
    angle = np.asarray(angle, dtype=np.float64)
    n = np.linalg.norm(axis, axis=-1, keepdims=True)
    unit = np.divide(axis, n, out=np.zeros_like(axis), where=n > 1e-12)
    rv = unit * angle[..., None]
    lead = rv.shape[:-1]
    return Rotation.from_rotvec(rv.reshape(-1, 3)).as_matrix().reshape(lead + (3, 3))


def rotvec(R):
    """SO(3) rotation vector (..., 3) of rotation matrix R (..., 3, 3), exact up to pi."""
    R = np.asarray(R, dtype=np.float64)
    lead = R.shape[:-2]
    return Rotation.from_matrix(R.reshape(-1, 3, 3)).as_rotvec().reshape(lead + (3,))


def axis_angle_deg(R):
    """(unit_axis (..., 3), angle_deg (...,)) of rotation matrix R (..., 3, 3), exact up to 180 deg."""
    rv = rotvec(R)
    ang = np.linalg.norm(rv, axis=-1)
    ax = np.divide(rv, ang[..., None], out=np.zeros_like(rv), where=ang[..., None] > 1e-12)
    return ax, np.degrees(ang)


def rotz(angle):
    """3x3 rotation matrix about the z axis by angle (rad)."""
    return Rotation.from_euler("z", float(angle)).as_matrix()


def rotx(angle):
    """3x3 rotation matrix about the x axis by angle (rad)."""
    return Rotation.from_euler("x", float(angle)).as_matrix()


# ------------------------------------------------------------------ Object geometry (numpy or jax.numpy)

def obj_drop(P, oid, up, capsule=True, xp=np):
    """How far below its centre each pool object reaches when world vertical in body axes is `up` (..., 3).

    Supports both numpy (xp=np) and jax.numpy (xp=jnp), and arbitrary leading batch dims matching `oid` or broadcast
    against `oid` (e.g. (K, B, 3) with oid (B,)).
    """
    f32 = xp.float32
    idx = oid.astype(xp.int32)
    if "hull" in P:      # scanned tools (real_tools.pool): the lowest point of the convex hull
        return xp.max(-xp.einsum("...j,...kj->...k", up, xp.asarray(np.asarray(P["hull"], np.float32), f32)[idx]), -1)
    get = lambda k: xp.asarray(np.asarray(P[k], np.float32), f32)[idx]
    cs = get("cyl_size")
    r, hl = cs[..., 0], cs[..., 1]
    along = xp.abs(up[..., 0])
    eps = 1e-12 if xp is not np else 0.0
    side = r if capsule else r * xp.sqrt(xp.maximum(1.0 - along ** 2, eps))
    cyl = along * hl + side
    box = xp.sum(xp.abs(up) * get("box"), -1)
    hand = xp.where(get("cyl") > 0.5, cyl, box)
    head = xp.sum(xp.abs(up) * get("head"), -1) - up[..., 0] * get("head_x")
    return xp.maximum(hand, xp.where(get("head_on") > 0.5, head, -1e6))


def count_handovers(start_zone, zone):
    """Exclusive-side handover indicator (..., G) bool: switches 1 -> 2 or 2 -> 1 across any zone-3 midpoints."""
    zc = np.asarray(zone, dtype=int)
    hand = np.zeros_like(zc, dtype=bool)
    last_ex = np.asarray(start_zone, dtype=int).copy()
    for gi in range(zc.shape[-1]):
        z = zc[..., gi]
        hand[..., gi] = ((last_ex == 1) & (z == 2)) | ((last_ex == 2) & (z == 1))
        ex = (z == 1) | (z == 2)
        last_ex = np.where(ex, z, last_ex)
    return hand


# ------------------------------------------------------------------ MuJoCo model / XML helpers

def patch_option(xml, ccd_tol=0.0, ccd_iters=0, impratio=0.0):
    """Set ccd_tolerance, ccd_iterations, and/or impratio on the MJCF <option> element via ElementTree."""
    if not (ccd_tol > 0 or ccd_iters > 0 or impratio > 0):
        return xml
    root = ET.fromstring(xml)
    opt = root.find("option")
    assert opt is not None, "no <option> element in the scene"
    if ccd_tol > 0:
        opt.set("ccd_tolerance", f"{ccd_tol:g}")
    if ccd_iters > 0:
        opt.set("ccd_iterations", str(int(ccd_iters)))
    if impratio > 0:
        opt.set("impratio", f"{impratio:g}")
    return ET.tostring(root, encoding="unicode")


def act_read_matrix(m):
    """(nu, nq) float32 matrix mapping qpos -> ctrl that holds the pose (supports joint and fixed-tendon actuators)."""
    import mujoco
    read = np.zeros((m.nu, m.nq), np.float32)
    for i in range(m.nu):
        if int(m.actuator_trntype[i]) == int(mujoco.mjtTrn.mjTRN_TENDON):
            t = int(m.actuator_trnid[i, 0])
            for w in range(m.tendon_adr[t], m.tendon_adr[t] + m.tendon_num[t]):
                read[i, m.jnt_qposadr[m.wrap_objid[w]]] = m.wrap_prm[w]
        else:
            read[i, m.jnt_qposadr[m.actuator_trnid[i, 0]]] = 1.0
    return read


def act_vel_read_matrix(m):
    """(nu, nv) float32 matrix mapping qvel -> actuator velocity (supports joint and fixed-tendon actuators)."""
    import mujoco
    vread = np.zeros((m.nu, m.nv), np.float32)
    for i in range(m.nu):
        if int(m.actuator_trntype[i]) == int(mujoco.mjtTrn.mjTRN_TENDON):
            t = int(m.actuator_trnid[i, 0])
            for w in range(m.tendon_adr[t], m.tendon_adr[t] + m.tendon_num[t]):
                vread[i, m.jnt_dofadr[m.wrap_objid[w]]] = m.wrap_prm[w]
        else:
            vread[i, m.jnt_dofadr[m.actuator_trnid[i, 0]]] = 1.0
    return vread


def finger_pose0(m, joint_names, hand="sharpa"):
    """Start qpos before noise: qpos0 with the four fingers slightly bent and the thumb(s) opposed."""
    q = np.array(m.qpos0, np.float32)
    if hand not in ("shadow", "sharpa"):
        from .sharpa import hand_meta
        p0 = hand_meta(hand).get("pose0", {})
        for j in range(m.njnt):
            a, name = int(m.jnt_qposadr[j]), joint_names[j]
            if name in p0:
                q[a] = p0[name]
            elif name.startswith("right_") and ("left_" + name[6:]) in p0:
                q[a] = p0["left_" + name[6:]]
        return q
    for j in range(m.njnt):
        a, name = int(m.jnt_qposadr[j]), joint_names[j]
        if hand == "shadow":
            if name.endswith("J3") and name[3:5] in ("FF", "MF", "RF", "LF"):
                q[a] = 0.3
            if name == "rh_THJ4":
                q[a] = 1.0
        else:
            if name.endswith("_MCP_FE") and "thumb" not in name:
                q[a] = 0.3
            if name.endswith("_thumb_CMC_FE"):
                q[a] = 0.6
    return q


def body_subtree(m, root_names):
    """Set of body IDs for every body in `root_names` and all their descendants (None if any root is missing)."""
    names = [m.body(i).name for i in range(m.nbody)]
    if any(r not in names for r in root_names):
        return None
    sub = {names.index(r) for r in root_names}
    for b in range(m.nbody):                           # MuJoCo orders children after their parents
        if int(m.body_parentid[b]) in sub:
            sub.add(b)
    return sub


def hand_obj_pairs(tk, roots=None):
    """(npair + 1,) float32 mask: 1 for contact pairs between the object and any body in the hand subtree(s),
    0 for the rest and the trailing empty slot; None when any root body is absent from the model."""
    from nablaengine.envs.dmc import _pair_bodies
    roots = tk.spec.hand_roots() if roots is None else roots
    hand = body_subtree(tk.original, roots)
    if hand is None:
        return None
    ob = tk.spec.consts(tk)["L"]["obj_body"]
    b1, b2 = (np.asarray(x) for x in _pair_bodies(tk))
    hp = np.zeros(len(b1) + 1, np.float32)
    hp[:len(b1)] = [((x in hand) and y == ob) or ((y in hand) and x == ob) for x, y in zip(b1, b2)]
    return hp
