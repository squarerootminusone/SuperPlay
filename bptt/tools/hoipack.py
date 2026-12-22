"""Pack Play2Perfect scenes for NablaEngine's validation harness (supermimic nabla/hoi, steps 47 and 48): a run's
training scene (its config.resolved.toml) with one episode's pool tool baked into the MJCF, and windows of that
episode from a tools/record.py recording: start state and the recorded servo targets of every control step.

One arm (step 47): the scene as trained, the tool's geoms at their own sizes (geoms the tool lacks removed), its mass,
moments and centre of mass. Checked against scene.p2p_model, the per-world model MuJoCo C stepped for that world.

Twin arms (--twin, step 48): episode A's scene moved by +gap along y, and episode B's robot and tool mirrored through
the plane y = 0 (prefix h2_): a right arm with a right Sharpa hand. Mirroring through y = 0 maps positions and polar
vectors (slide axes, linear velocity) by S = diag(1, -1, 1), rotations R -> S R S (quaternion (w, -x, y, -z)) and axial
vectors (hinge axes, angular velocity) by -S, so hinge angles keep their values: B's recorded joint angles and servo
targets replay unchanged and give the mirror image of its episode. The two robots and tools also touch each other
(contype bits 16 / 32: robot A against robot B, not against itself; tools against tools); the table is widened along
y. Checked: every h2_ geom at the mirror image of its twin, and mirror-symmetric states stay mirror-symmetric under
MuJoCo C steps. Only one inert pad joint (scene.py: the engine's tendon-actuator table) is kept.

Runs on a login node (MuJoCo C only), with the run's own code on PYTHONPATH (handplay, nablapo):
  python tools/hoipack.py --run RUN --rec REC --out DIR --episodes 3 17 [--windows 16 --seconds 3]
  python tools/hoipack.py --run RUN --rec REC --out DIR --twin 3:17 5:40
"""
import argparse
import copy
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

S = np.array([1.0, -1.0, 1.0])
CONTROL_DT = 0.02


def qref(q):
    """Quaternion (w, x, y, z) of S R S for the rotation q."""
    q = np.asarray(q, np.float64)
    return np.array([q[0], -q[1], q[2], -q[3]])


def fmt(v):
    return " ".join(f"{float(x):.17g}" for x in v)


def tool_xml(xml, P, k):
    """The scene's MJCF with pool tool k in place of the build's bounding tool (scene.p2p_body): handle box or capsule
    and head at their own sizes, the geoms the tool lacks removed, its inertial (mass, principal moments in the body
    axes, centre of mass at (com_x, 0, 0))."""
    root = ET.fromstring(xml)
    obj = next(b for b in root.iter("body") if b.get("name") == "obj")
    geoms = {g.get("name"): g for g in obj.findall("geom")}
    keep = []
    if P["cyl"][k]:
        r, hl = P["cyl_size"][k]
        geoms["obj_hcyl"].set("size", fmt([r, hl]))
        keep.append("obj_hcyl")
    else:
        geoms["obj_handle"].set("size", fmt(P["box"][k]))
        keep.append("obj_handle")
    if P["head_on"][k]:
        geoms["obj_head"].set("size", fmt(P["head"][k]))
        geoms["obj_head"].set("pos", fmt([P["head_x"][k], 0, 0]))
        keep.append("obj_head")
    for n, g in geoms.items():
        if n not in keep:
            obj.remove(g)
    inert = obj.find("inertial")
    inert.set("pos", fmt([P["com_x"][k], 0, 0]))
    inert.set("mass", f"{float(P['mass'][k]):.17g}")
    inert.set("diaginertia", fmt(P["inertia"][k]))
    return ET.tostring(root, encoding="unicode"), keep


def check_tool(xml_k, keep, m_build, P, k, rec=None, env_k=None):
    """Largest differences between the baked tool's model and scene.p2p_model's (and the recording's model_e<k>.mjb):
    object mass, moments, centre of mass, and the size and centre of each geom the tool has."""
    from handplay import scene
    m1 = mujoco.MjModel.from_xml_string(xml_k)
    refs = [("p2p_model", scene.p2p_model(m_build, P, k))]
    if rec is not None and env_k is not None and (rec / f"model_e{env_k}.mjb").exists():
        refs.append(("model_e", mujoco.MjModel.from_binary_path(str(rec / f"model_e{env_k}.mjb"))))
    out = {}
    b1 = mujoco.mj_name2id(m1, mujoco.mjtObj.mjOBJ_BODY, "obj")
    for name, m0 in refs:
        b0 = mujoco.mj_name2id(m0, mujoco.mjtObj.mjOBJ_BODY, "obj")
        d = [abs(m1.body_mass[b1] - m0.body_mass[b0]), np.abs(m1.body_inertia[b1] - m0.body_inertia[b0]).max(),
             np.abs(m1.body_ipos[b1] - m0.body_ipos[b0]).max()]
        for g in keep:
            g1 = mujoco.mj_name2id(m1, mujoco.mjtObj.mjOBJ_GEOM, g)
            g0 = mujoco.mj_name2id(m0, mujoco.mjtObj.mjOBJ_GEOM, g)
            n = 2 if m1.geom_type[g1] == mujoco.mjtGeom.mjGEOM_CAPSULE else 3
            d += [np.abs(m1.geom_size[g1, :n] - m0.geom_size[g0, :n]).max(), np.abs(m1.geom_pos[g1] - m0.geom_pos[g0]).max()]
            assert m0.geom_contype[g0] or m0.geom_conaffinity[g0], (name, g, "switched off in the reference")
        for g in set(("obj_handle", "obj_hcyl", "obj_head")) - set(keep):
            g0 = mujoco.mj_name2id(m0, mujoco.mjtObj.mjOBJ_GEOM, g)
            assert g0 < 0 or not (m0.geom_contype[g0] or m0.geom_conaffinity[g0]), (name, g, "on in the reference")
        assert m1.nq == m0.nq and m1.nv == m0.nv and m1.nu == m0.nu, (name, m1.nq, m0.nq, m1.nu, m0.nu)
        out[name] = float(max(d))
    return out


def windows(qpos, qvel, ctrl, e, W, T, zmin=-0.03, obj_q=None):
    """Start steps of up to W windows of T control steps in episode e, spread over the recording, whose tool stays above
    zmin (m, its centre against the table top) at the start and end of the window."""
    n = ctrl.shape[0]
    starts = np.linspace(0, n - T, 4 * W).round().astype(int)
    ok = [s for s in starts if qpos[s, e, obj_q + 2] > zmin and qpos[s + T, e, obj_q + 2] > zmin]
    pick = np.asarray(ok)[np.linspace(0, len(ok) - 1, min(W, len(ok))).round().astype(int)] if ok else np.zeros(0, int)
    return np.unique(pick)


def mirror_spec(xml, gap, prefix="h2_", tool=True):
    """Robot and tool of a one-arm scene, moved by +gap along y and mirrored through y = 0, as an MjSpec whose world
    holds them (table, lights, pad bodies, tendons and the pad's servo removed), for attaching with the prefix."""
    sp = mujoco.MjSpec.from_string(xml)
    for g in list(sp.worldbody.geoms):
        sp.delete(g)
    for li in list(sp.worldbody.lights):
        sp.delete(li)
    for b in list(sp.worldbody.bodies):
        if b.name.startswith("pad") or (b.name == "obj" and not tool):
            sp.delete(b)
    for a in list(sp.actuators):
        if a.name == "pad_ta":
            sp.delete(a)
    for t in list(sp.tendons):
        sp.delete(t)
    for b in sp.worldbody.bodies:                       # the arm's base and the tool: moved, then mirrored
        b.pos = np.asarray(b.pos) + np.array([0.0, gap, 0.0])
    for b in sp.bodies:
        if b.name == "world":
            continue
        assert b.alt.type == mujoco.mjtOrientation.mjORIENTATION_QUAT, b.name
        b.pos = S * np.asarray(b.pos)
        b.quat = qref(b.quat)
        b.ipos = S * np.asarray(b.ipos)
        b.iquat = qref(b.iquat)
        fi = np.asarray(b.fullinertia, np.float64)
        if np.isfinite(fi).all() and np.abs(fi).sum() > 0:
            b.fullinertia = fi * np.array([1, 1, 1, -1, 1, -1])   # ixx iyy izz ixy ixz iyz under S I S
        for j in b.joints:
            j.pos = S * np.asarray(j.pos)
            if j.type == mujoco.mjtJoint.mjJNT_HINGE:
                j.axis = -S * np.asarray(j.axis)
            elif j.type == mujoco.mjtJoint.mjJNT_SLIDE:
                j.axis = S * np.asarray(j.axis)
            else:
                assert j.type == mujoco.mjtJoint.mjJNT_FREE, (b.name, j.type)
        for g in b.geoms:
            assert g.alt.type == mujoco.mjtOrientation.mjORIENTATION_QUAT, g.name
            ft = np.asarray(g.fromto, np.float64)
            if np.isfinite(ft).all():
                g.fromto = np.concatenate([S * ft[:3], S * ft[3:]])
            g.pos = S * np.asarray(g.pos)
            g.quat = qref(g.quat)
            assert g.type != mujoco.mjtGeom.mjGEOM_MESH, f"{g.name}: a mesh would need its own mirrored copy"
        for s in b.sites:
            assert s.alt.type == mujoco.mjtOrientation.mjORIENTATION_QUAT, s.name
            s.pos = S * np.asarray(s.pos)
            s.quat = qref(s.quat)
        assert not b.frames and not b.cameras, f"{b.name}: frames or cameras are not mirrored"
    return sp


def twin_xml(xml_a, xml_b, gap, tool_b=True):
    """One MJCF: scene A moved by +gap along y, scene B's robot and tool mirrored (prefix h2_), contacts between the two
    robots and between the tools, the table widened along y."""
    sa = mujoco.MjSpec.from_string(xml_a)
    for b in sa.worldbody.bodies:
        if not b.name.startswith("pad"):
            b.pos = np.asarray(b.pos) + np.array([0.0, gap, 0.0])
    sb = mirror_spec(xml_b, gap, tool=tool_b)
    for sp, side in ((sa, 16), (sb, 32)):
        for b in sp.bodies:
            for g in b.geoms:
                if b.name == "obj":
                    g.conaffinity = int(g.conaffinity) | 2      # tools against tools
                elif b.name != "world" and (g.contype or g.conaffinity):   # robot shapes: against the other robot's
                    g.contype = int(g.contype) | side
                    g.conaffinity = int(g.conaffinity) | (48 - side)
    table = next(g for g in sa.worldbody.geoms if g.name == "table")
    assert table.type == mujoco.mjtGeom.mjGEOM_BOX, "twin arms need the P2P table (task.table=p2p)"
    table.size = np.asarray(table.size) + np.array([0.0, gap, 0.0])
    sa.attach(sb, prefix="h2_", frame=sa.worldbody.add_frame())
    return sa.to_xml()


def mirror_state(m1, mt, q1, v1, prefix="h2_"):
    """qpos, qvel of the one-arm model m1 as the mirrored robot's coordinates in the twin model mt: (qpos index, value)
    pairs for every joint of m1 that has a h2_ twin (free joint: position S p, quaternion (w, -x, y, -z), linear
    velocity S v, angular velocity -S w)."""
    qi, qv, vi, vv = [], [], [], []
    for j in range(m1.njnt):
        jt = mujoco.mj_name2id(mt, mujoco.mjtObj.mjOBJ_JOINT, prefix + m1.joint(j).name)
        if jt < 0:
            continue
        a, b = m1.jnt_qposadr[j], mt.jnt_qposadr[jt]
        da, db = m1.jnt_dofadr[j], mt.jnt_dofadr[jt]
        if m1.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
            p = S * q1[a:a + 3]
            qi += list(range(b, b + 7))
            qv += list(p) + list(qref(q1[a + 3:a + 7]))
            vi += list(range(db, db + 6))
            vv += list(S * v1[da:da + 3]) + list(-S * v1[da + 3:da + 6])
        else:
            qi.append(b); qv.append(q1[a]); vi.append(db); vv.append(v1[da])
    return np.array(qi), np.array(qv), np.array(vi), np.array(vv)


def plain_state(m1, mt, q1, v1, shift=0.0):
    """(qpos index, value) pairs of m1's joints in mt under the same names; the free joint moved by shift along y."""
    qi, qv, vi, vv = [], [], [], []
    for j in range(m1.njnt):
        jt = mujoco.mj_name2id(mt, mujoco.mjtObj.mjOBJ_JOINT, m1.joint(j).name)
        a, b, da, db = m1.jnt_qposadr[j], mt.jnt_qposadr[jt], m1.jnt_dofadr[j], mt.jnt_dofadr[jt]
        nq, nv = {0: (7, 6), 1: (4, 3)}.get(int(m1.jnt_type[j]), (1, 1))
        x = np.array(q1[a:a + nq], np.float64)
        if m1.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
            x[1] += shift
        qi += list(range(b, b + nq)); qv += list(x)
        vi += list(range(db, db + nv)); vv += list(v1[da:da + nv])
    return np.array(qi), np.array(qv), np.array(vi), np.array(vv)


def ctrl_map(m1, mt, prefix=""):
    """For every actuator of mt with that prefix, its index in m1 (by name), -1 for none."""
    out = np.full(mt.nu, -1)
    for i in range(mt.nu):
        n = mt.actuator(i).name
        if n.startswith(prefix) and (prefix or not n.startswith("h2_")):
            out[i] = mujoco.mj_name2id(m1, mujoco.mjtObj.mjOBJ_ACTUATOR, n[len(prefix):])
    return out


def check_twin(m1, mt, q, v, ctrl_seq, steps=50):
    """The mirror check on the twin model: robot B in the mirror image of robot A's state (both from q, v of m1, A moved
    by the twin's gap): (largest distance of an h2_ geom from the mirror image of its twin at the start, and after
    `steps` control steps of the same targets for both, the largest qpos difference between B and the mirror of A)."""
    gap = float(mt.body("base").pos[1] - m1.body("base").pos[1])
    d = mujoco.MjData(mt)
    ia, xa, ja, wa = plain_state(m1, mt, q, v, shift=gap)
    d.qpos[ia], d.qvel[ja] = xa, wa
    qa = q.copy()                                      # A's state moved by gap, then mirrored for B
    oj = m1.jnt_qposadr[mujoco.mj_name2id(m1, mujoco.mjtObj.mjOBJ_JOINT, "obj")]
    qa[oj + 1] += gap
    ib, xb, jb, wb = mirror_state(m1, mt, qa, v)
    d.qpos[ib], d.qvel[jb] = xb, wb
    mujoco.mj_forward(mt, d)
    geo = 0.0
    for g in range(mt.ngeom):
        n = mt.geom(g).name
        if n.startswith("h2_"):
            t = mujoco.mj_name2id(mt, mujoco.mjtObj.mjOBJ_GEOM, n[3:])
            geo = max(geo, float(np.abs(d.geom_xpos[g] - S * d.geom_xpos[t]).max()))
    ca, cb = ctrl_map(m1, mt, ""), ctrl_map(m1, mt, "h2_")
    sub = int(round(CONTROL_DT / mt.opt.timestep))
    for t in range(steps):
        u = ctrl_seq[t]
        d.ctrl[:] = np.where(ca >= 0, u[np.maximum(ca, 0)], 0) + np.where(cb >= 0, u[np.maximum(cb, 0)], 0)
        for _ in range(sub):
            mujoco.mj_step(mt, d)
    qa_now = np.zeros(m1.nq)
    for j in range(m1.njnt):
        jt = mujoco.mj_name2id(mt, mujoco.mjtObj.mjOBJ_JOINT, m1.joint(j).name)
        nq = {0: 7, 1: 4}.get(int(m1.jnt_type[j]), 1)
        qa_now[m1.jnt_qposadr[j]:m1.jnt_qposadr[j] + nq] = d.qpos[mt.jnt_qposadr[jt]:mt.jnt_qposadr[jt] + nq]
    ib, xb, _, _ = mirror_state(m1, mt, qa_now, np.zeros(m1.nv))
    xb = np.array(xb)
    sym = float(np.abs(d.qpos[ib] - xb).max())
    return geo, sym


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--rec", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--episodes", type=int, nargs="*", default=[])
    ap.add_argument("--twin", nargs="*", default=[], help="A:B episode pairs")
    ap.add_argument("--gap", type=float, default=0.22, help="twin arms: each arm moved this far from y = 0 (m)")
    ap.add_argument("--windows", type=int, default=16)
    ap.add_argument("--seconds", type=float, default=3.0)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    from nablapo.config import resolve
    from handplay.env import HandPlay
    cfg = resolve(Path(a.run) / "config.resolved.toml").config.task
    hp = HandPlay(cfg)
    P, xml = hp.pool, hp.xml
    rec, out = Path(a.rec), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    z = np.load(rec / "record.npz")
    meta = json.loads((rec / "record.json").read_text())
    eps = meta["episodes"]
    qpos, qvel, ctrl = z["qpos"], z["qvel"], z["ctrl"]
    m_build = mujoco.MjModel.from_xml_string(xml)
    assert m_build.nq == qpos.shape[2] and m_build.nu == ctrl.shape[2], (m_build.nq, qpos.shape, m_build.nu, ctrl.shape)
    T = int(round(a.seconds / CONTROL_DT))
    obj_q = int(m_build.jnt_qposadr[mujoco.mj_name2id(m_build, mujoco.mjtObj.mjOBJ_JOINT, "obj")])
    kinds = P["type_names"] if "type_names" in P else None

    def one(e):
        k = int(eps[e]["oid"])
        xk, keep = tool_xml(xml, P, k)
        chk = check_tool(xk, keep, m_build, P, k, rec, eps[e].get("env", e))
        return k, xk, keep, chk

    report = []
    for e in a.episodes:
        k, xk, keep, chk = one(e)
        assert max(chk.values()) < 1e-9, chk
        ws = windows(qpos, qvel, ctrl, e, a.windows, T, obj_q=obj_q)
        name = f"p2p_{eps[e]['kind']}_e{e}{a.tag}"
        d = out / name
        d.mkdir(exist_ok=True)
        (d / "model.xml").write_text(xk)
        np.savez(d / "windows.npz", qpos=np.stack([qpos[s, e] for s in ws]).astype(np.float64),
                 qvel=np.stack([qvel[s, e] for s in ws]).astype(np.float64),
                 ctrl=np.stack([ctrl[s:s + T, e] for s in ws]).astype(np.float64), start=ws)
        info = dict(name=name, episode=e, oid=k, kind=eps[e]["kind"], geoms=keep, windows=len(ws), seconds=a.seconds,
                    substeps=int(round(CONTROL_DT / m_build.opt.timestep)), goals=eps[e].get("goals"),
                    run=str(a.run), update=meta.get("update"), check=chk, nq=m_build.nq, nv=m_build.nv, nu=m_build.nu)
        (d / "meta.json").write_text(json.dumps(info, indent=1))
        report.append(info)
        print("PACK", json.dumps({x: info[x] for x in ("name", "oid", "kind", "geoms", "windows", "check")}))
    for pair in a.twin:
        ea, eb = (int(x) for x in pair.split(":"))
        ka, xa, keep_a, chk_a = one(ea)
        kb, xb, keep_b, chk_b = one(eb)
        assert max(chk_a.values()) < 1e-9 and max(chk_b.values()) < 1e-9, (chk_a, chk_b)
        xt = twin_xml(xa, xb, a.gap)
        mt = mujoco.MjModel.from_xml_string(xt)
        ma, mb = mujoco.MjModel.from_xml_string(xa), mujoco.MjModel.from_xml_string(xb)
        geo, sym = check_twin(ma, mt, qpos[0, ea].astype(np.float64), qvel[0, ea].astype(np.float64),
                              ctrl[:50, ea].astype(np.float64)) if ka == kb else check_twin_same(xa, a.gap, qpos, qvel, ctrl, ea)
        wa = set(windows(qpos, qvel, ctrl, ea, 4 * a.windows, T, obj_q=obj_q).tolist())
        wb = set(windows(qpos, qvel, ctrl, eb, 4 * a.windows, T, obj_q=obj_q).tolist())
        both = sorted(wa & wb)
        ws = np.asarray(both)[np.linspace(0, len(both) - 1, min(a.windows, len(both))).round().astype(int)]
        Q, V, U = [], [], []
        ca, cb = ctrl_map(ma, mt, ""), ctrl_map(mb, mt, "h2_")
        oa = ma.jnt_qposadr[mujoco.mj_name2id(ma, mujoco.mjtObj.mjOBJ_JOINT, "obj")]
        for s in ws:
            q, v = np.zeros(mt.nq), np.zeros(mt.nv)
            i, x, j, w = plain_state(ma, mt, qpos[s, ea].astype(np.float64), qvel[s, ea].astype(np.float64), shift=a.gap)
            q[i], v[j] = x, w
            qb = qpos[s, eb].astype(np.float64).copy()
            qb[oa + 1] += a.gap                          # B's tool moved with B's robot, then mirrored
            i, x, j, w = mirror_state(mb, mt, qb, qvel[s, eb].astype(np.float64))
            q[i], v[j] = x, w
            ua, ub = ctrl[s:s + T, ea].astype(np.float64), ctrl[s:s + T, eb].astype(np.float64)
            u = np.where(ca >= 0, ua[:, np.maximum(ca, 0)], 0) + np.where(cb >= 0, ub[:, np.maximum(cb, 0)], 0)
            Q.append(q); V.append(v); U.append(u)
        name = f"p2p_twin_{eps[ea]['kind']}_{eps[eb]['kind']}_e{ea}_{eb}{a.tag}"
        d = out / name
        d.mkdir(exist_ok=True)
        (d / "model.xml").write_text(xt)
        np.savez(d / "windows.npz", qpos=np.stack(Q), qvel=np.stack(V), ctrl=np.stack(U), start=ws)
        info = dict(name=name, episodes=[ea, eb], oids=[ka, kb], kinds=[eps[ea]["kind"], eps[eb]["kind"]], gap=a.gap,
                    windows=len(ws), seconds=a.seconds, substeps=int(round(CONTROL_DT / mt.opt.timestep)),
                    mirror_geom_m=geo, mirror_sym_qpos=sym, nq=mt.nq, nv=mt.nv, nu=mt.nu, nbody=mt.nbody,
                    ngeom=mt.ngeom, run=str(a.run), update=meta.get("update"))
        (d / "meta.json").write_text(json.dumps(info, indent=1))
        report.append(info)
        print("TWIN", json.dumps({x: info[x] for x in ("name", "windows", "mirror_geom_m", "mirror_sym_qpos", "nv", "nbody")}))
    (out / f"pack{a.tag}.json").write_text(json.dumps(report, indent=1))


def check_twin_same(xa, gap, qpos, qvel, ctrl, ea):
    """The mirror check with B = A (the same tool on both sides), for a pair whose tools differ: the twin of A and A."""
    mt = mujoco.MjModel.from_xml_string(twin_xml(xa, xa, gap))
    ma = mujoco.MjModel.from_xml_string(xa)
    return check_twin(ma, mt, qpos[0, ea].astype(np.float64), qvel[0, ea].astype(np.float64), ctrl[:50, ea].astype(np.float64))


if __name__ == "__main__":
    main()
