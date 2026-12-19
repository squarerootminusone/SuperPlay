"""Scripted two-hand scenes for NablaEngine's validation harness (supermimic nabla/hoi, steps 49-51), packed like
tools/hoipack.py (model.xml, windows.npz, meta.json per scene).

  --twin1 E: twin KUKA arms (hoipack's twin: episode E's left arm and its mirror image 0.44 m apart) and ONE tool, E's,
             lying across the table between them; each hand grasps one end (the left one first), both lift it.
  --g1 puppet|free E: the G1 with two Sharpa hands (handplay.bimanual.g1_xml) at its table with E's tool; both hands
             grasp it and lift it. puppet: pelvis on the servo base; free: standing on the floor on its leg servos.

Per window a fresh run of handplay.bimanual.script_grasp in MuJoCo C (tool turned by up to 20 degrees and moved by up
to 2 cm, the hands' closing times shifted): the window's start state and the recorded servo targets from s0 (0.5 or
1.0 s into the run) for 3 s. Runs on a login node with the run's code (handplay) plus this repository's bimanual.py on
PYTHONPATH:
  python tools/hoiscript.py --run RUN --rec REC --out DIR --twin1 187 --windows 16
  python tools/hoiscript.py --run RUN --rec REC --out DIR --g1 puppet 187
"""
import argparse
import json
import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import hoipack  # noqa: E402
from handplay import bimanual, scene  # noqa: E402

S = bimanual.S
SCRIPT_S, WIN_S = 4.0, 3.0


def site_down():
    """The Sharpa's grasp_site orientation with its fingers along +x and the palm down (the floating scene at rest)."""
    m = mujoco.MjModel.from_xml_string(scene.compose(hand="sharpa"))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    return d.site_xmat[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "grasp_site")].reshape(3, 3).copy()


def tool_frame(m, d):
    b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "obj")
    return d.xpos[b].copy(), d.xmat[b].reshape(3, 3).copy()


def grasp_fn(m, P, k, R0, mirrored, sign, palm_up=0.022):
    """A hand's grasp callable for script_grasp: the point on the tool's axis at the hand's end (sign +1: the end at
    larger y), the palm site 2.2 cm above it, fingers across the tool, palm down (mirrored: the right hand)."""
    hl = float(P["cyl_size"][k][1] if P["cyl"][k] else P["box"][k][0])
    off_head = float(P["head_x"][k]) if P["head_on"][k] else 0.6 * hl

    def f(d):
        p, R = tool_frame(m, d)
        ax = R[:, 0]
        ends = (off_head, -0.6 * hl)
        pts = [p + o * ax for o in ends]
        pt = max(pts, key=lambda x: sign * x[1])
        psi = np.arctan2(ax[1], ax[0]) - np.pi / 2
        psi = (psi + np.pi / 2) % np.pi - np.pi / 2     # fingers pointing away from the robot (+x)
        if mirrored:
            Rh = np.diag(S) @ bimanual.rotz(-psi) @ R0 @ np.diag(S)
        else:
            Rh = bimanual.rotz(psi) @ R0
        return pt + np.array([0, 0, palm_up]), Rh
    return f


def hand_spec(m, prefix_act, site, arm_joints, grasp, t_close, t_lift):
    jid = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in arm_joints]
    assert min(jid) >= 0, arm_joints
    acts = []
    for j in jid:
        a = [i for i in range(m.nu) if m.actuator_trnid[i, 0] == j and m.actuator_trntype[i] == mujoco.mjtTrn.mjTRN_JOINT]
        assert len(a) == 1, (m.joint(j).name, a)
        acts.append(a[0])
    return dict(prefix=prefix_act, site=mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, site),
                dofs=np.array([m.jnt_dofadr[j] for j in jid]), arm_acts=np.array(acts), grasp=grasp,
                t_close=t_close, t_lift=t_lift)


def place_tool(m, d, xy, yaw):
    """The tool lying on the table at xy, turned by yaw about z, 1 cm above its resting height (it settles)."""
    a = m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "obj")]
    tb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "table")
    top = m.geom_pos[tb][2] + m.geom_size[tb][2]
    b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "obj")
    lo = 0.0
    for g in range(m.ngeom):
        if m.geom_bodyid[g] == b:
            lo = max(lo, m.geom_size[g][0] if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CAPSULE else m.geom_size[g][2])
    d.qpos[a:a + 3] = [xy[0], xy[1], top + lo + 0.01]
    d.qpos[a + 3:a + 7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
    d.qvel[m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "obj")]:][:6] = 0


def settle(m, d, seconds):
    for _ in range(int(round(seconds / m.opt.timestep))):
        mujoco.mj_step(m, d)


def run_windows(m, d0, make_hands, W, rng, tool_xy, label):
    """W windows: per window a scripted run from d0 (tool moved and turned at random), the state at s0 and the targets
    from there. Returns qpos (W, nq), qvel, ctrl (W, T, nu), starts, and per window the tool's lift (m) at the end."""
    T, sub = int(round(WIN_S / 0.02)), int(round(0.02 / m.opt.timestep))
    Q, V, U, S0, L, PZ = [], [], [], [], [], []
    for w in range(4 * W):
        if len(Q) == W:
            break
        d = mujoco.MjData(m)
        d.qpos[:], d.qvel[:], d.ctrl[:] = d0.qpos, d0.qvel, d0.ctrl
        yaw = np.pi / 2 + rng.uniform(-0.35, 0.35)
        xy = np.asarray(tool_xy) + rng.uniform(-0.02, 0.02, 2)
        place_tool(m, d, xy, yaw)
        settle(m, d, 0.6)
        z0 = tool_frame(m, d)[0][2]
        hands = make_hands(dt_close=rng.uniform(-0.15, 0.15))
        snap = []
        sub_ctrl = []
        dd = mujoco.MjData(m)
        dd.qpos[:], dd.qvel[:], dd.ctrl[:], dd.act[:] = d.qpos, d.qvel, d.ctrl, d.act
        s0 = 0.5 if w % 2 == 0 else 1.0
        n0 = int(round(s0 / 0.02))
        # the scripted run, recording the state at s0
        ctrl = bimanual.script_grasp(m, dd, hands, SCRIPT_S, rec_at=n0, rec=snap)
        z1 = tool_frame(m, dd)[0][2]
        pb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        pz = float(dd.xpos[pb][2]) if pb >= 0 else 1.0
        if pz < 0.6:                                 # the robot fell: not kept
            PZ.append(-round(pz, 3))
            continue
        if z1 - z0 < -0.05:                          # the tool left the table: not kept
            continue
        PZ.append(round(pz, 3))
        Q.append(snap[0][0]); V.append(snap[0][1]); U.append(ctrl[n0:n0 + T]); S0.append(n0); L.append(z1 - z0)
    print(label, "lifts (cm):", " ".join(f"{100 * x:.1f}" for x in L), "| pelvis z at the end:", PZ, flush=True)
    return np.stack(Q), np.stack(V), np.stack(U), np.array(S0), np.array(L)


def write(out, name, xml, Q, V, U, S0, info):
    d = out / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "model.xml").write_text(xml)
    np.savez(d / "windows.npz", qpos=Q, qvel=V, ctrl=U, start=S0)
    m = mujoco.MjModel.from_xml_string(xml)
    info = dict(info, name=name, windows=len(Q), seconds=WIN_S, substeps=int(round(0.02 / m.opt.timestep)), nq=m.nq,
                nv=m.nv, nu=m.nu, nbody=m.nbody, ngeom=m.ngeom)
    (d / "meta.json").write_text(json.dumps(info, indent=1))
    print("SCRIPT", json.dumps({k: info.get(k) for k in ("name", "windows", "nv", "nbody", "lift_cm")}), flush=True)


def twin1(a, hp, eps, qpos, qvel, ctrl, rng):
    """Twin arms, one tool (episode E's). Windows start at moments when the 22.8 policy holds E's tool in the air: arm A
    (E's scene moved +gap) replays the policy's recorded targets from there; arm B, the mirror image of A's own state
    at that moment (no tool of its own), opens its hand and reaches with it to the tool's end farther from A's palm
    (damped least squares on its palm site, its orientation kept), closes its fingers from 1.2 s and holds."""
    P, xml = hp.pool, hp.xml
    e = a.twin1
    k = int(eps[e]["oid"])
    xa, _ = hoipack.tool_xml(xml, P, k)
    xt = hoipack.twin_xml(xa, xa, a.gap, tool_b=False)
    mt = mujoco.MjModel.from_xml_string(xt)
    ma = mujoco.MjModel.from_xml_string(xa)
    oq = ma.jnt_qposadr[mujoco.mj_name2id(ma, mujoco.mjtObj.mjOBJ_JOINT, "obj")]
    T = int(round(WIN_S / 0.02))
    # moments with the tool in the air on B's side of A's workspace (B's base is 2 gap away: its reach)
    held = [t for t in range(0, qpos.shape[0] - T - 1, 10)
            if 0.06 < qpos[t, e, oq + 2] < 0.45 and qpos[t, e, oq + 1] + a.gap < a.reach_y]
    assert len(held) >= a.windows, f"episode {e}: {len(held)} moments with the tool in the air within B's reach"
    ts = np.asarray(held)[np.linspace(0, len(held) - 1, min(len(held), 4 * a.windows)).round().astype(int)]
    ca = hoipack.ctrl_map(ma, mt, "")
    hb = hand_spec(mt, "h2_a_left_", "h2_grasp_site", [f"h2_joint{n}" for n in range(1, 8)], None, 0.7, 99.0)
    sa = mujoco.mj_name2id(mt, mujoco.mjtObj.mjOBJ_SITE, "grasp_site")
    hl = float(P["cyl_size"][k][1] if P["cyl"][k] else P["box"][k][0])
    ends = (float(P["head_x"][k]) if P["head_on"][k] else 0.8 * hl, -0.8 * hl)
    sub = int(round(0.02 / mt.opt.timestep))
    Q, V, U, info_w, T0, nbad = [], [], [], [], [], 0
    for t0 in ts:
        d = mujoco.MjData(mt)
        q, v = qpos[t0, e].astype(np.float64), qvel[t0, e].astype(np.float64)
        i, x, j, w = hoipack.plain_state(ma, mt, q, v, shift=a.gap)
        d.qpos[i], d.qvel[j] = x, w
        i, x, j, w = hoipack.mirror_state(ma, mt, qpos[0, e].astype(np.float64), np.zeros_like(v))
        d.qpos[i] = x                                # B: the mirror of the episode's start pose
        mujoco.mj_forward(mt, d)
        # B's arm placed by inverse kinematics with its palm 6 cm from the tool's far end (on B's side); a window
        # whose B then overlaps anything is dropped
        R0 = site_down()

        def far_end(d):
            """The tool's end farther from A's palm and B's palm orientation over it (palm down, fingers across)."""
            p, R = tool_frame(mt, d)
            pt = max([p + o * R[:, 0] for o in ends], key=lambda y: np.linalg.norm(y - d.site_xpos[sa]))
            ax = R[:, 0]
            psi = np.arctan2(ax[1], ax[0]) - np.pi / 2
            psi = (psi + np.pi / 2) % np.pi - np.pi / 2
            return pt, np.diag(S) @ bimanual.rotz(-psi) @ R0 @ np.diag(S)
        pt, Rb = far_end(d)
        for _ in range(4):
            qb = bimanual.ik(mt, d, hb["dofs"], hb["site"], pt + np.array([0.0, 0.0, 0.10]), Rb, w_rot=0.3, iters=30)
            d.qpos[[mt.jnt_qposadr[mt.dof_jntid[v]] for v in hb["dofs"]]] = qb
            mujoco.mj_forward(mt, d)
        bad = [(mt.geom(c.geom1).name, mt.geom(c.geom2).name, round(1000 * c.dist, 1)) for c in d.contact[:d.ncon]
               if c.dist < -0.002 and any(mt.body(mt.geom_bodyid[g]).name.startswith("h2_") for g in (c.geom1, c.geom2))]
        if bad:
            nbad += 1
            if nbad <= 3:
                print("  dropped t0", t0, bad[:4], "palm-target", round(100 * float(np.linalg.norm(
                    d.site_xpos[hb["site"]] - pt - np.array([0, 0, 0.10]))), 1), "cm", flush=True)
            continue
        qs, vs = d.qpos.copy(), d.qvel.copy()
        cb = np.array(d.ctrl)
        for n in range(1, 8):                        # B's arm holds its start pose, its hand opens
            jn = mujoco.mj_name2id(mt, mujoco.mjtObj.mjOBJ_JOINT, f"h2_joint{n}")
            cb[mujoco.mj_name2id(mt, mujoco.mjtObj.mjOBJ_ACTUATOR, f"h2_actuator{n}")] = d.qpos[mt.jnt_qposadr[jn]]
        U_w = np.zeros((T, mt.nu))
        nb_contact = 0
        for t in range(T):
            ua = ctrl[t0 + t, e].astype(np.float64)
            u = np.where(ca >= 0, ua[np.maximum(ca, 0)], cb)
            pt, Rb = far_end(d)
            down = np.clip((t * 0.02 - 0.1) / 0.5, 0, 1)
            qb = bimanual.ik(mt, d, hb["dofs"], hb["site"], pt + np.array([0.0, 0.0, 0.10 - 0.065 * down]), Rb, w_rot=0.3)
            acts = hb["arm_acts"]
            cb[acts] = cb[acts] + np.clip(qb - cb[acts], -0.06, 0.06)
            frac = np.clip((t * 0.02 - hb["t_close"]) / 0.5, 0, 1)
            for i2, val in bimanual.finger_targets(mt, "h2_a_left_", frac).items():
                cb[i2] = val
            u = np.where(ca >= 0, ua[np.maximum(ca, 0)], cb)
            U_w[t] = u
            d.ctrl[:] = u
            for _ in range(sub):
                mujoco.mj_step(mt, d)
            ob = mujoco.mj_name2id(mt, mujoco.mjtObj.mjOBJ_BODY, "obj")
            nb_contact += any(ob in (mt.geom_bodyid[c.geom1], mt.geom_bodyid[c.geom2]) and
                              any(mt.body(mt.geom_bodyid[g]).name.startswith("h2_") for g in (c.geom1, c.geom2))
                              for c in d.contact[:d.ncon])
        if not np.isfinite(d.qpos).all() or d.warning[mujoco.mjtWarning.mjWARN_BADQACC].number:
            continue
        Q.append(qs); V.append(vs); U.append(U_w); info_w.append(nb_contact); T0.append(t0)
        if len(Q) == a.windows:
            break
    print(f"twin1 e{e}: steps with hand B on the tool per window:", info_w, flush=True)
    write(Path(a.out), f"p2p_twin1_{eps[e]['kind']}_e{e}", xt, np.stack(Q), np.stack(V), np.stack(U), np.array(T0),
          dict(episode=e, oid=k, kind=eps[e]["kind"], gap=a.gap, lift_cm=None, b_tool_steps=info_w,
               script="hand B reaches for the tool held by the policy (tools/hoiscript.py twin1)", run=str(a.run)))


G1_STANCE = {"hip_pitch": -0.312, "knee": 0.669, "ankle_pitch": -0.363}   # Menagerie g1's knees-bent keyframe
G1_POSE = {"shoulder_pitch": -0.45, "left_shoulder_roll": 0.15, "right_shoulder_roll": -0.15, "elbow": 1.0}


def g1(a, hp, eps, rng):
    P = hp.pool
    base, e = a.g1[0], int(a.g1[1])
    k = int(eps[e]["oid"])
    mp = mujoco.MjModel.from_xml_string(hp.xml)      # the training scene's step and tool shape
    hc = mujoco.mj_name2id(mp, mujoco.mjtObj.mjOBJ_GEOM, "obj_hcyl")
    cap = hc < 0 or mp.geom_type[hc] == mujoco.mjtGeom.mjGEOM_CAPSULE
    xml = bimanual.g1_xml(bimanual.tool_body_xml(P, k, capsule=cap), base=base, timestep=float(mp.opt.timestep),
                          mount_roll=a.mount_roll, leg_kp=4.0 if base == "free" else 1.0)
    m = mujoco.MjModel.from_xml_string(xml)
    d0 = mujoco.MjData(m)
    def arm(side):
        return [f"{side}_{n}_joint" for n in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll",
                                              "wrist_pitch", "wrist_yaw")]

    pose = dict(G1_POSE, **(G1_STANCE if base == "free" else {}))
    for j in range(m.njnt):
        n = m.joint(j).name
        for key, val in pose.items():
            if key in n and not bimanual._is_hand_joint(n):
                d0.qpos[m.jnt_qposadr[j]] = val
    if base == "free":                               # the feet on the floor
        mujoco.mj_forward(m, d0)
        feet = [g for g in range(m.ngeom) if "foot" in m.geom(g).name]
        low = min(d0.geom_xpos[g][2] - m.geom_size[g][0] for g in feet)
        d0.qpos[2] -= low - 0.001
    for i in range(m.nu):
        if m.actuator_trntype[i] == mujoco.mjtTrn.mjTRN_JOINT:
            d0.ctrl[i] = d0.qpos[m.jnt_qposadr[m.actuator_trnid[i, 0]]]
    for pre in ("a_left_", "right_a_"):
        for i2, val in bimanual.finger_targets(m, pre, 0.0).items():
            d0.ctrl[i2] = val
    R0 = site_down()
    tx = bimanual.TABLE["x"] - 0.08
    top = bimanual.TABLE["top"]
    # the arms placed by inverse kinematics with the palms 12 cm over the tool's ends (palm down), held there
    for side, sgn, site, mirrored in (("left", 1, "grasp_site", False), ("right", -1, "right_grasp_site", True)):
        h = hand_spec(m, "x", site, arm(side), None, 0, 0)
        Rt = np.diag(S) @ R0 @ np.diag(S) if mirrored else R0
        q = bimanual.ik(m, d0, h["dofs"], h["site"], np.array([tx, sgn * 0.09, top + 0.15]), Rt, iters=80)
        d0.qpos[[m.jnt_qposadr[m.dof_jntid[v]] for v in h["dofs"]]] = q
        d0.ctrl[h["arm_acts"]] = q
    mujoco.mj_forward(m, d0)
    if base == "free":                               # stand: let it settle on its legs
        settle(m, d0, 1.0)
    mujoco.mj_forward(m, d0)

    def hands(dt_close):
        return [hand_spec(m, "a_left_", "grasp_site", arm("left"), grasp_fn(m, P, k, R0, False, +1), 1.4, 2.4),
                hand_spec(m, "right_a_", "right_grasp_site", arm("right"), grasp_fn(m, P, k, R0, True, -1),
                          1.6 + dt_close, 2.4)]
    Q, V, U, S0, L = run_windows(m, d0, hands, a.windows, rng, (tx, 0.0), f"g1 {base} e{e}")
    write(Path(a.out), f"p2p_g1{base}_{eps[e]['kind']}_e{e}", xml, Q, V, U, S0,
          dict(episode=e, oid=k, kind=eps[e]["kind"], base=base, lift_cm=[round(100 * x, 1) for x in L],
               script="handplay.bimanual.script_grasp", run=str(a.run)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--rec", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--twin1", type=int)
    ap.add_argument("--g1", nargs=2, metavar=("BASE", "EPISODE"))
    ap.add_argument("--gap", type=float, default=0.22)
    ap.add_argument("--reach-y", type=float, default=0.18, help="twin1: the held tool at most this far along y (m)")
    ap.add_argument("--windows", type=int, default=16)
    ap.add_argument("--mount-roll", type=float, default=0.0, help="g1: the hands' turn about the forearm (rad)")
    ap.add_argument("--seed", type=int, default=49)
    a = ap.parse_args()
    from nablapo.config import resolve
    from handplay.env import HandPlay
    hp = HandPlay(resolve(Path(a.run) / "config.resolved.toml").config.task)
    rec = Path(a.rec)
    z = np.load(rec / "record.npz")
    eps = json.loads((rec / "record.json").read_text())["episodes"]
    rng = np.random.default_rng(a.seed)
    if a.twin1 is not None:
        twin1(a, hp, eps, z["qpos"], z["qvel"], z["ctrl"], rng)
    if a.g1:
        g1(a, hp, eps, rng)


if __name__ == "__main__":
    main()
