"""Two-handed Unitree G1 + dual Sharpa ball tasks: catch, toss, juggle (hand-to-hand), and wall bounce.

Fits inside NablaEngine's fast <=64-dof, <=64-body forest path (14 arm + 44 finger + 6 ball = 64 dofs, 60 fused bodies)
and uses the fast-impact contact settings from NABLA_SETTINGS.md (elliptic cone, impratio 5, 3.33 ms, 3 mm soft onset,
adj_clamp_kv=1, DK_SPEC_PRED=0).
"""
import json
import math
import re as _re

import jax
import jax.numpy as jnp
import numpy as np

from . import bimanual, g1, scene
from .env import F32, HandPlay, KP, mv, norm

G1_BALL_GOALS = ("catch", "toss", "wall", "juggle")


def layout(m):
    """Index tables of the two-hand G1 ball scene (same layout convention as g1play.layout)."""
    import mujoco
    jid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)
    bid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)
    names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(m.nu)]
    read = np.zeros((m.nu, m.nq), np.float32)
    for i in range(m.nu):
        if int(m.actuator_trntype[i]) == int(mujoco.mjtTrn.mjTRN_TENDON):
            t = int(m.actuator_trnid[i, 0])
            for w in range(m.tendon_adr[t], m.tendon_adr[t] + m.tendon_num[t]):
                read[i, m.jnt_qposadr[m.wrap_objid[w]]] = m.wrap_prm[w]
        else:
            read[i, m.jnt_qposadr[m.actuator_trnid[i, 0]]] = 1.0
    oj = jid("obj")
    robot = [j for j in range(m.njnt) if j != oj]
    arm_j = [n for s in g1.SIDES for n in g1.arm_joints(s)]
    tips = [t for s in g1.SIDES for t in g1.tip_bodies(s)]
    off = np.asarray(json.loads(scene.SHARPA_META.read_text())["tip_offset"], np.float32)
    S = np.asarray(bimanual.S, np.float32)
    sites = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, g1.palm_site(s)) for s in g1.SIDES]
    assert min(sites) >= 0 and min(bid(t) for t in tips) >= 0
    return dict(
        names=names, read=read, obj_q=int(m.jnt_qposadr[oj]), obj_v=int(m.jnt_dofadr[oj]),
        hand_q=np.array([m.jnt_qposadr[j] for j in robot], np.int32),
        hand_v=np.array([m.jnt_dofadr[j] for j in robot], np.int32),
        base_q=np.array([m.jnt_qposadr[jid(n)] for n in arm_j], np.int32), arm=True,
        base_act=np.array([names.index(f"A_{n}") for n in arm_j], np.int32), obj_body=bid("obj"),
        tip_bodies=[bid(t) for t in tips], tip_offsets=np.stack([off] * 5 + [S * off] * 5),
        tip_offset=off, hand="sharpa", palm_site=sites[0], palm_sites=sites, arm_joints=arm_j,
        joint_names=[mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in range(m.njnt)],
    )


def _cup_both_fingers(m, L, cmd):
    """Servo targets for both Sharpa hands from (finger MCP, finger PIP/DIP, thumb CMC, thumb MCP/IP), rad."""
    u = np.zeros(m.nu, np.float64)
    base_set = set(L["base_act"].tolist())
    for i, n in enumerate(L["names"]):
        if i in base_set:
            continue
        if "thumb" in n:
            u[i] = cmd[2] if n.endswith("CMC_FE") else cmd[3] if n.endswith(("MCP_FE", "IP")) else 0.0
        elif n.endswith("MCP_FE"):
            u[i] = cmd[0]
        elif n.endswith(("PIP", "DIP")):
            u[i] = cmd[1] * (1.0 if n.endswith("PIP") else 0.7)
    return np.clip(u, m.actuator_ctrlrange[:, 0], m.actuator_ctrlrange[:, 1])


def settle_g1_cup(m, L, x=0.04, y=0.16, z=0.24, half=0.0335):
    """Place both G1 palms face-up (tilted slightly inward) at (x, +-y, z) and settle a ball in the left cup."""
    import mujoco
    palm_pos = {"left": (x, y, z), "right": (x, -y, z)}
    palm_R = {"left": g1.palm_orient("left", math.pi),
              "right": g1.palm_orient("right", math.pi)}
    d = mujoco.MjData(m)
    d.qpos[:] = m.qpos0
    g1.home(m, d, palm_pos, palm_R, iters=120)
    q_up = d.qpos.copy()
    err = {s: float(np.linalg.norm(d.site_xpos[L["palm_sites"][i]] - np.array(palm_pos[s])))
           for i, s in enumerate(g1.SIDES)}
    base_set = set(L["base_act"].tolist())

    cands = [(0.3, 0.4, 0.7, 0.2), (0.4, 0.5, 0.8, 0.3), (0.5, 0.6, 0.9, 0.4),
             (0.6, 0.7, 1.1, 0.4), (0.7, 0.8, 1.2, 0.4), (0.85, 0.85, 1.3, 0.4)]
    n_step = max(int(round(0.8 / m.opt.timestep)), 100)
    chosen = None
    for cmd in cands:
        mujoco.mj_resetData(m, d)
        d.qpos[:] = q_up
        u = _cup_both_fingers(m, L, cmd)
        for i in range(m.nu):
            if i not in base_set:
                j = int(m.actuator_trnid[i, 0])
                d.qpos[m.jnt_qposadr[j]] = u[i]
        u[L["base_act"]] = (L["read"] @ d.qpos)[L["base_act"]]
        d.ctrl[:] = u
        mujoco.mj_kinematics(m, d)
        pl = d.site_xpos[L["palm_sites"][0]].copy()
        d.qpos[L["obj_q"]:L["obj_q"] + 7] = [pl[0] + 0.01, pl[1], pl[2] + half + 0.015, 1.0, 0.0, 0.0, 0.0]
        mujoco.mj_step(m, d, n_step)
        op = d.qpos[L["obj_q"]:L["obj_q"] + 3].copy()
        pp_L = d.site_xpos[L["palm_sites"][0]].copy()
        pR_L = d.site_xmat[L["palm_sites"][0]].reshape(3, 3).copy()
        pp_R = d.site_xpos[L["palm_sites"][1]].copy()
        pR_R = d.site_xmat[L["palm_sites"][1]].reshape(3, 3).copy()
        dist = float(np.linalg.norm(op - pp_L))
        vel = float(np.linalg.norm(d.qvel[L["obj_v"]:L["obj_v"] + 3]))
        if dist < 0.095 and vel < 0.03 and op[2] > half + 0.05:
            bl_L = (pR_L.T @ (op - pp_L)).astype(np.float32)
            # Mirror across hand y=0 for right palm local sweet spot
            bl_R = (bl_L * np.array([1.0, -1.0, 1.0], np.float32)).astype(np.float32)
            chosen = dict(
                q_cup=d.qpos.astype(np.float32), u_cup=u.astype(np.float32),
                palm_p=np.stack([pp_L, pp_R]).astype(np.float32),
                palm_R=np.stack([pR_L, pR_R]).astype(np.float32),
                ball_local=np.stack([bl_L, bl_R]).astype(np.float32),
                palm_up_local=np.stack([pR_L.T @ np.array([0.0, 0.0, 1.0]),
                                        pR_R.T @ np.array([0.0, 0.0, 1.0])]).astype(np.float32),
                cmd=list(cmd), dist=dist, home=dict(q=d.qpos[L["base_q"]].tolist(), palm_err=err),
            )
            break
    assert chosen is not None, f"settle_g1_cup: no candidate finger cup held the ball stably (ik err={err})"

    q_open = q_up.copy()
    u_open = _cup_both_fingers(m, L, (0.2, 0.25, 0.55, 0.1))
    for i in range(m.nu):
        if i not in base_set:
            j = int(m.actuator_trnid[i, 0])
            q_open[m.jnt_qposadr[j]] = u_open[i]
    u_open[L["base_act"]] = (L["read"] @ q_open)[L["base_act"]]
    chosen["q_open"] = q_open.astype(np.float32)
    chosen["u_open"] = u_open.astype(np.float32)
    return chosen


class G1Throw(HandPlay):
    """Two-handed Unitree G1 + dual Sharpa ball catch / toss / juggle / wall task."""
    domain, task = "handplay", "g1_throw"

    def __init__(self, cfg):
        assert cfg.goals in G1_BALL_GOALS, f"G1Throw: unsupported goals={cfg.goals!r}"
        assert cfg.shape == "sphere", "G1Throw: needs shape=sphere"
        self.cfg = cfg
        self.control_dt, self.time_limit = float(cfg.control_dt), float(cfg.episode_s)
        self.max_reward = max(float(cfg.w_reach + cfg.w_launch + cfg.w_calm + cfg.w_wrap + cfg.w_up), 1.0)
        self.sizes, self.pool, self.goal_bank, self.lpeg, self._kd, self._c = None, None, None, None, None, None
        self.xml = self._build()

    def _build(self):
        c = self.cfg
        hand = scene.compose(
            timestep=c.timestep, mass=c.mass, mu=c.mu, self_pairs=c.self_pairs, self_margin=c.self_margin,
            hand_shapes=c.hand_shapes, hand_contact=c.hand_solimp + (";" + c.hand_solref if c.hand_solref else ""),
            self_contact=c.self_solimp, hand_margin=c.hand_margin, hand_pad=c.hand_pad, cone=c.cone,
            hand="sharpa", nativeccd=c.nativeccd,
        )
        mu = c.mu_rest if c.mu_rest > 0 else c.mu
        if c.mu_rest > 0:
            hand = scene.set_friction(hand, c.mu_rest, c.mu_tip)
        solimp = (c.obj_solimp + (";" + c.obj_solref if c.obj_solref or c.obj_solmix else "")
                  + (f";{c.obj_solmix:g}" if c.obj_solmix else ""))
        obj_xml = (f'<body name="obj" pos="0.04 0.16 0.28"><freejoint name="obj"/>'
                   f'<geom name="obj" type="sphere" size="{c.half:g}" mass="{c.mass:g}" condim="3" '
                   f'friction="{mu:g} 0.005 0.0001" contype="2" conaffinity="1"'
                   + scene.obj_contact(solimp) + ' rgba="0.85 0.94 0.18 1"/></body>')
        xml = g1.build(obj_xml, hand, mu=mu, cross="tips", rim=0.0, arm_kp=5.0,
                       mount_roll=c.g1_mount_roll, torso_col=c.g1_torso_col)
        if c.goals == "wall":
            xml = scene.add_wall(xml, c.wall_x, c.wall_e, c.wall_tc, mu=0.6, arm_table=False)
        if c.ccd_tol > 0 or c.ccd_iters > 0:
            extra = ((f' ccd_tolerance="{c.ccd_tol:g}"' if c.ccd_tol > 0 else "")
                     + (f' ccd_iterations="{c.ccd_iters}"' if c.ccd_iters > 0 else ""))
            xml, k = _re.subn(r"<option\b", "<option" + extra, xml, count=1)
            assert k == 1
        if c.impratio > 0:
            tag = _re.search(r"<option\b[^>]*>", xml).group(0)
            new = (_re.sub(r'impratio="[^"]*"', f'impratio="{c.impratio:g}"', tag) if "impratio=" in tag
                   else tag.replace("<option", f'<option impratio="{c.impratio:g}"', 1))
            xml = xml.replace(tag, new, 1)
        return xml

    def visual_xml(self):
        if g1.G1_MESH_DIR.exists() and (any(g1.G1_MESH_DIR.glob("*.STL")) or any(g1.G1_MESH_DIR.glob("*.stl"))):
            return g1.add_visuals(self.xml, scene.compose(hand="sharpa", visual=True))
        return self.xml

    def params(self):
        return None

    def hand_roots(self):
        return tuple(g1.hand_root(s) for s in g1.SIDES)

    def arm_joints(self):
        return tuple(n for s in g1.SIDES for n in g1.arm_joints(s))

    def arm_gains(self):
        k = 5.0
        gs = [bimanual._gains(n) for n in self.arm_joints()]
        return [x[1] * k for x in gs], [x[2] * k ** 0.5 for x in gs]

    def _out(self, p):
        x_hi = max(0.55, self.cfg.wall_x + 0.12) if self.cfg.goals == "wall" else 0.50
        return ((p[:, 0] < -0.35) | (p[:, 0] > x_hi) | (jnp.abs(p[:, 1]) > 0.65)
                | (p[:, 2] > 1.50) | (p[:, 2] <= self.cfg.half + 0.012))

    def consts(self, env):
        if self._c is not None:
            return self._c
        import mujoco
        m, cfg = env.original, self.cfg
        assert m.nq == env.nq and m.nv == env.nv and m.nu == env.nu, "converted model changed state layout"
        L = layout(m)
        lo, hi = np.array(m.actuator_ctrlrange, np.float32).T
        dscale = np.full(m.nu, cfg.d_fing, np.float32)
        dscale[L["base_act"]] = cfg.d_arm
        fabs = np.zeros(m.nu, bool)
        if cfg.finger_action == "absolute":
            fabs[:] = dscale > 0
            fabs[L["base_act"]] = False
            assert fabs.any() and np.all(hi[fabs] > lo[fabs])
        robot_v = set(L["hand_v"].tolist())
        arm_v = np.array([m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)]
                          for n in L["arm_joints"]], np.int32)
        fing_v = np.array(sorted(robot_v - set(arm_v.tolist())), np.int32)
        if not (cfg.w_vel_arm > 0 or cfg.w_vel_hand > 0):
            arm_v = fing_v = None
        cup = settle_g1_cup(m, L, x=cfg.cup_x, y=0.18, z=cfg.cup_z, half=cfg.half)
        qlo, qhi = np.full(m.nq, -np.inf, np.float32), np.full(m.nq, np.inf, np.float32)
        for j in range(m.njnt):
            if m.jnt_limited[j]:
                qlo[m.jnt_qposadr[j]], qhi[m.jnt_qposadr[j]] = m.jnt_range[j]
        fingers = np.array([a for a in L["hand_q"] if a not in set(L["base_q"].tolist())], np.int32)
        kp = (cfg.kp_len or cfg.half * cfg.kp_scale) * KP
        self._c = dict(
            L=L, site0=cup["palm_p"][0], clear=None, palm_normal=cup["palm_R"][0], palm_R0=cup["palm_R"],
            lo=lo, hi=hi, dscale=dscale, fabs=fabs, arm_v=arm_v, arm_w=None, fing_v=fing_v,
            pose0=cup["q_cup"], qlo=qlo, qhi=qhi, fingers=fingers, kp=kp,
            tips=np.zeros((1, 10), np.float32), rest_z=float(cfg.half), home=cup["home"], cup=cup,
            read=L["read"], pair_tip=None, sizes=None, models=None, pool=None, socket=None,
        )
        return self._c

    def pair_tip(self, env):
        c = self.consts(env)
        if c["pair_tip"] is None:
            from nablaengine.envs.dmc import _pair_bodies
            b1, b2 = _pair_bodies(env)
            ob, tb = c["L"]["obj_body"], c["L"]["tip_bodies"]
            T = np.zeros((len(b1), len(tb)), np.float32)
            for k, t in enumerate(tb):
                T[:, k] = ((b1 == t) & (b2 == ob)) | ((b2 == t) & (b1 == ob))
            T[-1] = 0
            c["pair_tip"] = T
        return c["pair_tip"]

    def tips(self, env, F):
        L = self.consts(env)["L"]
        off = L["tip_offsets"]
        return jnp.stack([F.xpos[:, b] + mv(F.xmat[:, b], jnp.asarray(off[k]))
                          for k, b in enumerate(L["tip_bodies"])], 1)

    def _cups(self, c, F, B):
        """Returns palm_p (B, 2, 3), palm_R (B, 2, 3, 3), p_cup (B, 2, 3), up_align (B, 2)."""
        L, cup = c["L"], c["cup"]
        sL, sR = L["palm_sites"]
        pL, pR = F.site_xpos(sL), F.site_xpos(sR)
        RL, RR = F.site_xmat(sL), F.site_xmat(sR)
        bl = jnp.asarray(cup["ball_local"], F32)
        ul = jnp.asarray(cup["palm_up_local"], F32)
        cL = pL + mv(RL, jnp.broadcast_to(bl[0], (B, 3)))
        cR = pR + mv(RR, jnp.broadcast_to(bl[1], (B, 3)))
        uL = jnp.clip(mv(RL, jnp.broadcast_to(ul[0], (B, 3)))[:, 2], 0.0, 1.0)
        uR = jnp.clip(mv(RR, jnp.broadcast_to(ul[1], (B, 3)))[:, 2], 0.0, 1.0)
        return jnp.stack([pL, pR], 1), jnp.stack([RL, RR], 1), jnp.stack([cL, cR], 1), jnp.stack([uL, uR], 1)

    def reset(self, env, rnd, B):
        c, cfg = self.consts(env), self.cfg
        L, cup = c["L"], c["cup"]
        is_catch = cfg.goals == "catch"
        q_base = jnp.asarray(cup["q_open"] if is_catch else cup["q_cup"], F32)
        u_base = jnp.asarray(cup["u_open"] if is_catch else cup["u_cup"], F32)
        q = jnp.broadcast_to(q_base, (B, env.nq))
        fm = np.zeros(env.nq, np.float32)
        fm[c["fingers"]] = 1.0
        f_noise = cfg.reset_joint_noise * (1.0 if is_catch else 0.3)
        q = jnp.clip(q + rnd.uniform((B, env.nq), -f_noise, f_noise) * jnp.asarray(fm),
                     jnp.asarray(c["qlo"]), jnp.asarray(c["qhi"]))
        bq = jnp.asarray(L["base_q"])
        an = rnd.uniform((B, len(L["base_q"])), -cfg.reset_arm_noise, cfg.reset_arm_noise)
        q = q.at[:, bq].set(jnp.clip(q[:, bq] + an, jnp.asarray(c["qlo"])[bq], jnp.asarray(c["qhi"])[bq]))

        Fr = env.kin.fk(env.o, q)
        palm_p, _, p_cup, _ = self._cups(c, Fr, B)
        oq, ov = L["obj_q"], L["obj_v"]
        v = jnp.zeros((B, env.nv), F32)
        zero = jnp.zeros((B,), F32)
        # Random starting side for juggle/toss/wall (0=left, 1=right)
        src = (rnd.uniform((B,), 0.0, 1.0) > 0.5).astype(F32) if cfg.goals in ("juggle", "toss") else zero
        src_cup = jnp.where(src[:, None] < 0.5, p_cup[:, 0], p_cup[:, 1])
        mid_palm = 0.5 * (palm_p[:, 0] + palm_p[:, 1])

        if is_catch:
            # Spawn above front two-hand workspace, falling into reachable left/center/right zone
            bx = mid_palm[:, 0] + rnd.uniform((B,), -0.06, 0.12)
            by = rnd.uniform((B,), -0.22, 0.22)
            dz = rnd.uniform((B,), cfg.catch_z_lo, cfg.catch_z_hi)
            bpos = jnp.stack([bx, by, mid_palm[:, 2] + dz], -1)
            vz = rnd.uniform((B,), cfg.catch_vz_lo, cfg.catch_vz_hi)
            t_f = (-vz + jnp.sqrt(jnp.maximum(vz * vz + 2.0 * 9.81 * dz, 1e-4))) / 9.81
            land_x = mid_palm[:, 0] + rnd.uniform((B,), -0.04, 0.08)
            land_y = rnd.uniform((B,), -0.18, 0.18)
            vxy = jnp.clip((jnp.stack([land_x, land_y], -1) - bpos[:, :2]) / jnp.maximum(t_f[:, None], 0.15),
                           -cfg.catch_vxy, cfg.catch_vxy)
            v = v.at[:, ov:ov + 2].set(vxy).at[:, ov + 2].set(vz)
            phase = jnp.full((B,), 2.0, F32)
            h_tgt = zero
            apex = jnp.ones((B,), F32)
        else:
            bpos = src_cup + rnd.uniform((B, 3), -0.002, 0.002)
            phase = zero
            h_tgt = (rnd.uniform((B,), cfg.toss_h_lo, cfg.toss_h_hi) if cfg.goals == "toss"
                     else jnp.full((B,), 0.16, F32) if cfg.goals == "juggle"
                     else jnp.full((B,), cfg.wall_x, F32))
            apex = zero

        q = q.at[:, oq:oq + 3].set(bpos).at[:, oq + 3].set(1.0).at[:, oq + 4:oq + 7].set(0.0)
        read_q = q @ jnp.asarray(c["read"]).T
        arm_act = jnp.asarray(L["base_act"])
        tgt = jnp.broadcast_to(u_base, (B, env.nu)).at[:, arm_act].set(read_q[:, arm_act])
        tgt = jnp.clip(tgt, jnp.asarray(c["lo"]), jnp.asarray(c["hi"]))
        gpos = src_cup
        Rg = jnp.broadcast_to(jnp.eye(3, dtype=F32), (B, 3, 3))
        gkp = gpos[:, None, :] + mv(Rg[:, None], jnp.asarray(c["kp"])[None])
        aux = {
            "tgt": tgt, "goal_pos": gpos, "goal_R": Rg.reshape(B, 9), "goal_kp": gkp.reshape(B, 12),
            "goal_angle": zero, "tipc": jnp.zeros((B, 10), F32), "hold": zero, "succ": zero, "lifted": zero,
            "regrasp": zero, "rest_z": jnp.full((B,), c["rest_z"], F32),
            "phase": phase, "air": zero, "z_rel": mid_palm[:, 2], "apex": apex, "best_apex": zero,
            "h_tgt": h_tgt, "wall_hit": zero, "wall_hits": zero, "palm_x0": jnp.full((B,), cfg.cup_x, F32),
            "palm_fwd": zero, "prev_vx": v[:, ov], "dropped_table": zero, "goals": zero,
            "gseed": rnd.uniform((B,), 0.0, 2.0 ** 24), "src_side": src,
            "just_rel": zero, "just_wall": zero, "just_catch": zero, "in_cup": zero, "catch_apex": zero,
        }
        return q, v, aux

    def after(self, env, s2, tgt, tipc, hand_in=None, wall_in=None, table_in=None, side_in=None):
        cfg, c, a = self.cfg, self.consts(env), s2.aux
        L = c["L"]
        sg = jax.lax.stop_gradient
        F = env.frames(s2)
        op = sg(self.obj_pose(env, F)[0])
        v = sg(s2.qvel[:, L["obj_v"]:L["obj_v"] + 3])
        spd = norm(v)
        B = op.shape[0]
        palm_p, _, p_cup, _ = self._cups(c, F, B)
        palm_p, p_cup = sg(palm_p), sg(p_cup)
        dL = norm(op - p_cup[:, 0])
        dR = norm(op - p_cup[:, 1])
        d_min = jnp.minimum(dL, dR)
        tipc = sg(tipc)
        in_hand = (sg(hand_in) > 0.5) if hand_in is not None else (jnp.sum(tipc, -1) > 0.5)
        if side_in is not None:
            in_L, in_R = sg(side_in[:, 0]) > 0.5, sg(side_in[:, 1]) > 0.5
        else:
            in_L, in_R = jnp.sum(tipc[:, :5], -1) > 0.5, jnp.sum(tipc[:, 5:], -1) > 0.5
        t_hit = (sg(table_in) > 0.5) if table_in is not None else jnp.zeros((B,), bool)
        w_hit_con = (sg(wall_in) > 0.5) if wall_in is not None else jnp.zeros((B,), bool)
        dropped = (a["dropped_table"] > 0.5) | t_hit | (op[:, 2] <= cfg.half + 0.012)
        ok = ~dropped

        phase, air, z_rel, apex, best_apex = a["phase"], a["air"], a["z_rel"], a["apex"], a["best_apex"]
        h_tgt, wall_hit, wall_hits, palm_fwd = a["h_tgt"], a["wall_hit"], a["wall_hits"], a["palm_fwd"]
        goals, src = a["goals"], a["src_side"]
        zero = jnp.zeros((B,), F32)
        just_rel = just_wall = just_catch = catch_apex = zero

        if cfg.goals == "catch":
            in_cup = ok & in_hand & (d_min < 0.095) & (spd < 0.45)
            hold = jnp.where(in_cup, a["hold"] + 1.0, 0.0)
            hit = ok & (hold >= cfg.hold_steps) & (a["succ"] < 0.5)
            just_catch = hit.astype(F32)
            goals = goals + just_catch
            succ = jnp.maximum(a["succ"], just_catch)
        elif cfg.goals == "toss":
            p0, p1, p2 = phase < 0.5, (phase >= 0.5) & (phase < 1.5), phase >= 1.5
            clear = ok & (~in_hand) & (d_min > 0.055) & (v[:, 2] > 0.25)
            air_p0 = jnp.where(clear, air + 1.0, 0.0)
            rel = p0 & (air_p0 >= 2.0)
            just_rel = rel.astype(F32)
            z_rel = jnp.where(rel, jnp.maximum(palm_p[:, 0, 2], palm_p[:, 1, 2]) + 0.05, z_rel)
            apex = jnp.where(rel, jnp.maximum(op[:, 2] - z_rel, 0.0),
                             jnp.where(p1 | p2, jnp.maximum(apex, op[:, 2] - z_rel), 0.0))
            to_p2 = p1 & (v[:, 2] < 0.0)
            phase = jnp.where(rel, 1.0, jnp.where(to_p2, 2.0, phase))
            air = jnp.where(p0, air_p0, air + 1.0)
            in_cup_raw = ok & in_hand & (d_min < 0.095) & (spd < 0.45)
            good_h = apex >= 0.60 * h_tgt
            in_cup = p2 & in_cup_raw & good_h
            low_catch = p2 & in_cup_raw & (~good_h)
            hold = jnp.where(in_cup | low_catch, a["hold"] + 1.0, 0.0)
            hit = in_cup & (hold >= cfg.hold_steps)
            retry = low_catch & (hold >= 6.0)
            just_catch = hit.astype(F32)
            catch_apex = jnp.where(hit, apex, 0.0)
            best_apex = jnp.where(hit, jnp.maximum(best_apex, apex), best_apex)
            goals = goals + just_catch
            succ = jnp.maximum(a["succ"], just_catch)
            rst = hit | retry
            def _draw_h(seed, k):
                key = jax.random.fold_in(jax.random.fold_in(jax.random.PRNGKey(29), seed.astype(jnp.int32).astype(jnp.uint32)), k.astype(jnp.uint32))
                return jax.random.uniform(key, (), F32, cfg.toss_h_lo, cfg.toss_h_hi)
            h_tgt = jnp.where(hit, jax.vmap(_draw_h)(a["gseed"], goals), h_tgt)
            phase, air, apex, hold = (jnp.where(rst, 0.0, x) for x in (phase, air, apex, hold))
        elif cfg.goals == "juggle":
            # Hand-to-hand throw & catch: src hand throws cleanly through air to dst = 1 - src hand
            p0, p1, p2 = phase < 0.5, (phase >= 0.5) & (phase < 1.5), phase >= 1.5
            d_src = jnp.where(src < 0.5, dL, dR)
            d_dst = jnp.where(src < 0.5, dR, dL)
            in_dst = jnp.where(src < 0.5, in_R, in_L)
            # Release cleanly from src hand moving toward dst hand and slightly up
            vy_to_dst = jnp.where(src < 0.5, -v[:, 1], v[:, 1])
            clear = ok & (~in_hand) & (d_src > 0.05) & (v[:, 2] > 0.20) & (vy_to_dst > 0.15)
            air_p0 = jnp.where(clear, air + 1.0, 0.0)
            rel = p0 & (air_p0 >= 2.0)
            just_rel = rel.astype(F32)
            z_src = jnp.where(src < 0.5, palm_p[:, 0, 2], palm_p[:, 1, 2])
            z_rel = jnp.where(rel, z_src + 0.05, z_rel)
            apex = jnp.where(rel, jnp.maximum(op[:, 2] - z_rel, 0.0),
                             jnp.where(p1 | p2, jnp.maximum(apex, op[:, 2] - z_rel), 0.0))
            to_p2 = p1 & (v[:, 2] < 0.0)
            phase = jnp.where(rel, 1.0, jnp.where(to_p2, 2.0, phase))
            air = jnp.where(p0, air_p0, air + 1.0)
            good_arc = (apex >= 0.08) & (air >= 4.0)
            in_cup = p2 & ok & in_dst & (d_dst < 0.095) & (spd < 0.50) & good_arc
            same_hand_back = p2 & ok & in_hand & (~in_dst) & (d_src < 0.09) & (spd < 0.45)
            hold = jnp.where(in_cup | same_hand_back, a["hold"] + 1.0, 0.0)
            hit = in_cup & (hold >= cfg.hold_steps)
            retry = same_hand_back & (hold >= 6.0)
            just_catch = hit.astype(F32)
            catch_apex = jnp.where(hit, apex, 0.0)
            best_apex = jnp.where(hit, jnp.maximum(best_apex, apex), best_apex)
            goals = goals + just_catch
            succ = jnp.maximum(a["succ"], just_catch)
            src = jnp.where(hit, 1.0 - src, src)
            rst = hit | retry
            phase, air, apex, hold = (jnp.where(rst, 0.0, x) for x in (phase, air, apex, hold))
        else:                                          # goals == "wall"
            p0, p1, p2 = phase < 0.5, (phase >= 0.5) & (phase < 1.5), phase >= 1.5
            x_line = cfg.cup_x + cfg.wall_reach_max
            max_px = jnp.maximum(palm_p[:, 0, 0], palm_p[:, 1, 0])
            palm_fwd = jnp.where(p0 | p1, jnp.maximum(palm_fwd, max_px - cfg.cup_x), palm_fwd)
            clear = ok & (~in_hand) & (d_min > 0.045) & (v[:, 0] > 0.40)
            rel = p0 & clear
            just_rel = rel.astype(F32)
            air = jnp.where(rel, 1.0, jnp.where(p0, 0.0, air + 1.0))
            hit_w = w_hit_con | ((op[:, 0] >= cfg.wall_x - cfg.half - 0.07) & (a["prev_vx"] > 0.20) & (v[:, 0] < -0.10))
            valid_w = p1 & ok & hit_w & (air >= 3.0) & (palm_fwd <= cfg.wall_reach_max + 0.04)
            just_wall = valid_w.astype(F32)
            wall_hit = jnp.where(valid_w, 1.0, wall_hit)
            wall_hits = wall_hits + just_wall
            phase = jnp.where(rel, 1.0, jnp.where(valid_w, 2.0, phase))
            in_cup_raw = ok & in_hand & (d_min < 0.095) & (spd < 0.55)
            in_cup = p2 & in_cup_raw
            short_back = p1 & (~valid_w) & in_cup_raw & (air >= 4.0)
            hold = jnp.where(in_cup | short_back, a["hold"] + 1.0, 0.0)
            hit = in_cup & (hold >= cfg.hold_steps)
            retry = short_back & (hold >= 4.0)
            just_catch = hit.astype(F32)
            goals = goals + just_catch
            succ = jnp.maximum(a["succ"], just_catch)
            rst = hit | retry
            phase, air, hold, wall_hit, palm_fwd = (jnp.where(rst, 0.0, x)
                                                    for x in (phase, air, hold, wall_hit, palm_fwd))

        mid_cup = 0.5 * (p_cup[:, 0] + p_cup[:, 1])
        gpos = jnp.where(src[:, None] < 0.5, p_cup[:, 1], p_cup[:, 0]) if cfg.goals == "juggle" else mid_cup
        Rg = a["goal_R"].reshape(B, 3, 3)
        gkp = gpos[:, None, :] + mv(Rg[:, None], jnp.asarray(c["kp"])[None])
        return {**a, "tgt": tgt, "tipc": tipc, "hold": hold, "succ": succ,
                "lifted": jnp.maximum(a["lifted"], ok.astype(F32)),
                "regrasp": a["regrasp"] + ok.astype(F32) * jnp.sum(jnp.maximum(tipc - a["tipc"], 0.0), -1),
                "goal_pos": gpos, "goal_kp": gkp.reshape(B, 12),
                "phase": phase, "air": air, "z_rel": z_rel, "apex": apex, "best_apex": best_apex,
                "h_tgt": h_tgt, "wall_hit": wall_hit, "wall_hits": wall_hits, "palm_fwd": palm_fwd,
                "prev_vx": v[:, 0], "dropped_table": dropped.astype(F32), "goals": goals, "src_side": src,
                "just_rel": just_rel, "just_wall": just_wall, "just_catch": just_catch,
                "in_cup": in_cup.astype(F32), "catch_apex": catch_apex}

    def obs(self, env, s, F, seen=None):
        c = self.consts(env)
        L = c["L"]
        hq, hv, ov = jnp.asarray(L["hand_q"]), jnp.asarray(L["hand_v"]), L["obj_v"]
        op, _ = self.obj_pose(env, F)
        B = op.shape[0]
        palm_p, palm_R, _, _ = self._cups(c, F, B)
        held = s.qpos @ jnp.asarray(c["read"]).T
        return {
            "hand_q": s.qpos[:, hq], "hand_v": 0.1 * s.qvel[:, hv], "tgt_err": s.aux["tgt"] - held,
            "obj_rel_L": op - palm_p[:, 0], "obj_rel_R": op - palm_p[:, 1], "obj_z": op[:, 2:3],
            "obj_v": jnp.concatenate([s.qvel[:, ov:ov + 3], 0.1 * s.qvel[:, ov + 3:ov + 6]], -1),
            "tips_rel": (self.tips(env, F) - op[:, None, :]).reshape(B, 30),
            "palm_pos": palm_p.reshape(B, 6),
            "palm_R": palm_R[:, :, :, :2].reshape(B, 12),
            "ball_phase": jnp.stack([s.aux["phase"] * 0.5, s.aux["h_tgt"], s.aux["apex"],
                                     s.aux["wall_hit"], s.aux["hold"] / max(self.cfg.hold_steps, 1),
                                     s.aux["src_side"]], -1),
        }

    def reward(self, env, s2, action, s, F):
        cfg, c = self.cfg, self.consts(env)
        L = c["L"]
        op, _ = self.obj_pose(env, F)
        v = s2.qvel[:, L["obj_v"]:L["obj_v"] + 3]
        spd = norm(v)
        B = op.shape[0]
        palm_p, _, p_cup, up_align = self._cups(c, F, B)
        dL, dR = norm(op - p_cup[:, 0]), norm(op - p_cup[:, 1])
        dxyL, dxyR = norm(op[:, :2] - p_cup[:, 0, :2]), norm(op[:, :2] - p_cup[:, 1, :2])
        tips = self.tips(env, F)
        dtipsL = jnp.mean(jnp.maximum(norm(tips[:, :5] - op[:, None, :]) - cfg.half - 0.010, 0.0), -1)
        dtipsR = jnp.mean(jnp.maximum(norm(tips[:, 5:] - op[:, None, :]) - cfg.half - 0.010, 0.0), -1)

        src = jax.lax.stop_gradient(s.aux["src_side"])
        if cfg.goals == "juggle":
            # Target catching hand is strictly the OTHER hand (dst = 1 - src)
            d_cup = jnp.where(src < 0.5, dR, dL)
            d_xy = jnp.where(src < 0.5, dxyR, dxyL)
            d_tips = jnp.where(src < 0.5, dtipsR, dtipsL)
            up_a = jnp.where(src < 0.5, up_align[:, 1], up_align[:, 0])
        else:
            use_L = dL <= dR
            d_cup = jnp.minimum(dL, dR)
            d_xy = jnp.where(use_L, dxyL, dxyR)
            d_tips = jnp.where(use_L, dtipsL, dtipsR)
            up_a = jnp.where(use_L, up_align[:, 0], up_align[:, 1])

        near = jnp.exp(-(d_cup / 0.11) ** 2)
        in_cup_smooth = jnp.exp(-(d_cup / 0.095) ** 2)
        ph = jax.lax.stop_gradient(s.aux["phase"])
        m0, m1, m2 = (ph < 0.5).astype(F32), ((ph >= 0.5) & (ph < 1.5)).astype(F32), (ph >= 1.5).astype(F32)
        ok = 1.0 - jax.lax.stop_gradient(s2.aux["dropped_table"])

        if cfg.goals == "toss":
            good_p2 = (jax.lax.stop_gradient(s.aux["apex"]) >= 0.60 * jax.lax.stop_gradient(s.aux["h_tgt"])).astype(F32)
            m2_eff = m2 * good_p2 * (jax.lax.stop_gradient(s.aux["air"]) <= 90.0).astype(F32)
        elif cfg.goals == "juggle":
            good_p2 = (jax.lax.stop_gradient(s.aux["apex"]) >= 0.08).astype(F32)
            m2_eff = m2 * good_p2 * (jax.lax.stop_gradient(s.aux["air"]) <= 90.0).astype(F32)
        elif cfg.goals == "wall":
            m2_eff = m2 * (jax.lax.stop_gradient(s.aux["air"]) <= 90.0).astype(F32)
        else:
            m2_eff = m2

        w_trk = m2_eff + (0.35 * m1 if cfg.goals in ("toss", "juggle") else 0.15 * m1)
        reach = cfg.w_reach * w_trk * (0.65 * (1.0 - jnp.tanh(d_cup / 0.18)) + 0.35 * (1.0 - jnp.tanh(d_xy / 0.14)))
        wrap = cfg.w_wrap * m2_eff * near * (1.0 - jnp.tanh(d_tips / 0.05))
        calm = cfg.w_calm * m2_eff * in_cup_smooth * jnp.exp(-(spd ** 2) / 0.8)
        up = cfg.w_up * up_a * (1.0 if cfg.goals == "catch" else m2_eff)

        launch = jnp.zeros((B,), F32)
        if cfg.goals == "toss":
            h_tgt = jax.lax.stop_gradient(s.aux["h_tgt"])
            v_tgt = jnp.sqrt(2.0 * 9.81 * h_tgt)
            max_pz = jnp.maximum(palm_p[:, 0, 2], palm_p[:, 1, 2])
            above_palm = jnp.clip((op[:, 2] - (max_pz + 0.055)) / h_tgt, 0.0, 1.2)
            p0_rew = jnp.tanh(v[:, 2] / v_tgt) + 1.5 * above_palm - 0.30 * norm(v[:, :2])
            z_goal = jax.lax.stop_gradient(s.aux["z_rel"]) + h_tgt
            p1_rew = (1.0 - jnp.tanh(jnp.abs(op[:, 2] - z_goal) / 0.22)) + 0.4 * jnp.exp(-(d_xy / 0.16) ** 2)
            over_z = jnp.maximum(max_pz - (cfg.cup_z + 0.20), 0.0)
            launch = cfg.w_launch * (m0 * p0_rew + m1 * p1_rew) - 6.0 * over_z
        elif cfg.goals == "juggle":
            vy_to_dst = jnp.where(src < 0.5, -v[:, 1], v[:, 1])
            z_src = jnp.where(src < 0.5, palm_p[:, 0, 2], palm_p[:, 1, 2])
            max_pz = jnp.maximum(palm_p[:, 0, 2], palm_p[:, 1, 2])
            above = jnp.clip((op[:, 2] - (z_src + 0.05)) / 0.18, 0.0, 1.2)
            # Small negative bias at zero velocity so the policy cannot park in Phase 0 after catch 1
            p0_rew = (0.75 * jnp.tanh(v[:, 2] / 1.7) + 0.90 * jnp.tanh(vy_to_dst / 1.3)
                      + 1.3 * above - 0.30 * jnp.abs(v[:, 0]) - 0.35)
            p1_rew = (1.1 * (1.0 - jnp.tanh(d_xy / 0.22)) + 0.5 * jnp.tanh(vy_to_dst / 1.3))
            over_z = jnp.maximum(max_pz - (cfg.cup_z + 0.18), 0.0)
            launch = cfg.w_launch * (m0 * p0_rew + m1 * p1_rew) - 6.0 * over_z
        elif cfg.goals == "wall":
            x_line = cfg.cup_x + cfg.wall_reach_max
            max_px = jnp.maximum(palm_p[:, 0, 0], palm_p[:, 1, 0])
            dist_w = max(float(cfg.wall_x - cfg.cup_x), 0.25)
            past_palm = jnp.clip((op[:, 0] - (max_px + 0.055)) / max(0.30, 0.5 * dist_w), 0.0, 1.2)
            v_scale = 2.0 + 2.0 * dist_w
            vz_scale = 1.3 + 1.4 * dist_w
            d_scale = max(0.25, 0.8 * dist_w)
            p0_rew = (jnp.tanh(v[:, 0] / v_scale) + 0.60 * jnp.tanh(v[:, 2] / vz_scale)
                      + 1.2 * past_palm - 0.35 * jnp.abs(v[:, 1]) - 0.25)
            d_wall = jnp.maximum(cfg.wall_x - cfg.half - op[:, 0], 0.0)
            p1_rew = 1.6 * (1.0 - jnp.tanh(d_wall / d_scale)) + 0.5 * jnp.tanh(v[:, 0] / v_scale)
            over_fwd = jnp.maximum(max_px - x_line, 0.0)
            launch = cfg.w_launch * (m0 * p0_rew + m1 * p1_rew) - 3.0 * over_fwd

        a2 = s2.aux
        just_drop = jax.lax.stop_gradient(a2["dropped_table"]) * (1.0 - jax.lax.stop_gradient(s.aux["dropped_table"]))
        bonus = (1.5 * jax.lax.stop_gradient(a2["in_cup"])
                 + 3.0 * jax.lax.stop_gradient(a2["just_rel"])
                 + 10.0 * jax.lax.stop_gradient(a2["just_wall"])
                 + cfg.w_catch * jax.lax.stop_gradient(a2["just_catch"])
                 - 5.0 * just_drop)
        # Gentle arm home-posture pull keeps the off-arm naturally in front instead of flailing/clipping
        q_arm = s2.qpos[:, jnp.asarray(L["base_q"])]
        q_arm0 = jnp.asarray(c["home"]["q"], F32)
        posture = -0.12 * jnp.mean((q_arm - q_arm0) ** 2, -1)
        act = -cfg.w_act * self._act_cost(c, action) - self._speed_cost(c, s2) + posture
        if cfg.w_grip > 0:
            act = act - cfg.w_grip * self._grip_effort(env, c, s2)
        terms = {"reach": ok * (reach + wrap + up), "lift": ok * launch,
                 "goal": ok * calm, "bonus": ok * bonus, "act": act}
        return sum(terms.values()), terms

    def terminated(self, env, s, F):
        p, _ = self.obj_pose(env, F)
        return self._out(p) | (s.aux["dropped_table"] > 0.5)
