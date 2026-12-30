"""Two-hand play on the G1 (task.robot=g1): HandPlay's Play2Perfect-style stage 1 (50-goal chains, the tolerance
curriculum, the levels reward) on the G1's upper body with a Sharpa hand on each wrist (handplay.g1: pelvis welded,
waist locked, 14 arm joints, 2 x 22 finger joints) at a 0.3 x 1 m table, with the two-hand pool (handplay.two_hand_objects:
balls, big boxes, Play2Perfect's tools).

What differs from the one-hand task:
- starts and goals come from a bank made offline per pool object (tools/build_g1_goal_bank.py, task.g1_bank): a start on the table
  the hands can grip from (2-3 cm clear of them at home), then 50 goals the hands can hold (handplay.g1_goals: reach
  maps, ball and box goals between the two palms, tools held by the handle pointing back to the hand, cross-zone goals
  that force a handover), each clearing the table. A world's chain is picked by its seed (training: the first
  J - n_eval chains of its object; the evaluator: the last n_eval);
- the policy sees each hand's palm pose, fingertips and keypoints relative to that palm, and the object's kind;
- the reach term pays the closer hand (no term for using both hands: they come from the task);
- the keypoint spheres of the goal term have the object's own radius (two_hand_objects r_reward: a ball's radius, a box's
  largest half extent, a tool's half handle);
- the episode ends when the object leaves the table (OUT_FALL below its top) or the workspace.
task.g1_hands=left parks the right arm behind the table's near edge (PARK) and holds its servos still."""
import json
import math
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from . import bimanual, g1, geom, real_tools, scene, sharpa, two_hand_objects as tho
from .env import F32, HandPlay, KP_P2P, mv, norm, quat_mat
from .so3 import heading_mat, mm, mtv

DATA = Path(__file__).resolve().parent / "data"
PARK = (-0.30, -0.30, 0.10)      # g1_hands=left: the right palm behind the table's near edge (x -0.15), clear of the rim
OUT_FALL = 0.10                  # the episode ends with the object this far below the table top (it fell off the table)
OUT_X, OUT_Y, OUT_Z = 0.45, 0.75, 0.80


def layout(m, hand="sharpa"):
    """Index tables of the compiled G1 scene, with HandPlay's keys (scene.layout) and per hand the palm sites and tips.
    Handles both welded (fixed pelvis) and free-base (floating_base_joint + legs + waist) G1 models."""
    import mujoco
    jid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)
    bid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)
    names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(m.nu)]
    read = geom.act_read_matrix(m)
    oj = jid("obj")
    free_j = {j for j in range(m.njnt) if int(m.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_FREE)}
    robot = [j for j in range(m.njnt) if j not in free_j]
    rj = jid("floating_base_joint")
    root_q = int(m.jnt_qposadr[rj]) if rj >= 0 else None
    root_v = int(m.jnt_dofadr[rj]) if rj >= 0 else None
    arm_j = [n for s in g1.SIDES for n in g1.arm_joints(s)]
    leg_j = [n for n in g1.body_joints() if jid(n) >= 0]
    leg_q = np.array([m.jnt_qposadr[jid(n)] for n in leg_j], np.int32)
    leg_v = np.array([m.jnt_dofadr[jid(n)] for n in leg_j], np.int32)
    leg_act = np.array([names.index(f"A_{n}") for n in leg_j], np.int32)
    tips = [t for s in g1.SIDES for t in g1.tip_bodies(s, hand=hand)]
    meta = scene.hand_meta(hand)
    S = np.asarray(bimanual.S, np.float32)            # the right hand is the left one mirrored through its y = 0
    if "tip_offsets" in meta:
        offs_l = np.asarray(meta["tip_offsets"], np.float32)
        tip_offsets = np.concatenate([offs_l, offs_l * S[None]], axis=0)
        off = np.asarray(meta["tip_offset"], np.float32)
    else:
        off = np.asarray(meta["tip_offset"], np.float32)
        tip_offsets = np.stack([off] * 5 + [S * off] * 5)
    sites = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, g1.palm_site(s)) for s in g1.SIDES]
    assert min(sites) >= 0 and min(bid(t) for t in tips) >= 0
    sh_bodies = [bid(f"{s}_shoulder_pitch_link") for s in g1.SIDES]
    foot_bodies = [bid(f"{s}_ankle_roll_link") for s in g1.SIDES] if rj >= 0 else []
    return dict(names=names, read=read, obj_q=int(m.jnt_qposadr[oj]), obj_v=int(m.jnt_dofadr[oj]),
                root_q=root_q, root_v=root_v,
                hand_q=np.array([m.jnt_qposadr[j] for j in robot], np.int32),
                hand_v=np.array([m.jnt_dofadr[j] for j in robot], np.int32),
                base_q=np.array([m.jnt_qposadr[jid(n)] for n in arm_j], np.int32), arm=True,
                base_act=np.array([names.index(f"A_{n}") for n in arm_j], np.int32),
                leg_q=leg_q, leg_v=leg_v, leg_act=leg_act, leg_joints=leg_j,
                pelvis_body=bid("pelvis"), torso_body=bid("torso_link"),
                shoulder_bodies=sh_bodies, foot_bodies=foot_bodies,
                obj_body=bid("obj"), tip_bodies=[bid(t) for t in tips], tip_offsets=tip_offsets,
                tip_offset=off, hand=hand, palm_site=sites[0], palm_sites=sites, arm_joints=arm_j,
                joint_names=[mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in range(m.njnt)])


class G1Play(HandPlay):
    domain, task = "handplay", "g1"

    def __init__(self, cfg):
        self.cfg = cfg
        self._check(cfg)
        self.control_dt, self.time_limit = float(cfg.control_dt), float(cfg.episode_s)
        self.max_reward = float(
            cfg.w_reach + cfg.w_lift + cfg.w_goal * (1.0 + 1.5 * cfg.goal_lin)
            + cfg.w_bonus + cfg.w_goal_wide + cfg.w_rot + cfg.w_ho_reach + 0.6 * cfg.w_far
        )
        self.sizes, self.lpeg, self._kd, self._c = None, None, None, None
        z = np.load(DATA / cfg.g1_bank)
        st = json.loads(str(z["settings"]))
        if st.get("vol_y") is not None:
            assert float(st["vol_y"]) <= float(cfg.g1_table_half_y) + 1e-3, (
                f"{cfg.g1_bank}: bank vol_y={st['vol_y']} exceeds task.g1_table_half_y={cfg.g1_table_half_y}")
        if st.get("mount_roll") is not None:
            assert abs(float(st["mount_roll"]) - float(cfg.g1_mount_roll)) < 1e-2, (
                f"{cfg.g1_bank}: bank mount_roll={st['mount_roll']:.4f} != task.g1_mount_roll={cfg.g1_mount_roll:.4f}")
        P = tho.pool(st["counts"], st["pool_seed"], box_half=st.get("box_half"), box_mass=st.get("box_mass"))
        assert len(P["mass"]) == len(z["mass"]) and np.allclose(P["mass"], z["mass"]), \
            f"{cfg.g1_bank}: made for another pool than two_hand_objects.pool()"
        kinds = [k for k in cfg.g1_kinds.replace(" ", "").split(",") if k]
        assert kinds and all(k in tho.KINDS for k in kinds), f"task.g1_kinds={cfg.g1_kinds!r}: of {tho.KINDS}"
        assert cfg.obj_capsule or "ball" not in kinds, \
            "task.robot=g1: ball objects require task.obj_capsule=true (cylinder balls collapse to 0.2 mm flat disks)"
        keep = np.flatnonzero(np.isin(P["kind"], [tho.KINDS.index(k) for k in kinds]))
        assert len(keep), f"task.g1_kinds={cfg.g1_kinds!r}: no such objects in the bank's pool"
        file = cfg.tool_file if cfg.g1_tools == "real" else ""
        assert file or not cfg.tool_file, "task.robot=g1: task.tool_file with task.g1_tools=real"
        if file:
            assert kinds == ["tool"], "task.tool_file: tools only (task.g1_kinds=tool)"
            scans = real_tools.pool(file, original=True)
            keep = real_tools.take(scans, P, keep)
        P = {k: v[keep] for k, v in P.items()}
        if cfg.obj_mass_scale != 1.0:
            for k in ("mass", "inertia"):
                P[k] = P[k] * cfg.obj_mass_scale
        self.pool = P
        self.n_eval = int(z["n_eval"])
        self.n_train = int(z["pos"].shape[1]) - self.n_eval
        # the bank on the device in float16 (positions to 0.25 mm, rotations to 0.06 deg): half the program's constants
        self.goal_bank = {k: z[k][keep].astype(np.float16) for k in ("start_pos", "start_quat", "pos", "quat")}
        self.goal_bank["zone"] = z["zone"][keep].astype(np.int8)
        if cfg.g1_tools == "real":
            P, self.goal_bank = real_tools.place(scans, P, self.goal_bank) if file else real_tools.swap(P, self.goal_bank)
            self.pool = P
        hand = geom.count_handovers(z["start_zone"][keep], z["zone"][keep])
        self.hand_cum = np.concatenate([np.zeros(hand.shape[:2] + (1,), int), np.cumsum(hand, -1)], -1)
        self.bank_info = dict(file=cfg.g1_bank, objects=int(len(keep)), chains=int(z["pos"].shape[1]),
                              n_eval=self.n_eval, goals=int(z["pos"].shape[2]))
        self.p2p_b = dict(scene.p2p_bounds(P), capsule=cfg.obj_capsule)
        if cfg.g1_tools == "real":
            self.p2p_b = real_tools.bounds(P, self.p2p_b)
        self.p2p_g = scene.p2p_geoms(self.p2p_b)
        self.xml = self._build()

    @staticmethod
    def _check(cfg):
        """The options this task implements; the rest are the one-hand task's."""
        # the one-hand task's arm, its options and the ones that read one palm, one hand or its own goals
        off = ("arm", "sizes", "obj_first", "p2p_goal_bank", "arm_kp", "arm_kd", "arm_effort", "arm_d", "w_vel_arm_j",
               "arm_damping_ratio", "arm_modal", "reset_clear", "push_force", "push_torque", "delay_obj", "noise_obj_pos",
               "noise_obj_rot", "w_slip", "grip_ctrl", "w_vib", "w_band", "w_ftrack", "w_touch_force", "force_cap",
               "finger_cap_deg", "goal_reach", "jump", "calls", "split", "memory")
        for k in off:
            v = getattr(cfg, k)
            assert not v, f"task.robot=g1: not with task.{k} ({v!r})"
        assert cfg.adapt <= 1, "task.robot=g1: not with task.adapt"
        assert not cfg.goal_clear and cfg.p2p_goal_clear < 0, "task.robot=g1: the bank's goals clear the table already"
        assert cfg.arm_gain_span == 1 and cfg.finger_kp_scale == 1.0 and not cfg.self_collide
        assert cfg.goals == "p2p" and cfg.reward == "levels" and cfg.obs_set == "p2p", \
            "task.robot=g1: goals=p2p, reward=levels, obs_set=p2p"
        assert cfg.obj_kp_reward == "fixed", "task.robot=g1: Play2Perfect's fixed-size goal keypoints (obj_kp_reward=fixed)"
        assert cfg.critic_extra in ("none", "contact"), "task.robot=g1: critic_extra supports 'none' or 'contact'"
        if cfg.g1_reach_mode == "biomech":
            assert not cfg.g1_handover_reach and cfg.w_ho_reach == 0 and cfg.g1_reach_far == 0, \
                "task.g1_reach_mode=biomech: incompatible with g1_handover_reach, w_ho_reach, or g1_reach_far"
        if cfg.g1_base == "free":
            assert cfg.cone in ("pyramidal", "elliptic") and cfg.inertia == "body" and cfg.invweight in ("per_world_mass", "model"), \
                "task.g1_base=free: requires inertia=body, invweight in ('per_world_mass', 'model')"
        else:
            assert cfg.cone == "pyramidal" and cfg.inertia == "body" and cfg.invweight in ("per_world", "per_world_mass"), \
                "task.robot=g1: per-world objects need cone=pyramidal, inertia=body, invweight=per_world(_mass)"
        assert cfg.shape == "box" and cfg.goals != "socket"

    def _build(self):
        """The scene's MJCF: the floating Sharpa scene with the task's hand settings (scene.compose), its hand taken
        twice onto the G1 (g1.build), the object at the pool's bounds."""
        c = self.cfg
        h = c.hand if c.hand != "shadow" else "sharpa"
        hand = scene.compose(timestep=c.timestep, mass=c.mass, mu=c.mu, self_pairs=c.self_pairs, self_margin=c.self_margin,
                             hand_shapes=c.hand_shapes, hand_proxy=c.hand_proxy, hand_fine=c.hand_fine, hand_contact=c.hand_solimp + (";" + c.hand_solref if c.hand_solref else ""),
                             self_contact=c.self_solimp, hand_margin=c.hand_margin, hand_pad=c.hand_pad, cone=c.cone,
                             hand=h, nativeccd=c.nativeccd)
        mu = c.mu_rest if c.mu_rest > 0 else c.mu
        if c.mu_rest > 0:
            hand = scene.set_friction(hand, c.mu_rest, c.mu_tip, hand=h)
        if c.tip_pad:
            hand = scene.set_tip_pad(hand, [float(x) for x in c.tip_pad.replace(";", ",").split(",")], hand=h)
        solimp = c.obj_solimp + (";" + c.obj_solref if c.obj_solref or c.obj_solmix else "") + (
            f";{c.obj_solmix:g}" if c.obj_solmix else "")
        tbl = dict(g1.TABLE, half_y=c.g1_table_half_y) if abs(c.g1_table_half_y - g1.TABLE["half_y"]) > 1e-6 else None
        extra_kw = (dict(base=c.g1_base, leg_gains=c.g1_leg_gains, floor_geom=c.g1_floor_geom)
                    if c.g1_base != "welded" else {})
        xml = g1.build(scene.p2p_body(self.p2p_b, mu, solimp), hand, mu=mu, fine=c.hand_fine, table=tbl, cross=c.g1_cross, rim=c.g1_rim,
                       arm_kp=c.g1_arm_kp, arm_gains=c.g1_arm_gains, mount_roll=c.g1_mount_roll, torso_col=c.g1_torso_col, hand=h,
                       **extra_kw)
        if c.obj_condim != 3:
            xml = scene.set_obj_condim(xml, c.obj_condim, c.obj_torsion, c.obj_rolling)
        xml = sharpa.with_surfaces(xml, h, c.hand_shapes)
        if c.g1_tools == "real":
            xml = real_tools.with_surfaces(xml, c.tool_file, original=True)
        return geom.patch_option(xml, c.ccd_tol, c.ccd_iters, c.impratio)

    def visual_xml(self, g1_meshes=True):
        """The scene with the G1's and both hands' visual meshes and its contact shapes hidden (g1.add_visuals), for
        drawing only."""
        h = self.cfg.hand if self.cfg.hand != "shadow" else "sharpa"
        return g1.add_visuals(self.xml, scene.compose(hand=h, visual=True), g1_meshes=g1_meshes, hand=h)

    def arm_joints(self):
        return tuple(n for s in g1.SIDES for n in g1.arm_joints(s))

    def hand_roots(self):
        h = self.cfg.hand if self.cfg.hand != "shadow" else "sharpa"
        return tuple(g1.hand_root(s, hand=h) for s in g1.SIDES)

    def arm_gains(self):
        """The arm servos' kp and kd (14 each) as g1.build makes them."""
        g = [bimanual._gains(n, preset=self.cfg.g1_arm_gains, arm_kp=float(self.cfg.g1_arm_kp)) for n in self.arm_joints()]
        return [x[1] for x in g], [x[2] for x in g]

    def _servo(self, xml):
        return xml

    def notes(self, task):
        kind_counts = ", ".join(f"{k} {int((self.pool['kind'] == i).sum())}"
                                for i, k in enumerate(tho.KINDS) if (self.pool["kind"] == i).any())
        desc = (f"Unitree G1 full legged body (free pelvis, 12 leg + 3 waist dofs, {self.cfg.g1_leg_gains} gains, "
                f"4 cm open tabletop, {self.cfg.g1_floor_geom} floor), Play2Perfect's Sharpa on each wrist"
                if self.cfg.g1_base == "free" else
                f"Unitree G1 upper body (pelvis fixed, waist locked, torso leaning {g1.LEAN:.2f} rad), Play2Perfect's Sharpa "
                "on each wrist (the right one mirrored), no gravity compensation, the G1's arm torque limits")
        return [desc,
                f"two-hand pool: {kind_counts}; "
                f"bank {self.bank_info}"] + (["right hand off (parked)"] if self.cfg.g1_hands == "left" else [])

    # ------------------------------------------------------------------ constants
    def consts(self, env):
        if self._c is not None:
            return self._c
        import mujoco
        m, cfg = env.original, self.cfg
        assert m.nq == env.nq and m.nv == env.nv and m.nu == env.nu, "the converted model changed the state layout"
        L = layout(m, hand=cfg.hand if cfg.hand != "shadow" else "sharpa")
        names = L["names"]
        lo, hi = np.array(m.actuator_ctrlrange, np.float32).T
        dscale = np.full(m.nu, cfg.d_fing, np.float32)
        dscale[L["base_act"]] = cfg.d_arm
        if len(L["leg_act"]):
            dscale[L["leg_act"]] = cfg.d_arm
        dscale[[i for i, n in enumerate(names) if n.startswith("pad")]] = 0.0
        if cfg.g1_hands == "left":                     # the right arm's and hand's servos hold their start targets
            r_arm = {f"A_{n}" for n in g1.arm_joints("right")}
            dscale[[i for i, n in enumerate(names) if n.startswith("right_") or n in r_arm]] = 0.0
        fabs = np.zeros(m.nu, bool)
        if cfg.finger_action == "absolute":
            fabs[:] = dscale > 0
            fabs[L["base_act"]] = False
            if len(L["leg_act"]):
                fabs[L["leg_act"]] = False
            assert fabs.any() and np.all(hi[fabs] > lo[fabs])
        labs = np.zeros(m.nu, bool)
        leg_q0 = np.zeros(m.nu, np.float32)
        leg_scale = np.zeros(m.nu, np.float32)
        z_stand = None
        if len(L["leg_act"]):
            for idx, jn in zip(L["leg_act"], L["leg_joints"]):
                kp, _, _, lim, _ = g1._leg_gains(jn, preset=cfg.g1_leg_gains)
                leg_scale[idx] = 0.25 * lim / kp
            if cfg.g1_leg_action == "absolute":
                labs[L["leg_act"]] = True
        robot_v = set(L["hand_v"].tolist())
        arm_v = np.array([m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in L["arm_joints"]],
                         np.int32)
        fing_v = np.array(sorted(robot_v - set(arm_v.tolist()) - set(L["leg_v"].tolist())), np.int32)
        if not (cfg.w_vel_arm > 0 or cfg.w_vel_hand > 0):
            arm_v = fing_v = None
        # the start pose: fingers bent a little and the thumbs opposed (scene.pose0), the palms at g1.HOME by IK
        pose0 = geom.finger_pose0(m, L["joint_names"], cfg.hand if cfg.hand != "shadow" else "sharpa")
        if L["root_q"] is not None:
            q_st, z_stand, foot_z0 = g1.stand_qpos(m)
            pose0[L["root_q"]:L["root_q"] + 7] = q_st[L["root_q"]:L["root_q"] + 7]
            pose0[L["leg_q"]] = q_st[L["leg_q"]]
            leg_q0[L["leg_act"]] = pose0[L["leg_q"]]
        home_base = g1.HOME_ELBOW_DOWN if cfg.g1_elbow_down else g1.HOME
        target = dict(home_base, **({"right": PARK} if cfg.g1_hands == "left" else {}))
        d = mujoco.MjData(m)
        d.qpos[:] = pose0
        g1.home(m, d, target, iters=120 if cfg.g1_elbow_down else 80, elbow_down=cfg.g1_elbow_down)
        pose0[L["base_q"]] = d.qpos[L["base_q"]]
        err = {s: float(np.linalg.norm(d.site_xpos[L["palm_sites"][i]] - np.array(target[s]))) for i, s in enumerate(g1.SIDES)}
        # (g1.home holds the palm exactly palm down and gives up a few cm of position for it: 2.5 cm at g1.HOME)
        assert max(err.values()) < 0.05, f"no arm pose reaches the start palms: {err}"
        palm_R0 = np.stack([d.site_xmat[s].reshape(3, 3) for s in L["palm_sites"]]).astype(np.float32)
        home = dict(q=d.qpos[L["base_q"]].tolist(), palm_err=err)
        if z_stand is not None:
            home["z_stand"] = round(float(z_stand), 4)
            home["foot_z0"] = round(float(foot_z0), 4)
            home["shoulders"] = [d.xpos[b].round(4).tolist() for b in L["shoulder_bodies"]]
        home_z_grid = home_q_grid = home_q_poses = None
        if cfg.g1_home_z or cfg.g1_eval_z > 0 or cfg.g1_home_pose:
            # smooth warm-started IK table from z=0.30 down to z=0.15 in 1 cm steps for per-world start heights
            home_z_grid = np.linspace(0.15, 0.30, 16, dtype=np.float32)
            arm_dofs = {s: [int(m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)])
                            for n in g1.arm_joints(s)] for s in g1.SIDES}
            arm_qadr = {s: [int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)])
                            for n in g1.arm_joints(s)] for s in g1.SIDES}
            sides_ik = ("left",) if cfg.g1_hands == "left" else g1.SIDES

            def _build_z_table(rolls, y_abs=0.24, tol=0.05):
                tbl = np.zeros((len(home_z_grid), len(L["base_q"])), np.float32)
                d_z = mujoco.MjData(m)
                d_z.qpos[:] = pose0
                Rs = {s: g1.palm_orient(s, rolls[s]) for s in g1.SIDES}
                if cfg.g1_elbow_down:
                    # Seed from natural elbow-down posture and sweep bottom-up (0.15 -> 0.30) so every height stays
                    # cleanly elbow-down with 0 mm IK error and zero inverted overhead branch contamination.
                    for s in sides_ik:
                        wr0 = (1.40 - float(rolls[s])) if s == "left" else -(1.40 - float(rolls[s]))
                        d_z.qpos[arm_qadr[s]] = [0.0, 0.25 if s == "left" else -0.25, 0.0, -0.30,
                                                 float(np.clip(wr0, -1.5, 1.5)), 0.0, 0.0]
                    mujoco.mj_forward(m, d_z)
                    order = range(len(home_z_grid))
                else:
                    order = range(len(home_z_grid) - 1, -1, -1)
                for idx in order:
                    z_val = float(home_z_grid[idx])
                    for s_i, s in enumerate(sides_ik):
                        yy = y_abs if s == "left" else -y_abs
                        tgt_p = np.array([home_base[s][0], yy, z_val], float)
                        q_arm = bimanual.ik(m, d_z, arm_dofs[s], L["palm_sites"][s_i], tgt_p, Rs[s], iters=120 if cfg.g1_elbow_down else 100)
                        d_z.qpos[arm_qadr[s]] = q_arm
                    mujoco.mj_forward(m, d_z)
                    for s_i, s in enumerate(sides_ik):
                        yy = y_abs if s == "left" else -y_abs
                        e_z = float(np.linalg.norm(d_z.site_xpos[L["palm_sites"][s_i]]
                                                   - np.array([home_base[s][0], yy, z_val])))
                        assert e_z < tol, f"IK table rolls={rolls} z={z_val:.2f} {s}: err={e_z:.3f} m"
                    tbl[idx] = d_z.qpos[L["base_q"]]
                return tbl

            home_q_grid = _build_z_table({"left": 0.0, "right": 0.0}, y_abs=0.24, tol=0.05)
            if cfg.g1_home_pose in ("palm_in", "palm_in_all"):
                pi = math.pi
                specs = [
                    ({"left": 0.0, "right": 0.0}, 0.24),                 # 0: palm_down (flat objects)
                    ({"left": 0.5 * pi, "right": 0.5 * pi}, 0.26),       # 1: palms-inward / thumbs-up (human neutral)
                ]
                home_q_poses = np.stack([_build_z_table(r, y_abs=y, tol=0.09) for r, y in specs], axis=0)
            elif cfg.g1_home_pose == "varieties":
                pi = math.pi
                specs = [
                    ({"left": 0.0, "right": 0.0}, 0.24),                 # 0: palm_down
                    ({"left": 0.5 * pi, "right": 0.5 * pi}, 0.26),       # 1: palms-inward (thumbs up)
                    ({"left": 0.72 * pi, "right": 0.72 * pi}, 0.26),     # 2: cupped ~40 deg upward (under-scoop)
                    ({"left": 0.78 * pi, "right": 0.35 * pi}, 0.26),     # 3: asym left support-cup + right top/side
                    ({"left": 0.35 * pi, "right": 0.78 * pi}, 0.26),     # 4: asym right support-cup + left top/side
                ]
                home_q_poses = np.stack([_build_z_table(r, y_abs=y, tol=0.09) for r, y in specs], axis=0)
        if cfg.g1_hands == "left":                     # the parked hand: all of it behind the table's near edge
            rb = geom.body_subtree(m, ("right_wrist_roll_link",))
            home["park_max_x"] = float(d.xpos[sorted(rb), 0].max())
            assert home["park_max_x"] < -g1.TABLE["half_x"] - 0.01, f"the parked right hand reaches the table: {home}"
        qlo, qhi = np.full(m.nq, -np.inf, np.float32), np.full(m.nq, np.inf, np.float32)
        for j in range(m.njnt):
            if m.jnt_limited[j]:
                qlo[m.jnt_qposadr[j]], qhi[m.jnt_qposadr[j]] = m.jnt_range[j]
        fingers = np.array([a for a in L["hand_q"] if a not in set(L["base_q"].tolist()) and a not in set(L["leg_q"].tolist())], np.int32)
        arm_noise_q = L["base_q"][:7] if cfg.g1_hands == "left" else L["base_q"]
        leg_q_offset = np.zeros(len(L["hand_q"]), np.float32)
        if len(L["leg_q"]):
            hq_pos = {int(a): i for i, a in enumerate(L["hand_q"])}
            for qa in L["leg_q"]:
                leg_q_offset[hq_pos[int(qa)]] = pose0[int(qa)]
        kp = (0.75 * np.array([0.141, 0.03025, 0.0271]) * KP_P2P).astype(np.float32)   # Play2Perfect's fixed keypoints
        P = self.pool
        blk, inert = scene.p2p_block(P, self.p2p_g)
        from . import p2p_objects
        pool = dict(P=P, blk=blk, inert=inert, rest_z=P["rest_z"].astype(np.float32), scale=P["scale"].astype(np.float32),
                    kp_obs=(0.75 * p2p_objects.OBJECT_BASE_SIZE * P["scale"][:, None, :] * KP_P2P[None]).astype(np.float32),
                    kp_scaled=False, cache={}, r_reward=P["r_reward"].astype(np.float32),
                    kind=np.eye(len(tho.KINDS), dtype=np.float32)[P["kind"]])
        home_midair_q = None
        if cfg.g1_midair_p > 0 and cfg.g1_hands != "left":
            # 3 MuJoCo-verified collision-free mid-air start poses (0.0 mm torso/hand penetration, clears all pool objects):
            # 0: wide symmetric palm_in at (+0.05, +-0.22, 0.25) for wide objects (rest_z >= 0.06)
            # 1: left palm_up cradle at (+0.05, +0.18, 0.22) + right palm_in poised at (+0.05, -0.22, 0.26)
            # 2: right palm_up cradle at (+0.05, -0.18, 0.22) + left palm_in poised at (+0.05, +0.22, 0.26)
            pi = math.pi
            mid_specs = [
                ({"left": (0.05, 0.22, 0.25), "right": (0.05, -0.22, 0.25)},
                 {"left": g1.palm_orient("left", 0.5 * pi), "right": g1.palm_orient("right", 0.5 * pi)}),
                ({"left": (0.05, 0.18, 0.22), "right": (0.05, -0.22, 0.26)},
                 {"left": g1.palm_orient("left", pi), "right": g1.palm_orient("right", 0.5 * pi)}),
                ({"left": (0.05, 0.22, 0.26), "right": (0.05, -0.18, 0.22)},
                 {"left": g1.palm_orient("left", 0.5 * pi), "right": g1.palm_orient("right", pi)}),
            ]
            mid_qs = []
            for p_tgt, R_tgt in mid_specs:
                d_m = mujoco.MjData(m)
                d_m.qpos[:] = pose0
                g1.home(m, d_m, p_tgt, palm_R=R_tgt, iters=120, elbow_down=cfg.g1_elbow_down)
                for side in g1.SIDES:
                    sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, g1.palm_site(side))
                    err = float(np.linalg.norm(d_m.site_xpos[sid] - np.asarray(p_tgt[side])))
                    assert err < 0.05, f"g1_midair_p IK failed for {side} at {p_tgt[side]}: err={err:.3f} m"
                mid_qs.append(d_m.qpos[L["base_q"]].astype(np.float32))
            home_midair_q = np.stack(mid_qs, axis=0)
        self._c = dict(L=L, site0=np.zeros(3, np.float32), clear=None, palm_normal=palm_R0[0], palm_R0=palm_R0, lo=lo,
                       hi=hi, dscale=dscale, fabs=fabs, labs=labs, leg_q0=leg_q0, leg_scale=leg_scale,
                       leg_q_offset=leg_q_offset, z_stand=z_stand, arm_v=arm_v, arm_w=None, fing_v=fing_v, pose0=pose0,
                       qlo=qlo, qhi=qhi, fingers=fingers, arm_noise_q=arm_noise_q, kp=kp,
                       tips=np.zeros((1, 10), np.float32), rest_z=None, home=home, home_z_grid=home_z_grid,
                       home_q_grid=home_q_grid, home_q_poses=home_q_poses, home_midair_q=home_midair_q, read=L["read"],
                       pair_tip=None, sizes=None, models=None, pool=pool, socket=None)
        return self._c

    def tool_in_palm(self, env, F, s):
        raise NotImplementedError("task.robot=g1: no single palm")

    def _out(self, p):
        out_y = max(OUT_Y, float(self.cfg.g1_table_half_y) + 0.25)
        return ((jnp.abs(p[:, 0]) > OUT_X) | (jnp.abs(p[:, 1]) > out_y) | (p[:, 2] > OUT_Z) | (p[:, 2] < -OUT_FALL))

    # ------------------------------------------------------------------ starts and goals: the bank
    def _chain_index(self, gseed, xp=jnp):
        """The world's chain of its object: training (gseed >= 0) one of the first n_train, the evaluator (gseed < 0)
        one of the last n_eval."""
        i = gseed.astype(xp.int32)
        return xp.where(gseed < 0, self.n_train + (-1 - i) % self.n_eval, i % self.n_train)

    def _bank(self, a, k):
        b = self.goal_bank
        oid = jax.lax.stop_gradient(a["oid"]).astype(jnp.int32)
        j = self._chain_index(jax.lax.stop_gradient(a["gseed"]))
        k = jnp.clip(jnp.asarray(k).astype(jnp.int32), 0, b["pos"].shape[2] - 1)
        pos = jnp.asarray(b["pos"])[oid, j, k].astype(F32)
        return pos, quat_mat(jnp.asarray(b["quat"])[oid, j, k].astype(F32))

    def bank_goal(self, gseed, k):
        raise NotImplementedError("task.robot=g1: goals by object (G1Play._bank)")

    def _start(self, a):
        """The object's start (position (B, 3), quaternion (B, 4)) of the world's chain, 1 mm above the table."""
        b = self.goal_bank
        oid = jax.lax.stop_gradient(a["oid"]).astype(jnp.int32)
        j = self._chain_index(jax.lax.stop_gradient(a["gseed"]))
        p = jnp.asarray(b["start_pos"])[oid, j].astype(F32) + jnp.asarray([0.0, 0.0, 1e-3], F32)
        q = jnp.asarray(b["start_quat"])[oid, j].astype(F32)
        return p, q / norm(q)[:, None]

    def _bank_zone(self, a, k):
        b = self.goal_bank
        oid = jax.lax.stop_gradient(a["oid"]).astype(jnp.int32)
        j = self._chain_index(jax.lax.stop_gradient(a["gseed"]))
        k = jnp.clip(jnp.asarray(k).astype(jnp.int32), 0, b["zone"].shape[2] - 1)
        return jnp.asarray(b["zone"])[oid, j, k].astype(F32)

    def _goal_fields(self, a):
        z0 = jnp.zeros_like(a["gseed"])
        gpos, Rg = self._bank(a, z0)
        kp = jnp.asarray(self.consts_cached()["kp"])
        gkp = gpos[:, None, :] + mv(Rg[:, None], kp[None])
        B = gpos.shape[0]
        out = {"goal_pos": gpos, "goal_R": Rg.reshape(B, 9), "goal_kp": gkp.reshape(B, 12)}
        if self.cfg.g1_handover_reach == "zone" or self.cfg.w_ho_reach > 0:
            out["goal_zone"] = self._bank_zone(a, z0)
        return out

    def consts_cached(self):
        assert self._c is not None, "consts() first"
        return self._c

    @staticmethod
    def _arm_pose_for_z(c, zh, pose_idx=None):
        """(B, 14) arm joint targets linearly interpolated from consts' IK height grid (z in [0.15, 0.30])."""
        zg = jnp.asarray(c["home_z_grid"])
        z = jnp.clip(zh, zg[0], zg[-1])
        t = (z - zg[0]) / (zg[1] - zg[0])
        i0 = jnp.clip(jnp.floor(t).astype(jnp.int32), 0, len(c["home_z_grid"]) - 2)
        f = (t - i0)[:, None]
        if pose_idx is not None and c.get("home_q_poses") is not None:
            qp = jnp.asarray(c["home_q_poses"])
            return (1.0 - f) * qp[pose_idx, i0] + f * qp[pose_idx, i0 + 1]
        qg = jnp.asarray(c["home_q_grid"])
        return (1.0 - f) * qg[i0] + f * qg[i0 + 1]

    def _reset_home_z(self, c, rnd, oid, B):
        """(B,) per-world palm start height from cfg.g1_home_z ('tool:lo[,hi]' or 'auto:clear[,hi]')."""
        mode, _, spec = self.cfg.g1_home_z.partition(":")
        vals = [float(x) for x in spec.split(",") if x]
        if mode == "tool":
            is_tool = jnp.asarray(c["pool"]["P"]["kind"] == tho.KINDS.index("tool"))[oid]
            lo_t = vals[0]
            hi_t = vals[1] if len(vals) > 1 else lo_t
            zt = rnd.uniform((B,), lo_t, hi_t) if hi_t > lo_t else jnp.full((B,), lo_t, F32)
            return jnp.where(is_tool, zt, 0.30)
        if mode == "uni":
            lo_z = vals[0]
            hi_z = vals[1] if len(vals) > 1 else lo_z
            return rnd.uniform((B,), lo_z, hi_z) if hi_z > lo_z else jnp.full((B,), lo_z, F32)
        if mode == "auto":
            clear = vals[0]
            rz = jnp.asarray(c["pool"]["rest_z"])[oid]
            z_lo = jnp.clip(2.0 * rz + clear, 0.15, 0.30)
            if len(vals) > 1 and vals[1] > 0.15:
                z_hi = jnp.maximum(z_lo, jnp.full((B,), vals[1], F32))
                return z_lo + rnd.uniform((B,), 0.0, 1.0) * (z_hi - z_lo)
            return z_lo
        raise ValueError(f"task.g1_home_z={self.cfg.g1_home_z!r}: expected 'tool:...' or 'auto:...'")

    def reset(self, env, rnd, B):
        c, cfg = self.consts(env), self.cfg
        L = c["L"]
        N = len(c["pool"]["rest_z"])
        oid_probs = getattr(self, "_oid_probs_live", None)
        if oid_probs is not None:
            cdf = jnp.cumsum(oid_probs)
            cdf = cdf / jnp.maximum(cdf[-1], 1e-12)
            u = rnd.uniform((B,), 0.0, 1.0)
            oid = jnp.clip(jnp.sum(u[:, None] >= cdf[None, :-1], axis=-1), 0, N - 1).astype(jnp.int32)
        else:
            oid = (jnp.arange(B) + jnp.floor(rnd.uniform((), 0.0, N)).astype(jnp.int32)) % N
        q = jnp.broadcast_to(jnp.asarray(c["pose0"]), (B, env.nq))
        if cfg.g1_home_z or cfg.g1_home_pose:
            zh = self._reset_home_z(c, rnd, oid, B) if cfg.g1_home_z else jnp.full((B,), 0.30, F32)
            pidx = None
            if cfg.g1_home_pose == "palm_in":
                rz = jnp.asarray(c["pool"]["rest_z"])[oid]
                pidx = jnp.where(rz >= 0.06, 1, 0).astype(jnp.int32)
            elif cfg.g1_home_pose == "palm_in_all":
                pidx = jnp.ones((B,), jnp.int32)
            elif cfg.g1_home_pose == "varieties":
                n_p = c["home_q_poses"].shape[0]
                rz = jnp.asarray(c["pool"]["rest_z"])[oid]
                # Geometric guard: thin objects on table (rest_z < 6 cm) use palm_down/palm_in (0..1);
                # taller objects (rest_z >= 6 cm) use all 5 varieties (including cupped-up & asymmetric)
                n_use = jnp.where(rz >= 0.06, float(n_p), 2.0)
                pidx = jnp.floor(rnd.uniform((B,), 0.0, 1.0) * n_use).astype(jnp.int32)
            q = q.at[:, jnp.asarray(L["base_q"])].set(self._arm_pose_for_z(c, zh, pose_idx=pidx))
        fm, am = np.zeros(env.nq, np.float32), np.zeros(env.nq, np.float32)
        fm[c["fingers"]] = 1.0
        am[c["arm_noise_q"]] = 1.0
        noise = rnd.uniform((B, env.nq), -cfg.reset_joint_noise, cfg.reset_joint_noise)
        q = jnp.clip(q + noise * jnp.asarray(fm), jnp.asarray(c["qlo"]), jnp.asarray(c["qhi"]))
        an = rnd.uniform((B, env.nq), -cfg.reset_arm_noise, cfg.reset_arm_noise)
        q = jnp.clip(q + an * jnp.asarray(am), jnp.asarray(c["qlo"]), jnp.asarray(c["qhi"]))
        zero = jnp.zeros((B,), F32)
        extra = {"oid": oid.astype(F32), "since": zero, "goals": zero, "near": zero, "tol": zero - 1.0, "gema": zero - 1.0,
                 "clk": zero, "gseed": rnd.uniform((B,), 0.0, 2.0 ** 24)}
        p0, q0 = self._start(extra)
        rest_start = jnp.maximum(p0[:, 2] - 1e-4, 1e-3)
        gfields = self._goal_fields(extra)
        if cfg.g1_midair_p > 0 and c.get("home_midair_q") is not None:
            is_mid = rnd.uniform((B,), 0.0, 1.0) < float(cfg.g1_midair_p)
            rz = jnp.asarray(c["pool"]["rest_z"])[oid]
            side_r = rnd.uniform((B,), 0.0, 1.0) < 0.5
            mid_idx = jnp.where(rz >= 0.06, 0, jnp.where(side_r, 1, 2)).astype(jnp.int32)
            q_mid_arm = jnp.asarray(c["home_midair_q"])[mid_idx]
            q = q.at[:, jnp.asarray(L["base_q"])].set(
                jnp.where(is_mid[:, None], q_mid_arm, q[:, jnp.asarray(L["base_q"])]))
            p_mid = jnp.where(
                (mid_idx == 0)[:, None],
                jnp.broadcast_to(jnp.asarray([0.05, 0.0, 0.25], F32), (B, 3)),
                jnp.stack([jnp.full((B,), 0.05, F32),
                           jnp.where(mid_idx == 1, 0.18, -0.18),
                           0.22 + 0.05 + rz], -1))
            # Align tool handle roughly along +x (small yaw jitter +-30 deg) so long tools don't swing into the opposite hand
            yaw = jnp.where(mid_idx == 0, rnd.uniform((B,), -math.pi, math.pi),
                            rnd.uniform((B,), -math.pi / 6.0, math.pi / 6.0))
            q_mid = jnp.stack([jnp.cos(0.5 * yaw), zero, zero, jnp.sin(0.5 * yaw)], -1)
            p0 = jnp.where(is_mid[:, None], p_mid, p0)
            q0 = jnp.where(is_mid[:, None], q_mid, q0)
        a = L["obj_q"]
        q = q.at[:, a:a + 3].set(p0).at[:, a + 3:a + 7].set(q0)
        tgt = jnp.clip(q @ jnp.asarray(c["read"]).T, jnp.asarray(c["lo"]), jnp.asarray(c["hi"]))
        aux = {"tgt": tgt, **gfields, "goal_angle": zero, "tipc": jnp.zeros((B, len(L["tip_bodies"])), F32),
               "hold": zero, "succ": zero, "lifted": zero, "regrasp": zero,
               "rest_z": rest_start, **extra}
        if cfg.w_band > 0 or cfg.grip_r0 > 0:
            aux["hforce"] = zero
        if cfg.critic_extra == "contact":
            aux["sforce"] = jnp.zeros((B, 2), F32)
        return q, jnp.zeros((B, env.nv), F32), aux

    def bank_start(self, env, s, a):
        """The evaluator's start: the object at the start of the chain its seed (a["gseed"] < 0) picks, and its first
        goal (s: the env state after reset; env: the engine task)."""
        ts = s.ts
        c = self.consts(env)
        L = c["L"]
        o = L["obj_q"]
        p0, q0 = self._start(a)
        qpos = ts.qpos.at[:, o:o + 3].set(p0).at[:, o + 3:o + 7].set(q0)
        aux = {**a, **self._goal_fields(a), "rest_z": jnp.maximum(p0[:, 2] - 1e-4, 1e-3)}
        # Always reset arms & targets to clean eval start pose so g1_midair_p / varieties / g1_home_z never leak into eval
        if c.get("home_q_grid") is not None:
            eval_z = float(self.cfg.g1_eval_z) if self.cfg.g1_eval_z > 0 else 0.30
            zh = jnp.full((qpos.shape[0],), eval_z, F32)
            pidx = None
            if self.cfg.g1_home_pose == "palm_in":
                rz = jnp.asarray(c["pool"]["rest_z"])[aux["oid"].astype(jnp.int32)]
                pidx = jnp.where(rz >= 0.06, 1, 0).astype(jnp.int32)
            elif self.cfg.g1_home_pose == "palm_in_all":
                pidx = jnp.ones((qpos.shape[0],), jnp.int32)
            qpos = qpos.at[:, jnp.asarray(L["base_q"])].set(self._arm_pose_for_z(c, zh, pose_idx=pidx))
        elif self.cfg.g1_midair_p > 0:
            qpos = qpos.at[:, jnp.asarray(L["base_q"])].set(jnp.asarray(c["pose0"])[jnp.asarray(L["base_q"])])
        aux["tgt"] = jnp.clip(qpos @ jnp.asarray(c["read"]).T, jnp.asarray(c["lo"]), jnp.asarray(c["hi"]))
        ts2 = ts._replace(qpos=qpos, aux=aux)
        return s._replace(ts=env._attach(ts2))

    def eval_rows(self, m):
        """The evaluator's G1 rows: goals and lifted share per episode by object kind, handover goals reached per episode
        (a goal in one hand's own zone after one in the other's), from its records m (goals, lifted, oid, gseed)."""
        P, g = self.pool, m["goals"]
        oid = m["oid"].astype(int)
        out = {}
        for i, name in enumerate(tho.KINDS):
            s = P["kind"][oid] == i
            if s.any():
                out[f"goals_{name}"] = float(np.mean(g[s]))
                if "lifted" in m:
                    out[f"lifted_{name}"] = float(np.mean(m["lifted"][s] > 0))
        j = np.asarray(self._chain_index(np.asarray(m["gseed"]), np))
        k = np.clip(g.astype(int), 0, self.hand_cum.shape[2] - 1)
        h = self.hand_cum[oid, j, k]
        out["handovers_per_episode"] = float(np.mean(h))
        tool = P["kind"][oid] == tho.KINDS.index("tool")
        if tool.any():
            out["handovers_per_tool_episode"] = float(np.mean(h[tool]))
        if "real_ho" in m:
            rh = m["real_ho"]
            out["real_handovers_per_episode"] = float(np.mean(rh))
            if tool.any():
                out["real_handovers_per_tool_episode"] = float(np.mean(rh[tool]))
        return out

    # ------------------------------------------------------------------ observation and reward
    def obs(self, env, s, F, seen=None):
        """Play2Perfect's actor list (HandPlay.obs, obs_set = p2p) with palm pose, fingertips and keypoints per hand
        (left, then right), and the object's kind (one-hot over two_hand_objects.KINDS). With g1_base=free, spatial
        features are expressed in the gravity-aligned pelvis heading frame and pelvis IMU + table pose are appended."""
        assert seen is None, "task.robot=g1: no delayed or noisy object pose (task.delay_obj, noise_obj_*)"
        c = self.consts(env)
        L = c["L"]
        op, oR = self.obj_pose(env, F)
        palms = [F.site_xpos(si) for si in L["palm_sites"]]
        if self.cfg.obs_barrier:
            op, oR, palms = jax.lax.optimization_barrier((op, oR, palms))
        oid = s.aux["oid"].astype(jnp.int32)
        ko = jnp.asarray(c["pool"]["kp_obs"])[oid]
        Rg = s.aux["goal_R"].reshape(-1, 3, 3)
        k_obj = op[:, None, :] + mv(oR[:, None], ko)
        k_goal = s.aux["goal_pos"][:, None, :] + mv(Rg[:, None], ko)
        tips = self.tips(env, F)
        B = op.shape[0]
        ov = L["obj_v"]
        free = L["root_q"] is not None
        if free:
            from .so3 import quat_mul
            p_pel = F.xpos[:, L["pelvis_body"]]
            R_pel = F.xmat[:, L["pelvis_body"]]
            R_tor = F.xmat[:, L["torso_body"]]
            Rh, sy, cy = heading_mat(R_pel)
            Rh_T = jnp.swapaxes(Rh, -1, -2)
            half_y = 0.5 * jnp.arctan2(sy, cy)
            zero_ = jnp.zeros_like(half_y)
            q_yinv = jnp.stack([jnp.cos(half_y), zero_, zero_, -jnp.sin(half_y)], -1)
            q_obj_h = quat_mul(q_yinv, self._obj_quat(L, s, oR))
            if self.cfg.quat_sign == "positive":
                q_obj_h = q_obj_h * jnp.where(q_obj_h[:, :1] < 0, -1.0, 1.0)
            palms_h = [mtv(Rh, p - p_pel) for p in palms]
            palm_rot_h = [self._palm_quat(c, mm(Rh_T, F.site_xmat(si)), c["palm_R0"][h])[:, [1, 2, 3, 0]]
                          for h, si in enumerate(L["palm_sites"])]
            tips_h = [mtv(Rh[:, None], tips[:, 5 * h:5 * h + 5] - p[:, None]).reshape(B, 15)
                      for h, p in enumerate(palms)]
            kp_palm_h = [mtv(Rh[:, None], k_obj - p[:, None]).reshape(B, 12) for p in palms]
            kp_goal_h = mtv(Rh[:, None], k_obj - k_goal).reshape(B, 12)
            rv = L["root_v"]
            pel_w = 0.5 * s.qvel[:, rv + 3:rv + 6]
            pel_g = -R_pel[:, 2, :]
            tor_g = -R_tor[:, 2, :]
            tbl_rel = mtv(Rh, -p_pel)
            tbl_h = jnp.concatenate([tbl_rel, -sy[:, None], cy[:, None]], -1)
            d = {"joint_pos": s.qpos[:, jnp.asarray(L["hand_q"])] - jnp.asarray(c["leg_q_offset"]),
                 "joint_vel": s.qvel[:, jnp.asarray(L["hand_v"])],
                 "prev_action_targets": s.aux["tgt"] - jnp.asarray(c["leg_q0"]),
                 "palm_pos": jnp.concatenate(palms_h, -1),
                 "palm_rot": jnp.concatenate(palm_rot_h, -1),
                 "object_rot": q_obj_h[:, [1, 2, 3, 0]],
                 "fingertip_pos_rel_palm": jnp.concatenate(tips_h, -1),
                 "keypoints_rel_palm": jnp.concatenate(kp_palm_h, -1),
                 "keypoints_rel_goal": kp_goal_h,
                 "object_scales": jnp.asarray(c["pool"]["scale"])[oid],
                 "pelvis_ang_vel": pel_w,
                 "pelvis_gravity": pel_g,
                 "torso_gravity": tor_g,
                 "table_rel_h": tbl_h}
        else:
            d = {"joint_pos": s.qpos[:, jnp.asarray(L["hand_q"])], "joint_vel": s.qvel[:, jnp.asarray(L["hand_v"])],
                 "prev_action_targets": s.aux["tgt"], "palm_pos": jnp.concatenate(palms, -1),
                 "palm_rot": jnp.concatenate([self._palm_quat(c, F.site_xmat(si), c["palm_R0"][h])[:, [1, 2, 3, 0]]
                                              for h, si in enumerate(L["palm_sites"])], -1),
                 "object_rot": self._obj_quat(L, s, oR)[:, [1, 2, 3, 0]],
                 "fingertip_pos_rel_palm": jnp.concatenate([(tips[:, 5 * h:5 * h + 5] - p[:, None]).reshape(B, 15)
                                                            for h, p in enumerate(palms)], -1),
                 "keypoints_rel_palm": jnp.concatenate([(k_obj - p[:, None]).reshape(B, 12) for p in palms], -1),
                 "keypoints_rel_goal": (k_obj - k_goal).reshape(B, 12),
                 "object_scales": jnp.asarray(c["pool"]["scale"])[oid]}
        if self.cfg.g1_obs_kind:
            d["object_kind"] = jnp.asarray(c["pool"]["kind"])[oid]
        if self.cfg.obs_objvel:
            v_lin, v_ang = s.qvel[:, ov:ov + 3], 0.1 * s.qvel[:, ov + 3:ov + 6]
            if free:
                v_lin, v_ang = mtv(Rh, v_lin), mtv(Rh, v_ang)
            d["object_vel"] = jnp.concatenate([v_lin, v_ang], -1)
        if self.cfg.effort_hist == 0:
            if self.cfg.obs_effort:
                d["servo_effort"] = self._finger_load(env, c, s)
            if self.cfg.obs_arm_effort:
                d["arm_effort"] = self._servo_effort_obs(env, c, s, fingers=False, arm=True)
        if self.cfg.obs_mass:
            d["object_mass"] = jnp.log(jnp.asarray(c["pool"]["inert"])[oid, :1] / 0.1)
        if self.cfg.obs_barrier:
            d = dict(zip(d, jax.lax.optimization_barrier(tuple(d.values()))))
        return d

    def _hand_reach_dists(self, env, s2, F, op):
        """(B, 2) per-hand mean reach distance (m) for (left, right) across five fingertips and palm."""
        c = self.consts(env)
        L = c["L"]
        palms = jnp.stack([F.site_xpos(si) for si in L["palm_sites"]], 1)           # (B, 2, 3)
        B = op.shape[0]
        rt = self.cfg.reach_to
        if rt in ("surface", "inset"):
            ins = self.cfg.reach_inset if rt == "inset" else 0.0
            dt = self.tip_gaps(env, s2, F, inset=ins).reshape(B, 2, 5)
            dp = self.surface_dist(env, s2, F, palms, inset=ins)
            return (jnp.sum(dt, -1) + dp) / 6.0
        if rt == "kind":
            dts = self.tip_gaps(env, s2, F).reshape(B, 2, 5)
            dps = self.surface_dist(env, s2, F, palms)
            ds = (jnp.sum(dts, -1) + dps) / 6.0
            dtc = norm(self.tips(env, F) - op[:, None, :]).reshape(B, 2, 5)
            dpc = norm(palms - op[:, None, :])
            dc = (jnp.sum(dtc, -1) + dpc) / 6.0
            is_tool = jnp.asarray(c["pool"]["P"]["kind"] == tho.KINDS.index("tool"))[
                jax.lax.stop_gradient(s2.aux["oid"]).astype(jnp.int32)]
            return jnp.where(is_tool[:, None], dc, ds)
        dt = norm(self.tips(env, F) - op[:, None, :]).reshape(B, 2, 5)
        dp = norm(palms - op[:, None, :])
        return (jnp.sum(dt, -1) + dp) / 6.0

    def _reach_dist(self, env, s2, F, op, lift=None, sg_aux=None):
        """The closer hand's reach distance (m): per hand the mean over its five fingertips and palm (task.reach_to),
        the smaller of the two (only the left with g1_hands=left). With g1_handover_reach, while lifted blends 0.5*min +
        0.5*d_target toward the receiving hand for exclusive-zone goals."""
        d = self._hand_reach_dists(env, s2, F, op)
        if self.cfg.g1_hands == "left":
            return d[:, 0]
        d_min = jnp.min(d, -1)
        if self.cfg.g1_reach_far > 0:
            w_far = self.cfg.g1_reach_far
            d_min = (1.0 - w_far) * d_min + w_far * jnp.max(d, -1)
        hr = self.cfg.g1_handover_reach
        if hr and lift is not None and sg_aux is not None:
            if hr == "zone":
                gz = sg_aux["goal_zone"]
                d_tgt = jnp.where(gz == 1.0, d[:, 0], jnp.where(gz == 2.0, d[:, 1], d_min))
            else:
                gy = sg_aux["goal_pos"][:, 1]
                d_tgt = jnp.where(gy > 0.15, d[:, 0], jnp.where(gy < -0.15, d[:, 1], d_min))
            w = 0.5 * jax.lax.stop_gradient(lift)
            return (1.0 - w) * d_min + w * d_tgt
        return d_min

    def _ho_reach_term(self, env, s2, F, op, gate, sg_aux):
        """Standalone lifted receiving-hand reach reward: pulls the receiving hand onto the object for exclusive-zone
        goals (goal_zone 1=left, 2=right) independent of reach_hold. Blends tight (ho_reach_scale) + wide (0.40 m)
        tanh so an idle hand 40-50 cm away still receives a strong approach gradient."""
        if self.cfg.g1_hands == "left" or sg_aux is None or "goal_zone" not in sg_aux:
            return None
        d = self._hand_reach_dists(env, s2, F, op)
        gz = sg_aux["goal_zone"]
        is_excl = ((gz == 1.0) | (gz == 2.0)).astype(F32)
        d_recv = jnp.where(gz == 1.0, d[:, 0], d[:, 1])
        s = 0.5 * (1.0 - jnp.tanh(d_recv / self.cfg.ho_reach_scale)) + 0.5 * (1.0 - jnp.tanh(d_recv / 0.40))
        return self.cfg.w_ho_reach * gate * is_excl * s

    def _biomech_reach_term(self, env, s2, F, op, lift, gate, sg_aux):
        """General Diedrichsen-OFC biomechanical reach (zero goal_zone, zero ho_reach, zero g1_reach_far):
        weights left/right hands smoothly by softmax(-||ref - shoulder_h|| / T) where ref blends from
        object pos (pickup) to goal pos (delivery/handover). Per-hand hold decay only attenuates a hand
        that is already close to the lifted object, so an idle goal-side hand keeps full approach gradient."""
        cfg = self.cfg
        d = self._hand_reach_dists(env, s2, F, op)                                  # (B, 2)
        if cfg.g1_hands == "left":
            w = jnp.broadcast_to(jnp.asarray([1.0, 0.0], F32), d.shape)
        else:
            L = self.consts(env)["L"]
            if L["root_q"] is not None:
                sh = jax.lax.stop_gradient(jnp.stack([F.xpos[:, b] for b in L["shoulder_bodies"]], 1))  # (B, 2, 3)
                g = jax.lax.stop_gradient(gate)[:, None]
                ref = (1.0 - g) * jax.lax.stop_gradient(op) + g * sg_aux["goal_pos"]    # (B, 3)
                r_sh = norm(ref[:, None, :] - sh)                                       # (B, 2)
            else:
                from . import g1_goals as gg
                sh = jnp.asarray([gg.SHOULDER["left"], gg.SHOULDER["right"]], F32)      # (2, 3)
                g = jax.lax.stop_gradient(gate)[:, None]
                ref = (1.0 - g) * jax.lax.stop_gradient(op) + g * sg_aux["goal_pos"]    # (B, 3)
                r_sh = norm(ref[:, None, :] - sh[None, :, :])                           # (B, 2)
            w = jax.nn.softmax(-r_sh / float(cfg.g1_reach_temp), axis=-1)
        if cfg.rew_kernel == "rational":
            s = 1.0 / (1.0 + d / 0.08)
        elif cfg.reach_wide > 0:
            s = 0.5 * (1.0 - jnp.tanh(d / 0.08)) + 0.5 * (1.0 - jnp.tanh(d / cfg.reach_wide))
        else:
            s = 1.0 - jnp.tanh(d / 0.08)
        # Only decay reach_hold on a hand that is already close to the lifted object
        close_h = jnp.exp(-((jax.lax.stop_gradient(d) / 0.08) ** 2))
        rw_h = cfg.w_reach * (1.0 - (1.0 - cfg.reach_hold) * jax.lax.stop_gradient(lift)[:, None] * close_h)
        return jnp.sum(w * rw_h * s, axis=-1)

    def _kp_radius(self, env, s, p):
        """The object's own radius (two_hand_objects r_reward): a ball's radius, a box's largest half extent, half a
        tool's handle (clamped below by task.g1_kp_r_min when > 0 so short tools keep strong rotational gradient)."""
        r = jnp.asarray(self.consts(env)["pool"]["r_reward"])[jax.lax.stop_gradient(s.aux["oid"]).astype(jnp.int32)]
        return jnp.maximum(r, self.cfg.g1_kp_r_min) if self.cfg.g1_kp_r_min > 0 else r

    def fall_state(self, env, s, F):
        """(dz, tilt) of the free pelvis relative to standing pose; (0, 0) for welded base."""
        c = self.consts(env)
        L = c["L"]
        if L["root_q"] is None:
            z = jnp.zeros(s.qpos.shape[:1], F32)
            return z, z
        pz = F.xpos[:, L["pelvis_body"], 2]
        gz = -F.xmat[:, L["pelvis_body"], 2, 2]
        return pz - float(c["z_stand"]), jnp.abs(gz + 1.0)

    def terminated(self, env, s, F):
        out = super().terminated(env, s, F)
        if self.cfg.g1_base == "free":
            dz, tilt = self.fall_state(env, s, F)
            fall = (jnp.abs(dz) > float(self.cfg.g1_fall_height)) | (tilt > float(self.cfg.g1_fall_tilt))
            out = out | fall
        return out
