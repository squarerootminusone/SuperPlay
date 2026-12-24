"""The reduced play task on NablaEngine: a Shadow hand on a servo base picks a cube up from the table and brings it to
a goal pose (a lift plus a rotation of a set angle about a random axis), in the style of Play2Perfect's play stage with
one goal per episode.

HandPlay is the task definition (a nablaengine.envs Spec: reset, observation, reward, termination) and HandTask the
engine wrapper (a nablaengine.envs Task whose action is a change of the servo targets). Both are JAX only.
"""
import math

import jax
import jax.numpy as jnp
import numpy as np
from nablaengine.envs.dmc import Spec
from nablaengine.envs.env import Task as EngineTask, TaskState

from . import geom, scene

F32 = jnp.float32
KP = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], np.float32)   # keypoint directions (a tetrahedron)
def mat2quat(R):
    """(B, 3, 3) rotation matrices -> (B, 4) unit quaternions w x y z with w >= 0 (Shepperd's method)."""
    t = R[:, 0, 0] + R[:, 1, 1] + R[:, 2, 2]
    cands = jnp.stack([
        jnp.stack([1 + t, R[:, 2, 1] - R[:, 1, 2], R[:, 0, 2] - R[:, 2, 0], R[:, 1, 0] - R[:, 0, 1]], -1),
        jnp.stack([R[:, 2, 1] - R[:, 1, 2], 1 + R[:, 0, 0] - R[:, 1, 1] - R[:, 2, 2], R[:, 0, 1] + R[:, 1, 0],
                   R[:, 0, 2] + R[:, 2, 0]], -1),
        jnp.stack([R[:, 0, 2] - R[:, 2, 0], R[:, 0, 1] + R[:, 1, 0], 1 - R[:, 0, 0] + R[:, 1, 1] - R[:, 2, 2],
                   R[:, 1, 2] + R[:, 2, 1]], -1),
        jnp.stack([R[:, 1, 0] - R[:, 0, 1], R[:, 0, 2] + R[:, 2, 0], R[:, 1, 2] + R[:, 2, 1],
                   1 - R[:, 0, 0] - R[:, 1, 1] + R[:, 2, 2]], -1)], 1)          # (B, 4 candidates, 4)
    k = jnp.argmax(jnp.stack([t, R[:, 0, 0], R[:, 1, 1], R[:, 2, 2]], -1), -1)
    q = jnp.take_along_axis(cands, k[:, None, None], 1)[:, 0]
    q = q / jnp.linalg.norm(q, axis=-1, keepdims=True)
    return q * jnp.where(q[:, :1] < 0, -1.0, 1.0)


KP_P2P = np.array([[1, 1, 1], [1, 1, -1], [-1, -1, 1], [-1, -1, -1]], np.float32)   # Play2Perfect's KEYPOINT_CORNERS
# Play2Perfect's goal volume (play_env_cfg.ResetCfg target_volume_mins/maxs: x +-0.35, y +-0.2, z 0.6-0.95 with the robot at
# +y and the table top at 0.53), turned to this scene (the arm along -x) and measured from the table top
P2P_VOL_LO, P2P_VOL_HI = (-0.2, -0.35, 0.07), (0.2, 0.35, 0.42)
P2P_DELTA_M, P2P_DELTA_DEG, P2P_MAX_GOALS = 0.1, 90.0, 50
IIWA_SHOULDER_Z = 0.36                                 # height of the arm's joint 2 above its base, m
GOAL_DRAWS = 24                                        # candidates per goal with task.goal_reach / goal_clear
P2P_FALL = 0.43                                        # task.table = p2p: the episode ends this far below the table top (P2P: object z < 0.1, top at 0.53)
P2P_BOX_Y = 0.6                                        # goals = p2p: the workspace's half width in y (goals reach 0.35)


def quat_mat(q):
    """Rotation matrices of quaternions (w x y z, normalised here); of normal samples: uniformly random rotations."""
    q = q / norm(q)[:, None]
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return jnp.stack([jnp.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
                      jnp.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
                      jnp.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)], -2)


def norm(x, axis=-1):
    return jnp.sqrt(jnp.sum(x * x, axis) + 1e-10)



# Small rotations as multiply-and-sum: XLA fuses these with their neighbours, while an einsum or @ on 3x3 blocks
# becomes a matrix-product kernel of its own (thousands of launches per training update).
def mv(R, v):
    """R @ v over the last two / last axis, broadcasting the leading ones."""
    return jnp.sum(R * v[..., None, :], -1)


def mtv(R, v):
    """R^T @ v."""
    return jnp.sum(R * v[..., :, None], -2)


def mm(A, B):
    """A @ B of (..., 3, 3) blocks."""
    return jnp.sum(A[..., :, :, None] * B[..., None, :, :], -2)

def rodrigues(axis, angle):
    """Rotation matrices (B, 3, 3) of angle (B,) about unit axis (B, 3)."""
    x, y, z = axis[:, 0], axis[:, 1], axis[:, 2]
    o = jnp.zeros_like(x)
    K = jnp.stack([jnp.stack([o, -z, y], -1), jnp.stack([z, o, -x], -1), jnp.stack([-y, x, o], -1)], -2)
    s, c = jnp.sin(angle)[:, None, None], jnp.cos(angle)[:, None, None]
    return jnp.eye(3, dtype=F32) + s * K + (1 - c) * mm(K, K)


def quat_mul(p, q):
    """Hamilton products (..., 4) of quaternions (w, x, y, z)."""
    w1, v1, w2, v2 = p[..., :1], p[..., 1:], q[..., :1], q[..., 1:]
    return jnp.concatenate([w1 * w2 - jnp.sum(v1 * v2, -1, keepdims=True), w1 * v2 + w2 * v1 + jnp.cross(v1, v2)], -1)


def quat_exp(th):
    """The unit quaternions (..., 4) of rotation vectors th (..., 3), by series in |th/2|^2: smooth at zero to every
    order (a substep turns the object by well under 0.1 rad, where the series is exact to float precision)."""
    x = 0.25 * jnp.sum(th * th, -1, keepdims=True)
    c = 1.0 - x / 2 + x * x / 24 - x ** 3 / 720
    s = 1.0 - x / 6 + x * x / 120 - x ** 3 / 5040
    return jnp.concatenate([c, 0.5 * s * th], -1)


BALL_GOALS = ("catch", "toss", "wall", "juggle")


class HandPlay(Spec):
    domain, task = "handplay", "cube"
    max_reward = None
    contacts = True

    def __init__(self, cfg):
        self.cfg = cfg
        self.control_dt, self.time_limit = float(cfg.control_dt), float(cfg.episode_s)
        if cfg.goals in BALL_GOALS:
            self.max_reward = max(float(cfg.w_reach + cfg.w_launch + cfg.w_calm + cfg.w_wrap + cfg.w_up), 1.0)
        else:
            self.max_reward = (float(cfg.w_reach + cfg.w_lift + cfg.w_goal + cfg.w_bonus + cfg.w_goal_wide) if cfg.reward == "levels"
                               else max(float(cfg.w_near), 1.0))
        # cfg.sizes: several boxes in one build, each world with its own (the engine's per-world object size and
        # inertia). The scene then has a cube of the largest half extent, which bounds every world's box.
        self.sizes = scene.parse_sizes(cfg.sizes) if cfg.sizes else None
        box = dict(half=cfg.half, shape=cfg.shape, half_y=cfg.half_y, half_z=cfg.half_z)
        # cfg.objects: Play2Perfect's object pool, each world with one (the engine's per-world object geoms and inertia)
        self.goal_bank = None
        if getattr(cfg, "p2p_goal_bank", ""):
            from pathlib import Path
            z = np.load(Path(__file__).resolve().parent / "data" / cfg.p2p_goal_bank)
            self.goal_bank = (z["pos"].astype(np.float32), z["quat"].astype(np.float32))       # (chains, 51, 3 | 4)
        self.pool = None
        if cfg.objects == "p2p":
            from handplay import p2p_objects
            assert not cfg.sizes and not cfg.obj_first, "task.objects: not with task.sizes or obj_first"
            # task.cone=elliptic: per-world parameters with the elliptic cone need NablaEngine m20 or later (older builds refuse)
            assert cfg.inertia == "body", "task.objects: each world's inertia through body_inertial (task.inertia=body)"
            assert cfg.invweight in ("per_world", "per_world_mass"), (
                "task.objects=p2p: task.invweight=per_world (or per_world_mass); with 'model' every world's contact "
                "weights come from the build body's placeholder inertial")
            self.pool = p2p_objects.pool(per_type=cfg.obj_per_type, cylinders=cfg.obj_cyl,
                                         types=p2p_objects.TYPES if cfg.obj_cuboids else p2p_objects.P2P_TYPES)
            if cfg.obj_mass == "real":
                p2p_objects.real_mass(self.pool)
            if cfg.obj_mass_scale != 1.0:
                for k in ("mass", "inertia"):
                    self.pool[k] = self.pool[k] * cfg.obj_mass_scale
            self.p2p_b = dict(scene.p2p_bounds(self.pool), capsule=cfg.obj_capsule)
            self.p2p_g = scene.p2p_geoms(self.p2p_b)
            box = dict(half=cfg.half, shape="p2p", p2p=self.p2p_b)
        if self.sizes is not None:
            assert cfg.shape == "box" and not cfg.obj_first, "task.sizes: boxes only, not with the world model"
            # the scene's box: a cube (its inertial frame is then the body frame) of the largest half extent, or
            # with inertia=fixed of half cfg.half, whose inertia every world then has
            box = dict(half=float(cfg.half if cfg.inertia == "fixed" else self.sizes.max()), shape="box")
        self.lpeg = None
        if cfg.shape == "lpeg":                        # the L-peg (scene.lpeg_body) and, with goals=socket, its socket
            v = [float(x) * 1e-3 for x in cfg.lpeg.split(",")]
            assert len(v) == 4 and min(v) > 0, "task.lpeg: four positive sizes in mm"
            assert not cfg.sizes and not cfg.objects, "task.shape=lpeg: not with task.sizes or task.objects"
            self.lpeg = dict(la=v[0], w=v[1], lb=v[2], h=v[3])
            box = {**box, "lpeg": self.lpeg}
        assert (cfg.goals == "socket") == (cfg.shape == "lpeg"), "task.goals=socket and task.shape=lpeg go together"
        self.compose_kw = dict(timestep=cfg.timestep, mass=cfg.mass, mu=cfg.mu, self_collide=cfg.self_collide, self_pairs=cfg.self_pairs, self_margin=cfg.self_margin, hand_shapes=cfg.hand_shapes,
                               hand_contact=cfg.hand_solimp + (";" + cfg.hand_solref if cfg.hand_solref else ""),
                               self_contact=cfg.self_solimp, hand_margin=cfg.hand_margin, hand_pad=cfg.hand_pad, obj_first=cfg.obj_first,
                               arm=cfg.arm, arm_x=cfg.arm_x, arm_z=cfg.arm_z, cone=cfg.cone,
                               obj_solimp=cfg.obj_solimp + (";" + cfg.obj_solref if cfg.obj_solref or cfg.obj_solmix else "") + (f";{cfg.obj_solmix:g}" if cfg.obj_solmix else ""), hand=cfg.hand, arm_table=cfg.arm_table,
                               nativeccd=cfg.nativeccd, **box)
        self._kd = None                                # the arm's dampings where task.arm_damping_ratio sets them
        self.xml = geom.patch_option(self._servo(self._table(scene.compose(**self.compose_kw))),
                                     cfg.ccd_tol, cfg.ccd_iters, cfg.impratio)
        self._c = None

    def params(self):
        """The engine's per-world parameters of a build with several box sizes, else None."""
        from nablaengine.params import PhysicsParams
        if self.pool is not None:
            b = self.p2p_b
            mx = {"obj_handle": b["box"], "obj_hcyl": (b["cyl"] or (0, 0)) + (0.0,), "obj_head": b["head"]}
            pm = {"obj_handle": 0.0, "obj_hcyl": 0.0, "obj_head": b["head_x"]}
            push = self.cfg.push_force > 0 or self.cfg.push_torque > 0
            assert not (self.cfg.push_decay > 0 and (self.cfg.push_force > 5 or self.cfg.push_torque > 0.5)), \
                "task.push_decay > 0 with a one-step push's size (Play2Perfect's 16.7 N/kg, 1.67 N m/kg): set task.push_decay=0"
            return PhysicsParams(("object_size", "body_inertial") + (("xfrc",) if push else ()), size_geom=self.p2p_g,
                                 object_size_max=tuple(tuple(mx[g][:3]) for g in self.p2p_g),
                                 object_pos_max=tuple(pm[g] for g in self.p2p_g), inertial_bodies=("obj",),
                                 xfrc_bodies=("obj",) if push else (), invweight0=self.cfg.invweight)
        assert not (self.cfg.push_force or self.cfg.push_torque), "task.push_*: needs task.objects=p2p"
        if self.sizes is None:
            return None
        mode = self.cfg.inertia                        # how each world gets its box's inertia (HandplayConfig.inertia)
        extra = {"body": ("body_inertial",), "torso": ("torso_inertia",), "fixed": ()}[mode]
        return PhysicsParams(("object_size",) + extra, size_geom="obj",
                             inertial_bodies=("obj",) if mode == "body" else (),
                             object_size_max=tuple(float(x) for x in self.sizes.max(0)),
                             invweight0=self.cfg.invweight)

    def source(self):
        return self.xml, {}

    def visual_xml(self):
        """The same scene with visual meshes (the Sharpa's and the arm's), for drawing only."""
        return self._servo(self._table(scene.compose(**self.compose_kw, visual=True)))

    def arm_joints(self):
        """The arm's joint names in servo order (HandTask._arm_consts)."""
        return scene.ARM_JOINTS

    def hand_roots(self):
        """The hands' root bodies: the finger chains end there (HandTask.finger_servos, hand_force)."""
        return ("rh_palm",) if self.cfg.hand == "shadow" else ("left_hand_C_MC",)

    def arm_d(self):
        """task.arm_d as seven numbers, None where empty."""
        v = [float(x) for x in self.cfg.arm_d.split(",")] if self.cfg.arm_d else None
        assert v is None or (len(v) == 7 and min(v) > 0), "task.arm_d: seven positive numbers"
        return v

    def _arm_pose(self):
        return scene.P2P_ARM_POSE if self.cfg.arm_pose == "p2p" else None

    def _table(self, xml):
        if self.cfg.mu_rest > 0:
            assert self.cfg.hand == "sharpa", "task.mu_rest: needs task.hand=sharpa"
            xml = scene.set_friction(xml, self.cfg.mu_rest, self.cfg.mu_tip)
        xml = scene.p2p_table(xml) if self.cfg.table == "p2p" else xml
        if self.cfg.tip_pad:
            assert self.cfg.hand == "sharpa", "task.tip_pad: needs task.hand=sharpa"
            xml = scene.set_tip_pad(xml, [float(x) for x in self.cfg.tip_pad.replace(";", ",").split(",")])
        if self.cfg.obj_condim != 3:
            xml = scene.set_obj_condim(xml, self.cfg.obj_condim, self.cfg.obj_torsion)
        if self.cfg.goals == "socket":
            c = self.cfg
            xml = scene.add_socket(xml, self.lpeg, c.socket_clear, c.socket_depth, c.socket_wall, (c.socket_x, c.socket_y),
                                   c.mu_rest if c.mu_rest > 0 else c.mu, c.arm_table)
        if self.cfg.goals == "wall":
            c = self.cfg
            xml = scene.add_wall(xml, c.wall_x, c.wall_e, c.wall_tc, mu=0.6, arm_table=c.arm_table)
        return xml

    def _out(self, p):
        """(B,) 1 where the object at p (B, 3) has left the workspace."""
        if self.cfg.goals in BALL_GOALS:
            x_hi = max(0.50, self.cfg.wall_x + 0.10) if self.cfg.goals == "wall" else 0.45
            return ((p[:, 0] < -0.45) | (p[:, 0] > x_hi) | (jnp.abs(p[:, 1]) > 0.45)
                    | (p[:, 2] > 1.50) | (p[:, 2] <= self.cfg.half + 0.012))
        y = P2P_BOX_Y if self.cfg.goals == "p2p" else 0.4
        low = P2P_FALL if self.cfg.table == "p2p" else 0.05
        return (jnp.abs(p[:, 0]) > 0.4) | (jnp.abs(p[:, 1]) > y) | (p[:, 2] > 0.7) | (p[:, 2] < -low)

    def arm_set(self, key):
        """A per-joint arm setting (arm_kp, arm_kd, arm_effort, arm_d) as seven numbers, None where empty."""
        v = getattr(self.cfg, key)
        if not v:
            return None
        v = [float(x) for x in v.replace(" ", "").split(",")]
        assert len(v) == 7 and min(v) > 0, f"task.{key}: seven positive numbers"
        return v

    def arm_gains(self):
        """The arm servos' gains and dampings (two lists of seven) as the scene has them."""
        if self.cfg.arm_servo == "menagerie":
            return [2000.0] * 7, [200.0] * 7
        return (self.arm_set("arm_kp") or list(scene.P2P_ARM_KP)), (self._kd or list(scene.P2P_ARM_KD))

    def _servo(self, xml):
        if self.cfg.finger_kp_scale != 1.0:
            xml = scene.scale_finger_servo(xml, self.cfg.finger_kp_scale)
        ratio = self.cfg.arm_damping_ratio
        if self.cfg.arm_servo == "menagerie":
            assert ratio == 0 and self.cfg.arm_torque == "p2p", "task.arm_damping_ratio, arm_torque: need task.arm_servo=p2p"
            assert not (self.cfg.arm_kp or self.cfg.arm_kd or self.cfg.arm_effort), "task.arm_kp...: need arm_servo=p2p"
            return xml
        assert self.cfg.arm, "task.arm_servo: needs task.arm"
        if ratio > 0 and self._kd is None:
            I = scene.arm_inertia(xml, 0.5 * (self.cfg.hand_z_lo + self.cfg.hand_z_hi), self._arm_pose())[0]
            self._kd = [round(float(2 * ratio * np.sqrt(k * i)), 4) for k, i in zip(self.arm_set("arm_kp") or scene.P2P_ARM_KP, np.diag(I))]
            n = self.cfg.arm_damping_joints
            assert n <= 7, "task.arm_damping_joints: the arm has 7 joints"
            self._kd[n:] = scene.P2P_ARM_KD[n:]
        if self.cfg.arm_kd:
            assert ratio == 0, "task.arm_kd: not with task.arm_damping_ratio"
            self._kd = self.arm_set("arm_kd")
        effort = self.arm_set("arm_effort") or (scene.REAL_ARM_EFFORT if self.cfg.arm_torque == "real" else None)
        return scene.p2p_arm_servo(xml, self._kd, effort, self.arm_set("arm_kp"))

    def notes(self, task):
        hand = (["Shadow hand with capsule fingertips; forearm, wrist and knuckle hubs do not collide"]
                if self.cfg.hand == "shadow" else
                ["Play2Perfect's left Sharpa hand, one box or capsule per link (tools/sharpa_mjcf.py)"])
        arm = ["KUKA iiwa 14, gravity compensated, " + ("links 3-7 touch the table" if self.cfg.arm_table
               else "without contacts")] if self.cfg.arm else []
        return hand + arm

    # ------------------------------------------------------------------ constants
    def consts(self, env):
        if self._c is not None:
            return self._c
        import mujoco
        m, cfg = env.original, self.cfg
        assert m.nq == env.nq and m.nv == env.nv and m.nu == env.nu, "the converted model changed the state layout"
        L = scene.layout(m)
        site0, site_mat = scene.rest(m, L)
        lo, hi = np.array(m.actuator_ctrlrange, np.float32).T
        dscale = np.full(m.nu, cfg.d_fing, np.float32)
        if L["arm"]:
            dscale[L["base_act"]] = self.arm_set("arm_d") or cfg.d_arm
        else:
            dscale[L["base_act"][:3]] = cfg.d_lin
            dscale[L["base_act"][3:]] = cfg.d_rot
        dscale[[i for i, n in enumerate(L["names"]) if n.startswith("pad")]] = 0.0   # the Sharpa's inert pad servo
        arm_v = fing_v = None                          # joint-speed penalty: the arm's and the fingers' velocity entries
        if cfg.w_vel_arm > 0 or cfg.w_vel_hand > 0:
            assert L["arm"], "task.w_vel_arm, w_vel_hand: need task.arm"
            arm_v = np.array([m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)]
                              for n in scene.ARM_JOINTS], np.int32)
            fing_v = np.array([a for a in L["hand_v"] if a not in set(arm_v.tolist())], np.int32)
            assert len(arm_v) == 7 and len(fing_v) == len(L["hand_v"]) - 7
        assert cfg.finger_action == "absolute" or (cfg.force_cap <= 0 and cfg.finger_cap_deg <= 0 and cfg.grip_ctrl <= 0), \
            "task.force_cap, finger_cap_deg, grip_ctrl: act on absolute finger targets only (finger_action=absolute)"
        arm_w = None
        if cfg.w_vel_arm_j:
            arm_w = np.array([float(x) for x in cfg.w_vel_arm_j.split(",")], np.float32)
            assert len(arm_w) == 7 and (arm_w >= 0).all() and cfg.w_vel_arm > 0, "task.w_vel_arm_j: 7 weights >= 0, with w_vel_arm > 0"
        fabs = np.zeros(m.nu, bool)                    # finger_action = absolute: every servo but the arm's or base's
        if cfg.finger_action == "absolute":            # and the pad's
            fabs[:] = dscale > 0
            fabs[L["base_act"]] = False
            assert fabs.any() and np.all(hi[fabs] > lo[fabs]), "finger_action = absolute: a finger servo without a range"
        pose0 = scene.pose0(m, L)
        qlo, qhi = np.full(m.nq, -np.inf, np.float32), np.full(m.nq, np.inf, np.float32)
        for j in range(m.njnt):
            a = int(m.jnt_qposadr[j])
            if m.jnt_limited[j]:
                qlo[a], qhi[a] = m.jnt_range[j]
        home = None
        cup = None
        if cfg.goals in BALL_GOALS:
            assert L["arm"] and L["hand"] == "sharpa" and cfg.shape == "sphere", \
                "goals in catch/toss/wall: needs arm=iiwa14, hand=sharpa, shape=sphere"
            cup = scene.settle_cup(m, L, x=cfg.cup_x, z=cfg.cup_z, half=cfg.half)
            pose0 = cup["q_cup"].copy()
            site0 = cup["palm_p"].copy()
            site_mat = cup["palm_R"].copy()
            home = cup["home"]
        elif L["arm"]:                                 # the palm above the table centre, palm down, as without an arm
            site0 = np.array([0.0, 0.0, 0.5 * (cfg.hand_z_lo + cfg.hand_z_hi)])
            site_mat = scene.palm_down()
            q, ep, er = scene.arm_home(m, L, pose0, site0, site_mat, self._arm_pose())
            assert ep < 2e-3 and er < 2e-2, f"no arm pose reaches the start: {ep:.4f} m, {er:.4f} rad"
            pose0[L["base_q"]] = q
            home = dict(q=q.tolist(), pos_err=ep, rot_err=er)
        fingers = np.array([a for a in L["hand_q"] if a not in set(L["base_q"].tolist())], np.int32)
        tips = np.zeros((1, 5), np.float32)            # filled at the first step (needs the engine's pair list)
        # rest_z: the object's centre height at rest (one size); with several sizes it is each world's aux["rest_z"]
        rest_z = (None if self.sizes is not None or self.pool is not None
                  else self.lpeg["h"] / 2 if self.lpeg is not None
                  else float(scene.obj_geom(cfg.shape, cfg.half, cfg.half_y, cfg.half_z)[1]))
        kp = (cfg.kp_len or cfg.half * cfg.kp_scale) * KP
        socket = None
        if cfg.goals == "socket":                      # the inserted pose (upright, as the socket) and the one above it
            ins = np.array([cfg.socket_x, cfg.socket_y, rest_z], np.float32)
            pre = ins + np.array([0.0, 0.0, cfg.socket_pre], np.float32)
            socket = dict(in_pos=ins, pre_pos=pre, in_kp=(ins[None] + kp).astype(np.float32),
                          pre_kp=(pre[None] + kp).astype(np.float32))
        pool = None
        if self.pool is not None:                      # Play2Perfect: reward keypoints of a fixed size (its fixed_size
            from handplay import p2p_objects           # x keypoint_scale / 2), observed keypoints of the object's scale
            kp = (0.75 * np.array([0.141, 0.03025, 0.0271]) * KP_P2P).astype(np.float32)
            blk, inert = scene.p2p_block(self.pool, self.p2p_g)
            P = self.pool
            pool = dict(P=P, blk=blk, inert=inert, rest_z=P["rest_z"].astype(np.float32),
                        scale=P["scale"].astype(np.float32),
                        kp_obs=(0.75 * p2p_objects.OBJECT_BASE_SIZE * P["scale"][:, None, :] * KP_P2P[None]).astype(np.float32),
                        kp_scaled=cfg.obj_kp_reward == "scaled",
                        cache={})
        models = None if self.sizes is None else scene.sized_models(m, self.sizes, cfg.mass, cfg.inertia != "fixed")
        clear = None
        if cfg.reset_clear > 0:
            assert L["arm"] and self.pool is not None and L["hand"] == "sharpa", \
                "task.reset_clear: the Sharpa on the arm with Play2Perfect's objects"
            clear = self._clear_geometry(m)
        self._c = dict(L=L, site0=site0.astype(np.float32), clear=clear, palm_normal=site_mat, lo=lo, hi=hi, dscale=dscale, fabs=fabs, arm_v=arm_v, arm_w=arm_w, fing_v=fing_v,
                       pose0=pose0, qlo=qlo, qhi=qhi, fingers=fingers, kp=kp, tips=tips, rest_z=rest_z,
                       home=home, cup=cup, read=L["read"], pair_tip=None, sizes=self.sizes, models=models, pool=pool,
                       socket=socket)
        return self._c

    def pair_tip(self, env):
        """(npair + 1, K): 1 where the pair joins fingertip k and the object (the last row is the empty slot)."""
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

    # ------------------------------------------------------------------ geometry
    def obj_pose(self, env, F):
        b = self.consts(env)["L"]["obj_body"]
        return F.xpos[:, b], F.xmat[:, b]

    def kp_world(self, env, oid):
        """(B, 4, 3) reward keypoint offsets per world (task.obj_kp_reward=scaled: the object's), or None: c["kp"]."""
        pool = self.consts(env)["pool"]
        if pool is None or not pool["kp_scaled"]:
            return None
        return jnp.asarray(pool["kp_obs"])[jax.lax.stop_gradient(oid).astype(jnp.int32)]

    def obj_kp(self, env, F, s=None):
        p, R = self.obj_pose(env, F)
        ko = self.kp_world(env, s.aux["oid"]) if s is not None and "oid" in s.aux else None
        if ko is not None:
            return p[:, None, :] + mv(R[:, None], ko)
        assert self.consts(env)["pool"] is None or not self.consts(env)["pool"]["kp_scaled"], "obj_kp: the state's oid"
        return p[:, None, :] + mv(R[:, None], jnp.asarray(self.consts(env)["kp"])[None])

    def tips(self, env, F):
        L = self.consts(env)["L"]
        offs = L.get("tip_offsets")
        if offs is not None:
            return jnp.stack([F.xpos[:, b] + mv(F.xmat[:, b], jnp.asarray(offs[k]))
                              for k, b in enumerate(L["tip_bodies"])], 1)
        off = jnp.asarray(L["tip_offset"])
        return jnp.stack([F.xpos[:, b] + mv(F.xmat[:, b], off) for b in L["tip_bodies"]], 1)

    def errors(self, env, s, F):
        """Per world: mean and max keypoint distance to the goal, position error (m), rotation error (rad)."""
        kp = self.obj_kp(env, F, s)
        d = norm(kp - s.aux["goal_kp"].reshape(-1, 4, 3))
        p, R = self.obj_pose(env, F)
        Rg = s.aux["goal_R"].reshape(-1, 3, 3)
        tr = jnp.sum(R * Rg, (1, 2))
        ang = jnp.arccos(jnp.clip((tr - 1.0) * 0.5, -1.0 + 1e-6, 1.0 - 1e-6))
        return d.mean(-1), d.max(-1), norm(p - s.aux["goal_pos"]), ang

    # ------------------------------------------------------------------ Spec interface
    def _clear_geometry(self, m):
        """task.reset_clear: the hand's enclosing shapes (scene.sharpa_enclosing) as points with radii in their bodies' frames (capsules: 7 points
        along the axis; boxes: a 3x3x3 grid of radius 0, and the box itself for the object's corners), and per pool
        object its handle and head as boxes in the object's frame (a lying cylinder or capsule by its bounding box)."""
        import mujoco
        sh = scene.sharpa_enclosing()
        pts, pb, pr, boxes = [], [], [], []
        for name, s in sh.items():
            b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, name)
            assert b >= 0, name
            if s["type"] == "capsule":
                a, e = np.array(s["fromto"][:3]), np.array(s["fromto"][3:])
                for t in np.linspace(0.0, 1.0, 7):
                    pts.append(a + t * (e - a))
                    pb.append(b)
                    pr.append(s["size"][0])
            else:
                R = np.zeros(9)
                mujoco.mju_quat2Mat(R, np.asarray(s["quat"], float))
                R = R.reshape(3, 3)
                h, c0 = np.asarray(s["size"]), np.asarray(s["pos"])
                for u in np.stack(np.meshgrid(*[[-1.0, 0.0, 1.0]] * 3, indexing="ij"), -1).reshape(-1, 3):
                    pts.append(c0 + R @ (h * u))
                    pb.append(b)
                    pr.append(0.0)
                boxes.append((b, c0, R, h))
        P = self.pool
        cap = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "obj_hcyl")
        cap = cap >= 0 and m.geom_type[cap] == mujoco.mjtGeom.mjGEOM_CAPSULE
        r, hl = P["cyl_size"][:, 0], P["cyl_size"][:, 1]
        hcyl = np.stack([hl + (r if cap else 0.0), r, r], 1)
        handle = np.where(P["cyl"][:, None], hcyl, P["box"])
        N = len(handle)
        cen = np.stack([np.zeros((N, 3)), np.stack([P["head_x"], np.zeros(N), np.zeros(N)], 1)], 1)
        half = np.stack([handle, P["head"]], 1)
        on = np.stack([np.ones(N, bool), P["head_on"].astype(bool)], 1)
        f = lambda x: np.asarray(x, np.float32)
        return dict(pts=f(pts), pb=np.array(pb, np.int32), pr=f(pr), boxes=[(b, f(c0), f(R), f(h)) for b, c0, R, h in boxes],
                    cen=f(cen), half=f(half), on=on)

    def _clear_pick(self, env, c, q, oxy, yaw, rest, oid):
        """The first of the K candidate placements (oxy (K, B, 2), yaw (K, B)) that keeps task.reset_clear between the
        hand at q (B, nq) and the object (the first one when none does): (B, 2), (B,)."""
        cl, gap = c["clear"], self.cfg.reset_clear
        Fr = env.kin.fk(env.o, q)
        xpos, xmat = Fr.xpos, Fr.xmat                  # (B, nbody, 3), (B, nbody, 3, 3)
        pb = cl["pb"]
        X = xpos[:, pb] + jnp.einsum("bnij,nj->bni", xmat[:, pb], jnp.asarray(cl["pts"]))      # (B, Np, 3)
        K = oxy.shape[0]
        opos = jnp.concatenate([oxy, jnp.broadcast_to(rest[None, :, None] + 1e-3, (K,) + rest.shape + (1,))], -1)
        cs, sn = jnp.cos(yaw)[..., None], jnp.sin(yaw)[..., None]
        d = X[None] - opos[:, :, None, :]                                                        # (K, B, Np, 3)
        xo = jnp.stack([cs * d[..., 0] + sn * d[..., 1], -sn * d[..., 0] + cs * d[..., 1], d[..., 2]], -1)
        cen, half = jnp.asarray(cl["cen"])[oid], jnp.asarray(cl["half"])[oid]                     # (B, 2, 3)
        on = jnp.asarray(cl["on"])[oid]                                                            # (B, 2)
        rel = jnp.abs(xo[:, :, :, None, :] - cen[None, :, None]) - half[None, :, None]           # (K, B, Np, 2, 3)
        out = jnp.sqrt(jnp.sum(jnp.maximum(rel, 0.0) ** 2, -1))                                  # (K, B, Np, 2)
        bad = jnp.any((out < jnp.asarray(cl["pr"])[None, None, :, None] + gap) & on[None, :, None, :], (2, 3))
        sg = np.stack(np.meshgrid(*[[-1.0, 1.0]] * 3, indexing="ij"), -1).reshape(-1, 3).astype(np.float32)
        co = cen[:, :, None, :] + half[:, :, None, :] * sg[None, None]                             # (B, 2, 8, 3)
        cw = jnp.stack([cs[..., None] * co[None, ..., 0] - sn[..., None] * co[None, ..., 1],
                        sn[..., None] * co[None, ..., 0] + cs[..., None] * co[None, ..., 1],
                        jnp.broadcast_to(co[None, ..., 2], (K,) + co.shape[:-1])], -1) + opos[:, :, None, None, :]
        for b, c0, R, h in cl["boxes"]:                 # the object's corners inside the palm's or pinky_MC's box
            Cw = xpos[:, b] + jnp.einsum("bij,j->bi", xmat[:, b], jnp.asarray(c0))                # (B, 3)
            Rw = jnp.einsum("bij,jk->bik", xmat[:, b], jnp.asarray(R))                            # (B, 3, 3)
            loc = jnp.einsum("kbpcj,bji->kbpci", cw - Cw[None, :, None, None, :], Rw)            # (K, B, 2, 8, 3)
            inside = jnp.all(jnp.abs(loc) <= jnp.asarray(h) + gap, -1) & on[None, :, :, None]
            bad = bad | jnp.any(inside, (2, 3))
        k = jnp.argmax(~bad, 0)                                                                    # (B,)
        B = oxy.shape[1]
        return oxy[k, jnp.arange(B)], yaw[k, jnp.arange(B)]

    def _reset_ball(self, env, rnd, B):
        """Reset for goals in ('catch', 'toss', 'wall') from palm-up cupped starts."""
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
        # Exact palm pose after arm/finger noise so the ball starts aligned with the actual palm
        Fr = env.kin.fk(env.o, q)
        palm_p = Fr.site_xpos(L["palm_site"])
        palm_R = Fr.site_xmat(L["palm_site"])
        ball_local = jnp.asarray(cup["ball_local"], F32)
        cup_p = palm_p + mv(palm_R, jnp.broadcast_to(ball_local, (B, 3)))
        oq, ov = L["obj_q"], L["obj_v"]
        v = jnp.zeros((B, env.nv), F32)
        zero = jnp.zeros((B,), F32)
        if is_catch:
            dx = rnd.uniform((B, 2), -cfg.catch_xy, cfg.catch_xy)
            dz = rnd.uniform((B, 1), cfg.catch_z_lo, cfg.catch_z_hi)
            bpos = jnp.concatenate([palm_p[:, :2] + dx, palm_p[:, 2:3] + dz], -1)
            vz = rnd.uniform((B,), cfg.catch_vz_lo, cfg.catch_vz_hi)
            t_f = (vz + jnp.sqrt(jnp.maximum(vz * vz + 2.0 * 9.81 * dz[:, 0], 1e-4))) / 9.81
            land = palm_p[:, :2] + rnd.uniform((B, 2), -0.07, 0.07)
            vxy = jnp.clip((land - bpos[:, :2]) / jnp.maximum(t_f[:, None], 0.15), -cfg.catch_vxy, cfg.catch_vxy)
            v = v.at[:, ov:ov + 2].set(vxy).at[:, ov + 2].set(vz)
            phase = jnp.full((B,), 2.0, F32)
            h_tgt = zero
            apex = jnp.ones((B,), F32)
        else:
            bpos = cup_p + rnd.uniform((B, 3), -0.002, 0.002)
            phase = zero
            h_tgt = (rnd.uniform((B,), cfg.toss_h_lo, cfg.toss_h_hi) if cfg.goals == "toss"
                     else jnp.full((B,), cfg.wall_x, F32))
            apex = zero
        q = q.at[:, oq:oq + 3].set(bpos).at[:, oq + 3].set(1.0).at[:, oq + 4:oq + 7].set(0.0)
        # Servo targets: hold noisy arm pose + settled cup finger preload
        read_q = q @ jnp.asarray(c["read"]).T
        arm_act = jnp.asarray(L["base_act"])
        tgt = jnp.broadcast_to(u_base, (B, env.nu)).at[:, arm_act].set(read_q[:, arm_act])
        tgt = jnp.clip(tgt, jnp.asarray(c["lo"]), jnp.asarray(c["hi"]))
        gpos = (cup_p if is_catch else
                cup_p.at[:, 2].add(h_tgt) if cfg.goals == "toss" else
                jnp.stack([jnp.full((B,), cfg.wall_x - cfg.half, F32), cup_p[:, 1], cup_p[:, 2] + 0.15], -1))
        Rg = jnp.broadcast_to(jnp.eye(3, dtype=F32), (B, 3, 3))
        gkp = gpos[:, None, :] + mv(Rg[:, None], jnp.asarray(c["kp"])[None])
        aux = {
            "tgt": tgt, "goal_pos": gpos, "goal_R": Rg.reshape(B, 9), "goal_kp": gkp.reshape(B, 12),
            "goal_angle": zero, "tipc": jnp.zeros((B, 5), F32), "hold": zero, "succ": zero, "lifted": zero,
            "regrasp": zero, "rest_z": jnp.full((B,), c["rest_z"], F32),
            "phase": phase, "air": zero, "z_rel": palm_p[:, 2], "apex": apex, "best_apex": zero,
            "h_tgt": h_tgt, "wall_hit": zero, "wall_hits": zero, "palm_x0": palm_p[:, 0], "palm_fwd": zero,
            "prev_vx": v[:, ov], "dropped_table": zero, "goals": zero, "gseed": rnd.uniform((B,), 0.0, 2.0 ** 24),
            "just_rel": zero, "just_wall": zero, "just_catch": zero, "in_cup": zero, "catch_apex": zero,
        }
        return q, v, aux

    def reset(self, env, rnd, B):
        if self.cfg.goals in BALL_GOALS:
            assert self.cfg.goals != "juggle", "task.goals=juggle requires task.robot=g1"
            return self._reset_ball(env, rnd, B)
        c, cfg = self.consts(env), self.cfg
        L = c["L"]
        q = jnp.broadcast_to(jnp.asarray(c["pose0"]), (B, env.nq))
        noise = rnd.uniform((B, env.nq), -cfg.reset_joint_noise, cfg.reset_joint_noise)
        fm = np.zeros(env.nq, np.float32)
        fm[c["fingers"]] = 1.0
        q = jnp.clip(q + noise * jnp.asarray(fm), jnp.asarray(c["qlo"]), jnp.asarray(c["qhi"]))
        KC = 8 if c["clear"] is not None else 0        # task.reset_clear: candidate placements, picked after the arm noise
        oxy = (rnd.uniform((KC, B, 2) if KC else (B, 2), -cfg.obj_xy, cfg.obj_xy)
               + jnp.asarray([cfg.obj_x0, cfg.obj_y0], F32))
        yaw = rnd.uniform((KC, B) if KC else (B,), -math.radians(cfg.start_yaw), math.radians(cfg.start_yaw))
        zero = jnp.zeros((B,), F32)
        extra = {}
        if c["pool"] is not None:                       # pool objects in turn along the batch, from a random first one
            N = len(c["pool"]["rest_z"])
            oid = (jnp.arange(B) + jnp.floor(rnd.uniform((), 0.0, N)).astype(jnp.int32)) % N
            rest = jnp.asarray(c["pool"]["rest_z"])[oid]
            extra = {"oid": oid.astype(F32)}
        elif c["sizes"] is None:
            rest = jnp.full((B,), c["rest_z"], F32)
        else:                                          # the sizes in turn along the batch, from a random first one
            K = len(c["sizes"])
            oid = (jnp.arange(B) + jnp.floor(rnd.uniform((), 0.0, K)).astype(jnp.int32)) % K
            size = jnp.asarray(c["sizes"])[oid]
            rest = size[:, 2]
            extra = {"osize": size, "oid": oid.astype(F32)}
        a = L["obj_q"]
        if not KC:
            opos = jnp.concatenate([oxy, rest[:, None] + 1e-3], -1)
            oquat = jnp.stack([jnp.cos(yaw / 2), zero, zero, jnp.sin(yaw / 2)], -1)
            q = q.at[:, a:a + 3].set(opos).at[:, a + 3:a + 7].set(oquat)
        bq = jnp.asarray(L["base_q"])
        if L["arm"]:                                   # the arm near its start pose: the palm within a few cm of it
            an = rnd.uniform((B, len(L["base_q"])), -cfg.reset_arm_noise, cfg.reset_arm_noise)
            q = q.at[:, bq].set(jnp.clip(q[:, bq] + an, jnp.asarray(c["qlo"])[bq], jnp.asarray(c["qhi"])[bq]))
        else:
            site = jnp.concatenate([oxy + rnd.uniform((B, 2), -cfg.hand_xy, cfg.hand_xy),
                                    rnd.uniform((B, 1), cfg.hand_z_lo, cfg.hand_z_hi)], -1)
            base = jnp.concatenate([site - jnp.asarray(c["site0"]), rnd.uniform((B, 3), -0.05, 0.05)], -1)
            q = q.at[:, bq].set(base)
        if KC:                                         # task.reset_clear: the placement, now that the hand is placed
            oxy, yaw = self._clear_pick(env, c, q, oxy, yaw, rest, oid)
            opos = jnp.concatenate([oxy, rest[:, None] + 1e-3], -1)
            oquat = jnp.stack([jnp.cos(yaw / 2), zero, zero, jnp.sin(yaw / 2)], -1)
            q = q.at[:, a:a + 3].set(opos).at[:, a + 3:a + 7].set(oquat)
        tgt = jnp.clip(q @ jnp.asarray(c["read"]).T, jnp.asarray(c["lo"]), jnp.asarray(c["hi"]))
        # goal: a point above the table and the start orientation turned by the goal angle about a random axis
        gpos = jnp.concatenate([rnd.uniform((B, 2), -cfg.goal_xy, cfg.goal_xy),
                                rnd.uniform((B, 1), cfg.goal_z_lo, cfg.goal_z_hi)], -1)
        ax = rnd.normal((B, 3))
        ax = ax / norm(ax)[:, None]
        ang = rnd.uniform((B,), math.radians(cfg.goal_angle_min), math.radians(cfg.goal_angle_max))
        R0 = rodrigues(jnp.broadcast_to(jnp.asarray([0.0, 0.0, 1.0], F32), (B, 3)), yaw)
        Rg = mm(rodrigues(ax, ang), R0)
        if cfg.goals == "p2p":                         # Play2Perfect's first goal: anywhere in its volume, any orientation
            lo, hi = jnp.asarray(P2P_VOL_LO, F32), jnp.asarray(P2P_VOL_HI, F32)
            gpos = lo + (hi - lo) * rnd.uniform((B, 3), 0.0, 1.0)
            Rg = quat_mat(rnd.normal((B, 4)))
            if self._filtered():
                K = GOAL_DRAWS
                gpos, Rg = self._pick_goal(c, lo + (hi - lo) * rnd.uniform((K, B, 3), 0.0, 1.0),
                                           quat_mat(rnd.normal((K * B, 4))).reshape(K, B, 3, 3), extra.get("oid"))
            # since: steps since the last goal; goals: goals reached; near: steps near the goal (in total); tol: the
            # curriculum's tolerance (-1 until the batch gives it); gema: goals per finished episode (moving mean, -1:
            # none yet); clk: steps since the last tightening; gseed: the world's seed for its next goals
            extra = {**extra, "since": zero, "goals": zero, "near": zero, "tol": zero - 1.0, "gema": zero - 1.0,
                     "clk": zero, "gseed": rnd.uniform((B,), 0.0, 2.0 ** 24)}
            if self.goal_bank is not None:
                gpos, Rg = self.bank_goal(extra["gseed"], zero)
            if self._clear_margin() is not None:
                gpos = self.clear_table(env, extra, gpos, Rg)
            if cfg.push_force > 0 or cfg.push_torque > 0:   # each world's chance of a push per step (task.push_p_*)
                lo, hi = math.log(cfg.push_p_lo), math.log(cfg.push_p_hi)
                extra = {**extra, "push_p": jnp.exp(rnd.uniform((B,), lo, hi)), "plift": zero}
                if cfg.push_decay > 0:                 # the lasting push of the last step, force and torque per kg
                    extra = {**extra, "push_w": jnp.zeros((B, 6), F32)}
            if cfg.reward == "p2p":                    # the records of _p2p_records; -1: the next step's own distances
                extra = {**extra, "rec_lift": zero, "rec_kp": zero - 1.0, "rec_tip": jnp.full((B, 5), -1.0, F32)}
        if cfg.goals == "socket":                      # first stage: the peg upright socket_pre above the socket
            gpos = jnp.broadcast_to(jnp.asarray(c["socket"]["pre_pos"]), (B, 3))
            Rg = jnp.broadcast_to(jnp.eye(3, dtype=F32), (B, 3, 3))
            ang = zero
            extra = {**extra, "stage": zero}
        if cfg.w_band > 0 or cfg.grip_r0 > 0:          # the hand-tool normal force of the last step, N (w_band, grip_r0)
            extra = {**extra, "hforce": zero}
        if cfg.w_slip > 0 or cfg.grip_ctrl > 0:        # the tool's keypoints in the palm's frame, last step (w_slip)
            extra = {**extra, "slip_rel": jnp.zeros((B, 12), F32), "slip_ok": zero}
        if cfg.grip_ctrl > 0:                          # the grip layer's force cap per world (share of the limit)
            extra = {**extra, "gc_cap": zero + cfg.grip_ctrl}
        if cfg.w_vib > 0:                              # the tool's 12 point velocities and their last change (w_vib)
            extra = {**extra, "vib_v": jnp.zeros((B, 36), F32), "vib_dv": jnp.zeros((B, 36), F32), "vib_n": zero}
        ko = self.kp_world(env, extra["oid"]) if "oid" in extra else None
        gkp = (gpos[:, None, :] + mv(Rg[:, None], ko) if ko is not None
               else gpos[:, None, :] + mv(Rg[:, None], jnp.asarray(c["kp"])[None]))
        aux = {"tgt": tgt, "goal_pos": gpos, "goal_R": Rg.reshape(B, 9), "goal_kp": gkp.reshape(B, 12),
               "goal_angle": ang, "tipc": jnp.zeros((B, 5), F32), "hold": zero, "succ": zero, "lifted": zero,
               "regrasp": zero, "rest_z": rest, **extra}
        if cfg.jump:                                   # the switch-time term's history (HandTask._step_x)
            M = int(env.info["maxcon"])
            aux.update(jq=jnp.repeat(q[:, None, :], 3, 1), jc_pair=jnp.full((B, M), -1.0, F32),
                       jc_pos=jnp.zeros((B, M, 3), F32), jc_nrm=jnp.zeros((B, M, 3), F32),
                       jc_dist=jnp.zeros((B, M), F32), jc_f=jnp.zeros((B, M, 3), F32))
            if cfg.jump_local or cfg.jump_fine:
                aux["jv"] = jnp.zeros((B, env.nv), F32)
            if cfg.jump_fine:
                aux["jctl"] = tgt
        return q, jnp.zeros((B, env.nv), F32), aux

    @staticmethod
    def _act_cost(c, action):
        """Mean squared action. finger_action = absolute: a finger action is a position, not an effort, so only the
        delta actions (arm or base) count, with the same divisor, which leaves their cost as it was."""
        if not c["fabs"].any():
            return jnp.mean(action ** 2, -1)
        return jnp.sum(jnp.where(jnp.asarray(c["fabs"]), 0.0, action ** 2), -1) / action.shape[-1]

    def _grip_gate(self, c, s, s2, op, rest):
        """(B,) task.grip_r0's weight on the effort cost, no gradient: clip(ln(F / (grip_r0 x need)), 0, 3) times a gate
        rising from 1.5 to 2.5 cm of lift; F the hand-tool normal force at the step's last substep, need = tool mass x
        |tool acceleration over the step + gravity| / grip_mu."""
        cfg, sg = self.cfg, jax.lax.stop_gradient
        assert c["pool"] is not None, "task.grip_r0: needs the object pool (per-world masses)"
        m_obj = jnp.asarray(c["pool"]["inert"])[sg(s2.aux["oid"]).astype(jnp.int32), 0]
        ov = c["L"]["obj_v"]
        acc = (s2.qvel[:, ov:ov + 3] - s.qvel[:, ov:ov + 3]) / cfg.control_dt
        need = m_obj * jnp.linalg.norm(acc + jnp.asarray([0.0, 0.0, 9.81], jnp.float32), axis=-1) / cfg.grip_mu
        ratio = s2.aux["hforce"] / jnp.maximum(cfg.grip_r0 * need, 1e-3)
        up = jnp.clip((op[:, 2] - rest - 0.015) / 0.01, 0.0, 1.0)
        return sg(up * jnp.clip(jnp.log(jnp.maximum(ratio, 1e-6)), 0.0, 3.0))

    def _grip_effort(self, env, c, s2):
        """Mean over the finger actuators of (kp (target - angle) / force limit)^2: how hard the finger servos push."""
        e = self._finger_load(env, c, s2)
        return jnp.mean(e * e, -1)

    def _finger_load(self, env, c, s2):
        """(B, finger actuators) kp (target - angle) / force limit: each finger servo's push over its limit."""
        if c.get("_grip") is None:
            m = env.original
            fm = (np.asarray(c["dscale"]) > 0) & ~np.isin(np.arange(m.nu), c["L"]["base_act"])
            idx = np.nonzero(fm)[0]
            lim = np.where(m.actuator_forcelimited[idx], np.abs(m.actuator_forcerange[idx]).max(-1), 1.0)
            c["_grip"] = (idx, (m.actuator_gainprm[idx, 0] / lim).astype(np.float32))
        idx, k = c["_grip"]
        q = s2.qpos @ jnp.asarray(c["read"]).T
        return (s2.aux["tgt"] - q)[:, jnp.asarray(idx)] * jnp.asarray(k)

    def _speed_cost(self, c, s2):
        """Play2Perfect's joint-speed penalty (its reward_utils.action_penalty: an L1 norm of the joint velocities),
        with the corner at zero rounded (quadratic below 0.05 rad/s) so that its slope is defined at rest."""
        if c["arm_v"] is None:
            return 0.0
        sab = lambda v: jnp.sqrt(v * v + 0.05 ** 2) - 0.05
        va = sab(s2.qvel[:, jnp.asarray(c["arm_v"])])
        arm = jnp.sum(va, -1) * self.cfg.w_vel_arm if c["arm_w"] is None else va @ jnp.asarray(c["arm_w"])
        return (arm
                + self.cfg.w_vel_hand * jnp.sum(sab(s2.qvel[:, jnp.asarray(c["fing_v"])]), -1))

    def tool_in_palm(self, env, F, s):
        """(B, 12) the tool's four keypoints in the palm body's frame."""
        m = env.original
        pb = [m.body(i).name for i in range(m.nbody)].index(self.hand_roots()[0])
        pp, R = F.xpos[:, pb], F.xmat[:, pb]
        kp = self.obj_kp(env, F, s)
        return jnp.einsum("bji,bkj->bki", R, kp - pp[:, None, :]).reshape(kp.shape[0], 12)

    def _after_ball(self, env, s2, tgt, tipc, hand_in, wall_in, table_in):
        """State-machine bookkeeping for goals in ('catch', 'toss', 'wall') (stop-grad)."""
        cfg, c, a = self.cfg, self.consts(env), s2.aux
        L, cup = c["L"], c["cup"]
        sg = jax.lax.stop_gradient
        F = env.frames(s2)
        op = sg(self.obj_pose(env, F)[0])
        v = sg(s2.qvel[:, L["obj_v"]:L["obj_v"] + 3])
        spd = norm(v)
        palm_p = sg(F.site_xpos(L["palm_site"]))
        palm_R = sg(F.site_xmat(L["palm_site"]))
        B = op.shape[0]
        p_cup = palm_p + mv(palm_R, jnp.broadcast_to(jnp.asarray(cup["ball_local"], F32), (B, 3)))
        d_cup = norm(op - p_cup)
        tipc = sg(tipc)
        in_hand = (sg(hand_in) > 0.5) if hand_in is not None else (jnp.sum(tipc, -1) > 0.5)
        t_hit = (sg(table_in) > 0.5) if table_in is not None else jnp.zeros((B,), bool)
        w_hit_con = (sg(wall_in) > 0.5) if wall_in is not None else jnp.zeros((B,), bool)
        dropped = (a["dropped_table"] > 0.5) | t_hit | (op[:, 2] <= cfg.half + 0.012)
        ok = ~dropped

        phase = a["phase"]
        air = a["air"]
        z_rel = a["z_rel"]
        apex = a["apex"]
        best_apex = a["best_apex"]
        h_tgt = a["h_tgt"]
        wall_hit = a["wall_hit"]
        wall_hits = a["wall_hits"]
        palm_x0 = a["palm_x0"]
        palm_fwd = a["palm_fwd"]
        goals = a["goals"]
        zero = jnp.zeros((B,), F32)
        just_rel = zero
        just_wall = zero
        just_catch = zero
        catch_apex = zero

        if cfg.goals == "catch":
            in_cup = ok & in_hand & (d_cup < 0.085) & (spd < 0.45)
            hold = jnp.where(in_cup, a["hold"] + 1.0, 0.0)
            hit = ok & (hold >= cfg.hold_steps) & (a["succ"] < 0.5)
            just_catch = hit.astype(F32)
            goals = goals + just_catch
            succ = jnp.maximum(a["succ"], just_catch)
        elif cfg.goals == "toss":
            p0 = phase < 0.5
            p1 = (phase >= 0.5) & (phase < 1.5)
            p2 = phase >= 1.5
            clear = ok & (~in_hand) & (d_cup > 0.055) & (v[:, 2] > 0.25)
            air_p0 = jnp.where(clear, air + 1.0, 0.0)
            rel = p0 & (air_p0 >= 2.0)
            just_rel = rel.astype(F32)
            z_rel = jnp.where(rel, palm_p[:, 2] + 0.05, z_rel)
            apex = jnp.where(rel, jnp.maximum(op[:, 2] - z_rel, 0.0),
                             jnp.where(p1 | p2, jnp.maximum(apex, op[:, 2] - z_rel), 0.0))
            to_p2 = p1 & (v[:, 2] < 0.0)
            phase = jnp.where(rel, 1.0, jnp.where(to_p2, 2.0, phase))
            air = jnp.where(p0, air_p0, air + 1.0)
            in_cup_raw = ok & in_hand & (d_cup < 0.085) & (spd < 0.45)
            good_h = apex >= 0.60 * h_tgt
            in_cup = p2 & in_cup_raw & good_h
            low_catch = p2 & in_cup_raw & (~good_h)
            hold = jnp.where(in_cup, a["hold"] + 1.0, jnp.where(low_catch, a["hold"] + 1.0, 0.0))
            hit = in_cup & (hold >= cfg.hold_steps)
            retry = low_catch & (hold >= 6.0)
            just_catch = hit.astype(F32)
            catch_apex = jnp.where(hit, apex, 0.0)
            best_apex = jnp.where(hit, jnp.maximum(best_apex, apex), best_apex)
            goals = goals + just_catch
            succ = jnp.maximum(a["succ"], just_catch)
            # Chain next toss on catch (or retry if landed too low)
            rst = hit | retry
            def _draw_h(seed, k):
                key = jax.random.fold_in(jax.random.fold_in(jax.random.PRNGKey(29), seed.astype(jnp.int32).astype(jnp.uint32)), k.astype(jnp.uint32))
                return jax.random.uniform(key, (), F32, cfg.toss_h_lo, cfg.toss_h_hi)
            next_h = jax.vmap(_draw_h)(a["gseed"], goals)
            h_tgt = jnp.where(hit, next_h, h_tgt)
            phase = jnp.where(rst, 0.0, phase)
            air = jnp.where(rst, 0.0, air)
            apex = jnp.where(rst, 0.0, apex)
            hold = jnp.where(rst, 0.0, hold)
        else:                                          # goals == "wall"
            p0 = phase < 0.5
            p1 = (phase >= 0.5) & (phase < 1.5)
            p2 = phase >= 1.5
            x_line = cfg.cup_x + cfg.wall_reach_max
            palm_fwd = jnp.where(p0 | p1, jnp.maximum(palm_fwd, palm_p[:, 0] - cfg.cup_x), palm_fwd)
            clear = ok & (~in_hand) & (d_cup > 0.045) & (v[:, 0] > 0.40)
            rel = p0 & clear
            just_rel = rel.astype(F32)
            air = jnp.where(rel, 1.0, jnp.where(p0, 0.0, air + 1.0))
            hit_w = w_hit_con | ((op[:, 0] >= cfg.wall_x - cfg.half - 0.07) & (a["prev_vx"] > 0.20) & (v[:, 0] < -0.10))
            valid_w = p1 & ok & hit_w & (air >= 3.0) & (palm_fwd <= cfg.wall_reach_max + 0.04)
            just_wall = valid_w.astype(F32)
            wall_hit = jnp.where(valid_w, 1.0, wall_hit)
            wall_hits = wall_hits + just_wall
            phase = jnp.where(rel, 1.0, jnp.where(valid_w, 2.0, phase))
            in_cup_raw = ok & in_hand & (d_cup < 0.09) & (spd < 0.55)
            in_cup = p2 & in_cup_raw
            # If a short throw fell back into the hand without hitting the wall, allow an immediate re-throw
            short_back = p1 & (~valid_w) & in_cup_raw & (air >= 4.0)
            hold = jnp.where(in_cup, a["hold"] + 1.0, jnp.where(short_back, a["hold"] + 1.0, 0.0))
            hit = in_cup & (hold >= cfg.hold_steps)
            retry = short_back & (hold >= 4.0)
            just_catch = hit.astype(F32)
            goals = goals + just_catch
            succ = jnp.maximum(a["succ"], just_catch)
            # Chain next wall throw on catch; palm_x0 stays pinned to cup_x (no creeping toward wall!)
            rst = hit | retry
            phase = jnp.where(rst, 0.0, phase)
            air = jnp.where(rst, 0.0, air)
            hold = jnp.where(rst, 0.0, hold)
            wall_hit = jnp.where(rst, 0.0, wall_hit)
            palm_fwd = jnp.where(rst, 0.0, palm_fwd)

        gpos = (p_cup if cfg.goals == "catch" else
                jnp.where((phase < 1.5)[:, None], p_cup.at[:, 2].set(z_rel + h_tgt), p_cup) if cfg.goals == "toss" else
                jnp.where((phase < 1.5)[:, None],
                          jnp.stack([jnp.full((B,), cfg.wall_x - cfg.half, F32), p_cup[:, 1], p_cup[:, 2] + 0.15], -1),
                          p_cup))
        Rg = a["goal_R"].reshape(B, 3, 3)
        gkp = gpos[:, None, :] + mv(Rg[:, None], jnp.asarray(c["kp"])[None])
        return {**a, "tgt": tgt, "tipc": tipc, "hold": hold, "succ": succ,
                "lifted": jnp.maximum(a["lifted"], ok.astype(F32)),
                "regrasp": a["regrasp"] + ok.astype(F32) * jnp.sum(jnp.maximum(tipc - a["tipc"], 0.0), -1),
                "goal_pos": gpos, "goal_kp": gkp.reshape(B, 12),
                "phase": phase, "air": air, "z_rel": z_rel, "apex": apex, "best_apex": best_apex,
                "h_tgt": h_tgt, "wall_hit": wall_hit, "wall_hits": wall_hits,
                "palm_x0": palm_x0, "palm_fwd": palm_fwd, "prev_vx": v[:, 0],
                "dropped_table": dropped.astype(F32), "goals": goals,
                "just_rel": just_rel, "just_wall": just_wall, "just_catch": just_catch,
                "in_cup": in_cup.astype(F32), "catch_apex": catch_apex}

    def after(self, env, s2, tgt, tipc, hand_in=None, wall_in=None, table_in=None):
        if self.cfg.goals in BALL_GOALS:
            return self._after_ball(env, s2, tgt, tipc, hand_in, wall_in, table_in)
        a = self._after0(env, s2, tgt, tipc)
        cfg = self.cfg
        if cfg.w_slip > 0 or cfg.grip_ctrl > 0:
            F = env.frames(s2)
            z = jax.lax.stop_gradient(self.obj_pose(env, F)[0][:, 2])
            rel = jax.lax.stop_gradient(self.tool_in_palm(env, F, s2))
            ok = (z > s2.aux["rest_z"] + 0.02).astype(F32)
            if cfg.grip_ctrl > 0:                      # slip over the last step (cm), both ends lifted, raises the cap
                d = (rel - s2.aux["slip_rel"]).reshape(-1, 4, 3)
                slip = s2.aux["slip_ok"] * ok * 100.0 * jnp.mean(jnp.sqrt(jnp.sum(d * d, -1) + 1e-12), -1)
                base = cfg.grip_ctrl
                kept = base + cfg.grip_ctrl_decay * (s2.aux["gc_cap"] - base)
                a = {**a, "gc_cap": jnp.minimum(jnp.maximum(base * (1.0 + cfg.grip_ctrl_slip * slip), kept), 1.0)}
            a = {**a, "slip_rel": rel, "slip_ok": ok}
        if self.cfg.w_vib > 0:
            vk = jax.lax.stop_gradient(self.point_vel(env, s2).reshape(-1, 36))
            a = {**a, "vib_dv": jnp.where(s2.aux["vib_n"][:, None] > 0, vk - s2.aux["vib_v"], 0.0), "vib_v": vk,
                 "vib_n": s2.aux["vib_n"] + 1.0}
        return a

    def tip_caps(self, env):
        """Per fingertip body (L["tip_bodies"] order): (3, 3) points along its collision capsule's axis (both ends of the
        segment and its middle) in the body's frame, and the capsule's radius (5,)."""
        c = self.consts(env)
        if c.get("_tipcap") is None:
            import mujoco
            m = env.original
            offs, rads = [], []
            for tb in c["L"]["tip_bodies"]:
                gs = [g for g in range(m.ngeom) if m.geom_bodyid[g] == tb and m.geom_contype[g] + m.geom_conaffinity[g] > 0]
                assert len(gs) == 1 and m.geom_type[gs[0]] == mujoco.mjtGeom.mjGEOM_CAPSULE, ("tip_caps", tb, gs)
                g = gs[0]
                Rg = np.zeros(9); mujoco.mju_quat2Mat(Rg, m.geom_quat[g])
                ax = Rg.reshape(3, 3)[:, 2] * m.geom_size[g, 1]
                offs.append(np.stack([m.geom_pos[g] - ax, m.geom_pos[g], m.geom_pos[g] + ax]))
                rads.append(m.geom_size[g, 0])
            c["_tipcap"] = (np.asarray(offs, np.float32), np.asarray(rads, np.float32))
        return c["_tipcap"]

    def tip_gaps(self, env, s, F, inset=0.0):
        """(B, K) gap (m) between each fingertip's collision capsule and the tool's surface (0 touching or inside),
        from three points on the capsule's axis (the nearest of them, less its radius)."""
        c = self.consts(env)
        off, rad = self.tip_caps(env)
        b = np.asarray(c["L"]["tip_bodies"])
        n = len(b)
        pts = F.xpos[:, b][:, :, None, :] + jnp.einsum("bkij,kpj->bkpi", F.xmat[:, b], jnp.asarray(off))
        d = self.surface_dist(env, s, F, pts.reshape(pts.shape[0], 3 * n, 3), jnp.repeat(jnp.asarray(rad), 3), inset=inset)
        return jnp.min(d.reshape(-1, n, 3), -1)

    def surface_dist(self, env, s, F, pts, rad=0.0, inset=0.0):
        """(B, P) distance (m) of world points pts (B, P, 3) to the tool's surface: its handle (cuboid, or cylinder along
        x) and head (cuboid centred head_x along x), less rad (P,) (a sphere's radius around each point), 0 on or
        inside; smoothed at 0 (sqrt(d^2 + 1e-8) - 1e-4). inset > 0 shrinks object half-extents/radius inward (clamped at 0)."""
        pool = self.consts(env)["pool"]
        assert pool is not None, "task.reach_to=surface/inset: needs the object pool (shapes)"
        P = pool["P"]
        oid = jax.lax.stop_gradient(s.aux["oid"]).astype(jnp.int32)
        g = lambda k: jnp.asarray(np.asarray(P[k], np.float32))[oid]
        op, R = self.obj_pose(env, F)
        p = jnp.einsum("bji,bkj->bki", R, pts - op[:, None, :])                     # body frame
        sq = lambda q: jnp.sum(jnp.maximum(q, 0.0) ** 2, -1)
        box_h = jnp.maximum(g("box") - inset, 0.0) if inset > 0 else g("box")
        box = sq(jnp.abs(p) - box_h[:, None, :])
        cs = g("cyl_size")                                                            # radius, half length
        r_c = jnp.maximum(cs[:, None, 0] - inset, 0.0) if inset > 0 else cs[:, None, 0]
        hl_c = jnp.maximum(cs[:, None, 1] - inset, 0.0) if inset > 0 else cs[:, None, 1]
        rr = jnp.sqrt(p[..., 1] ** 2 + p[..., 2] ** 2 + 1e-12)                       # radial, from the x axis
        if self.cfg.obj_capsule:                       # round handles collide as capsules: round ends past the half length
            ax = jnp.maximum(jnp.abs(p[..., 0]) - hl_c, 0.0)
            cyl = jnp.maximum(jnp.sqrt(ax * ax + rr * rr) - r_c, 0.0) ** 2
        else:
            cyl = sq(jnp.stack([jnp.abs(p[..., 0]) - hl_c, rr - r_c], -1))
        hand2 = jnp.where(g("cyl")[:, None] > 0.5, cyl, box)
        ph = p - jnp.stack([g("head_x"), jnp.zeros_like(oid, F32), jnp.zeros_like(oid, F32)], -1)[:, None, :]
        head_h = jnp.maximum(g("head") - inset, 0.0) if inset > 0 else g("head")
        head2 = jnp.where(g("head_on")[:, None] > 0.5, sq(jnp.abs(ph) - head_h[:, None, :]), 1e6)
        d = jnp.maximum(jnp.sqrt(jnp.minimum(hand2, head2) + 1e-12) - rad, 0.0)
        return jnp.sqrt(d * d + 1e-8) - 1e-4

    def low_point(self, env, s, F):
        """(B,) height (m) of the object's lowest point: the support of its contact shapes (handle box, or round handle
        along x as a capsule with obj_capsule, and head box at head_x) under its pose."""
        pool = self.consts(env)["pool"]
        assert pool is not None, "task.lift_low: needs the object pool (shapes)"
        op, R = self.obj_pose(env, F)
        oid = jax.lax.stop_gradient(s.aux["oid"])
        return op[:, 2] - geom.obj_drop(pool["P"], oid, R[:, 2, :], self.cfg.obj_capsule, xp=jnp)

    def point_vel(self, env, s, F=None):
        """(B, 12, 3) world velocities of 12 points on the tool: +-r and +-r/2 on its body axes (r half the handle's
        length, as the sphere12 keypoints), from the free joint's linear (world) and angular (body) velocity."""
        F = env.frames(s) if F is None else F
        _, R = self.obj_pose(env, F)
        ov, pool = self.consts(env)["L"]["obj_v"], self.consts(env)["pool"]
        if pool is not None:
            r = 0.5 * 0.04 * jnp.asarray(pool["scale"])[jax.lax.stop_gradient(s.aux["oid"]).astype(jnp.int32), 0]
        else:
            r = jnp.full(R.shape[:1], self.cfg.half, F32)
        K = np.concatenate([np.eye(3), -np.eye(3)]).astype(np.float32)
        k = r[:, None, None] * jnp.asarray(np.concatenate([K, 0.5 * K]))[None]          # (B, 12, 3) body frame
        v, w = s.qvel[:, ov:ov + 3], s.qvel[:, ov + 3:ov + 6]
        return v[:, None, :] + mv(R[:, None], jnp.cross(jnp.broadcast_to(w[:, None, :], k.shape), k))

    def _after0(self, env, s2, tgt, tipc):
        """The bookkeeping part of the state after a step (no gradient): servo targets, fingertip contacts, the
        success counter (keypoints within cfg.tol for cfg.hold_steps steps in a row), lift and regrasp counts."""
        cfg, a = self.cfg, s2.aux
        c_rest = a["rest_z"]
        F = env.frames(s2)
        _, dmax, _, rot = self.errors(env, s2, F)
        z = self.obj_pose(env, F)[0][:, 2]
        sg = jax.lax.stop_gradient
        hold = jnp.where(sg(dmax) < cfg.tol, a["hold"] + 1.0, 0.0)
        up = (sg(z) > c_rest + 0.02).astype(F32)
        tipc = sg(tipc)
        if cfg.goals == "p2p":
            return self._chain(env, s2, a, sg(dmax), sg(rot), sg(z), tgt, tipc, up)
        if cfg.goals == "socket":                      # the second stage starts once the peg is above the socket
            S = self.consts(env)["socket"]
            done = a["stage"] > 0.5
            switch = ~done & (sg(dmax) < cfg.socket_pre_tol)
            hold = jnp.where(done & (sg(dmax) < cfg.tol), a["hold"] + 1.0, 0.0)
            a = {**a, "stage": jnp.maximum(a["stage"], switch.astype(F32)),
                 "goal_pos": jnp.where(switch[:, None], jnp.asarray(S["in_pos"])[None], a["goal_pos"]),
                 "goal_kp": jnp.where(switch[:, None], jnp.asarray(S["in_kp"]).reshape(1, 12), a["goal_kp"])}
        return {**a, "tgt": tgt, "tipc": tipc, "hold": hold,
                "succ": jnp.maximum(a["succ"], (hold >= cfg.hold_steps).astype(F32)),
                "lifted": jnp.maximum(a["lifted"], (sg(z) > c_rest + 0.03).astype(F32)),
                "regrasp": a["regrasp"] + up * jnp.sum(jnp.maximum(tipc - a["tipc"], 0.0), -1)}

    BANK_EVAL = 512                                    # the bank's last chains, for the evaluator only (gseed < 0)

    def bank_goal(self, gseed, k):
        """Goal k of the chain a world's seed picks: position (B, 3) and rotation (B, 3, 3)."""
        pos, quat = self.goal_bank
        n = pos.shape[0] - self.BANK_EVAL
        i = jnp.where(gseed < 0, n - 1 - gseed.astype(jnp.int32), gseed.astype(jnp.int32) % n)
        k = jnp.clip(k.astype(jnp.int32), 0, pos.shape[1] - 1)
        return jnp.asarray(pos)[i, k], quat_mat(jnp.asarray(quat)[i, k])

    def _bank(self, a, k):
        """Goal k of the world's bank chain (aux a): position (B, 3), rotation (B, 3, 3)."""
        return self.bank_goal(a["gseed"], k)

    def _clear_margin(self):
        """The clearance clear_table keeps: p2p_goal_clear; with a goal bank and goal_clear, 0 (the bank's goals skip
        _pick_goal's table test); None: no raising."""
        if self.cfg.p2p_goal_clear >= 0:
            return self.cfg.p2p_goal_clear
        return 0.0 if (self.goal_bank is not None and self.cfg.goal_clear) else None

    def clear_table(self, env, a, gpos, Rg):
        """Goal positions raised until the world's object, at the goal, is _clear_margin() above the table (z = 0)."""
        pool = self.consts(env)["pool"]
        margin = self._clear_margin()
        if margin is None or pool is None:
            return gpos
        drop = geom.obj_drop(pool["P"], a["oid"], Rg[:, 2], self.cfg.obj_capsule, xp=jnp)
        return gpos.at[:, 2].set(jnp.maximum(gpos[:, 2], drop + margin))

    def _filtered(self):
        return self.cfg.goal_reach > 0 or self.cfg.goal_clear

    def _pick_goal(self, c, gpos, Rg, oid):
        """Of K candidate goals per world, positions (K, B, 3) and rotations (K, B, 3, 3), the first that the arm reaches
        (cfg.goal_reach: the goal's distance from the arm's shoulder) and whose tool clears the table's height
        (cfg.goal_clear); where none does, the one that misses by the least."""
        cfg = self.cfg
        miss = jnp.zeros(gpos.shape[:2], F32)
        if cfg.goal_reach > 0:
            sh = jnp.asarray([cfg.arm_x, 0.0, cfg.arm_z + IIWA_SHOULDER_Z], F32)
            miss = miss + jnp.maximum(norm(gpos - sh) - cfg.goal_reach, 0.0)
        if cfg.goal_clear:
            down = geom.obj_drop(c["pool"]["P"], oid, Rg[..., 2, :], cfg.obj_capsule, xp=jnp)
            miss = miss + jnp.maximum(down - gpos[..., 2], 0.0)
        j = jnp.argmin(miss, 0)                        # the first of equal ones
        b = jnp.arange(gpos.shape[1])
        return gpos[j, b], Rg[j, b]

    def _rot_tol_rad(self, tol):
        if self.cfg.p2p_rot_tol1 > 0:
            span = max(self.cfg.p2p_tol0 - self.cfg.p2p_tol1, 1e-6)
            frac = jnp.clip((tol - self.cfg.p2p_tol1) / span, 0.0, 1.0)
            rot_deg = self.cfg.p2p_rot_tol1 + frac * (self.cfg.p2p_rot_tol - self.cfg.p2p_rot_tol1)
            return rot_deg * (math.pi / 180.0)
        return math.radians(self.cfg.p2p_rot_tol)

    def _near_goal(self, dmax, rot, tol):
        """Play2Perfect's test (the farthest keypoint within 1.5 x the tolerance), and the angle limit if there is one."""
        near = dmax <= 1.5 * tol
        return near & (rot <= self._rot_tol_rad(tol)) if self.cfg.p2p_rot_tol > 0 else near

    def _chain(self, env, s2, a, dmax, rot, z, tgt, tipc, up):
        """after() with Play2Perfect's goals (cfg.goals = p2p): goal hits, the next goal, the tolerance curriculum."""
        cfg = self.cfg
        B = dmax.shape[0]
        # current tolerance before this step's hit test
        if cfg.cur_mode == "kind":
            pool = self.consts(env)["pool"]
            assert pool is not None, "task.cur_mode=kind requires a pooled object task"
            P = pool["P"]
            kinds = P["kind"] if "kind" in P else P["type"]
            K_kind = int(np.max(kinds)) + 1
            wk = jnp.asarray(np.asarray(kinds, np.int32))[a["oid"].astype(jnp.int32)]
            M = jnp.arange(K_kind)[:, None] == wk[None, :]                             # (K, B)
            known_k = M & (a["tol"][None] > 0)
            tol_k = jnp.where(jnp.any(known_k, 1), jnp.min(jnp.where(known_k, a["tol"][None], 1.0), 1), cfg.p2p_tol0)
            tol = tol_k[wk]
        elif cfg.cur_mode == "episode":
            pinned = a["clk"] < -1e6                                                   # ChainEvaluator pins tol & clk=-1e9
            tol_ep = jnp.clip(cfg.p2p_tol0 * (0.9 ** a["goals"]), cfg.p2p_tol1, cfg.p2p_tol0)
            tol = jnp.where(pinned, a["tol"], tol_ep)
        else:
            known = a["tol"] > 0
            tol = jnp.where(jnp.any(known), jnp.min(jnp.where(known, a["tol"], 1.0)), cfg.p2p_tol0)
        near = a["near"] + self._near_goal(dmax, rot, tol).astype(F32)
        hit = near >= cfg.hold_steps
        goals = a["goals"] + hit
        since = jnp.where(hit, 0.0, a["since"] + 1.0)
        near = jnp.where(hit, 0.0, near)
        # the next goal of each world that reached its goal, from the world's seed and its goal count
        lo, hi = jnp.asarray(P2P_VOL_LO, F32), jnp.asarray(P2P_VOL_HI, F32)

        def draw(seed, k):
            key = jax.random.fold_in(jax.random.fold_in(jax.random.PRNGKey(17), seed.astype(jnp.int32).astype(jnp.uint32)), k.astype(jnp.uint32))
            k1, k2, k3 = jax.random.split(key, 3)
            return (jax.random.uniform(k1, (3,), F32, -P2P_DELTA_M, P2P_DELTA_M), jax.random.normal(k2, (3,), F32),
                    jax.random.uniform(k3, (), F32, -math.radians(P2P_DELTA_DEG), math.radians(P2P_DELTA_DEG)))
        Rp = a["goal_R"].reshape(B, 3, 3)
        if self._filtered():                           # several candidates per world, the first one that fits
            K = GOAL_DRAWS

            def draws(seed, k):
                key = jax.random.fold_in(jax.random.fold_in(jax.random.PRNGKey(17), seed.astype(jnp.int32).astype(jnp.uint32)), k.astype(jnp.uint32))
                k1, k2, k3 = jax.random.split(key, 3)
                return (jax.random.uniform(k1, (K, 3), F32, -P2P_DELTA_M, P2P_DELTA_M), jax.random.normal(k2, (K, 3), F32),
                        jax.random.uniform(k3, (K,), F32, -math.radians(P2P_DELTA_DEG), math.radians(P2P_DELTA_DEG)))
            dp, ax, ang = (jnp.swapaxes(x, 0, 1) for x in jax.vmap(draws)(a["gseed"], goals))      # (K, B, ...)
            turn = rodrigues((ax / norm(ax)[..., None]).reshape(-1, 3), ang.reshape(-1)).reshape(K, B, 3, 3)
            npos, nR = self._pick_goal(self.consts(env), jnp.clip(a["goal_pos"] + dp, lo, hi), mm(turn, Rp[None]), a.get("oid"))
            gpos = jnp.where(hit[:, None], npos, a["goal_pos"])
            Rg = jnp.where(hit[:, None, None], nR, Rp)
        else:
            dp, ax, ang = jax.vmap(draw)(a["gseed"], goals)
            gpos = jnp.where(hit[:, None], jnp.clip(a["goal_pos"] + dp, lo, hi), a["goal_pos"])
            Rg = jnp.where(hit[:, None, None], mm(rodrigues(ax / norm(ax)[:, None], ang), Rp), Rp)
        if self.goal_bank is not None:
            bpos, bR = self._bank(a, goals)
            gpos, Rg = jnp.where(hit[:, None], bpos, a["goal_pos"]), jnp.where(hit[:, None, None], bR, Rp)
        if self._clear_margin() is not None:
            gpos = jnp.where(hit[:, None], self.clear_table(env, a, gpos, Rg), gpos)
        ko = self.kp_world(env, a["oid"]) if "oid" in a else None
        gkp = (gpos[:, None, :] + mv(Rg[:, None], ko) if ko is not None
               else gpos[:, None, :] + mv(Rg[:, None], jnp.asarray(self.consts(env)["kp"])[None]))
        # the curriculum: episodes that end now (10 s since the last goal, 50 goals, the object out of the workspace)
        p = self.obj_pose(env, env.frames(s2))[0]
        out = self._out(p)
        end = (since >= round(10.0 / cfg.control_dt)) | (goals >= P2P_MAX_GOALS) | jax.lax.stop_gradient(out)
        if cfg.cur_mode == "kind":
            nend_k = jnp.sum(M * end[None], 1)
            g_known_k = M & (a["gema"][None] >= 0)
            any_gk = jnp.any(g_known_k, 1)
            gema_prev_k = jnp.where(any_gk, jnp.sum(jnp.where(g_known_k, a["gema"][None], 0.0), 1)
                                    / jnp.maximum(jnp.sum(g_known_k, 1), 1), 0.0)
            mean_end_k = jnp.sum(M * (goals * end)[None], 1) / jnp.maximum(nend_k, 1)
            w_k = 1.0 - 0.999 ** nend_k
            gema_k = jnp.where(nend_k > 0, (1.0 - w_k) * jnp.where(any_gk, gema_prev_k, mean_end_k) + w_k * mean_end_k, gema_prev_k)
            clk_k = jnp.where(jnp.any(M, 1), jnp.max(jnp.where(M, a["clk"][None], -1e10), 1), 0.0) + 1.0
            tighten_k = (clk_k >= round(cfg.p2p_cur_s / cfg.control_dt)) & (gema_k >= cfg.p2p_cur_goals)
            tol_k = jnp.where(tighten_k, jnp.maximum(0.9 * tol_k, cfg.p2p_tol1), tol_k)
            clk_k = jnp.where(tighten_k, 0.0, clk_k)
            tol_out = tol_k[wk]
            gema_out = jnp.where(any_gk | (nend_k > 0), gema_k, -1.0)[wk]
            clk_out = clk_k[wk]
        elif cfg.cur_mode == "episode":
            pinned = a["clk"] < -1e6
            tol_out = jnp.where(pinned, a["tol"], jnp.clip(cfg.p2p_tol0 * (0.9 ** goals), cfg.p2p_tol1, cfg.p2p_tol0))
            gema_out = goals.astype(F32)
            clk_out = jnp.where(pinned, a["clk"], a["clk"] + 1.0)
        else:
            nend = jnp.sum(end)
            g_known = a["gema"] >= 0
            gema = jnp.where(jnp.any(g_known), jnp.sum(jnp.where(g_known, a["gema"], 0.0)) / jnp.maximum(jnp.sum(g_known), 1), 0.0)
            w = 1.0 - 0.999 ** nend                        # each finished episode moves the mean by about 0.1%
            gema = jnp.where(nend > 0, (1 - w) * jnp.where(jnp.any(g_known), gema, jnp.sum(goals * end) / jnp.maximum(nend, 1))
                             + w * jnp.sum(goals * end) / jnp.maximum(nend, 1), gema)
            clk = jnp.max(a["clk"]) + 1.0
            tighten = (clk >= round(cfg.p2p_cur_s / cfg.control_dt)) & (gema >= cfg.p2p_cur_goals)
            tol = jnp.where(tighten, jnp.maximum(0.9 * tol, cfg.p2p_tol1), tol)
            clk = jnp.where(tighten, 0.0, clk)
            one = jnp.ones((B,), F32)
            tol_out, gema_out, clk_out = tol * one, jnp.where(jnp.any(g_known) | (nend > 0), gema, -1.0) * one, clk * one
        if cfg.reward == "p2p":                        # a new goal clears the distances' records, not the lift
            _, up_, kp_, tip_ = self._p2p_records(env, s2, a)
            a = {**a, "rec_lift": up_, "rec_kp": jnp.where(hit, -1.0, kp_), "rec_tip": jnp.where(hit[:, None], -1.0, tip_)}
        extra_zone = ({"goal_zone": jnp.where(hit, self._bank_zone(a, goals), a["goal_zone"])} if "goal_zone" in a else {})
        return {**a, "tgt": tgt, "tipc": tipc, "hold": near, "since": since, "goals": goals.astype(F32), "near": near,
                "tol": tol_out, "gema": gema_out, "clk": clk_out,
                "goal_pos": gpos, "goal_R": Rg.reshape(B, 9), "goal_kp": gkp.reshape(B, 12), **extra_zone,
                "succ": jnp.maximum(a["succ"], hit.astype(F32)),
                "lifted": jnp.maximum(a["lifted"], (z > a["rest_z"] + 0.03).astype(F32)),
                **({"plift": jnp.maximum(a["plift"], (z > a["rest_z"] + 0.15).astype(F32))} if "plift" in a else {}),
                **({"push_w": env.lasting_push(a, s2.t - 1)} if "push_w" in a else {}),   # what the step to s2 used
                "regrasp": a["regrasp"] + up * jnp.sum(jnp.maximum(tipc - a["tipc"], 0.0), -1)}

    def _palm_quat(self, c, R, ref=None):
        """The palm's quaternion (w x y z). quat_sign = continuous: on the side of its start orientation (the palm
        does not get 180 degrees away from it), in place of w >= 0."""
        q = mat2quat(R)
        if self.cfg.quat_sign == "positive":
            return q
        ref_mat = c["palm_normal"] if ref is None else ref
        r = mat2quat(jnp.asarray(ref_mat, F32).reshape(1, 3, 3))
        return q * jnp.where(jnp.sum(q * r, -1, keepdims=True) < 0, -1.0, 1.0)

    def _obj_quat(self, L, s, oR):
        """The object's quaternion (w x y z). quat_sign = continuous: the free joint's own, which the simulator
        integrates without a sign rule (Play2Perfect passes its simulator's on the same way)."""
        if self.cfg.quat_sign == "positive":
            return mat2quat(oR)
        q = s.qpos[:, L["obj_q"] + 3:L["obj_q"] + 7]
        return q / jnp.linalg.norm(q, axis=-1, keepdims=True)

    def obs(self, env, s, F, seen=None):
        """seen: (B, 7) position and quaternion (w x y z) of the object as the policy is told it (task.delay_obj, noise_obj_*)
        in place of the true one."""
        c = self.consts(env)
        L = c["L"]
        hq, hv = jnp.asarray(L["hand_q"]), jnp.asarray(L["hand_v"])
        op, oR = self.obj_pose(env, F)
        if seen is not None:
            assert self.cfg.obs_set == "p2p" and not self.cfg.obs_objvel and not self.cfg.obj_kp_reward == "scaled"
            op, oR = seen[:, :3], quat_mat(seen[:, 3:])
        palm = F.site_xpos(L["palm_site"])
        if self.cfg.obs_barrier:  # the shared poses once, not per observation entry
            op, oR, palm = jax.lax.optimization_barrier((op, oR, palm))
        ov = L["obj_v"]
        kp = self.obj_kp(env, F, s)
        held = s.qpos @ jnp.asarray(c["read"]).T
        # several sizes: the policy also sees the box's half extents (in the box's frame, in units of 10 cm)
        size = {"obj_size": 10.0 * s.aux["osize"]} if c["sizes"] is not None and self.cfg.size_obs else {}
        if c["pool"] is not None:                       # Play2Perfect's object scale and keypoints of that scale
            oid = s.aux["oid"].astype(jnp.int32)
            ko = jnp.asarray(c["pool"]["kp_obs"])[oid]
            Rg = s.aux["goal_R"].reshape(-1, 3, 3)
            k_obj = op[:, None, :] + mv(oR[:, None], ko)
            k_goal = s.aux["goal_pos"][:, None, :] + mv(Rg[:, None], ko)
            size = {"obj_scale": jnp.asarray(c["pool"]["scale"])[oid], "kp_obs_rel": (k_obj - palm[:, None]).reshape(-1, 12),
                    "kp_obs_err": (k_goal - k_obj).reshape(-1, 12),
                    # Play2Perfect's actor fields in its own forms (ObsCfg.obs_list): prev_action_targets, palm_pos,
                    # palm_rot, object_rot (quaternions x y z w, as P2P's), fingertip_pos_rel_palm
                    "p2p_targets": s.aux["tgt"], "p2p_palm_pos": palm,
                    "p2p_palm_rot": self._palm_quat(c, F.site_xmat(L["palm_site"]))[:, [1, 2, 3, 0]],   # x y z w, as P2P
                    "p2p_obj_rot": (self._obj_quat(L, s, oR) if seen is None else seen[:, 3:])[:, [1, 2, 3, 0]],
                    "p2p_tips_palm": (self.tips(env, F) - palm[:, None, :]).reshape(-1, 15)}
        if c["pool"] is not None and self.cfg.obs_set == "p2p":   # exactly Play2Perfect's actor list (ObsCfg.obs_list)
            vel = ({"object_vel": jnp.concatenate([s.qvel[:, ov:ov + 3], 0.1 * s.qvel[:, ov + 3:ov + 6]], -1)}
                   if self.cfg.obs_objvel else {})
            if self.cfg.reward == "p2p":               # what this reward depends on (there only the critic sees it)
                _, up, rk, rt = self._p2p_records(env, s, s.aux)
                vel = {**vel, "closest_keypoint_max_dist": rk[:, None], "closest_fingertip_dist": rt, "lifted_object": up[:, None]}
            d = {"joint_pos": s.qpos[:, hq], "joint_vel": s.qvel[:, hv], "prev_action_targets": size["p2p_targets"],
                 "palm_pos": size["p2p_palm_pos"], "palm_rot": size["p2p_palm_rot"],
                 "object_rot": size["p2p_obj_rot"], "fingertip_pos_rel_palm": size["p2p_tips_palm"],
                 "keypoints_rel_palm": size["kp_obs_rel"], "keypoints_rel_goal": -size["kp_obs_err"],
                 "object_scales": size["obj_scale"], **vel}
            if self.cfg.obs_effort:                    # each finger servo's push over its limit
                d = {**d, "servo_effort": self._finger_load(env, c, s)}
            if self.cfg.obs_mass:                      # the tool's mass, as log(m / 100 g)
                d = {**d, "object_mass": jnp.log(jnp.asarray(c["pool"]["inert"])[oid, :1] / 0.1)}
            if self.cfg.obs_barrier:  # each piece once, then a plain join
                d = dict(zip(d, jax.lax.optimization_barrier(tuple(d.values()))))
            return d
        return {"hand_q": s.qpos[:, hq], "hand_v": 0.1 * s.qvel[:, hv], "tgt_err": s.aux["tgt"] - held,
                "obj_rel": op - palm, "obj_z": op[:, 2:3], "obj_R": oR[:, :, :2].reshape(-1, 6),
                "obj_v": jnp.concatenate([s.qvel[:, ov:ov + 3], 0.1 * s.qvel[:, ov + 3:ov + 6]], -1),
                "tips_rel": (self.tips(env, F) - op[:, None, :]).reshape(-1, 15),
                "kp_err": (s.aux["goal_kp"].reshape(-1, 4, 3) - kp).reshape(-1, 12), **size,
                **({"stage": s.aux["stage"][:, None],      # the stage, and the keypoints' way to the inserted pose
                    "kp_err_in": (jnp.asarray(c["socket"]["in_kp"])[None] - kp).reshape(-1, 12)}
                   if self.cfg.goals == "socket" else {}),
                **({"palm_pos": palm,
                    "palm_R": F.site_xmat(L["palm_site"])[:, :, :2].reshape(-1, 6),
                    "ball_phase": jnp.stack([s.aux["phase"] * 0.5, s.aux["h_tgt"], s.aux["apex"],
                                             s.aux["wall_hit"], s.aux["hold"] / max(self.cfg.hold_steps, 1)], -1)}
                   if self.cfg.goals in BALL_GOALS else {})}

    def _progress(self, env, st, F, goal):
        """What task.reward = changes pays differences of, against the goal fields `goal`: minus the summed fingertip
        distances to the object (m), the share of the goal height reached, minus the mean keypoint distance (m); and the
        largest keypoint distance."""
        st = st._replace(aux={**st.aux, **goal})
        op, _ = self.obj_pose(env, F)
        d_kp, d_max, _, rot = self.errors(env, st, F)
        rest = st.aux["rest_z"]
        h = jnp.clip((op[:, 2] - rest) / jnp.maximum(goal["goal_pos"][:, 2] - rest, 0.02), 0.0, 1.0)
        return (-jnp.sum(norm(self.tips(env, F) - op[:, None, :]), -1), h, -d_kp), (d_max, rot)

    def _reward_changes(self, env, s2, s, F):
        cfg, c = self.cfg, self.consts(env)
        goal = {k: s.aux[k] for k in ("goal_pos", "goal_R", "goal_kp")}      # the goal in force during the step
        new, err = self._progress(env, s2, F, goal)
        old, _ = self._progress(env, s, env.frames(s), goal)
        terms = {k: w * (b - a) for k, w, a, b in zip(("reach", "lift", "closer"), (cfg.c_reach, cfg.c_lift, cfg.c_goal), old, new)}
        terms["act"] = -self._speed_cost(c, s2)
        if cfg.goals == "p2p" and cfg.w_near > 0:
            step_tol = jnp.where(s.aux["tol"] > 0, s.aux["tol"], s2.aux["tol"])
            near = self._near_goal(*(jax.lax.stop_gradient(x) for x in (*err, step_tol)))
            terms["near"] = cfg.w_near * near.astype(F32)
        return sum(terms.values()), terms

    def _p2p_records(self, env, st, prev):
        """Play2Perfect's reward_utils at state st, with the goal and the records of the aux dict prev: what the step gained
        (metres by which the five fingertips and the farthest keypoint beat their records), the lifted latch (10 cm up) and
        the records after the step."""
        F = env.frames(st)
        op, _ = self.obj_pose(env, F)
        d_max = self.errors(env, st._replace(aux={**st.aux, **{k: prev[k] for k in ("goal_pos", "goal_R", "goal_kp")}}), F)[1]
        tip = norm(F.xpos[:, np.asarray(self.consts(env)["L"]["tip_bodies"])] - op[:, None, :])      # the last links' origins, as theirs
        up = jnp.maximum(prev["rec_lift"], (jax.lax.stop_gradient(op[:, 2]) - prev["rest_z"] > 0.10).astype(F32))
        kp0 = jnp.where(prev["rec_kp"] < 0, d_max, prev["rec_kp"])
        tip0 = jnp.where(prev["rec_tip"] < 0, tip, prev["rec_tip"])
        if self.cfg.p2p_progress == "step":            # each step's change, both signs; the "records" are last step's distances
            return (jnp.sum(tip0 - tip, -1), kp0 - d_max), up, d_max, tip
        gain = jnp.sum(jnp.maximum(tip0 - tip, 0.0), -1), jnp.maximum(kp0 - d_max, 0.0)
        return gain, up, jnp.minimum(kp0, d_max), jnp.minimum(tip0, tip)

    def _reward_p2p(self, env, s2, s, F):
        """Play2Perfect's reward (upstream reward_utils.compute_rewards), all of it times p2p_rew_scale: 50 per metre a
        fingertip beats its record and 20 x (5 cm + height gained) until the tool is lifted, 300 once for lifting it 10 cm,
        then 200 per metre the farthest keypoint beats its record; 100 for each of the steps that count towards a goal, and
        the joint-speed penalty. The records' gradient runs through the steps before."""
        cfg, k = self.cfg, self.cfg.p2p_rew_scale
        (tip, kp), up, _, _ = self._p2p_records(env, s2, s.aux)
        op, _ = self.obj_pose(env, F)
        goal = {g: s.aux[g] for g in ("goal_pos", "goal_R", "goal_kp")}
        _, d_max, _, rot = self.errors(env, s2._replace(aux={**s2.aux, **goal}), F)
        step_tol = jnp.where(s.aux["tol"] > 0, s.aux["tol"], s2.aux["tol"])
        near = self._near_goal(*(jax.lax.stop_gradient(x) for x in (d_max, rot, step_tol)))
        terms = {"reach": k * 50.0 * tip * (1.0 - up),
                 "lift": k * 20.0 * jnp.clip(0.05 + op[:, 2] - s.aux["rest_z"], 0.0, 0.5) * (1.0 - up),
                 "lifted": k * 300.0 * (up - s.aux["rec_lift"]), "closer": k * 200.0 * kp * up,
                 "near": k * 100.0 * near.astype(F32), "act": -k * self._speed_cost(self.consts(env), s2)}
        return sum(terms.values()), terms

    def _sphere_dist(self, env, s, F):
        """task.reward_kp = sphere6 / sphere12: mean distance of keypoints at +-r on the tool's three axes (and, for
        sphere12, the same at r / 2) to their goal places; r is half the handle's length (pool objects) or cfg.half."""
        p, R = self.obj_pose(env, F)
        r = self._kp_radius(env, s, p)
        K = np.concatenate([np.eye(3), -np.eye(3)]).astype(np.float32)
        if self.cfg.reward_kp == "sphere12":
            K = np.concatenate([K, 0.5 * K])
        k = r[:, None, None] * jnp.asarray(K)[None]                                  # (B, n, 3)
        Rg = s.aux["goal_R"].reshape(-1, 3, 3)
        d = (p - s.aux["goal_pos"])[:, None, :] + mv(R[:, None], k) - mv(Rg[:, None], k)
        return jnp.mean(norm(d), -1)

    def _reach_dist(self, env, s2, F, op, lift=None, sg_aux=None):
        """reward=levels: the reach term's distance (m), the mean over the five fingertips and the palm (task.reach_to)."""
        palm = F.site_xpos(self.consts(env)["L"]["palm_site"])
        if self.cfg.reach_to in ("surface", "inset"):  # fingertip capsules' and the palm point's gap to the surface
            ins = self.cfg.reach_inset if self.cfg.reach_to == "inset" else 0.0
            return (jnp.sum(self.tip_gaps(env, s2, F, inset=ins), -1) + self.surface_dist(env, s2, F, palm[:, None, :], inset=ins)[:, 0]) / 6.0
        d_tips = norm(self.tips(env, F) - op[:, None, :])
        return (jnp.sum(d_tips, -1) + norm(palm - op)) / 6.0

    def _ho_reach_term(self, env, s2, F, op, gate, sg_aux):
        """Optional standalone receiving-hand reach reward while lifted (overridden by G1Play)."""
        return None

    def _kp_radius(self, env, s, p):
        """(B,) the radius of the reward's keypoint spheres (reward_kp = sphere*): half the handle's length (pool
        objects) or cfg.half."""
        pool = self.consts(env)["pool"]
        if pool is not None:
            return 0.5 * 0.04 * jnp.asarray(pool["scale"])[jax.lax.stop_gradient(s.aux["oid"]).astype(jnp.int32), 0]
        return jnp.full(p.shape[:1], self.cfg.half, F32)

    def _near_curve(self, d):
        """task.near = curve at the mean keypoint distance d (m): ln(near_from / d) / ln(near_from / near_full) to the power
        near_pow, 0 beyond near_from and 1 within near_full."""
        cfg = self.cfg
        x = jnp.log(cfg.near_from / jnp.maximum(d, cfg.near_full)) / math.log(cfg.near_from / cfg.near_full)
        return jnp.maximum(x, 0.0) ** cfg.near_pow

    def _reward_ball(self, env, s2, action, s, F):
        """Differentiable per-phase reward for goals in ('catch', 'toss', 'wall')."""
        cfg, c = self.cfg, self.consts(env)
        L, cup = c["L"], c["cup"]
        op, _ = self.obj_pose(env, F)
        v = s2.qvel[:, L["obj_v"]:L["obj_v"] + 3]
        spd = norm(v)
        palm_p = F.site_xpos(L["palm_site"])
        palm_R = F.site_xmat(L["palm_site"])
        B = op.shape[0]
        p_cup = palm_p + mv(palm_R, jnp.broadcast_to(jnp.asarray(cup["ball_local"], F32), (B, 3)))
        d_cup = norm(op - p_cup)
        d_xy = norm(op[:, :2] - p_cup[:, :2])
        # Surface gap (ball radius + ~10 mm fingertip capsule radius) so pressing deeper into the ball pays 0
        d_tips = jnp.mean(jnp.maximum(norm(self.tips(env, F) - op[:, None, :]) - cfg.half - 0.010, 0.0), -1)
        up_vec = mv(palm_R, jnp.broadcast_to(jnp.asarray(cup["palm_up_local"], F32), (B, 3)))
        up_align = jnp.clip(up_vec[:, 2], 0.0, 1.0)
        near = jnp.exp(-(d_cup / 0.10) ** 2)
        in_cup_smooth = jnp.exp(-(d_cup / 0.09) ** 2)

        ph = jax.lax.stop_gradient(s.aux["phase"])
        m0 = (ph < 0.5).astype(F32)
        m1 = ((ph >= 0.5) & (ph < 1.5)).astype(F32)
        m2 = (ph >= 1.5).astype(F32)
        ok = 1.0 - jax.lax.stop_gradient(s2.aux["dropped_table"])
        # Gate toss phase-2 reward by real apex height (>= 60% target) & cap linger time so hovering never beats catching
        if cfg.goals == "toss":
            good_p2 = (jax.lax.stop_gradient(s.aux["apex"]) >= 0.60 * jax.lax.stop_gradient(s.aux["h_tgt"])).astype(F32)
            fresh_p2 = (jax.lax.stop_gradient(s.aux["air"]) <= 90.0).astype(F32)
            m2_eff = m2 * good_p2 * fresh_p2
        elif cfg.goals == "wall":
            fresh_p2 = (jax.lax.stop_gradient(s.aux["air"]) <= 90.0).astype(F32)
            m2_eff = m2 * fresh_p2
        else:
            m2_eff = m2

        # Catch / intercept terms (active in valid phase 2, plus light tracking in phase 1; zero free sitting pay in phase 0)
        w_trk = m2_eff + (0.35 * m1 if cfg.goals == "toss" else 0.15 * m1)
        reach = cfg.w_reach * w_trk * (0.65 * (1.0 - jnp.tanh(d_cup / 0.16)) + 0.35 * (1.0 - jnp.tanh(d_xy / 0.12)))
        wrap = cfg.w_wrap * m2_eff * near * (1.0 - jnp.tanh(d_tips / 0.05))
        calm = cfg.w_calm * m2_eff * in_cup_smooth * jnp.exp(-(spd ** 2) / 0.8)
        up = cfg.w_up * up_align * (1.0 if cfg.goals == "catch" else m2_eff)

        # Launch & flight terms: strictly odd/symmetric tanh(v) in phase 0 (integrates to 0 under oscillation!)
        launch = jnp.zeros((B,), F32)
        if cfg.goals == "toss":
            h_tgt = jax.lax.stop_gradient(s.aux["h_tgt"])
            v_tgt = jnp.sqrt(2.0 * 9.81 * h_tgt)
            vxy = norm(v[:, :2])
            above_palm = jnp.clip((op[:, 2] - (palm_p[:, 2] + 0.055)) / h_tgt, 0.0, 1.2)
            p0_rew = jnp.tanh(v[:, 2] / v_tgt) + 1.5 * above_palm - 0.30 * vxy
            z_goal = jax.lax.stop_gradient(s.aux["z_rel"]) + h_tgt
            p1_rew = (1.0 - jnp.tanh(jnp.abs(op[:, 2] - z_goal) / 0.22)) + 0.4 * jnp.exp(-(d_xy / 0.15) ** 2)
            # Keep arm naturally bent near table height (z <= cup_z + 0.15 = 0.45 m) instead of fully extended
            over_z = jnp.maximum(palm_p[:, 2] - (cfg.cup_z + 0.15), 0.0)
            launch = cfg.w_launch * (m0 * p0_rew + m1 * p1_rew) - 6.0 * over_z
        elif cfg.goals == "wall":
            x_line = cfg.cup_x + cfg.wall_reach_max
            past_palm = jnp.clip((op[:, 0] - (palm_p[:, 0] + 0.055)) / 0.22, 0.0, 1.2)
            p0_rew = jnp.tanh(v[:, 0] / 2.4) + 0.45 * jnp.tanh(v[:, 2] / 1.6) + 1.2 * past_palm - 0.35 * jnp.abs(v[:, 1])
            d_wall = jnp.maximum(cfg.wall_x - cfg.half - op[:, 0], 0.0)
            p1_rew = 1.6 * (1.0 - jnp.tanh(d_wall / 0.25)) + 0.5 * jnp.tanh(v[:, 0] / 2.2)
            # Hard world-space throw/catch line at cup_x + wall_reach_max (never drifts forward!)
            over_fwd = jnp.maximum(palm_p[:, 0] - x_line, 0.0)
            launch = cfg.w_launch * (m0 * p0_rew + m1 * p1_rew) - 8.0 * over_fwd

        # Hold + one-time event bonuses (stop-grad transitions, zero exploitability)
        a2 = s2.aux
        catch_scale = (0.5 + 0.5 * jnp.exp(-((jax.lax.stop_gradient(a2["catch_apex"]) - jax.lax.stop_gradient(s.aux["h_tgt"]))
                                             / jnp.maximum(0.35 * jax.lax.stop_gradient(s.aux["h_tgt"]), 0.05)) ** 2)
                       if cfg.goals == "toss" else 1.0)
        just_drop = jax.lax.stop_gradient(a2["dropped_table"]) * (1.0 - jax.lax.stop_gradient(s.aux["dropped_table"]))
        bonus = (1.5 * jax.lax.stop_gradient(a2["in_cup"])
                 + 3.0 * jax.lax.stop_gradient(a2["just_rel"])
                 + 10.0 * jax.lax.stop_gradient(a2["just_wall"])
                 + cfg.w_catch * catch_scale * jax.lax.stop_gradient(a2["just_catch"]))
        act = -cfg.w_act * self._act_cost(c, action) - self._speed_cost(c, s2)
        if cfg.w_grip > 0:
            act = act - cfg.w_grip * self._grip_effort(env, c, s2)
        terms = {"reach": ok * (reach + wrap + up), "lift": ok * launch,
                 "goal": ok * calm, "bonus": ok * bonus - 5.0 * just_drop, "act": act}
        return sum(terms.values()), terms

    def reward(self, env, s2, action, s, F):
        if self.cfg.goals in BALL_GOALS:
            return self._reward_ball(env, s2, action, s, F)
        if self.cfg.reward == "changes":
            return self._reward_changes(env, s2, s, F)
        if self.cfg.reward == "p2p":
            return self._reward_p2p(env, s2, s, F)
        cfg, c = self.cfg, self.consts(env)
        op, _ = self.obj_pose(env, F)
        sg_ = s2
        if cfg.goals in ("p2p", "socket"):             # the goal in force during the step: s2 may hold the next one
            sg_ = s2._replace(aux={**s2.aux, **{k: s.aux[k] for k in ("goal_pos", "goal_R", "goal_kp")
                                                if k in s.aux},
                                   **({"goal_zone": s.aux["goal_zone"]} if "goal_zone" in s.aux else {})})
        d_kp, d_max, _, rot = self.errors(env, sg_, F)
        d_r = d_kp if cfg.reward_kp == "goal" else self._sphere_dist(env, sg_, F)   # the reward's own keypoints
        gz, rest = sg_.aux["goal_pos"][:, 2], s2.aux["rest_z"]
        if cfg.goals == "socket":                      # lifted to the first stage's height; full once past that stage
            up_ = op[:, 2] - rest
            lift = jnp.where(s.aux["stage"] > 0.5, 1.0, jnp.clip(up_ / cfg.socket_pre, 0.0, 1.0)) \
                if cfg.socket_pre > 0 else jnp.ones_like(rest)
        else:
            up_ = self.low_point(env, s2, F) if cfg.lift_low else op[:, 2] - rest
            lift = jnp.clip(up_ / jnp.maximum(gz - rest, 0.02), 0.0, 1.0)
        d_reach = self._reach_dist(env, s2, F, op, lift=lift, sg_aux=sg_.aux)
        reach_w = cfg.w_reach * (1.0 - (1.0 - cfg.reach_hold) * jax.lax.stop_gradient(lift))
        if cfg.rew_kernel == "rational":
            reach_s = 1.0 / (1.0 + d_reach / 0.08)
            goal_s = 1.0 / (1.0 + d_r / 0.10)
        else:
            reach_s = (0.5 * (1.0 - jnp.tanh(d_reach / 0.08)) + 0.5 * (1.0 - jnp.tanh(d_reach / cfg.reach_wide))
                       if cfg.reach_wide > 0 else 1.0 - jnp.tanh(d_reach / 0.08))
            goal_s = 1.0 - jnp.tanh(d_r / 0.10)
        if cfg.goal_lift_gate:
            gate = jnp.clip(up_ / cfg.goal_gate_h, 0.0, 1.0) if (cfg.goal_gate_h > 0 and cfg.goals != "socket") else lift
            goal_s = gate * goal_s
        terms = {"reach": reach_w * reach_s, "lift": cfg.w_lift * lift,
                 "goal": cfg.w_goal * goal_s,
                 "bonus": cfg.w_bonus * jnp.exp(-(d_r / cfg.bonus_scale) ** 2),
                 "act": -cfg.w_act * self._act_cost(c, action) - self._speed_cost(c, s2)}
        if cfg.w_goal_wide > 0:
            terms["goal_wide"] = cfg.w_goal_wide * lift * (1.0 - jnp.tanh(d_r / cfg.goal_wide))
        if cfg.w_ho_reach > 0:
            ho_gate = jnp.clip(up_ / cfg.goal_gate_h, 0.0, 1.0) if (cfg.goal_gate_h > 0 and cfg.goals != "socket") else lift
            ho_t = self._ho_reach_term(env, s2, F, op, jax.lax.stop_gradient(ho_gate), sg_.aux)
            if ho_t is not None:
                terms["ho_reach"] = ho_t
        if cfg.w_far > 0:
            terms["far"] = cfg.w_far * jnp.maximum(0.6 - d_r, 0.0)
        if cfg.w_grip > 0:
            wg = cfg.w_grip
            if cfg.grip_ramp:                          # brought in as the batch's goals per episode rise
                assert cfg.goals == "p2p", "task.grip_ramp: needs goals=p2p (its goals-per-episode mean)"
                g0, g1 = (float(x) for x in cfg.grip_ramp.split(","))
                wg = wg * jnp.clip((jax.lax.stop_gradient(s2.aux["gema"]) - g0) / (g1 - g0), 0.0, 1.0)
            eff = self._grip_effort(env, c, s2)
            if cfg.grip_r0 > 0:                        # only the grip beyond grip_r0 x what the carry needs, while up
                eff = eff * self._grip_gate(c, s, s2, op, rest)
            terms["grip"] = -wg * eff
        if cfg.w_band > 0:                            # the hand-tool force against the band around what the carry needs
            pool = c["pool"]
            assert pool is not None, "task.w_band: needs the object pool (per-world masses)"
            sg = jax.lax.stop_gradient
            m_obj = jnp.asarray(pool["inert"])[sg(s2.aux["oid"]).astype(jnp.int32), 0]
            ov = c["L"]["obj_v"]
            acc = sg(s2.qvel[:, ov:ov + 3] - s.qvel[:, ov:ov + 3]) / cfg.control_dt
            need = m_obj * norm(acc + jnp.asarray([0.0, 0.0, 9.81], F32)) / cfg.band_mu
            lo = cfg.band_lo * need
            hi = jnp.maximum(cfg.band_hi * need, cfg.band_floor)
            Fh = sg(s2.aux["hforce"])
            ok = sg((op[:, 2] > rest + 0.02).astype(F32))
            e = jnp.abs(self._finger_load(env, c, s2))
            tl = env._touching_servos(s2)[:, jnp.asarray(c["_grip"][0])].astype(F32)   # (_finger_load sets c["_grip"])
            load = jnp.sum(e * tl, -1) / jnp.maximum(jnp.sum(tl, -1), 1.0)
            over = jnp.minimum(jnp.maximum(Fh - hi, 0.0) / hi, 3.0)
            under = jnp.minimum(jnp.maximum(lo - Fh, 0.0) / jnp.maximum(lo, 1e-3), 1.0)
            terms["band"] = -cfg.w_band * ok * (over - under) * load
        if cfg.w_ftrack > 0:                          # touching fingers' servo load near a target (Closing the Reality Gap)
            e = jnp.abs(self._finger_load(env, c, s2))
            tl = env._touching_servos(s2)[:, jnp.asarray(c["_grip"][0])].astype(F32)
            ok = jax.lax.stop_gradient((op[:, 2] > rest + 0.02).astype(F32))
            g = jnp.exp(-((e - cfg.ftrack_e) ** 2) / (2.0 * cfg.ftrack_sigma ** 2))
            terms["ftrack"] = cfg.w_ftrack * ok * jnp.sum(g * tl, -1) / jnp.maximum(jnp.sum(tl, -1), 1.0)
        if cfg.w_vib > 0:                             # the tool jerking or chattering (smooth turning and travel are free)
            dv = self.point_vel(env, s2, F) - self.point_vel(env, s)
            prev = jax.lax.stop_gradient(s.aux["vib_dv"]).reshape(dv.shape)
            if cfg.vib == "jerk":
                x = jnp.mean(norm(dv - prev), -1)
            else:
                x = jnp.mean(jnp.sqrt(jnp.maximum(-jnp.sum(dv * prev, -1), 0.0) + 1e-12) - 1e-6, -1)
            wv = cfg.w_vib * (s.aux["vib_n"] >= 2.0).astype(F32)
            if cfg.vib_ramp:
                assert cfg.goals == "p2p", "task.vib_ramp: needs goals=p2p (its goals-per-episode mean)"
                g0, g1 = (float(x_) for x_ in cfg.vib_ramp.split(","))
                wv = wv * jnp.clip((jax.lax.stop_gradient(s2.aux["gema"]) - g0) / (g1 - g0), 0.0, 1.0)
            terms["vib"] = -wv * (jnp.sqrt(1.0 + (x / cfg.vib_scale) ** 2) - 1.0)
        if cfg.w_slip > 0:                            # the tool sliding in the palm's frame while lifted, cm per step
            ok = s.aux["slip_ok"] * jax.lax.stop_gradient((op[:, 2] > rest + 0.02).astype(F32))
            dr = (self.tool_in_palm(env, F, s2) - s.aux["slip_rel"]).reshape(-1, 4, 3)
            terms["slip"] = -cfg.w_slip * ok * 100.0 * jnp.mean(jnp.sqrt(jnp.sum(dr * dr, -1) + 1e-12), -1)
        if cfg.w_touch_force > 0:                     # touching fingers pushing beyond touch_force_free of their limit
            _, k = env.finger_servos()
            q = s2.qpos @ jnp.asarray(c["read"]).T
            load = jnp.abs(s2.aux["tgt"] - q) * jnp.asarray(k)
            over = jnp.maximum(load - cfg.touch_force_free, 0.0) * env._touching_servos(s2)
            terms["touch_force"] = -cfg.w_touch_force * jnp.sum(over * over, -1)
        if cfg.goals == "socket":
            terms["stage"] = cfg.w_stage * s2.aux["stage"]
        if cfg.w_rot > 0:                              # the angle to the goal, smooth at zero: sin(angle / 2) from the matrices
            R, Rg = self.obj_pose(env, F)[1], sg_.aux["goal_R"].reshape(-1, 3, 3)
            sh = jnp.sqrt(jnp.maximum((3.0 - jnp.sum(R * Rg, (1, 2))) / 4.0, 0.0) + 1e-6)
            rot_s = 1.0 - jnp.tanh(sh / math.sin(math.radians(cfg.rot_scale) / 2))
            if cfg.goal_lift_gate:
                gate = jnp.clip(up_ / cfg.goal_gate_h, 0.0, 1.0) if (cfg.goal_gate_h > 0 and cfg.goals != "socket") else lift
                rot_s = gate * rot_s
            terms["rot"] = cfg.w_rot * rot_s
        near = None
        step_tol = jnp.where(s.aux["tol"] > 0, s.aux["tol"], s2.aux["tol"]) if cfg.goals == "p2p" else None
        if cfg.goals == "p2p" and cfg.w_near > 0:
            near = self._near_goal(*(jax.lax.stop_gradient(x) for x in (d_max, rot, step_tol)))
            terms["near"] = cfg.w_near * near.astype(F32)
            if cfg.near_rot > 0:                       # pays the change of g: holding still earns nothing, closing the angle does
                rtol = self._rot_tol_rad(step_tol)
                def g(dm, ang):                        # 1 inside the angle limit, falling smoothly beyond; 0 off the keypoint zone
                    over = jnp.maximum(ang - rtol, 0.0) / math.radians(cfg.near_rot)
                    return (jax.lax.stop_gradient(dm) <= 1.5 * step_tol).astype(F32) * jnp.exp(-over ** 2)
                _, dm0, _, rot0 = self.errors(env, s, env.frames(s))
                terms["rotin"] = cfg.w_near * (g(d_max, rot) - g(dm0, rot0))
            if cfg.near == "curve":                    # a counted step pays the curve; every step pays near_steps x its change
                y, y0 = self._near_curve(d_kp), self._near_curve(self.errors(env, s, env.frames(s))[0])
                terms["near"] = terms["near"] * y
                terms["closer"] = cfg.w_near * cfg.near_steps * (y - y0)
        if cfg.w_stall > 0:                            # penalize hovering/freezing after pickup while outside the goal
            ov = c["L"]["obj_v"]
            v_lin = s2.qvel[:, ov:ov + 3]
            w_ang = s2.qvel[:, ov + 3:ov + 6]
            spd = jnp.sqrt(jnp.sum(v_lin * v_lin, -1) + (0.05 ** 2) * jnp.sum(w_ang * w_ang, -1) + 1e-8)
            still = jnp.exp(-((spd / cfg.stall_v) ** 2))
            lifted_ok = jax.lax.stop_gradient((up_ > 0.04).astype(F32))
            if near is None:
                near = (self._near_goal(*(jax.lax.stop_gradient(x) for x in (d_max, rot, step_tol)))
                        if cfg.goals == "p2p" else jax.lax.stop_gradient(d_max < cfg.tol))
            out_goal = jax.lax.stop_gradient((~near).astype(F32))
            terms["stall"] = -cfg.w_stall * lifted_ok * out_goal * still
        return sum(terms.values()), terms

    def terminated(self, env, s, F):
        p, _ = self.obj_pose(env, F)
        out = self._out(p)
        if self.cfg.goals == "p2p":                    # Play2Perfect ends the episode at max_consecutive_successes
            out = out | (s.aux["goals"] >= P2P_MAX_GOALS)
        if self.cfg.goals in BALL_GOALS:
            out = out | (s.aux["dropped_table"] > 0.5)
        return out


class HandTask(EngineTask):
    """The engine task with relative actions: the servo targets move by dscale * clip(action, -1, 1) per control
    step, inside the actuators' control ranges; the targets are part of the state (aux["tgt"]). With
    task.finger_action = absolute the finger targets follow the action as a position in the control range instead
    (Play2Perfect's hand action, upstream isaacsimenvs/tasks/play/utils/action_utils.py)."""

    def __init__(self, spec, **kw):
        self.P = spec.params()
        if self.P is None:
            super().__init__(spec, backend="jax", **kw)
        else:                                          # the engine Task has no argument for per-world parameters
            from nablaengine import jax_ffi
            init, mode = jax_ffi.init, spec.cfg.inertia
            body = {"com_body": "obj"} if mode == "torso" else {}      # the torso fields' body
            jax_ffi.init = lambda *a, **k: init(*a, params=self.P, **body, **k)
            try:
                super().__init__(spec, backend="jax", **kw)
            finally:
                jax_ffi.init = init
            lay = self.info["com_layout"]
            # columns of the com row: the size; the mass and three moments (body) or the three moments (torso)
            inert = {"body": ("params.body_inertial", 7, 0), "torso": ("params.torso_inertia", 3, 1), "fixed": None}[mode]
            w_size = self.P.osize_width()
            assert lay["params.object_size"][1] == w_size and (inert is None or lay[inert[0]][1] == inert[1]), lay
            self._com = (int(self.info["com_words"]), lay["params.object_size"][0],
                         None if inert is None else (lay[inert[0]][0], inert[2]))
            self._xfrc = lay["params.xfrc"][0] if "params.xfrc" in lay else None
        self.ctrl_lo, self.ctrl_hi = self.action_low, self.action_high
        self.action_low = -np.ones(self.nu, np.float32)
        self.action_high = np.ones(self.nu, np.float32)

    def clamp(self, action):
        return jnp.clip(action, -1.0, 1.0)

    def obs_seen(self, state, seen):
        """The observation vector with the object's pose replaced by seen (HandPlay.obs)."""
        d = self.spec.obs(self, state, self.frames(state), seen=seen)
        return jnp.concatenate([v.reshape(v.shape[0], -1) for v in d.values()], -1)

    def targets(self, state, action):
        c = self.spec.consts(self)
        a, tgt, lo, hi = self.clamp(action), state.aux["tgt"], jnp.asarray(c["lo"]), jnp.asarray(c["hi"])
        ds = jnp.asarray(c["dscale"])
        if getattr(self, "gain_set", None) is not None:  # (tools/gainopt.py) the third row: factors on the arm's speed caps
            f = self.gain_set[2]                       # (7,) or one row per world
            ds = ds * jnp.ones(f.shape[:-1] + ds.shape, ds.dtype).at[..., jnp.asarray(c["L"]["base_act"])].set(f)
        delta = jnp.clip(tgt + ds * a, lo, hi)
        if not c["fabs"].any():
            out = delta
        else:
            k = self.spec.cfg.finger_ema               # a convex mix of two points of the range: no clip, no flat part
            out = jnp.where(jnp.asarray(c["fabs"]), k * (lo + 0.5 * (a + 1.0) * (hi - lo)) + (1.0 - k) * tgt, delta)
        return self._force_cap(c, state, self._finger_cap(c, state, out))

    def finger_servos(self):
        """Per actuator: the finger (index into the tip bodies) whose chain holds its joint, -1 for the rest; and kp over
        the force limit (1 / rad: the share of the limit one radian of servo error pushes with)."""
        if getattr(self, "_fs", None) is None:
            import mujoco
            c, m = self.spec.consts(self), self.original
            names = [m.body(i).name for i in range(m.nbody)]
            fing = (np.asarray(c["dscale"]) > 0) & ~np.isin(np.arange(self.nu), c["L"]["base_act"])
            fof = np.full(self.nu, -1)
            roots = set(self.spec.hand_roots())
            for fi, t0 in enumerate(c["L"]["tip_bodies"]):
                bs, b = set(), int(t0)
                while b > 0 and names[b] not in roots:
                    bs.add(b); b = int(m.body_parentid[b])
                for i in np.nonzero(fing)[0]:
                    if int(m.actuator_trntype[i]) == int(mujoco.mjtTrn.mjTRN_TENDON):
                        jid = int(m.wrap_objid[m.tendon_adr[int(m.actuator_trnid[i, 0])]])
                    else:
                        jid = int(m.actuator_trnid[i, 0])
                    if int(m.jnt_bodyid[jid]) in bs:
                        fof[i] = fi
            lim = np.where(m.actuator_forcelimited, np.abs(m.actuator_forcerange).max(-1), np.inf)
            self._fs = (fof, (m.actuator_gainprm[:, 0] / lim).astype(np.float32))
        return self._fs

    def _touching_servos(self, state):
        """(B, nu) 1 for the servos of fingers whose tip touched the tool in the last step (no gradient)."""
        fof, _ = self.finger_servos()
        tipc = jax.lax.stop_gradient(state.aux["tipc"])
        return (tipc[:, jnp.asarray(np.maximum(fof, 0))] > 0) & jnp.asarray(fof >= 0)[None]

    def _force_cap(self, c, state, t):
        """task.force_cap: touching fingers' targets within force_cap x limit / kp of their joints' angles."""
        cfg = self.spec.cfg
        cap = cfg.force_cap
        if cfg.grip_ctrl > 0:                          # task.grip_ctrl: the grip layer's cap per world, raised on slip
            assert cap <= 0, "task.grip_ctrl: not with task.force_cap"
            cap = jax.lax.stop_gradient(state.aux["gc_cap"])[:, None]
        elif cap <= 0:
            return t
        _, k = self.finger_servos()
        q = state.qpos @ jnp.asarray(c["read"]).T
        r = cap / jnp.asarray(np.maximum(k, 1e-6))
        return jnp.where(self._touching_servos(state), jnp.clip(t, q - r, q + r), t)

    def _finger_cap(self, c, state, t):
        """task.finger_cap_deg: finger servo targets kept within the cap of their joints' angles."""
        cap = self.spec.cfg.finger_cap_deg
        if cap <= 0:
            return t
        q = state.qpos @ jnp.asarray(c["read"]).T
        fm = jnp.asarray((np.asarray(c["dscale"]) > 0) & ~np.isin(np.arange(self.nu), c["L"]["base_act"]))
        r = math.radians(cap)
        return jnp.where(fm, jnp.clip(t, q - r, q + r), t)

    # ------------------------------------------------------------------ the arm servos' command (arm_ff, _modal, _gain_span)
    def _arm_consts(self):
        if getattr(self, "_ac", None) is None:
            import mujoco
            m, c = self.original, self.spec.consts(self)
            J = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in self.spec.arm_joints()]
            act = np.asarray(c["L"]["base_act"])
            assert [int(m.actuator_trnid[a, 0]) for a in act] == J, "the arm's servos in joint order"
            kp, kd = self.spec.arm_gains()
            assert np.allclose(m.actuator_gainprm[act, 0], kp) and np.allclose(m.actuator_biasprm[act, 2], -np.array(kd), atol=1e-3)
            bj = [int(m.jnt_bodyid[j]) for j in J]
            ob = int(c["L"]["obj_body"])

            def under(b, a):                           # body b hangs on body a
                while b > 0:
                    if b == a:
                        return 1.0
                    b = int(m.body_parentid[b])
                return 0.0
            Ri = np.zeros((m.nbody, 9))
            for b in range(m.nbody):
                mujoco.mju_quat2Mat(Ri[b], m.body_iquat[b])
            Ri = Ri.reshape(-1, 3, 3)
            Ib = np.einsum("bij,bj,bkj->bik", Ri, m.body_inertia, Ri)
            self._ac = dict(act=act, qa=m.jnt_qposadr[J], va=m.jnt_dofadr[J], kp=np.array(kp, np.float32), kd=np.array(kd, np.float32),
                            bj=np.array(bj), axis=np.array(m.jnt_axis[J], np.float32), jpos=np.array(m.jnt_pos[J], np.float32),
                            under=np.array([[under(b, a) for b in range(m.nbody)] for a in bj], np.float32), ob=ob,
                            mass=np.array(m.body_mass, np.float32), ipos=np.array(m.body_ipos, np.float32), Ib=Ib.astype(np.float32),
                            arma=np.array(m.dof_armature[m.jnt_dofadr[J]], np.float32),
                            pad=[i for i, n in enumerate(c["L"]["names"]) if n.startswith("pad")])
        return self._ac

    def arm_mass(self, state, n=4, load=True):
        """(B, n, n): the mass matrix of the first n arm joints with everything beyond them held still, from the body
        poses; with load, a tool that at least two fingertips press on counts as part of the hand (a point mass)."""
        ac, F = self._arm_consts(), self.frames(state)
        R, bj = F.xmat, ac["bj"][:n]
        com = F.xpos + jnp.einsum("bnij,nj->bni", R, jnp.asarray(ac["ipos"]))
        Iw = jnp.einsum("bnij,njk,bnlk->bnil", R, jnp.asarray(ac["Ib"]), R)
        z = jnp.einsum("bjik,jk->bji", R[:, bj], jnp.asarray(ac["axis"][:n]))
        o = F.xpos[:, bj] + jnp.einsum("bjik,jk->bji", R[:, bj], jnp.asarray(ac["jpos"][:n]))
        U, m = jnp.asarray(ac["under"][:n]), jnp.asarray(ac["mass"])
        Jv = jnp.cross(z[:, :, None, :], com[:, None] - o[:, :, None, :]) * U[None, :, :, None]
        M = (jnp.einsum("bink,bjnk,n->bij", Jv, Jv, m) + jnp.einsum("bik,in,bnkl,jn,bjl->bij", z, U, Iw, U, z)
             + jnp.diag(jnp.asarray(ac["arma"][:n])))
        pool = self.spec.consts(self)["pool"]
        if load and pool is not None:
            mo = jnp.asarray(pool["inert"])[state.aux["oid"].astype(jnp.int32), 0] * (state.aux["tipc"].sum(-1) >= 2)
            Jo = jnp.cross(z, F.xpos[:, ac["ob"]][:, None] - o)
            M = M + mo[:, None, None] * jnp.einsum("bik,bjk->bij", Jo, Jo)
        return M

    def command(self, state, tgt, action=None):
        """The position command the servos get for the target tgt. The servo's torque is kp (u - q) - kd q'; the wanted
        torque s kp (tgt - q) - (D q') + ff kd tgt' follows from u = q + s (tgt - q) - (D - kd) q' / kp + ...; u is held
        for the control step while the servo's own kp, kd act continuously."""
        cfg = self.spec.cfg
        if cfg.arm_ff == 0 and cfg.arm_modal == 0 and cfg.arm_gain_span == 1 and getattr(self, "gain_set", None) is None:
            return tgt
        ac = self._arm_consts()
        act, kp, kd = ac["act"], jnp.asarray(ac["kp"]), jnp.asarray(ac["kd"])
        q, v, ta = state.qpos[:, ac["qa"]], state.qvel[:, ac["va"]], tgt[:, act]
        u, s, d = ta, 1.0, kd
        if cfg.arm_gain_span > 1:
            assert action is not None, "task.arm_gain_span: command needs the action"
            s = jnp.exp(jnp.log(cfg.arm_gain_span) * self.clamp(action)[:, ac["pad"][0]])[:, None]
            d = kd * jnp.sqrt(s)
        if getattr(self, "gain_set", None) is not None:  # (tools/gainopt.py) factors on gain and damping, (7,) each
            s, d = s * self.gain_set[0], d * self.gain_set[1]
        scaled = cfg.arm_gain_span > 1 or getattr(self, "gain_set", None) is not None
        u = q + s * (ta - q) - (d - kd) / kp * v if scaled else u
        tv = (ta - state.aux["tgt"][:, act]) / cfg.control_dt   # the target's speed
        if cfg.arm_ff > 0:                             # (written as before the modal fix: bitwise the same)
            u = u + cfg.arm_ff * d / kp * (ta - state.aux["tgt"][:, act]) / cfg.control_dt
        if cfg.arm_modal > 0:                          # joints 1-4: the modal damping D in place of the diagonal d
            n = 4
            M = jax.lax.stop_gradient(self.arm_mass(state, n))
            Li = jnp.linalg.inv(jnp.linalg.cholesky(M))
            sk = jnp.broadcast_to(s * kp, v.shape)[:, :n]        # the stiffness the lines above give
            lam, V = jnp.linalg.eigh(jnp.einsum("bij,bj,bkj->bik", Li, sk, Li))
            Q = jnp.linalg.solve(Li, V)                # M = Q Q', K = Q diag(lam) Q'
            D = 2 * cfg.arm_modal * jnp.einsum("bij,bj,bkj->bik", Q, jnp.sqrt(lam), Q)
            Dx = jax.lax.stop_gradient(D) - jax.vmap(jnp.diag)(jnp.broadcast_to(d, v.shape)[:, :n])
            w = -v[:, :n] + (cfg.arm_ff * tv[:, :n] if cfg.arm_ff > 0 else 0.0)
            u = u.at[:, :n].add(jnp.einsum("bij,bj->bi", Dx, w) / kp[:n])
        c = self.spec.consts(self)
        return tgt.at[:, act].set(jnp.clip(u, jnp.asarray(c["lo"])[act], jnp.asarray(c["hi"])[act]))

    def tip_contacts(self, con):
        """(B, 5): 1 where the fingertip presses on the object in the step's last substep."""
        T = jnp.asarray(self.spec.pair_tip(self))
        idx = jnp.where(con["valid"] & (con["force_normal"] > 0), con["pair"], T.shape[0] - 1)
        return jnp.max(T[idx], 1)

    def com(self, state):
        """The engine's per-world input row: each world's box half extents, mass and principal moments (zero COM
        offsets), at the columns the build names; None for a build without per-world parameters."""
        if self.P is None:
            return None
        W, o_size, o_inert = self._com
        pool = self.spec.consts(self)["pool"]
        if pool is not None:                            # the world's pool object: geom blocks and inertial row
            oid = jax.lax.stop_gradient(state.aux["oid"]).astype(jnp.int32)
            blk, inert = jnp.asarray(pool["blk"])[oid], jnp.asarray(pool["inert"])[oid]
            com = jnp.zeros((oid.shape[0], W), F32).at[:, o_size:o_size + blk.shape[1]].set(blk)
            com = com.at[:, o_inert[0]:o_inert[0] + 7].set(inert)
            if self._xfrc is not None:                 # this step's push: force, torque (world), at the centre of mass
                f, t = self.push(state, inert[:, 0])
                c0 = inert[:, 4:7] + jnp.asarray([scene.P2P_IPOS0, 0.0, 0.0], F32)   # the inertial row's offset is from P2P_IPOS0
                com = com.at[:, self._xfrc:self._xfrc + 9].set(jnp.concatenate([f, t, c0], -1))
            return com
        size = jax.lax.stop_gradient(state.aux["osize"])
        B, mass = size.shape[0], float(self.spec.cfg.mass)
        com = jnp.zeros((B, W), F32).at[:, o_size:o_size + 3].set(size)
        if o_inert is None:
            return com
        x, y, z = size[:, 0] ** 2, size[:, 1] ** 2, size[:, 2] ** 2
        inert = jnp.stack([jnp.full((B,), mass, F32), mass / 3.0 * (y + z), mass / 3.0 * (x + z),
                           mass / 3.0 * (x + y)], -1)[:, o_inert[1]:]
        return com.at[:, o_inert[0]:o_inert[0] + inert.shape[1]].set(inert)

    def push(self, state, mass):
        """(force, torque) (B, 3) on the tool in this control step (task.push_*): each fires with the world's chance
        aux["push_p"], drawn from the world's seed and the step, so a stored state always gets the same; only once the
        tool has been lifted: a latch, set once its centre is 15 cm above its rest height, until the episode ends
        (Play2Perfect's lift latch at 15 cm, from the previous step), and only while a fingertip touches the tool (its
        contact in the previous step's last substep; Play2Perfect also pushes a dropped tool lying on the table).
        With task.push_decay the push lasts: lasting_push, under the same two conditions."""
        cfg = self.spec.cfg
        a = state.aux
        on = jax.lax.stop_gradient(a["plift"]) > 0.5
        on = on & (jax.lax.stop_gradient(a["tipc"]).sum(-1) > 0)   # and a fingertip touches it: no pushes on a dropped tool
        m = jax.lax.stop_gradient(mass)[:, None]
        if cfg.push_decay > 0:
            w = jnp.where(on[:, None], m * self.lasting_push(a, state.t), 0.0)
            return w[:, :3], w[:, 3:]
        ff, ft, nf, nt = self.push_draws(a, state.t)
        f = jnp.where((on & ff)[:, None], cfg.push_force * m * nf, 0.0)
        t = jnp.where((on & ft)[:, None], cfg.push_torque * m * nt, 0.0)
        return f, t

    def push_draws(self, a, t):
        """Whether a force and a torque fire at step t in each world, and their normal draws (B, 3) each."""
        def draw(seed, t):
            k = jax.random.split(jax.random.fold_in(jax.random.fold_in(jax.random.PRNGKey(31), seed.astype(jnp.int32).astype(jnp.uint32)),
                                                    t.astype(jnp.uint32)), 4)
            return (jax.random.uniform(k[0], ()), jax.random.uniform(k[1], ()),
                    jax.random.normal(k[2], (3,), F32), jax.random.normal(k[3], (3,), F32))
        uf, ut, nf, nt = jax.vmap(draw)(jax.lax.stop_gradient(a["gseed"]), t)
        p = jax.lax.stop_gradient(a["push_p"])
        return uf < p, ut < p, nf, nt

    def lasting_push(self, a, t):
        """(B, 6) force and torque per kg in step t (task.push_decay, OpenAI's cube, arXiv 1808.00177 C.2): a new draw where
        one fires, else that of the step before (aux["push_w"]) faded by push_decay per 80 ms. It runs from the episode's
        start, also while push() applies nothing."""
        cfg = self.spec.cfg
        ff, ft, nf, nt = self.push_draws(a, t)
        old = jax.lax.stop_gradient(a["push_w"]) * cfg.push_decay ** (cfg.control_dt / 0.08)
        return jnp.concatenate([jnp.where(ff[:, None], cfg.push_force * nf, old[:, :3]),
                                jnp.where(ft[:, None], cfg.push_torque * nt, old[:, 3:])], -1)

    def physics(self, qpos, qvel, warm, ctrl, substeps, contacts=False, com=None):
        """As the engine Task's, with the per-world input row com (None: the Task's own, zeros)."""
        ck = int(self.spec.cfg.adj_clamp_kv)
        ckw = {} if ck < 0 else {"clamp_kv": ck}       # task.adj_clamp_kv: the adjoint's variant (-1: the engine's)
        if com is None:
            assert self.P is None, "a build with per-world sizes needs the com row"
            if not ckw:
                return super().physics(qpos, qvel, warm, ctrl, substeps, contacts=contacts)
            com = jnp.zeros((qpos.shape[0], self._com_words), F32)   # (the engine Task's own row)
        from nablaengine.envs.env import MAX_SUBSTEPS
        fr = jnp.ones((qpos.shape[0],), F32)
        left, con = int(substeps), None
        while left:
            k = min(left, MAX_SUBSTEPS)
            if contacts and k == left:
                qpos, qvel, warm, ctab = self._ffi.step(qpos, qvel, warm, ctrl, fr, com, iterations=self.iterations,
                                                        substeps=k, contacts=True, **ckw)
                con = {key: jax.lax.stop_gradient(v) for key, v in self._ffi.contact_table(ctab).items()}
            else:
                qpos, qvel, warm = self._ffi.step(qpos, qvel, warm, ctrl, fr, com, iterations=self.iterations,
                                                  substeps=k, **ckw)
            left -= k
        return (qpos, qvel, warm, con) if contacts else (qpos, qvel, warm)

    def step(self, state, action):
        tgt = self.targets(state, action)
        cfg = self.spec.cfg
        if cfg.adapt > 1 or cfg.jump or cfg.calls or cfg.split:
            assert self.P is None, "adapt, jump, calls, split: not with task.sizes"
            assert (cfg.arm_ff == 0 and cfg.arm_modal == 0 and cfg.arm_gain_span == 1
                    and getattr(self, "gain_set", None) is None), \
                "adapt, jump, calls, split: not with task.arm_ff, arm_modal, arm_gain_span or a gain set"
            q, v, w, con, extra = self._step_x(state, tgt)
            aux = {**state.aux, **extra}
        else:
            q, v, w, con = self.physics(state.qpos, state.qvel, state.warm, self.command(state, tgt, action),
                                        self.n_sub * self.refine, contacts=True, com=self.com(state))
            aux = state.aux
        s2 = self._attach(TaskState(q, v, w, state.t + 1, aux))
        if cfg.goals in BALL_GOALS:
            kw = dict(hand_in=(self.hand_force(con) > 0.0).astype(F32),
                      wall_in=self.geom_touch(con, "wall") if cfg.goals == "wall" else None,
                      table_in=self.geom_touch(con, "table"))
            if len(self.spec.hand_roots()) == 2:
                kw["side_in"] = self.side_touch(con)
            a2 = self.spec.after(self, s2, tgt, self.tip_contacts(con), **kw)
        else:
            a2 = self.spec.after(self, s2, tgt, self.tip_contacts(con))
        if cfg.w_band > 0 or cfg.grip_r0 > 0:          # the hand-tool normal force at the step's last substep
            a2 = {**a2, "hforce": self.hand_force(con)}
        return self._attach(s2._replace(aux=a2), s2)

    def geom_touch(self, con, name):
        """(B,) 1.0 where static geom `name` presses on the object geom `obj` in the step's last substep."""
        cache = getattr(self, "_gt_mask", None)
        if cache is None:
            cache = self._gt_mask = {}
        if name not in cache:
            m = self.model
            mask = np.zeros(m.npair + 1, np.float32)
            for p in range(m.npair):
                n1, n2 = m.geom(int(m.pair_geom1[p])).name, m.geom(int(m.pair_geom2[p])).name
                if {n1, n2} == {"obj", name}:
                    mask[p] = 1.0
            cache[name] = mask
        M = jnp.asarray(cache[name])
        pair = jnp.where(con["pair"] >= 0, con["pair"], M.shape[0] - 1)
        fn = jnp.where(con["valid"], jnp.maximum(con["force_normal"], 0.0), 0.0)
        return jax.lax.stop_gradient((jnp.sum(fn * M[pair], -1) > 0.0).astype(F32))

    def hand_force(self, con):
        """(B,) summed normal force (N) of the contacts between the object and the hand(s) (each palm body and every
        body below it), no gradient."""
        if getattr(self, "_hp", None) is None:
            self._hp = geom.hand_obj_pairs(self)
        HP = jnp.asarray(self._hp)
        pair = jnp.where(con["pair"] >= 0, con["pair"], HP.shape[0] - 1)
        fn = jnp.where(con["valid"], jnp.maximum(con["force_normal"], 0.0), 0.0)
        return jax.lax.stop_gradient(jnp.sum(fn * HP[pair], -1))

    def side_touch(self, con):
        """(B, 2) 1.0 where left / right hand subtree presses on the object in the step's last substep."""
        if getattr(self, "_sp_side", None) is None:
            from nablaengine.envs.dmc import _pair_bodies
            m = self.original
            names = [m.body(i).name for i in range(m.nbody)]
            ob = self.spec.consts(self)["L"]["obj_body"]
            b1, b2 = (np.asarray(x) for x in _pair_bodies(self))
            mats = []
            for r in self.spec.hand_roots():
                sub = {names.index(r)}
                for b in range(m.nbody):
                    if int(m.body_parentid[b]) in sub:
                        sub.add(b)
                hp = np.zeros(len(b1) + 1, np.float32)
                hp[:len(b1)] = [((x in sub) and y == ob) or ((y in sub) and x == ob) for x, y in zip(b1, b2)]
                mats.append(hp)
            self._sp_side = np.stack(mats, -1)
        M = jnp.asarray(self._sp_side)
        pair = jnp.where(con["pair"] >= 0, con["pair"], M.shape[0] - 1)
        fn = jnp.where(con["valid"], jnp.maximum(con["force_normal"], 0.0), 0.0)
        return jax.lax.stop_gradient((jnp.sum(fn[..., None] * M[pair], 1) > 0.0).astype(F32))

    # ------------------------------------------------------------------ contact switches: adaptive steps, switch time
    def _one(self, q, v, w, ctrl, hs, com):
        """One substep of hs (B,) times the model's timestep (forest_engine.hscale; hs = 1 without it) and its contact
        table (the contacts found at the start positions, which act during the substep)."""
        q, v, w, ctab = self._ffi.step(q, v, w, ctrl, hs, com, iterations=self.iterations, substeps=1, contacts=True)
        return q, v, w, {k: jax.lax.stop_gradient(x) for k, x in self._ffi.contact_table(ctab).items()}

    def _pattern(self, con):
        """(B, npair): the number of contacts of every pair in a contact table."""
        npair = int(self.model.npair)
        idx = jnp.where(con["pair"] >= 0, con["pair"], npair)
        return jnp.sum(jax.nn.one_hot(idx, npair + 1, dtype=jnp.int32), 1)[:, :npair]

    def _adaptive(self, q, v, w, ctrl, R, com):
        """One substep as one step and as R steps of a R-th of its length; the R steps are kept in the worlds where the
        contact pattern changes at one of their starts (a contact starts or ends inside the substep). Returns the
        state, the last contact table, the table at the substep's start and the refined worlds (B,)."""
        B = q.shape[0]
        one = jnp.ones((B,), F32)
        qc, vc, wc, cc = self._one(q, v, w, ctrl, one, com)
        p0 = self._pattern(cc)
        qr, vr, wr, changed = q, v, w, jnp.zeros((B,), bool)
        for r in range(R):
            qr, vr, wr, cr = self._one(qr, vr, wr, ctrl, one / R, com)
            if r:
                changed = changed | jnp.any(self._pattern(cr) != p0, -1)

        def sel(x, y):
            return jnp.where(changed.reshape((B,) + (1,) * (x.ndim - 1)), x, y)
        return sel(qr, qc), sel(vr, vc), sel(wr, wc), {k: sel(cr[k], cc[k]) for k in cc}, cc, changed

    def _jconsts(self):
        if getattr(self, "_jc", None) is None:
            import mujoco
            from nablaengine.envs.dmc import _pair_bodies
            m0, c = self.original, self.spec.consts(self)
            ob = int(c["L"]["obj_body"])
            b1, b2 = _pair_bodies(self)
            Ri = np.zeros(9)
            mujoco.mju_quat2Mat(Ri, np.asarray(m0.body_iquat[ob], np.float64))
            Ri = Ri.reshape(3, 3)
            inertia = Ri @ np.diag(np.asarray(m0.body_inertia[ob], np.float64)) @ Ri.T
            self._jc = dict(ob=ob, b1=np.maximum(b1, 0), b2=np.maximum(b2, 0), Iinv=np.linalg.inv(inertia).astype(np.float32),
                            ipos=np.asarray(m0.body_ipos[ob], np.float32), mass=float(m0.body_mass[ob]),
                            ov=int(c["L"]["obj_v"]), npair=int(self.model.npair))
            # jump_exact: k/b of each pair's soft constraint (MuJoCo: b = 2/(dmax tc), k = d(r)/(dmax^2 tc^2 zeta^2),
            # so k/b = d / (2 dmax tc zeta^2); d(r) taken at the end of the solimp width, i.e. dmax), and the slot past
            # the last pair for unused table rows
            pm = self.model                            # the engine's model, whose contacts are explicit pairs
            tc, zeta = np.asarray(pm.pair_solref[:, 0], np.float64), np.asarray(pm.pair_solref[:, 1], np.float64)
            assert (tc > 0).all() and (zeta > 0).all(), "jump_exact: the standard solref form only"
            kb = 1.0 / (2.0 * tc * zeta ** 2)
            self._jc["kb"] = np.append(kb, 0.0).astype(np.float32)
        return self._jc

    def _integrate(self, q, dq):
        """q (B, nq) moved by the tangent dq (B, nv): slide and hinge joints add, free joints add the world linear part
        and turn the quaternion by the body-frame rotation vector (as mj_integratePos)."""
        if getattr(self, "_jmap", None) is None:
            m0 = self.original
            sq, sd, free = [], [], []
            for j in range(m0.njnt):
                ty, qa, da = int(m0.jnt_type[j]), int(m0.jnt_qposadr[j]), int(m0.jnt_dofadr[j])
                assert ty in (0, 2, 3), "jump_local: free, slide and hinge joints only"
                if ty == 0:
                    free.append((qa, da))
                else:
                    sq.append(qa)
                    sd.append(da)
            self._jmap = (np.asarray(sq, np.int32), np.asarray(sd, np.int32), free)
        sq, sd, free = self._jmap
        q = q.at[:, sq].add(dq[:, sd])
        for qa, da in free:
            q = q.at[:, qa:qa + 3].add(dq[:, da:da + 3])
            q = q.at[:, qa + 3:qa + 7].set(quat_mul(q[:, qa + 3:qa + 7], quat_exp(dq[:, da + 3:da + 6])))
        return q

    def _jump(self, X, Rm, now, prev, h, K, mot=None, fine=None):
        """The switch-time term at the start of a substep: zero in value, its gradient that of moving each contact
        switch of the object in time. X, Rm: body positions (B, nb, 3) and rotations (B, nb, 3, 3) at the substep's
        start and the K before it (differentiable); now, prev: the contact tables there and one substep earlier. A
        contact of now without a match in prev started between the two starts, one of prev without a match in now
        ended there. Its gap over the K+1 starts (the contact point carried with both bodies) gives a polynomial of
        degree K whose root t* in [-h, 0] dates the switch; t* is differentiated implicitly (dt* = -dg / g'(t*), |g'|
        at least jump_vmin). Started contacts act for -t* longer, ended ones for h + t* shorter than the discrete step
        has them: the term is (that time - its value) times the contact force's rate of change of the object's
        velocity (linear, and angular in the object's frame). Returns (dv, dw), each (B, 3)."""
        jc, cfg = self._jconsts(), self.spec.cfg
        sg = jax.lax.stop_gradient
        npair, ob = jc["npair"], jc["ob"]
        b1a, b2a = jnp.asarray(jc["b1"]), jnp.asarray(jc["b2"])
        tau = [-k * h for k in range(max(K, 1) + 1)]

        def lag(t, g):                                 # the polynomial through (tau_k, g_k) at t
            out = 0.0
            for k in range(K + 1):
                L = 1.0
                for i in range(K + 1):
                    if i != k:
                        L = L * (t - tau[i]) / (tau[k] - tau[i])
                out = out + g[k] * L
            return out

        def matched(a, b):
            same = (a["pair"][:, :, None] == b["pair"][:, None, :]) & (b["pair"][:, None, :] >= 0)
            d = jnp.sqrt(jnp.sum((a["pos"][:, :, None, :] - b["pos"][:, None, :, :]) ** 2, -1))
            return jnp.any(same & (d < cfg.jump_match), -1)

        dv = jnp.zeros((X[0].shape[0], 3), F32)
        dw = jnp.zeros_like(dv)
        for con, other, ref, started in ((now, prev, 0, True), (prev, now, 1, False)):
            if (cfg.jump_onset or cfg.jump_exact) and not started:
                continue
            valid = con["pair"] >= 0
            ev = valid & ~matched(con, other)
            pr = jnp.where(valid, con["pair"], npair)
            b1, b2 = b1a[pr], b2a[pr]
            ev = ev & ((b1 == ob) | (b2 == ob)) & (pr < npair)
            # the table's unused slots hold arbitrary numbers: replaced before any arithmetic, since a NaN in the branch
            # jnp.where drops still turns its gradient into NaN
            v3 = valid[..., None]
            x, n = jnp.where(v3, con["pos"], 0.0), jnp.where(v3, con["normal"], 0.0)
            d, f = jnp.where(valid, con["dist"], 1.0), jnp.where(v3, con["force"], 0.0)
            ok = jnp.isfinite(d) & jnp.all(jnp.isfinite(x) & jnp.isfinite(n) & jnp.isfinite(f), -1)
            x, n = jnp.where(ok[..., None], x, 0.0), jnp.where(ok[..., None], n, 0.0)
            d, f = jnp.where(ok, d, 1.0), jnp.where(ok[..., None], f, 0.0)
            ev = ev & ok
            f_det, f_fine = f, jnp.zeros_like(f)

            def at(k, b):
                Xb = jnp.take_along_axis(X[k], b[..., None], 1)
                Rb = jnp.take_along_axis(Rm[k], b[..., None, None], 1)
                return Xb, Rb
            if mot is None:
                X1r, R1r = at(ref, b1)
                X2r, R2r = at(ref, b2)
                m1 = mtv(sg(R1r), sg(x - X1r))      # the contact point on each body
                m2 = mtv(sg(R2r), sg(x - X2r))
                P1r = sg(X1r + mv(R1r, m1))
                P2r = sg(X2r + mv(R2r, m2))
                g = []
                for k in range(K + 1):
                    X1, R1 = at(k, b1)
                    X2, R2 = at(k, b2)
                    P1, P2 = X1 + mv(R1, m1), X2 + mv(R2, m2)
                    g.append(d + jnp.sum(n * ((P2 - P2r) - (P1 - P1r)), -1))
                gv = [sg(x_) for x_ in g]

                def fn(t, c):
                    return lag(t, c)
                cg, cs = g, gv
            else:
                # the local model: the same carried-point gap, as a function of time along the motion from this
                # table's start (q there, the substep's velocity v0 and acceleration a), and its exact value, first
                # and second time derivative there (forward-mode through forward kinematics); all three keep their
                # gradient to the state
                q0, qm1, v0, acc = mot
                qa, va, tr = (q0, v0, 0.0) if started else (qm1, v0 - acc * h, -h)

                def frames(s):
                    F = self.kin.fk(self.o, self._integrate(qa, va * s + 0.5 * acc * (s * s)))
                    return F.xpos, F.xmat

                def take(Xs, Rs, b):
                    return (jnp.take_along_axis(Xs, b[..., None], 1),
                            jnp.take_along_axis(Rs, b[..., None, None], 1))
                Xa, Ra = frames(jnp.zeros((), F32))
                (X1r, R1r), (X2r, R2r) = take(sg(Xa), sg(Ra), b1), take(sg(Xa), sg(Ra), b2)
                m1 = mtv(R1r, sg(x) - X1r)
                m2 = mtv(R2r, sg(x) - X2r)
                P1r, P2r = X1r + mv(R1r, m1), X2r + mv(R2r, m2)

                def G(s):
                    Xs, Rs = frames(s)
                    (X1, R1), (X2, R2) = take(Xs, Rs, b1), take(Xs, Rs, b2)
                    P1, P2 = X1 + mv(R1, m1), X2 + mv(R2, m2)
                    return d + jnp.sum(n * ((P2 - P2r) - (P1 - P1r)), -1)

                def dG(s):
                    return jax.jvp(G, (s,), (jnp.ones_like(s),))[1]
                s0 = jnp.zeros((), F32)
                c0 = G(s0)
                c1, c2 = jax.jvp(dG, (s0,), (jnp.ones_like(s0),))
                cg, cs = (c0, c1, c2), (sg(c0), sg(c1), sg(c2))

                def fn(t, c):
                    u = t - tr
                    return c[0] + c[1] * u + 0.5 * c[2] * u * u
            lo, hi = jnp.full_like(d, tau[1]), jnp.zeros_like(d)
            flo, fhi = fn(lo, cs), fn(hi, cs)
            bracket = jnp.sign(flo) != jnp.sign(fhi)
            def bis(_, c):
                lo, hi, flo = c
                mid = 0.5 * (lo + hi)
                fm = fn(mid, cs)
                left = jnp.sign(fm) == jnp.sign(flo)
                return jnp.where(left, mid, lo), jnp.where(left, hi, mid), jnp.where(left, fm, flo)
            lo, hi, flo = jax.lax.fori_loop(0, 30, bis, (lo, hi, flo))
            f0, f1 = fn(jnp.zeros_like(d), cs), fn(jnp.full_like(d, tau[1]), cs)
            lin = -f0 * h / jnp.where(jnp.abs(f0 - f1) > 1e-12, f0 - f1, 1e-12)
            t0 = jnp.where(bracket, 0.5 * (lo + hi), jnp.clip(lin, tau[1], 0.0))
            if fine is not None:
                # the switch's time from the fine re-simulation of the substep: fine[j] is the contact table at
                # -h + j h / R (j = 0..R); a started contact switches before the first fine start that has it, an
                # ended one before the first that lacks it; no such start: the fine run has no switch here
                Rf = len(fine) - 1
                P = jnp.stack([matched(con, fine[j]) for j in range(1, Rf + 1)])          # (R, B, M)
                hit = P if started else ~P
                first = jnp.argmax(hit, 0)
                bracket = jnp.any(hit, 0)
                t0 = jnp.where(bracket, -h + (first + 0.5) * (h / Rf), t0)
                if started and getattr(self, "_probe", None) is not None:
                    # the force of this contact at the first fine start that has it: within h / Rf of the touch
                    def mforce(tb):
                        same = (con["pair"][:, :, None] == tb["pair"][:, None, :]) & (tb["pair"][:, None, :] >= 0)
                        dd = jnp.sqrt(jnp.sum((con["pos"][:, :, None, :] - tb["pos"][:, None, :, :]) ** 2, -1))
                        same = same & (dd < cfg.jump_match)
                        oh = jax.nn.one_hot(jnp.argmax(same, -1), same.shape[-1]) * jnp.any(same, -1, keepdims=True)
                        ff = jnp.where(jnp.isfinite(tb["force"]), tb["force"], 0.0)
                        return jnp.einsum("bmk,bkc->bmc", oh, ff)
                    Ff = jnp.stack([mforce(fine[j]) for j in range(1, Rf + 1)])              # (R, B, M, 3)
                    f_fine = jnp.take_along_axis(Ff, first[None, ..., None], 0)[0]
            if mot is None:
                eps = 1e-3 * h
                slope = (fn(t0 + eps, cs) - fn(t0 - eps, cs)) / (2 * eps)
            else:
                slope = cs[1] + cs[2] * (t0 - tr)                            # exact
            slope_raw = slope
            vmin = 1e-4 if cfg.jump_exact else cfg.jump_vmin
            if cfg.jump_exact:                                               # the force jump at gap zero
                kb = jnp.asarray(jc["kb"])[pr]
                rate = sg(jnp.abs(slope))
                f = f * (rate / (rate + kb * sg(jnp.maximum(-d, 0.0)) + 1e-12))[..., None]
            slope = jnp.where(slope >= 0, jnp.maximum(slope, vmin), jnp.minimum(slope, -vmin))
            if started and getattr(self, "_probe", None) is not None:
                # tools/onsetprobe.py: the onset events of the object as numbers (no effect on the step)
                jax.debug.callback(self._probe, dict(
                    ev=ev & bracket, slope=sg(slope_raw), c2=sg(cs[2]) if mot is not None else jnp.zeros_like(d),
                    d=sg(d), f_det=sg(f_det), f_fine=sg(f_fine), f_used=sg(f), n=sg(n), b1=b1, b2=b2))
            pg = fn(t0, cg)
            tst = t0 - (pg - sg(pg)) / slope                                 # value t0, implicit derivative
            dur = -tst if started else tst + h                               # how long the contact acts in [-h, 0]
            # only a gap that changes sign between the two starts is a switch (the collision routine also adds and
            # drops points of a touching pair without a crossing; those get no term)
            if cfg.jump_value:                                               # the missed (started) or extra
                e = jnp.where(ev & bracket, dur if started else dur - h, 0.0)  # (ended) contact time
            else:
                e = jnp.where(ev & bracket, dur - sg(dur), 0.0)              # zero, with dur's gradient
            fo = jnp.where((b2 == ob)[..., None], f, jnp.where((b1 == ob)[..., None], -f, 0.0))
            dv = dv + jnp.sum(e[..., None] * fo, 1) / jc["mass"]
            Xo, Ro = sg(X[ref][:, ob]), sg(Rm[ref][:, ob])
            com_ = Xo + mv(Ro, jnp.asarray(jc["ipos"]))
            tq = jnp.cross(x - com_[:, None, :], fo)
            tl = mtv(Ro[:, None], tq)                          # torque in the object's frame
            dw_c = jnp.sum(e[..., None] * mv(jnp.asarray(jc["Iinv"]), tl), 1)
            dw = dw + dw_c
            dv = dv - mv(Ro, jnp.cross(dw_c, jnp.asarray(jc["ipos"])))
        return cfg.jump_scale * dv, cfg.jump_scale * dw

    def _one_hs(self, q, v, w, ctrl, hs, com):
        """_one with a derivative with respect to the step scale hs (B,): the engine's backward gives none, so the
        step's own rates stand in: dv'/dhs = (v' - v) / hs and dq'/dhs = (q' - q) / hs plus h (v' - v) moved into
        position coordinates (semi-implicit Euler, the dependence of the acceleration on hs left out)."""
        h = float(self.model.opt.timestep)
        sgr = jax.lax.stop_gradient

        @jax.custom_vjp
        def f(q, v, w, ctrl, hs, com):                                   # com an argument: no closed-over tracer
            q2, v2, w2, _ = self._one(q, v, w, ctrl, hs, com)
            return q2, v2, w2

        def fwd(q, v, w, ctrl, hs, com):
            (q2, v2, w2), vjp = jax.vjp(lambda a, b, c, d: self._one(a, b, c, d, sgr(hs), sgr(com))[:3], q, v, w, ctrl)
            return (q2, v2, w2), (vjp, q, v, q2, v2, hs, com)

        def bwd(res, cot):
            vjp, q, v, q2, v2, hs, com = res
            dq, dv, dw, dc = vjp(cot)
            hc = jnp.maximum(hs, 1e-3)[:, None]
            dvh = (v2 - v) / hc
            dqh = (q2 - q) / hc + (self._integrate(q2, h * (v2 - v)) - q2)
            dhs = jnp.sum(cot[0] * dqh, -1) + jnp.sum(cot[1] * dvh, -1)
            return dq, dv, dw, dc, dhs, jnp.zeros_like(com)
        f.defvjp(fwd, bwd)
        return f(q, v, w, ctrl, hs, com)

    def _split_sub(self, q, v, w, ctrl, com, iters):
        """One substep, redone as two steps meeting at the earliest switch of an object contact inside it (see
        task.split). Returns q, v, w and the contact table at the substep's start."""
        jc, cfg = self._jconsts(), self.spec.cfg
        sgr = jax.lax.stop_gradient
        npair, ob = jc["npair"], jc["ob"]
        b1a, b2a = jnp.asarray(jc["b1"]), jnp.asarray(jc["b2"])
        B = q.shape[0]
        one = jnp.ones((B,), F32)
        qa, va, wa, Ta = self._one(q, v, w, ctrl, one, com)                 # the plain substep, table at q
        _, _, _, Tb = self._one(sgr(qa), sgr(va), sgr(wa), sgr(ctrl), one, com)   # the table at its end

        def matched(A, Bt):
            same = (A["pair"][:, :, None] == Bt["pair"][:, None, :]) & (Bt["pair"][:, None, :] >= 0)
            d = jnp.sqrt(jnp.sum((A["pos"][:, :, None, :] - Bt["pos"][:, None, :, :]) ** 2, -1))
            return jnp.any(same & (d < cfg.jump_match), -1)

        def take(Xs, Rs, b):
            return jnp.take_along_axis(Xs, b[..., None], 1), jnp.take_along_axis(Rs, b[..., None, None], 1)
        F0, Fa = self.kin.fk(self.o, q), self.kin.fk(self.o, qa)
        theta = jnp.ones((B,), F32)
        for con, other, Fr in ((Tb, Ta, Fa), (Ta, Tb, F0)):                  # started (ref: end), ended (ref: start)
            valid = con["pair"] >= 0
            ev = valid & ~matched(con, other)
            pr = jnp.where(valid, con["pair"], npair)
            b1, b2 = b1a[pr], b2a[pr]
            ev = ev & ((b1 == ob) | (b2 == ob)) & (pr < npair)
            v3 = valid[..., None]
            x, nn = jnp.where(v3, con["pos"], 0.0), jnp.where(v3, con["normal"], 0.0)
            d = jnp.where(valid, con["dist"], 1.0)
            ok = jnp.isfinite(d) & jnp.all(jnp.isfinite(x) & jnp.isfinite(nn), -1)
            x, nn, d = jnp.where(ok[..., None], x, 0.0), jnp.where(ok[..., None], nn, 0.0), jnp.where(ok, d, 1.0)
            ev = ev & ok
            (X1r, R1r), (X2r, R2r) = take(sgr(Fr.xpos), sgr(Fr.xmat), b1), take(sgr(Fr.xpos), sgr(Fr.xmat), b2)
            m1 = mtv(R1r, x - X1r)
            m2 = mtv(R2r, x - X2r)
            P1r, P2r = X1r + mv(R1r, m1), X2r + mv(R2r, m2)

            def gap(F):
                (X1, R1), (X2, R2) = take(F.xpos, F.xmat, b1), take(F.xpos, F.xmat, b2)
                P1, P2 = X1 + mv(R1, m1), X2 + mv(R2, m2)
                return d + jnp.sum(nn * ((P2 - P2r) - (P1 - P1r)), -1)
            # the split aims 1 um past the switch (pressed in for a start, apart for an end), so that the second
            # step's collision pass already has the new pattern
            g0, g1 = gap(F0), gap(Fa)
            br = ev & (jnp.sign(g0) != jnp.sign(g1))
            tau = -1e-6 * jnp.sign(g0)
            g0, g1 = g0 - tau, g1 - tau
            den = jnp.where(jnp.abs(g0 - g1) > 1e-12, g0 - g1, 1e-12)
            th = jnp.clip(g0 / den, 0.0, 1.0)
            th_p = jnp.min(jnp.where(br, th, 1.0), -1)          # this pass's earliest switch, refined on its own
            if iters > 1:
                # regula falsi on the full simulator: step to theta, the gaps there, the bracket that keeps the sign
                # change (for the earliest switch only, the world's split time)
                k = jnp.argmin(jnp.where(br, th, 2.0), -1)
                pick = lambda z: jnp.take_along_axis(z, k[:, None], 1)[:, 0]
                gl, gr_, tl, tr_ = pick(g0), pick(g1), jnp.zeros((B,), F32), jnp.ones((B,), F32)
                has = jnp.any(br, -1)
                for _ in range(iters - 1):
                    tm = jnp.clip(th_p, 1e-3, 1.0 - 1e-3)
                    qm, _, _ = self._one_hs(q, v, w, ctrl, tm, com)
                    gm = pick(gap(self.kin.fk(self.o, qm))) - pick(tau)
                    left = jnp.sign(gm) != jnp.sign(gl)                     # root in [tl, tm]
                    tr_, gr_ = jnp.where(left, tm, tr_), jnp.where(left, gm, gr_)
                    tl, gl = jnp.where(left, tl, tm), jnp.where(left, gl, gm)
                    dd = jnp.where(jnp.abs(gl - gr_) > 1e-12, gl - gr_, 1e-12)
                    th_p = jnp.where(has, jnp.clip(tl + (tr_ - tl) * gl / dd, 0.0, 1.0), th_p)
            theta = jnp.minimum(theta, th_p)                    # the earliest of the started and ended switches
        split = theta < 1.0 - 1e-4
        t1 = jnp.clip(theta, 1e-3, 1.0)
        q1, v1, w1 = self._one_hs(q, v, w, ctrl, t1, com)
        q2, v2, w2 = self._one_hs(q1, v1, w1, ctrl, jnp.clip(1.0 - t1, 1e-3, 1.0), com)

        def sel(x, y):
            return jnp.where(split.reshape((B,) + (1,) * (x.ndim - 1)), x, y)
        return sel(q2, qa), sel(v2, va), sel(w2, wa), Ta

    def _step_x(self, state, tgt):
        """The control step one substep per engine call: with adapt the adaptive substeps, with jump the switch-time
        term added to the object's velocity after every substep (zero in value). The first substep is traced on its
        own (for the contact table's structure), the others in a lax.scan (a ten times smaller graph to compile).
        Returns q, v, warm, the last contact table and the aux entries to update (jump's history)."""
        cfg = self.spec.cfg
        q, v, w, a = state.qpos, state.qvel, state.warm, state.aux
        B = q.shape[0]
        n = self.n_sub * self.refine
        h = float(self.model.opt.timestep)
        com = jnp.zeros((B, self._com_words), F32)
        one = jnp.ones((B,), F32)
        R, K = int(cfg.adapt), int(cfg.jump)
        keys = ("pair", "pos", "normal", "dist", "force")
        if K:
            ov = self._jconsts()["ov"]
            qh = a["jq"]                                                     # (B, 3, nq): the last three starts
            prev = dict(pair=a["jc_pair"].astype(jnp.int32), pos=a["jc_pos"], normal=a["jc_nrm"], dist=a["jc_dist"],
                        force=a["jc_f"])
            if cfg.jump_local or cfg.jump_fine:
                prev["vel"] = a["jv"]
            if cfg.jump_fine:
                prev["ctl"] = a["jctl"]
        else:
            qh, prev = jnp.zeros((B, 0), F32), {}

        # body frames at the last K substep starts, carried (one forward kinematics per substep, not K + 1)
        if K:
            Fs0 = [self.kin.fk(self.o, qh[:, i]) for i in range(K)]
            fh = (jnp.stack([F.xpos for F in Fs0], 1), jnp.stack([F.xmat for F in Fs0], 1))
        else:
            fh = (jnp.zeros((B, 0), F32), jnp.zeros((B, 0), F32))

        def sub(q, v, w, qh, fh, prev):
            if cfg.split:
                q2, v2, w2, con = self._split_sub(q, v, w, tgt, com, int(cfg.split))
                return q2, v2, w2, qh, fh, prev, con
            if R > 1:
                q2, v2, w2, con, start, _ = self._adaptive(q, v, w, tgt, R, com)
            else:
                q2, v2, w2, con = self._one(q, v, w, tgt, one, com)
                start = con
            if K:
                F0 = self.kin.fk(self.o, q)
                X = [F0.xpos] + [fh[0][:, i] for i in range(K)]
                Rm = [F0.xmat] + [fh[1][:, i] for i in range(K)]
                mot = (q, qh[:, 0], v, (v - prev["vel"]) / h) if cfg.jump_local else None
                fine = None
                if cfg.jump_fine:
                    # the substep before this start again, in Rf steps of h / Rf from its start (no gradient); one
                    # more call for the table at its end
                    Rf, sgr = int(cfg.jump_fine), jax.lax.stop_gradient
                    qf, vf, wf, fine = sgr(qh[:, 0]), sgr(prev["vel"]), sgr(w), []
                    for j in range(Rf + 1):
                        qn, vn, wn, cj = self._one(qf, vf, wf, sgr(prev["ctl"]), one / Rf, com)
                        fine.append(cj)
                        qf, vf, wf = qn, vn, wn
                dv, dw = self._jump(X, Rm, start, prev, h, K, mot, fine)
                v2 = v2.at[:, ov:ov + 3].add(dv).at[:, ov + 3:ov + 6].add(dw)
                qh = jnp.concatenate([q[:, None], qh[:, :2]], 1)
                fh = (jnp.concatenate([F0.xpos[:, None], fh[0][:, :K - 1]], 1),
                      jnp.concatenate([F0.xmat[:, None], fh[1][:, :K - 1]], 1))
                prev = {**{k: start[k] for k in keys}, **({"vel": v} if cfg.jump_local or cfg.jump_fine else {}),
                        **({"ctl": tgt} if cfg.jump_fine else {})}
            return q2, v2, w2, qh, fh, prev, con

        q, v, w, qh, fh, prev, con = sub(q, v, w, qh, fh, prev)
        if n > 1:
            def body(c, _):
                return sub(*c[:6]), None
            (q, v, w, qh, fh, prev, con), _ = jax.lax.scan(body, (q, v, w, qh, fh, prev, con), None, length=n - 1)
        extra = {}
        if K:
            extra = dict(jq=qh, jc_pair=prev["pair"].astype(F32), jc_pos=prev["pos"], jc_nrm=prev["normal"],
                         jc_dist=prev["dist"], jc_f=prev["force"])
            if cfg.jump_local or cfg.jump_fine:
                extra["jv"] = prev["vel"]
            if cfg.jump_fine:
                extra["jctl"] = prev["ctl"]
        return q, v, w, con, extra
