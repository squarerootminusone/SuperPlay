"""Core differentiable dexterous manipulation environments on NablaEngine: Shadow/Sharpa hands on a servo base or KUKA
iiwa 14 arm for Play2Perfect object play, L-peg socket insertion, and single-arm ball throw/catch/wall tasks.

HandPlay is the task definition (Spec: reset, observation, reward, termination). Supporting modules:
so3.py (JAX SO(3) math), ball_play.py (single-arm ball mixin), hand_task.py (HandTask), event_split.py (substep split).
All are re-exported here for backwards compatibility.
"""
import math

import jax
import jax.numpy as jnp
import numpy as np
from nablaengine.envs.dmc import Spec

from . import geom, scene
from .ball_play import BALL_GOALS, BallPlayMixin
from .hand_task import HandTask
from .so3 import F32, mat2quat, mm, mtv, mv, norm, quat_exp, quat_mat, quat_mul, rodrigues

KP = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], np.float32)   # keypoint directions (a tetrahedron)
KP_P2P = np.array([[1, 1, 1], [1, 1, -1], [-1, -1, 1], [-1, -1, -1]], np.float32)   # Play2Perfect's KEYPOINT_CORNERS
P2P_VOL_LO, P2P_VOL_HI = (-0.2, -0.35, 0.07), (0.2, 0.35, 0.42)
P2P_DELTA_M, P2P_DELTA_DEG, P2P_MAX_GOALS = 0.1, 90.0, 50
IIWA_SHOULDER_Z = 0.36                                 # height of the arm's joint 2 above its base, m
GOAL_DRAWS = 24                                        # candidates per goal with task.goal_reach / goal_clear
P2P_FALL = 0.43                                        # task.table = p2p: the episode ends this far below the table top (P2P: object z < 0.1, top at 0.53)
P2P_BOX_Y = 0.6                                        # goals = p2p: the workspace's half width in y (goals reach 0.35)


class HandPlay(BallPlayMixin, Spec):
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
                ["Play2Perfect's left Sharpa hand, one box or capsule per link (tools/build_sharpa_assets.py)"])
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
            try:
                jax.lax.axis_index("dp")
                in_dp = True
            except NameError:
                in_dp = False
            if in_dp:
                k_any = jax.lax.pmax(jnp.any(known).astype(jnp.int32), "dp") > 0
                tol = jnp.where(k_any, jax.lax.pmin(jnp.min(jnp.where(known, a["tol"], 1.0)), "dp"), cfg.p2p_tol0)
            else:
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

        def _draw_next(_):
            if self.goal_bank is not None:
                npos, nR = self._bank(a, goals)
            elif self._filtered():                     # several candidates per world, the first one that fits
                K = GOAL_DRAWS

                def draws(seed, k):
                    key = jax.random.fold_in(jax.random.fold_in(jax.random.PRNGKey(17), seed.astype(jnp.int32).astype(jnp.uint32)), k.astype(jnp.uint32))
                    k1, k2, k3 = jax.random.split(key, 3)
                    return (jax.random.uniform(k1, (K, 3), F32, -P2P_DELTA_M, P2P_DELTA_M), jax.random.normal(k2, (K, 3), F32),
                            jax.random.uniform(k3, (K,), F32, -math.radians(P2P_DELTA_DEG), math.radians(P2P_DELTA_DEG)))
                dp, ax, ang = (jnp.swapaxes(x, 0, 1) for x in jax.vmap(draws)(a["gseed"], goals))      # (K, B, ...)
                turn = rodrigues((ax / norm(ax)[..., None]).reshape(-1, 3), ang.reshape(-1)).reshape(K, B, 3, 3)
                npos, nR = self._pick_goal(self.consts(env), jnp.clip(a["goal_pos"] + dp, lo, hi), mm(turn, Rp[None]), a.get("oid"))
            else:
                dp, ax, ang = jax.vmap(draw)(a["gseed"], goals)
                npos = jnp.clip(a["goal_pos"] + dp, lo, hi)
                nR = mm(rodrigues(ax / norm(ax)[:, None], ang), Rp)
            gp = jnp.where(hit[:, None], npos, a["goal_pos"])
            gR = jnp.where(hit[:, None, None], nR, Rp)
            if self._clear_margin() is not None:
                gp = jnp.where(hit[:, None], self.clear_table(env, a, gp, gR), gp)
            ko = self.kp_world(env, a["oid"]) if "oid" in a else None
            gk = (gp[:, None, :] + mv(gR[:, None], ko) if ko is not None
                  else gp[:, None, :] + mv(gR[:, None], jnp.asarray(self.consts(env)["kp"])[None]))
            return gp, gR, gk.reshape(B, 12)

        gpos, Rg, gkp = jax.lax.cond(jnp.any(hit), _draw_next, lambda _: (a["goal_pos"], Rp, a["goal_kp"]), None)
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
