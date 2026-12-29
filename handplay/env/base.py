"""Core HandPlay task specification: scene setup, constants, reset, step bookkeeping, and observations."""
import math
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from nablaengine.envs.dmc import Spec

from .. import geom, scene
from ..ball_play import BALL_GOALS, BallPlayMixin
from ..so3 import F32, mat2quat, mm, mv, norm, quat_mat, quat_mul, rodrigues
from .constants import GOAL_DRAWS, KP, KP_P2P, P2P_BOX_Y, P2P_FALL, P2P_VOL_HI, P2P_VOL_LO
from .contacts import ContactsMixin
from .goals import GoalsMixin
from .rewards import RewardsMixin


class HandPlay(ContactsMixin, GoalsMixin, RewardsMixin, BallPlayMixin, Spec):
    domain, task = "handplay", "cube"
    max_reward = None
    contacts = True

    def __init__(self, cfg):
        self.cfg = cfg
        self.control_dt, self.time_limit = float(cfg.control_dt), float(cfg.episode_s)
        if cfg.goals in BALL_GOALS:
            self.max_reward = max(float(cfg.w_reach + cfg.w_launch + cfg.w_calm + cfg.w_wrap + cfg.w_up), 1.0)
        else:
            self.max_reward = (
                float(cfg.w_reach + cfg.w_lift + cfg.w_goal * (1.0 + 1.5 * cfg.goal_lin) + cfg.w_bonus
                      + cfg.w_goal_wide + cfg.w_rot + cfg.w_ho_reach + 0.6 * cfg.w_far + cfg.w_ftrack
                      + (cfg.w_stage if cfg.goals == "socket" else 0.0))
                if cfg.reward == "levels" else max(float(cfg.w_near), 1.0)
            )
        # cfg.sizes: several boxes in one build, each world with its own (the engine's per-world object size and
        # inertia). The scene then has a cube of the largest half extent, which bounds every world's box.
        self.sizes = scene.parse_sizes(cfg.sizes) if cfg.sizes else None
        box = dict(half=cfg.half, shape=cfg.shape, half_y=cfg.half_y, half_z=cfg.half_z)
        # cfg.objects: Play2Perfect's object pool, each world with one (the engine's per-world object geoms and inertia)
        self.goal_bank = None
        if getattr(cfg, "p2p_goal_bank", ""):
            z = np.load(Path(__file__).resolve().parents[1] / "data" / cfg.p2p_goal_bank)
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
            if cfg.tool_file:
                from handplay import real_tools
                assert not (cfg.obj_mass or cfg.obj_cuboids), "task.tool_file: the tools have their own masses and shapes"
                self.pool = real_tools.pool(cfg.tool_file)
            else:
                self.pool = p2p_objects.pool(per_type=cfg.obj_per_type, cylinders=cfg.obj_cyl,
                                             types=p2p_objects.TYPES if cfg.obj_cuboids else p2p_objects.P2P_TYPES)
            if cfg.obj_mass == "real":
                p2p_objects.real_mass(self.pool)
            if cfg.obj_mass_scale != 1.0:
                assert not cfg.tool_file, "task.tool_file: not with task.obj_mass_scale"
                for k in ("mass", "inertia"):
                    self.pool[k] = self.pool[k] * cfg.obj_mass_scale
            self.p2p_b = dict(scene.p2p_bounds(self.pool), capsule=cfg.obj_capsule)
            if cfg.tool_file:
                self.p2p_b = real_tools.bounds(self.pool, self.p2p_b)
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
        assert self.pool is not None or not cfg.tool_file, "task.tool_file: with task.objects=p2p"
        self._kd = None                                # the arm's dampings where task.arm_damping_ratio sets them
        self.xml = geom.patch_option(self._servo(self._table(scene.compose(**self.compose_kw))),
                                     cfg.ccd_tol, cfg.ccd_iters, cfg.impratio)
        if cfg.tool_file:
            self.xml = real_tools.with_surfaces(self.xml, cfg.tool_file)
        self._c = None

    def params(self):
        """The engine's per-world parameters of a build with several box sizes, else None."""
        from nablaengine.engine.per_world.params import PhysicsParams
        if self.pool is not None:
            b = self.p2p_b
            mx = {"obj_handle": b["box"], "obj_hcyl": (b["cyl"] or (0, 0)) + (0.0,), "obj_head": b["head"]}
            pm = b.get("pos_max") or {"obj_handle": 0.0, "obj_hcyl": 0.0, "obj_head": b["head_x"]}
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
        return ("rh_palm",) if self.cfg.hand == "shadow" else (scene.hand_meta(self.cfg.hand)["root"],)

    def arm_d(self):
        """task.arm_d as seven numbers, None where empty."""
        v = [float(x) for x in self.cfg.arm_d.split(",")] if self.cfg.arm_d else None
        assert v is None or (len(v) == 7 and min(v) > 0), "task.arm_d: seven positive numbers"
        return v

    def _arm_pose(self):
        return scene.P2P_ARM_POSE if self.cfg.arm_pose == "p2p" else None

    def _table(self, xml):
        if self.cfg.mu_rest > 0:
            assert self.cfg.hand != "shadow", "task.mu_rest: not with task.hand=shadow"
            xml = scene.set_friction(xml, self.cfg.mu_rest, self.cfg.mu_tip, hand=self.cfg.hand)
        xml = scene.p2p_table(xml) if self.cfg.table == "p2p" else xml
        if self.cfg.tip_pad:
            assert self.cfg.hand != "shadow", "task.tip_pad: not with task.hand=shadow"
            xml = scene.set_tip_pad(xml, [float(x) for x in self.cfg.tip_pad.replace(";", ",").split(",")], hand=self.cfg.hand)
        if self.cfg.obj_condim != 3:
            xml = scene.set_obj_condim(xml, self.cfg.obj_condim, self.cfg.obj_torsion, self.cfg.obj_rolling)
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
            I = scene.arm_inertia(xml, 0.5 * (self.cfg.hand_z_lo + self.cfg.hand_z_hi), self._arm_pose(), self.cfg.hand)[0]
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
        L = scene.layout(m, cfg.hand)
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
            if "rest_quat" in P and "rest_z_k" in P:
                pool["rest_quat"] = P["rest_quat"].astype(np.float32)
                pool["rest_z_k"] = P["rest_z_k"].astype(np.float32)
        models = None if self.sizes is None else scene.sized_models(m, self.sizes, cfg.mass, cfg.inertia != "fixed")
        clear = None
        if cfg.reset_clear > 0:
            assert L["arm"] and self.pool is not None and L["hand"] != "shadow", \
                "task.reset_clear: a hand of scene.MULTI_HANDS on the arm with Play2Perfect's objects"
            clear = self._clear_geometry(m)
        self._c = dict(L=L, site0=site0.astype(np.float32), clear=clear, palm_normal=site_mat, lo=lo, hi=hi, dscale=dscale, fabs=fabs, arm_v=arm_v, arm_w=arm_w, fing_v=fing_v,
                       pose0=pose0, qlo=qlo, qhi=qhi, fingers=fingers, kp=kp, tips=tips, rest_z=rest_z,
                       home=home, cup=cup, read=L["read"], pair_tip=None, sizes=self.sizes, models=models, pool=pool,
                       socket=socket)
        return self._c

    # ------------------------------------------------------------------ reset / step / obs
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
        q_rest = None
        if c["pool"] is not None:                       # pool objects in turn along the batch, from a random first one
            N = len(c["pool"]["rest_z"])
            oid = (jnp.arange(B) + jnp.floor(rnd.uniform((), 0.0, N)).astype(jnp.int32)) % N
            if "rest_quat" in c["pool"]:
                K_r = c["pool"]["rest_quat"].shape[1]
                rk = jnp.floor(rnd.uniform((B,), 0.0, float(K_r))).astype(jnp.int32)
                q_rest = jnp.asarray(c["pool"]["rest_quat"])[oid, rk]
                rest = jnp.asarray(c["pool"]["rest_z_k"])[oid, rk]
            else:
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
        dz_rest = 5e-4 if q_rest is not None else 1e-3
        if not KC:
            opos = jnp.concatenate([oxy, rest[:, None] + dz_rest], -1)
            oquat = jnp.stack([jnp.cos(yaw / 2), zero, zero, jnp.sin(yaw / 2)], -1)
            if q_rest is not None:
                oquat = quat_mul(oquat, q_rest)
                oquat = oquat * jnp.where(oquat[:, :1] < 0, -1.0, 1.0)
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
            oxy, yaw = self._clear_pick(env, c, q, oxy, yaw, rest, oid, q_rest=q_rest)
            opos = jnp.concatenate([oxy, rest[:, None] + dz_rest], -1)
            oquat = jnp.stack([jnp.cos(yaw / 2), zero, zero, jnp.sin(yaw / 2)], -1)
            if q_rest is not None:
                oquat = quat_mul(oquat, q_rest)
                oquat = oquat * jnp.where(oquat[:, :1] < 0, -1.0, 1.0)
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
            if self.cfg.effort_hist == 0:
                if self.cfg.obs_effort:                # each finger servo's push over its limit
                    d = {**d, "servo_effort": self._finger_load(env, c, s)}
                if self.cfg.obs_arm_effort:            # each active arm servo's clamped torque fraction
                    d = {**d, "arm_effort": self._servo_effort_obs(env, c, s, fingers=False, arm=True)}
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
