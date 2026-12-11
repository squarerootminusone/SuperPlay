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

from . import scene

F32 = jnp.float32
KP = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], np.float32)   # keypoint directions (a tetrahedron)


def norm(x, axis=-1):
    return jnp.sqrt(jnp.sum(x * x, axis) + 1e-10)


def rodrigues(axis, angle):
    """Rotation matrices (B, 3, 3) of angle (B,) about unit axis (B, 3)."""
    x, y, z = axis[:, 0], axis[:, 1], axis[:, 2]
    o = jnp.zeros_like(x)
    K = jnp.stack([jnp.stack([o, -z, y], -1), jnp.stack([z, o, -x], -1), jnp.stack([-y, x, o], -1)], -2)
    s, c = jnp.sin(angle)[:, None, None], jnp.cos(angle)[:, None, None]
    return jnp.eye(3, dtype=F32) + s * K + (1 - c) * (K @ K)


class HandPlay(Spec):
    domain, task = "handplay", "cube"
    max_reward = None
    contacts = True

    def __init__(self, cfg):
        self.cfg = cfg
        self.control_dt, self.time_limit = float(cfg.control_dt), float(cfg.episode_s)
        self.max_reward = float(cfg.w_reach + cfg.w_lift + cfg.w_goal + cfg.w_bonus)
        # cfg.sizes: several boxes in one build, each world with its own (the engine's per-world object size and
        # inertia). The scene then has a cube of the largest half extent, which bounds every world's box.
        self.sizes = scene.parse_sizes(cfg.sizes) if cfg.sizes else None
        box = dict(half=cfg.half, shape=cfg.shape, half_y=cfg.half_y, half_z=cfg.half_z)
        if self.sizes is not None:
            assert cfg.shape == "box" and not cfg.obj_first, "task.sizes: boxes only, not with the world model"
            assert cfg.cone == "pyramidal", "task.sizes: the engine's per-world parameters need task.cone=pyramidal"
            # the scene's box: a cube (its inertial frame is then the body frame) of the largest half extent, or
            # with inertia=fixed of half cfg.half, whose inertia every world then has
            box = dict(half=float(cfg.half if cfg.inertia == "fixed" else self.sizes.max()), shape="box")
        self.xml = scene.compose(mass=cfg.mass, mu=cfg.mu, self_collide=cfg.self_collide, obj_first=cfg.obj_first,
                                 arm=cfg.arm, arm_x=cfg.arm_x, arm_z=cfg.arm_z, cone=cfg.cone, **box)
        self._c = None

    def params(self):
        """The engine's per-world parameters of a build with several box sizes, else None."""
        if self.sizes is None:
            return None
        from nablaengine.params import PhysicsParams
        mode = self.cfg.inertia                        # how each world gets its box's inertia (HandplayConfig.inertia)
        extra = {"body": ("body_inertial",), "torso": ("torso_inertia",), "fixed": ()}[mode]
        return PhysicsParams(("object_size",) + extra, size_geom="obj",
                             inertial_bodies=("obj",) if mode == "body" else (),
                             object_size_max=tuple(float(x) for x in self.sizes.max(0)),
                             invweight0=self.cfg.invweight)

    def source(self):
        return self.xml, {}

    def notes(self, task):
        return ["Shadow hand with capsule fingertips; forearm, wrist and knuckle hubs do not collide"] + (
            ["KUKA iiwa 14 without contacts, gravity compensated"] if self.cfg.arm else [])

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
            dscale[L["base_act"]] = cfg.d_arm
        else:
            dscale[L["base_act"][:3]] = cfg.d_lin
            dscale[L["base_act"][3:]] = cfg.d_rot
        pose0 = scene.pose0(m, L)
        qlo, qhi = np.full(m.nq, -np.inf, np.float32), np.full(m.nq, np.inf, np.float32)
        for j in range(m.njnt):
            a = int(m.jnt_qposadr[j])
            if m.jnt_limited[j]:
                qlo[a], qhi[a] = m.jnt_range[j]
        home = None
        if L["arm"]:                                   # the palm above the table centre, palm down, as without an arm
            site0 = np.array([0.0, 0.0, 0.5 * (cfg.hand_z_lo + cfg.hand_z_hi)])
            site_mat = scene.palm_down()
            q, ep, er = scene.arm_home(m, L, pose0, site0, site_mat)
            assert ep < 2e-3 and er < 2e-2, f"no arm pose reaches the start: {ep:.4f} m, {er:.4f} rad"
            pose0[L["base_q"]] = q
            home = dict(q=q.tolist(), pos_err=ep, rot_err=er)
        fingers = np.array([a for a in L["hand_q"] if a not in set(L["base_q"].tolist())], np.int32)
        tips = np.zeros((1, 5), np.float32)            # filled at the first step (needs the engine's pair list)
        # rest_z: the object's centre height at rest (one size); with several sizes it is each world's aux["rest_z"]
        rest_z = None if self.sizes is not None else float(scene.obj_geom(cfg.shape, cfg.half, cfg.half_y, cfg.half_z)[1])
        kp = (cfg.kp_len or cfg.half * cfg.kp_scale) * KP
        models = None if self.sizes is None else scene.sized_models(m, self.sizes, cfg.mass, cfg.inertia != "fixed")
        self._c = dict(L=L, site0=site0.astype(np.float32), palm_normal=site_mat, lo=lo, hi=hi, dscale=dscale,
                       pose0=pose0, qlo=qlo, qhi=qhi, fingers=fingers, kp=kp, tips=tips, rest_z=rest_z,
                       home=home, read=L["read"], pair_tip=None, sizes=self.sizes, models=models)
        return self._c

    def pair_tip(self, env):
        """(npair + 1, 5): 1 where the pair joins fingertip k and the object (the last row is the empty slot)."""
        c = self.consts(env)
        if c["pair_tip"] is None:
            from nablaengine.envs.dmc import _pair_bodies
            b1, b2 = _pair_bodies(env)
            ob = c["L"]["obj_body"]
            T = np.zeros((len(b1), 5), np.float32)
            for k, tb in enumerate(c["L"]["tip_bodies"]):
                T[:, k] = ((b1 == tb) & (b2 == ob)) | ((b2 == tb) & (b1 == ob))
            T[-1] = 0
            c["pair_tip"] = T
        return c["pair_tip"]

    # ------------------------------------------------------------------ geometry
    def obj_pose(self, env, F):
        b = self.consts(env)["L"]["obj_body"]
        return F.xpos[:, b], F.xmat[:, b]

    def obj_kp(self, env, F):
        p, R = self.obj_pose(env, F)
        return p[:, None, :] + jnp.einsum("bij,kj->bki", R, jnp.asarray(self.consts(env)["kp"]))

    def tips(self, env, F):
        c = self.consts(env)
        off = jnp.asarray(np.array(scene.TIP_OFFSET, np.float32))
        return jnp.stack([F.xpos[:, b] + jnp.einsum("bij,j->bi", F.xmat[:, b], off) for b in c["L"]["tip_bodies"]], 1)

    def errors(self, env, s, F):
        """Per world: mean and max keypoint distance to the goal, position error (m), rotation error (rad)."""
        kp = self.obj_kp(env, F)
        d = norm(kp - s.aux["goal_kp"].reshape(-1, 4, 3))
        p, R = self.obj_pose(env, F)
        Rg = s.aux["goal_R"].reshape(-1, 3, 3)
        tr = jnp.einsum("bij,bij->b", R, Rg)
        ang = jnp.arccos(jnp.clip((tr - 1.0) * 0.5, -1.0 + 1e-6, 1.0 - 1e-6))
        return d.mean(-1), d.max(-1), norm(p - s.aux["goal_pos"]), ang

    # ------------------------------------------------------------------ Spec interface
    def reset(self, env, rnd, B):
        c, cfg = self.consts(env), self.cfg
        L = c["L"]
        q = jnp.broadcast_to(jnp.asarray(c["pose0"]), (B, env.nq))
        noise = rnd.uniform((B, env.nq), -cfg.reset_joint_noise, cfg.reset_joint_noise)
        fm = np.zeros(env.nq, np.float32)
        fm[c["fingers"]] = 1.0
        q = jnp.clip(q + noise * jnp.asarray(fm), jnp.asarray(c["qlo"]), jnp.asarray(c["qhi"]))
        oxy = rnd.uniform((B, 2), -cfg.obj_xy, cfg.obj_xy)
        yaw = rnd.uniform((B,), -math.pi, math.pi)
        zero = jnp.zeros((B,), F32)
        extra = {}
        if c["sizes"] is None:
            rest = jnp.full((B,), c["rest_z"], F32)
        else:                                          # the sizes in turn along the batch, from a random first one
            K = len(c["sizes"])
            oid = (jnp.arange(B) + jnp.floor(rnd.uniform((), 0.0, K)).astype(jnp.int32)) % K
            size = jnp.asarray(c["sizes"])[oid]
            rest = size[:, 2]
            extra = {"osize": size, "oid": oid.astype(F32)}
        opos = jnp.concatenate([oxy, rest[:, None] + 1e-3], -1)
        oquat = jnp.stack([jnp.cos(yaw / 2), zero, zero, jnp.sin(yaw / 2)], -1)
        a = L["obj_q"]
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
        tgt = jnp.clip(q @ jnp.asarray(c["read"]).T, jnp.asarray(c["lo"]), jnp.asarray(c["hi"]))
        # goal: a point above the table and the start orientation turned by the goal angle about a random axis
        gpos = jnp.concatenate([rnd.uniform((B, 2), -cfg.goal_xy, cfg.goal_xy),
                                rnd.uniform((B, 1), cfg.goal_z_lo, cfg.goal_z_hi)], -1)
        ax = rnd.normal((B, 3))
        ax = ax / norm(ax)[:, None]
        ang = rnd.uniform((B,), math.radians(cfg.goal_angle_min), math.radians(cfg.goal_angle_max))
        R0 = rodrigues(jnp.broadcast_to(jnp.asarray([0.0, 0.0, 1.0], F32), (B, 3)), yaw)
        Rg = rodrigues(ax, ang) @ R0
        gkp = gpos[:, None, :] + jnp.einsum("bij,kj->bki", Rg, jnp.asarray(c["kp"]))
        aux = {"tgt": tgt, "goal_pos": gpos, "goal_R": Rg.reshape(B, 9), "goal_kp": gkp.reshape(B, 12),
               "goal_angle": ang, "tipc": jnp.zeros((B, 5), F32), "hold": zero, "succ": zero, "lifted": zero,
               "regrasp": zero, "rest_z": rest, **extra}
        return q, jnp.zeros((B, env.nv), F32), aux

    def after(self, env, s2, tgt, tipc):
        """The bookkeeping part of the state after a step (no gradient): servo targets, fingertip contacts, the
        success counter (keypoints within cfg.tol for cfg.hold_steps steps in a row), lift and regrasp counts."""
        cfg, a = self.cfg, s2.aux
        c_rest = a["rest_z"]
        F = env.frames(s2)
        _, dmax, _, _ = self.errors(env, s2, F)
        z = self.obj_pose(env, F)[0][:, 2]
        sg = jax.lax.stop_gradient
        hold = jnp.where(sg(dmax) < cfg.tol, a["hold"] + 1.0, 0.0)
        up = (sg(z) > c_rest + 0.02).astype(F32)
        tipc = sg(tipc)
        return {**a, "tgt": tgt, "tipc": tipc, "hold": hold,
                "succ": jnp.maximum(a["succ"], (hold >= cfg.hold_steps).astype(F32)),
                "lifted": jnp.maximum(a["lifted"], (sg(z) > c_rest + 0.03).astype(F32)),
                "regrasp": a["regrasp"] + up * jnp.sum(jnp.maximum(tipc - a["tipc"], 0.0), -1)}

    def obs(self, env, s, F):
        c = self.consts(env)
        L = c["L"]
        hq, hv = jnp.asarray(L["hand_q"]), jnp.asarray(L["hand_v"])
        op, oR = self.obj_pose(env, F)
        palm = F.site_xpos(L["palm_site"])
        ov = L["obj_v"]
        kp = self.obj_kp(env, F)
        held = s.qpos @ jnp.asarray(c["read"]).T
        # several sizes: the policy also sees the box's half extents (in the box's frame, in units of 10 cm)
        size = {"obj_size": 10.0 * s.aux["osize"]} if c["sizes"] is not None and self.cfg.size_obs else {}
        return {"hand_q": s.qpos[:, hq], "hand_v": 0.1 * s.qvel[:, hv], "tgt_err": s.aux["tgt"] - held,
                "obj_rel": op - palm, "obj_z": op[:, 2:3], "obj_R": oR[:, :, :2].reshape(-1, 6),
                "obj_v": jnp.concatenate([s.qvel[:, ov:ov + 3], 0.1 * s.qvel[:, ov + 3:ov + 6]], -1),
                "tips_rel": (self.tips(env, F) - op[:, None, :]).reshape(-1, 15),
                "kp_err": (s.aux["goal_kp"].reshape(-1, 4, 3) - kp).reshape(-1, 12), **size}

    def reward(self, env, s2, action, s, F):
        cfg, c = self.cfg, self.consts(env)
        op, _ = self.obj_pose(env, F)
        palm = F.site_xpos(c["L"]["palm_site"])
        d_tips = norm(self.tips(env, F) - op[:, None, :])
        d_reach = (jnp.sum(d_tips, -1) + norm(palm - op)) / 6.0
        d_kp, d_max, _, _ = self.errors(env, s2, F)
        gz, rest = s2.aux["goal_pos"][:, 2], s2.aux["rest_z"]
        lift = jnp.clip((op[:, 2] - rest) / (gz - rest), 0.0, 1.0)
        terms = {"reach": cfg.w_reach * (1.0 - jnp.tanh(d_reach / 0.08)), "lift": cfg.w_lift * lift,
                 "goal": cfg.w_goal * (1.0 - jnp.tanh(d_kp / 0.10)),
                 "bonus": cfg.w_bonus * jnp.exp(-(d_kp / 0.02) ** 2),
                 "act": -cfg.w_act * jnp.mean(action ** 2, -1)}
        return sum(terms.values()), terms

    def terminated(self, env, s, F):
        p, _ = self.obj_pose(env, F)
        return (jnp.abs(p[:, 0]) > 0.4) | (jnp.abs(p[:, 1]) > 0.4) | (p[:, 2] > 0.7) | (p[:, 2] < -0.05)


class HandTask(EngineTask):
    """The engine task with relative actions: the servo targets move by dscale * clip(action, -1, 1) per control
    step, inside the actuators' control ranges; the targets are part of the state (aux["tgt"])."""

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
            assert lay["params.object_size"][1] == 3 and (inert is None or lay[inert[0]][1] == inert[1]), lay
            self._com = (int(self.info["com_words"]), lay["params.object_size"][0],
                         None if inert is None else (lay[inert[0]][0], inert[2]))
        self.ctrl_lo, self.ctrl_hi = self.action_low, self.action_high
        self.action_low = -np.ones(self.nu, np.float32)
        self.action_high = np.ones(self.nu, np.float32)

    def clamp(self, action):
        return jnp.clip(action, -1.0, 1.0)

    def targets(self, state, action):
        c = self.spec.consts(self)
        return jnp.clip(state.aux["tgt"] + jnp.asarray(c["dscale"]) * self.clamp(action), jnp.asarray(c["lo"]),
                        jnp.asarray(c["hi"]))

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
        size = jax.lax.stop_gradient(state.aux["osize"])
        B, mass = size.shape[0], float(self.spec.cfg.mass)
        com = jnp.zeros((B, W), F32).at[:, o_size:o_size + 3].set(size)
        if o_inert is None:
            return com
        x, y, z = size[:, 0] ** 2, size[:, 1] ** 2, size[:, 2] ** 2
        inert = jnp.stack([jnp.full((B,), mass, F32), mass / 3.0 * (y + z), mass / 3.0 * (x + z),
                           mass / 3.0 * (x + y)], -1)[:, o_inert[1]:]
        return com.at[:, o_inert[0]:o_inert[0] + inert.shape[1]].set(inert)

    def physics(self, qpos, qvel, warm, ctrl, substeps, contacts=False, com=None):
        """As the engine Task's, with the per-world input row com (None: the Task's own, zeros)."""
        if com is None:
            assert self.P is None, "a build with per-world sizes needs the com row"
            return super().physics(qpos, qvel, warm, ctrl, substeps, contacts=contacts)
        from nablaengine.envs.env import MAX_SUBSTEPS
        fr = jnp.ones((qpos.shape[0],), F32)
        left, con = int(substeps), None
        while left:
            k = min(left, MAX_SUBSTEPS)
            if contacts and k == left:
                qpos, qvel, warm, ctab = self._ffi.step(qpos, qvel, warm, ctrl, fr, com, iterations=self.iterations,
                                                        substeps=k, contacts=True)
                con = {key: jax.lax.stop_gradient(v) for key, v in self._ffi.contact_table(ctab).items()}
            else:
                qpos, qvel, warm = self._ffi.step(qpos, qvel, warm, ctrl, fr, com, iterations=self.iterations,
                                                  substeps=k)
            left -= k
        return (qpos, qvel, warm, con) if contacts else (qpos, qvel, warm)

    def step(self, state, action):
        tgt = self.targets(state, action)
        q, v, w, con = self.physics(state.qpos, state.qvel, state.warm, tgt, self.n_sub * self.refine, contacts=True,
                                    com=self.com(state))
        s2 = self._attach(TaskState(q, v, w, state.t + 1, state.aux))
        return self._attach(s2._replace(aux=self.spec.after(self, s2, tgt, self.tip_contacts(con))), s2)
