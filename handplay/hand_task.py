"""HandTask: NablaEngine physics wrapper for HandPlay / G1Play / G1Throw (commands, pushes, contact queries)."""
import math

import jax
import jax.numpy as jnp
import numpy as np
from nablaengine.envs.env import Task as EngineTask, TaskState

from . import geom, scene
from .ball_play import BALL_GOALS
from .event_split import EventSplitMixin
from .so3 import F32, mv


class HandTask(EventSplitMixin, EngineTask):
    """The engine task with relative actions: the servo targets move by dscale * clip(action, -1, 1) per control
    step, inside the actuators' control ranges; the targets are part of the state (aux["tgt"]). With
    task.finger_action = absolute the finger targets follow the action as a position in the control range instead
    (Play2Perfect's hand action, upstream isaacsimenvs/tasks/play/utils/action_utils.py)."""

    def __init__(self, spec, **kw):
        self.fk_closed = spec.cfg.robot == "g1"  # (NablaEngine: 2 to 3% per update on the G1, nothing on one arm)
        self.knobs = dict(x.split("=", 1) for x in spec.cfg.engine_knobs.split())  # (the engine Task checks the names)
        self.P = spec.params()
        mc = int(getattr(spec.cfg, "g1_max_contacts", 0) or 0)
        mr = int(getattr(spec.cfg, "g1_max_rows", 0) or 0)
        cap_diag = bool(kw.pop("capacity_diag", False))
        extra_init = {**({"max_contacts": mc} if mc > 0 else {}), **({"max_rows": mr} if mr > 0 else {}),
                      **({"capacity_diag": True} if cap_diag else {})}
        if self.P is None and not extra_init:
            super().__init__(spec, backend="jax", **kw)
        else:                                          # the engine Task has no argument for per-world parameters / max_contacts
            from nablaengine import jax_ffi
            init, mode = jax_ffi.init, spec.cfg.inertia
            body = {"com_body": "obj"} if (self.P is not None and mode == "torso") else {}
            par = {"params": self.P} if self.P is not None else {}
            jax_ffi.init = lambda *a, **k: init(*a, **par, **body, **extra_init, **k)
            try:
                super().__init__(spec, backend="jax", **kw)
            finally:
                jax_ffi.init = init
            if self.P is not None:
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
        if c.get("labs") is not None and c["labs"].any():
            leg_u = jnp.clip(jnp.asarray(c["leg_q0"]) + jnp.asarray(c["leg_scale"]) * a, lo, hi)
            out = jnp.where(jnp.asarray(c["labs"]), leg_u, out)
        return self._force_cap(c, state, self._finger_cap(c, state, out))

    def finger_servos(self):
        """Per actuator: the finger (index into the tip bodies) whose chain holds its joint, -1 for the rest; and kp over
        the force limit (1 / rad: the share of the limit one radian of servo error pushes with)."""
        if getattr(self, "_fs", None) is None:
            import mujoco
            c, m = self.spec.consts(self), self.original
            names = [m.body(i).name for i in range(m.nbody)]
            non_fing = np.concatenate([c["L"]["base_act"], c["L"].get("leg_act", np.empty(0, np.int32))])
            fing = (np.asarray(c["dscale"]) > 0) & ~np.isin(np.arange(self.nu), non_fing)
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
        t2 = jnp.clip(t, q - r, q + r)
        return jnp.where(self._touching_servos(state), jnp.clip(t2, jnp.asarray(c["lo"]), jnp.asarray(c["hi"])), t)

    def _finger_cap(self, c, state, t):
        """task.finger_cap_deg: finger servo targets kept within the cap of their joints' angles."""
        cap = self.spec.cfg.finger_cap_deg
        if cap <= 0:
            return t
        q = state.qpos @ jnp.asarray(c["read"]).T
        non_fing = np.concatenate([c["L"]["base_act"], c["L"].get("leg_act", np.empty(0, np.int32))])
        fm = jnp.asarray((np.asarray(c["dscale"]) > 0) & ~np.isin(np.arange(self.nu), non_fing))
        r = math.radians(cap)
        t2 = jnp.clip(t, q - r, q + r)
        return jnp.where(fm, jnp.clip(t2, jnp.asarray(c["lo"]), jnp.asarray(c["hi"])), t)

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
            assert len(act) == 7, "task.arm_modal: written for a single 7-dof arm (not dual-arm)"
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
        if cfg.critic_extra == "contact" and len(self.spec.hand_roots()) == 2:
            a2 = {**a2, "sforce": self.side_force(con)}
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

    def side_force(self, con):
        """(B, 2) summed normal contact force (N) between the object and left / right hand subtrees, no gradient."""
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
        return jax.lax.stop_gradient(jnp.sum(fn[..., None] * M[pair], 1))

    def side_touch(self, con):
        """(B, 2) 1.0 where left / right hand subtree presses on the object in the step's last substep."""
        return (self.side_force(con) > 0.0).astype(F32)

    # ------------------------------------------------------------------ contact switches: adaptive steps, switch time
    def _one(self, q, v, w, ctrl, hs, com):
        """One substep of hs (B,) times the model's timestep (forest_engine.hscale; hs = 1 without it) and its contact
        table (the contacts found at the start positions, which act during the substep)."""
        ck = self.spec.cfg.adj_clamp_kv
        kw = {"clamp_kv": ck} if ck >= 0 else {}
        q, v, w, ctab = self._ffi.step(q, v, w, ctrl, hs, com, iterations=self.iterations, substeps=1, contacts=True, **kw)
        return q, v, w, {k: jax.lax.stop_gradient(x) for k, x in self._ffi.contact_table(ctab).items()}

    def _pattern(self, con):
        """(B, npair): the number of contacts of every pair in a contact table."""
        npair = int(self.model.npair)
        idx = jnp.where(con["pair"] >= 0, con["pair"], npair)
        return jnp.sum(jax.nn.one_hot(idx, npair + 1, dtype=jnp.int32), 1)[:, :npair]
