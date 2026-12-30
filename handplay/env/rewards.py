"""Reward, cost, and termination terms for HandPlay."""
import math

import jax
import jax.numpy as jnp
import numpy as np

from .. import geom
from ..ball_play import BALL_GOALS
from ..so3 import F32, mv, norm
from .constants import P2P_MAX_GOALS


class RewardsMixin:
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

    def _arm_torque_effort(self, env, c, s2):
        """Mean over active arm actuators of (kp (target - angle) / force limit)^2: steady-state arm gravity/load torque."""
        if c.get("_arm_tq") is None:
            m = env.original
            # Filter to active (dscale > 0) and force-limited arm actuators so parked arms (g1_hands='left')
            # and un-limited servos (arm_servo='menagerie') aren't spuriously penalized or saturated.
            am = (np.asarray(c["dscale"]) > 0) & np.isin(np.arange(m.nu), c["L"]["base_act"])
            idx = np.nonzero(am)[0]
            assert len(idx) > 0, "task.w_arm_torque: no active arm actuators"
            assert bool(np.all(m.actuator_forcelimited[idx])), "task.w_arm_torque: requires force-limited arm servos"
            lim = np.abs(m.actuator_forcerange[idx]).max(-1)
            c["_arm_tq"] = (idx, (m.actuator_gainprm[idx, 0] / lim).astype(np.float32))
        idx, k = c["_arm_tq"]
        q = s2.qpos @ jnp.asarray(c["read"]).T
        e = jnp.clip((s2.aux["tgt"] - q)[:, jnp.asarray(idx)] * jnp.asarray(k), -2.0, 2.0)
        return jnp.mean(e * e, -1)

    def _finger_load(self, env, c, s2):
        """(B, finger actuators) kp (target - angle) / force limit: each finger servo's push over its limit."""
        if c.get("_grip") is None:
            m = env.original
            non_fing = np.concatenate([c["L"]["base_act"], c["L"].get("leg_act", np.empty(0, np.int32))])
            fm = (np.asarray(c["dscale"]) > 0) & ~np.isin(np.arange(m.nu), non_fing)
            idx = np.nonzero(fm)[0]
            lim = np.where(m.actuator_forcelimited[idx], np.abs(m.actuator_forcerange[idx]).max(-1), 1.0)
            c["_grip"] = (idx, (m.actuator_gainprm[idx, 0] / lim).astype(np.float32))
        idx, k = c["_grip"]
        q = s2.qpos @ jnp.asarray(c["read"]).T
        return (s2.aux["tgt"] - q)[:, jnp.asarray(idx)] * jnp.asarray(k)

    def _servo_effort_spec(self, env, c, fingers=None, arm=None):
        """Cache and return exact MuJoCo actuator torque-fraction readouts (idx, gain0, bias0, bias1, bias2, lim, vread)
        for active finger and/or arm actuators (realistic motor current / joint torque sensor proxy)."""
        cfg = self.cfg
        if fingers is None:
            fingers = bool(cfg.obs_effort)
        if arm is None:
            arm = bool(cfg.obs_arm_effort)
        key = ("_seff", fingers, arm)
        if c.get(key) is None:
            m = env.original
            dpos = np.asarray(c["dscale"]) > 0
            is_arm = np.isin(np.arange(m.nu), c["L"]["base_act"])
            is_leg = np.isin(np.arange(m.nu), c["L"].get("leg_act", np.empty(0, np.int32)))
            sel = np.zeros(m.nu, bool)
            if fingers:
                sel |= dpos & ~is_arm & ~is_leg
            if arm:
                sel |= dpos & is_arm
            idx = np.nonzero(sel)[0]
            lim = np.where(m.actuator_forcelimited[idx], np.abs(m.actuator_forcerange[idx]).max(-1), 1.0).astype(np.float32)
            lim = np.maximum(lim, 1e-6)
            vread = geom.act_vel_read_matrix(m)[idx]
            read_i = np.asarray(c["read"], np.float32)[idx]
            g0 = m.actuator_gainprm[idx, 0].astype(np.float32)
            b0 = m.actuator_biasprm[idx, 0].astype(np.float32)
            b1 = m.actuator_biasprm[idx, 1].astype(np.float32)
            b2 = m.actuator_biasprm[idx, 2].astype(np.float32)
            c[key] = (idx, read_i, vread, g0, b0, b1, b2, lim)
        return c[key]

    def _servo_effort_dim(self, env):
        c = self.consts(env)
        return int(len(self._servo_effort_spec(env, c)[0]))

    def _servo_effort_obs(self, env, c, s2, fingers=None, arm=None):
        """(B, K) exact clamped actuator torque fraction clip((gain0*tgt + bias0 + bias1*q + bias2*qvel)/lim, -1, 1)."""
        idx, read_i, vread, g0, b0, b1, b2, lim = self._servo_effort_spec(env, c, fingers=fingers, arm=arm)
        q_a = s2.qpos @ jnp.asarray(read_i).T
        v_a = s2.qvel @ jnp.asarray(vread).T
        tau = s2.aux["tgt"][:, jnp.asarray(idx)] * jnp.asarray(g0) + jnp.asarray(b0) + q_a * jnp.asarray(b1) + v_a * jnp.asarray(b2)
        return jnp.clip(tau / jnp.asarray(lim), -1.0, 1.0)

    def _speed_cost(self, c, s2):
        """Play2Perfect's joint-speed penalty (its reward_utils.action_penalty: an L1 norm of the joint velocities),
        with the corner at zero rounded (quadratic below 0.05 rad/s) so that its slope is defined at rest."""
        if c["arm_v"] is None:
            return 0.0
        sab = lambda v: jnp.sqrt(v * v + 0.05 ** 2) - 0.05
        va = sab(s2.qvel[:, jnp.asarray(c["arm_v"])])
        arm = jnp.sum(va, -1) * self.cfg.w_vel_arm if c["arm_w"] is None else va @ jnp.asarray(c["arm_w"])
        return arm + self.cfg.w_vel_hand * jnp.sum(sab(s2.qvel[:, jnp.asarray(c["fing_v"])]), -1)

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
            near = self._near_goal(*(jax.lax.stop_gradient(x) for x in (*err, step_tol)), scale=cfg.near_rew_scale)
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
        k = self.cfg.p2p_rew_scale
        (tip, kp), up, _, _ = self._p2p_records(env, s2, s.aux)
        op, _ = self.obj_pose(env, F)
        goal = {g: s.aux[g] for g in ("goal_pos", "goal_R", "goal_kp")}
        _, d_max, _, rot = self.errors(env, s2._replace(aux={**s2.aux, **goal}), F)
        step_tol = jnp.where(s.aux["tol"] > 0, s.aux["tol"], s2.aux["tol"])
        near = self._near_goal(*(jax.lax.stop_gradient(x) for x in (d_max, rot, step_tol)), scale=self.cfg.near_rew_scale)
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
        d_kp, d_max, d_pos, rot = self.errors(env, sg_, F)
        d_r = d_kp if cfg.reward_kp == "goal" else self._sphere_dist(env, sg_, F)   # the reward's own keypoints
        gz, rest = sg_.aux["goal_pos"][:, 2], s2.aux["rest_z"]
        if cfg.goals == "socket":                      # lifted to the first stage's height; full once past that stage
            up_ = op[:, 2] - rest
            lift = jnp.where(s.aux["stage"] > 0.5, 1.0, jnp.clip(up_ / cfg.socket_pre, 0.0, 1.0)) \
                if cfg.socket_pre > 0 else jnp.ones_like(rest)
            gate = lift
        else:
            if cfg.lift_low:
                # Normalize both lift and goal_lift_gate against the goal pose's actual lowest-point clearance
                # so matching a low tilted/upright goal (e.g. 5-20 mm clear) achieves lift = gate = 1.0.
                up_ = self.low_point(env, s2, F)
                Rg_ = sg_.aux["goal_R"].reshape(-1, 3, 3)
                goal_clear = gz - geom.obj_drop(c["pool"]["P"], jax.lax.stop_gradient(s2.aux["oid"]),
                                                Rg_[:, 2, :], cfg.obj_capsule, xp=jnp)
                lift = jnp.clip(up_ / jnp.maximum(goal_clear, 0.005), 0.0, 1.0)
                gate_h = jnp.minimum(cfg.goal_gate_h, jnp.maximum(goal_clear, 0.005)) if cfg.goal_gate_h > 0 else jnp.maximum(goal_clear, 0.005)
                gate = jnp.clip(up_ / gate_h, 0.0, 1.0)
            else:
                up_ = op[:, 2] - rest
                lift = jnp.clip(up_ / jnp.maximum(gz - rest, 0.02), 0.0, 1.0)
                gate = jnp.clip(up_ / cfg.goal_gate_h, 0.0, 1.0) if cfg.goal_gate_h > 0 else lift
        if getattr(cfg, "g1_reach_mode", "") == "biomech" and hasattr(self, "_biomech_reach_term"):
            reach_term = self._biomech_reach_term(env, s2, F, op, lift, gate, sg_.aux)
        else:
            d_reach = self._reach_dist(env, s2, F, op, lift=lift, sg_aux=sg_.aux)
            reach_w = cfg.w_reach * (1.0 - (1.0 - cfg.reach_hold) * jax.lax.stop_gradient(lift))
            if cfg.rew_kernel == "rational":
                reach_s = 1.0 / (1.0 + d_reach / 0.08)
            else:
                reach_s = (0.5 * (1.0 - jnp.tanh(d_reach / 0.08)) + 0.5 * (1.0 - jnp.tanh(d_reach / cfg.reach_wide))
                           if cfg.reach_wide > 0 else 1.0 - jnp.tanh(d_reach / 0.08))
            reach_term = reach_w * reach_s
        gs = float(cfg.goal_scale)
        goal_s = 1.0 / (1.0 + d_r / gs) if cfg.rew_kernel == "rational" else 1.0 - jnp.tanh(d_r / gs)
        if cfg.goal_lin > 0:
            goal_s = goal_s + cfg.goal_lin * jnp.maximum(1.5 - d_r, 0.0)
        if cfg.goal_lift_gate:
            goal_s = gate * goal_s
        terms = {"reach": reach_term, "lift": cfg.w_lift * lift,
                 "goal": cfg.w_goal * goal_s,
                 "bonus": cfg.w_bonus * jnp.exp(-(d_r / cfg.bonus_scale) ** 2),
                 "act": -cfg.w_act * self._act_cost(c, action) - self._speed_cost(c, s2)}
        if cfg.w_goal_wide > 0:
            terms["goal_wide"] = cfg.w_goal_wide * lift * (1.0 - jnp.tanh(d_r / cfg.goal_wide))
        if cfg.w_ho_reach > 0:
            ho_t = self._ho_reach_term(env, s2, F, op, jax.lax.stop_gradient(gate), sg_.aux)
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
            if cfg.rot_pos_gate:
                pos_gate = 1.0 / (1.0 + d_pos / 0.15)
                rot_s = (gate if cfg.goal_lift_gate else 1.0) * pos_gate * rot_s
            elif cfg.goal_lift_gate:
                rot_s = gate * rot_s
            terms["rot"] = cfg.w_rot * rot_s
        near = None
        step_tol = jnp.where(s.aux["tol"] > 0, s.aux["tol"], s2.aux["tol"]) if cfg.goals == "p2p" else None
        if cfg.goals == "p2p" and cfg.w_near > 0:
            near = self._near_goal(*(jax.lax.stop_gradient(x) for x in (d_max, rot, step_tol)), scale=cfg.near_rew_scale)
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
        if cfg.w_jlim > 0 and c["L"].get("base_q") is not None:
            bq = jnp.asarray(c["L"]["base_q"])
            qlo = jnp.asarray(c["qlo"])[bq]
            qhi = jnp.asarray(c["qhi"])[bq]
            finite = jnp.isfinite(qlo) & jnp.isfinite(qhi) & ((qhi - qlo) > 1e-3)
            q_arm = s2.qpos[:, bq]
            span = jnp.where(finite, qhi - qlo, 1.0)
            qlo_s = jnp.where(finite, qlo, 0.0)
            u_norm = jnp.where(finite, (q_arm - qlo_s) / span, 0.5)
            m_ = float(cfg.jlim_margin)
            pen = jnp.maximum(m_ - u_norm, 0.0) / m_ + jnp.maximum(u_norm - (1.0 - m_), 0.0) / m_
            pen = jnp.where(finite, pen, 0.0)
            n_fin = jnp.maximum(jnp.sum(finite.astype(F32)), 1.0)
            terms["jlim"] = -cfg.w_jlim * (jnp.sum(pen * pen, -1) / n_fin)
        if cfg.w_arm_torque > 0 and c["L"].get("base_act") is not None:
            terms["arm_tq"] = -cfg.w_arm_torque * self._arm_torque_effort(env, c, s2)
        return sum(terms.values()), terms

    def terminated(self, env, s, F):
        p, _ = self.obj_pose(env, F)
        out = self._out(p)
        if self.cfg.goals == "p2p":                    # Play2Perfect ends the episode at max_consecutive_successes
            out = out | (s.aux["goals"] >= P2P_MAX_GOALS)
        if self.cfg.goals in BALL_GOALS:
            out = out | (s.aux["dropped_table"] > 0.5)
        return out
