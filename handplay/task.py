"""The handplay task family for NablaPO: HandEnv, HandplayTask, and Spec dispatch.

Configuration lives in config.py (HandplayConfig) and evaluators in eval.py (EngineEvaluator, MujocoEvaluator,
ChainEvaluator); both are re-exported here for backwards compatibility.
"""
import dataclasses

import jax.numpy as jnp
import numpy as np
from nablapo.tasks.api import Built, ObsLayout, SamplerSpace, Segment, Term
from nablapo.tasks.bench.env import BenchEnv
from nablapo.tasks.bench.task import BenchTask

from .config import HandplayConfig
from .eval import (
    ChainEvaluator, EngineEvaluator, MujocoEvaluator, _ForceTap, _actor,
    _hand_tool_pairs, _joint_groups, _pool_rows, _socket_rows,
    force_percentiles, joint_speeds, summary,
)


def lstm_obs(o, units):
    """The observation layout of a recurrent actor: the memory [h, c] takes the goal's place."""
    mem = (Segment("memory", 2 * units, 1.0, 0.0, "the LSTM's hidden and cell state"),)
    return ObsLayout(o.history, o.history_len, mem, 0, o.critic, actor_norm=o.actor_norm, current=o.current)


class HandEnv(BenchEnv):
    """The bench environment wrapper with the world-model hooks of this task: the model state is [qpos, qvel], its
    action input the servo targets the step applies (scaled to [-1, 1]); the counters in aux are recomputed from the
    predicted state, the fingertip contact flags are not predicted (kept); nothing ends an imagined episode."""

    wm_ctx_dim = 8

    def __init__(self, task, cfg):
        super().__init__(task, cfg)
        if cfg.robot == "g1" and cfg.g1_base == "free":
            self.hazard_thresholds = (float(cfg.g1_fall_height), float(cfg.g1_fall_tilt))
        self.priv_dim = {"none": 0, "objvel": 6, "p2p": 22, "contact": 27}[cfg.critic_extra]
        if self.priv_dim:
            # nablapo's trainer copies the critic's normaliser into the mlp actor ("the mlp actor reads the critic
            # normaliser's statistics"), so a critic input wider than the actor's failed there; the
            # learner copy NablaPO-crit gives the actor the first part of it (the critic's own segment comes last)
            from nablapo.core import trainer as _tr
            if not getattr(_tr, "CRITIC_WIDER_OK", False):
                raise NotImplementedError(f"task.critic_extra={cfg.critic_extra}: requires squarerootminusone/NablaPO "
                                          "(CRITIC_WIDER_OK), whose actor slices the leading prefix of cnorm")
            assert not cfg.memory, "task.critic_extra: not with task.memory"
            from .ball_play import BALL_GOALS
            if cfg.critic_extra == "contact":
                assert cfg.robot == "g1" and cfg.goals not in BALL_GOALS, (
                    "task.critic_extra=contact: requires task.robot=g1 with G1Play (not one-hand or ball goals)")
            else:
                assert cfg.robot != "g1", "task.critic_extra: with task.robot=g1 use 'none' or 'contact'"
        self.mem_dim = 2 * cfg.memory
        if cfg.memory:
            self.obs = lstm_obs(self.obs, cfg.memory)
        self.late = any((cfg.delay_act, cfg.delay_obs, cfg.delay_obj, cfg.noise_obj_pos, cfg.noise_obj_rot))
        assert not self.late or cfg.goals == "p2p", "task.delay_*, noise_obj_*: need task.goals=p2p (the world's seed)"
        # task.act_hist, obs_lag: inputs appended to the one observation segment that actor and critic share (the mlp
        # actor reads the critic normaliser's statistics, so both keep one layout)
        self.n_lag = {"none": 0, "all": 3, "pose": 1}[cfg.obs_lag]
        self.eff_hist = int(cfg.effort_hist)
        assert self.eff_hist == 0 or cfg.obs_effort or cfg.obs_arm_effort, (
            "task.effort_hist > 0: requires task.obs_effort=true and/or task.obs_arm_effort=true")
        self.eff_dim = task.spec._servo_effort_dim(task) if self.eff_hist > 0 else 0
        self.eff_qlen = self.eff_hist + (cfg.delay_obs if self.late else 0) if self.eff_hist > 0 else 0
        self.extra_dim = cfg.act_hist * self.action_dim + self.eff_hist * self.eff_dim + self.n_lag
        assert not self.n_lag or self.late, "task.obs_lag: needs task.delay_*"
        if self.extra_dim:
            assert not cfg.memory, "task.act_hist, effort_hist, obs_lag: not with task.memory"
            o = self.obs
            assert o.history_len == 1 and not o.goal and not o.current and len(o.history) == 1 and o.critic == o.history, (
                "task.act_hist, effort_hist, obs_lag: written for the bench layout of one shared observation segment", o)
            seg = (Segment("obs", self.obs_dim + self.extra_dim, 1.0, 0.0,
                           "the task's observation, then act_hist, effort_hist and obs_lag"),)
            self.obs = ObsLayout(seg, 1, (), 0, seg, actor_norm=self.obs.actor_norm)
            self.obs_dim = self.obs_dim + self.extra_dim
        if self.priv_dim:                              # the critic's own inputs, after the shared ones
            o = self.obs
            extra = (Segment("privileged", self.priv_dim, 1.0, 0.0, f"task.critic_extra={cfg.critic_extra} (critic only)"),)
            self.obs = ObsLayout(o.history, o.history_len, o.goal, o.decoder_tail, o.critic + extra,
                                 actor_norm=o.actor_norm, current=o.current)

    # ---- task.memory: the actor's LSTM state travels with the environment's state (aux["mem"], zero at an episode's
    # start), so windows, replay and evaluators carry it like any other state; the policy's action is [command, new
    # memory] and the simulator sees the command only
    def tables(self):
        t = {}
        if self.cfg.robot == "g1" and self.cfg.g1_adapt_sample and self.row_groups > 1:
            N = len(self.task.spec.pool["rest_z"])
            t["task/oid_probs"] = jnp.full((N,), 1.0 / N, jnp.float32)
        return t

    def bind(self, tables):
        e = super().bind(tables)
        e._oid_probs = tables.get("task/oid_probs")
        return e

    def batch_reset(self, key, n):
        p = getattr(self, "_oid_probs", None)
        if p is not None:
            self.task.spec._oid_probs_live = p
        try:
            s = super().batch_reset(key, n)
        finally:
            if p is not None:
                self.task.spec._oid_probs_live = None
        if self.late:
            s = self._late_reset(s)
        if self.cfg.act_hist:
            s = self._with_aux(s, {"ah": jnp.zeros((n, self.cfg.act_hist, self.action_dim))})
        if self.eff_hist:
            e0 = self._eff_now(s.ts)
            new_e = {"eh": jnp.repeat(e0[:, None], self.eff_qlen, 1)}
            if not self.late:
                new_e["eh_n"] = jnp.zeros((n,), jnp.float32)
            s = self._with_aux(s, new_e)
        return self._with_mem(s, jnp.zeros((n, self.mem_dim))) if self.mem_dim else s

    def _eff_now(self, ts):
        sp = self.task.spec
        return sp._servo_effort_obs(self.task, sp.consts(self.task), ts)

    def _eff_noise(self, aux, lag_o):
        """Deterministic per-frame Gaussian sensor noise (B, eff_hist, eff_dim) keyed by (gseed, frame_step) so a
        recorded past sensor reading retains its exact same noise realization as it shifts down the history buffer."""
        import jax
        from jax.ad_checkpoint import checkpoint_name
        std = float(self.cfg.noise_effort)
        step_n = aux["lq_n"] if self.late else aux["eh_n"]
        seed = aux["gseed"] if "gseed" in aux else jnp.arange(step_n.shape[0], dtype=jnp.float32)
        offsets = jnp.arange(self.eff_hist, dtype=jnp.float32)
        frames = jnp.maximum(step_n[:, None] - lag_o[:, None].astype(jnp.float32) - offsets[None, :], 0.0)
        dim = self.eff_dim

        def draw_one(sd, fs):
            k_base = jax.random.fold_in(jax.random.PRNGKey(47), sd.astype(jnp.int32).astype(jnp.uint32))
            return jax.vmap(lambda f: std * jax.random.normal(jax.random.fold_in(k_base, f.astype(jnp.uint32)),
                                                              (dim,), jnp.float32))(fs)
        return checkpoint_name(jax.vmap(draw_one)(seed, frames), "eff_noise")

    def _with_mem(self, s, mem):
        return self._with_aux(s, {"mem": mem})

    def _with_aux(self, s, new):
        ts = s.ts._replace(aux={**s.ts.aux, **new})
        return s._replace(ts=self.task._attach(ts, s.ts) if getattr(s.ts, "_frames", None) is not None else ts)

    # ---- task.delay_*, noise_obj_*: Play2Perfect's queues (upstream obs_utils._sample_delay, action_utils): the last
    # object poses (lq_pose), noisy observations (lq_obs) and actions (lq_act), newest first, travel in aux; lq_n counts the
    # episode's steps. Lags and noise follow from the world's seed and lq_n, so a stored state always shows the same.
    LATE = ("lq_pose", "lq_obs", "lq_act", "lq_n")

    def _late_draws(self, aux):
        """This step's lags (B,) of the action, the observation and the object pose, position noise (B, 3), rotation
        noise as a quaternion (B, 4); named, so that the backward pass keeps them (HandplayTask.build) instead of
        hashing again."""
        import jax
        from jax.ad_checkpoint import checkpoint_name
        c, f32 = self.cfg, jnp.float32

        def draw(seed, k):
            key = jax.random.fold_in(jax.random.fold_in(jax.random.PRNGKey(29), seed.astype(jnp.int32).astype(jnp.uint32)), k.astype(jnp.uint32))
            k = jax.random.split(key, 6)
            lag = [jax.random.randint(k[i], (), 0, m + 1) for i, m in enumerate((c.delay_act, c.delay_obs, c.delay_obj))]
            ax = jax.random.normal(k[4], (3,), f32)
            half = 0.5 * np.pi / 180.0 * c.noise_obj_rot * jax.random.uniform(k[5], (), f32, -1.0, 1.0)
            q = jnp.concatenate([jnp.cos(half)[None], jnp.sin(half) * ax / jnp.sqrt(jnp.sum(ax * ax) + 1e-12)])
            return (*lag, c.noise_obj_pos * jax.random.normal(k[3], (3,), f32), q)
        return tuple(checkpoint_name(x, "late_draws") for x in jax.vmap(draw)(aux["gseed"], aux["lq_n"]))

    def _late_obs(self, ts, pose_q, draws):
        """The observation of state ts with a pose of the queue pose_q (B, K, 7), late and noisy."""
        c = self.cfg
        if not (c.delay_obj or c.noise_obj_pos or c.noise_obj_rot):
            return self.task.obs(ts)
        from .env import quat_mul
        _, _, lag, dp, dq = draws
        p = pose_q[jnp.arange(lag.shape[0]), lag]
        quat = quat_mul(dq, p[:, 3:] / jnp.linalg.norm(p[:, 3:], axis=-1, keepdims=True))
        if c.quat_sign == "positive":
            quat = quat * jnp.where(quat[:, :1] < 0, -1.0, 1.0)
        return self.task.obs_seen(ts, jnp.concatenate([p[:, :3] + dp, quat], -1))

    def _pose(self, ts):
        a = self.task.spec.consts(self.task)["L"]["obj_q"]
        return ts.qpos[:, a:a + 7]

    def _late_reset(self, s):
        c, B = self.cfg, s.ts.qpos.shape[0]
        n = jnp.zeros((B,), jnp.float32)
        pq = jnp.repeat(self._pose(s.ts)[:, None], c.delay_obj + 1, 1)
        o = self._late_obs(s.ts, pq, self._late_draws({**s.ts.aux, "lq_n": n}))
        return self._with_aux(s, {"lq_pose": pq, "lq_obs": jnp.repeat(o[:, None], c.delay_obs + 1, 1),
                                  "lq_act": jnp.zeros((B, c.delay_act + 1, self.action_dim)), "lq_n": n})

    def _late_act(self, aux, action):
        """(the action the simulator gets, the new queue); at an episode's first step the queue holds that action."""
        a = action[..., :self.action_dim]
        q = jnp.concatenate([a[:, None], aux["lq_act"][:, :-1]], 1)
        q = jnp.where((aux["lq_n"] == 0)[:, None, None], a[:, None], q)
        return q[jnp.arange(a.shape[0]), self._late_draws(aux)[0]], q

    def _late_step(self, s, aux, aq):
        n = aux["lq_n"] + 1.0
        pq = jnp.concatenate([self._pose(s.ts)[:, None], aux["lq_pose"][:, :-1]], 1)
        o = self._late_obs(s.ts, pq, self._late_draws({**s.ts.aux, "lq_n": n}))
        return self._with_aux(s, {"lq_pose": pq, "lq_obs": jnp.concatenate([o[:, None], aux["lq_obs"][:, :-1]], 1),
                                  "lq_act": aq, "lq_n": n})

    def _extra(self, state, delayed=True):
        """(B, extra_dim): last actions (act_hist), servo effort history (effort_hist, delayed & noisy for actor when
        delayed=True; clean zero-lag for critic when delayed=False), and delays now (obs_lag)."""
        aux, c, parts = state.ts.aux, self.cfg, []
        if c.act_hist:
            parts.append(aux["ah"].reshape(aux["ah"].shape[0], -1))
        if self.eff_hist:
            B = aux["eh"].shape[0]
            if delayed and self.late:
                lag_o = self._late_draws(aux)[1]
                idx = lag_o[:, None] + jnp.arange(self.eff_hist)[None, :]
                eh = aux["eh"][jnp.arange(B)[:, None], idx]
            else:
                lag_o = jnp.zeros((B,), jnp.int32)
                eh = aux["eh"][:, :self.eff_hist]
            if delayed and c.noise_effort > 0:
                eh = jnp.clip(eh + self._eff_noise(aux, lag_o), -1.0, 1.0)
            parts.append(eh.reshape(B, -1))
        if self.n_lag:
            import jax
            dr = self._late_draws(aux)
            lag_a, lag_o = dr[0], dr[1]
            lag_p = lag_o + self._late_draws({**aux, "lq_n": jnp.maximum(aux["lq_n"] - lag_o, 0.0)})[2]   # when that observation was made
            f = lambda x, m: jax.lax.stop_gradient(x.astype(jnp.float32) / max(m, 1))[:, None]
            age = f(lag_p, c.delay_obs + c.delay_obj)
            parts += [age] if self.n_lag == 1 else [f(lag_a, c.delay_act), f(lag_o, c.delay_obs), age]
        return jnp.concatenate(parts, -1)

    def policy_obs(self, state, key=None):
        if self.late:
            aux = state.ts.aux
            o = aux["lq_obs"][jnp.arange(aux["lq_n"].shape[0]), self._late_draws(aux)[1]]
            g = jnp.zeros((o.shape[0], 0), o.dtype)
        else:
            o, g = super().policy_obs(state, key)
        if self.extra_dim:
            o = jnp.concatenate([o, self._extra(state, delayed=True)], -1)
        return (o, state.ts.aux["mem"]) if self.mem_dim else (o, g)

    def applied(self, action):
        return super().applied(action[..., :self.action_dim])

    def batch_step(self, state, action):
        own = (("ah",) if self.cfg.act_hist else ()) + (("eh",) if self.eff_hist else ()) + (
            ("eh_n",) if (self.eff_hist and not self.late) else ())
        bare = state._replace(ts=state.ts._replace(aux={k: v for k, v in state.ts.aux.items() if k not in own})) if own else state
        s = self._batch_step(bare, action)
        upd = {}
        if self.cfg.act_hist:                          # the action as sent joins the history, newest first
            a = self.applied(action)
            upd["ah"] = jnp.concatenate([a[:, None], state.ts.aux["ah"][:, :-1]], 1)
        if self.eff_hist:                              # latest servo effort joins the history, newest first
            e = self._eff_now(s.ts)
            upd["eh"] = jnp.concatenate([e[:, None], state.ts.aux["eh"][:, :-1]], 1)
            if not self.late:
                upd["eh_n"] = state.ts.aux["eh_n"] + 1.0
        return self._with_aux(s, upd) if upd else s

    def _batch_step(self, state, action):
        if not self.mem_dim and not self.late:
            return super().batch_step(state, action)
        aux, own = state.ts.aux, ("mem",) + self.LATE
        bare = state._replace(ts=state.ts._replace(aux={k: v for k, v in aux.items() if k not in own}))
        if self.late:
            act, aq = self._late_act(aux, action)
            s = self._late_step(super().batch_step(bare, act), aux, aq)
        else:
            s = super().batch_step(bare, action)
        return self._with_mem(s, action[..., self.action_dim:]) if self.mem_dim else s

    def compact(self, state):
        row = super().compact(state)
        if self.mem_dim:                               # half precision in the replay
            row = {**row, "aux": {**row["aux"], "mem": row["aux"]["mem"].astype(jnp.bfloat16)}}
        if self.late:
            row = {**row, "aux": {**row["aux"], **{k: row["aux"][k].astype(jnp.float16) for k in self.LATE[:3]}}}
        if self.eff_hist:
            row = {**row, "aux": {**row["aux"], "eh": row["aux"]["eh"].astype(jnp.float16)}}
        return row

    def restore(self, row):
        s = super().restore(row)
        if self.late:
            s = self._with_aux(s, {k: s.ts.aux[k].astype(jnp.float32) for k in self.LATE[:3]})
        if self.eff_hist:
            s = self._with_aux(s, {"eh": s.ts.aux["eh"].astype(jnp.float32)})
        return self._with_mem(s, s.ts.aux["mem"].astype(jnp.float32)) if self.mem_dim else s

    def critic_obs(self, state):
        import jax.numpy as jnp
        o = self.task.obs(state.ts)
        if self.extra_dim:
            o = jnp.concatenate([o, self._extra(state, delayed=False)], -1)
        if self.cfg.critic_extra == "none":
            return o
        ov, v = self.task.spec.consts(self.task)["L"]["obj_v"], state.ts.qvel
        objv = [v[:, ov:ov + 3], 0.1 * v[:, ov + 3:ov + 6]]
        if self.cfg.critic_extra == "objvel":
            return jnp.concatenate([o, *objv], -1)
        if self.cfg.critic_extra == "contact":
            ts = state.ts
            tk, sp = self.task, self.task.spec
            c = sp.consts(tk)
            F = tk.frames(ts)
            _, dmax, _, _ = sp.errors(tk, ts, F)
            op = sp.obj_pose(tk, F)[0]
            oid = ts.aux["oid"].astype(jnp.int32)
            mass = jnp.log(jnp.asarray(c["pool"]["inert"])[oid, :1] / 0.1)
            tipc = ts.aux["tipc"]
            sf = ts.aux["sforce"]
            d_lr = sp._hand_reach_dists(tk, ts, F, op)
            up = ts.aux["lifted"]
            since = ts.aux["since"] / round(10.0 / self.cfg.control_dt)
            goals = ts.aux["goals"] / 50.0
            priv = jnp.concatenate([*objv, mass, tipc, jnp.log1p(jnp.maximum(sf, 0.0)),
                                    (sf > 0.0).astype(jnp.float32), d_lr,
                                    up[:, None], since[:, None], goals[:, None], dmax[:, None]], -1)
            if self.cfg.critic_priv_sg:
                import jax
                priv = jax.lax.stop_gradient(priv)
            return jnp.concatenate([o, priv], -1)
        priv = jnp.concatenate([*self._palm_vel(state.ts), *objv, *self._p2p_priv(state.ts)], -1)
        if self.cfg.critic_priv_sg:
            import jax
            priv = jax.lax.stop_gradient(priv)
        return jnp.concatenate([o, priv], -1)

    def _palm_vel(self, ts):
        """The palm site's linear (m/s) and angular (rad/s) velocity: forward kinematics differentiated (forward mode)
        along the robot's joint velocities."""
        import jax
        tk = self.task
        L = tk.spec.consts(tk)["L"]
        hq, hv, site = jnp.asarray(L["hand_q"]), jnp.asarray(L["hand_v"]), L["palm_site"]

        def pose(qh):
            F = tk.frames(ts._replace(qpos=ts.qpos.at[:, hq].set(qh)))
            return F.site_xpos(site), F.site_xmat(site)
        (_, R), (v, dR) = jax.jvp(pose, (ts.qpos[:, hq],), (ts.qvel[:, hv],))
        W = jnp.einsum("bij,bkj->bik", dR, R)                 # dR R^T: the angular velocity's cross-product matrix
        return [v, jnp.stack([W[:, 2, 1], W[:, 0, 2], W[:, 1, 0]], -1)]

    def _p2p_priv(self, ts):
        """Play2Perfect's other privileged critic inputs: the largest keypoint distance to the goal (m), each fingertip's
        distance to the object's centre (m; theirs keep the episode's closest), the lifted latch, the episode's progress,
        the time since the last goal over its 10 s and the goals so far over 50."""
        tk, sp, cfg = self.task, self.task.spec, self.cfg
        F = tk.frames(ts)
        _, dmax, _, _ = sp.errors(tk, ts, F)
        op = sp.obj_pose(tk, F)[0]
        from .env import norm
        tip = norm(sp.tips(tk, F) - op[:, None, :])
        up = ts.aux["lifted"] if "lifted" in ts.aux else jnp.zeros_like(dmax)
        prog = ts.t.astype(jnp.float32) / self.time_limit * jnp.ones_like(dmax)
        if cfg.goals == "p2p":
            since = ts.aux["since"] / round(10.0 / cfg.control_dt)
            goals = ts.aux["goals"] / 50.0
        else:
            since = goals = jnp.zeros_like(dmax)
        return [dmax[:, None], tip] + [x[:, None] for x in (up, prog, since, goals)]

    def reward(self, prev, state, action):
        if not (self.cfg.log_terms or self.cfg.log_cur):
            return super().reward(prev, state, action)
        import jax
        r, terms = self.task.reward(state.ts, self.applied(action), prev.ts)
        mr = self.max_reward or 1.0                    # the log divides every term by it
        info = {"reward": r, **({k: jax.lax.stop_gradient(v) for k, v in terms.items()} if self.cfg.log_terms else {})}
        a, c = state.ts.aux, self.cfg
        if "gema" in a:
            g = jax.lax.stop_gradient(a["gema"])
            info["gema"] = g * mr
            if c.w_grip > 0:
                w = c.w_grip
                if c.grip_ramp:
                    g0, g1 = (float(x) for x in c.grip_ramp.split(","))
                    w = w * jnp.clip((g - g0) / (g1 - g0), 0.0, 1.0)
                info["grip_w"] = w * jnp.ones_like(g) * mr
        if "tol" in a:                                 # the goal tolerance (m; the curriculum's, -1 until known)
            t = jax.lax.stop_gradient(a["tol"])
            info["p2p_tol"] = jnp.where(t > 0, t, -1.0) * mr
        return r, info

    def smooth_delta(self, prev, state):
        """(B,) dimensionless state-discontinuity score between adjacent steps (object impulse + contact switches)
        for smooth state-similarity gradient damping (learner.window.soft_damp)."""
        import jax
        import jax.numpy as jnp
        ov = self.task.spec.consts(self.task)["L"]["obj_v"]
        dv = state.ts.qvel[:, ov:ov + 3] - prev.ts.qvel[:, ov:ov + 3]
        dw = state.ts.qvel[:, ov + 3:ov + 6] - prev.ts.qvel[:, ov + 3:ov + 6]
        dtip = jnp.sum(jnp.abs(state.ts.aux["tipc"] - prev.ts.aux["tipc"]), -1)
        d = (jnp.linalg.norm(dv, axis=-1) / 0.30
             + jnp.linalg.norm(dw, axis=-1) / 3.0
             + dtip / 2.0)
        return jax.lax.stop_gradient(d)

    def want_stride2(self, prev, state):
        """(B,) bool: whether this world is in smooth, far-from-goal transport with unchanged contacts so an adaptive
        window (learner.window.adapt_stride) can safely take a second control step with the same action."""
        import jax
        import jax.numpy as jnp
        dtip = jnp.sum(jnp.abs(state.ts.aux["tipc"] - prev.ts.aux["tipc"]), -1)
        F = self.task.frames(state.ts)
        _, _, dpos, _ = self.task.spec.errors(self.task, state.ts, F)
        return jax.lax.stop_gradient((dtip < 0.5) & (dpos > 0.08))

    def wm_ctx(self, state):
        """The cube's horizontal position and the first two columns of its rotation, in the world frame. The
        library's model takes a free root's height and yaw-free orientation only (right for a robot whose joints are
        relative to its root); here the hand's base joints are in the world frame, so the model also needs where the
        cube is and which way it faces."""
        import jax.numpy as jnp
        from nablapo.wm.models import quat_to_mat
        a = self.task.spec.consts(self.task)["L"]["obj_q"]
        q = state.ts.qpos
        R = quat_to_mat(q[:, a + 3:a + 7])
        return jnp.concatenate([q[:, a:a + 2], R[:, :, :2].reshape(-1, 6)], -1)

    def _aux_keys(self):
        if self._wm_aux is None:
            self._wm_aux = ([], False, {})
        return self._wm_aux

    def _targets(self, state, action):
        return self.task.targets(state.ts, self.applied(action))

    def truncated(self, state):
        """goals=p2p: also 10 s after the last goal reached (Play2Perfect zeroes its episode counter on each goal)."""
        out = state.ts.t >= self.time_limit
        if self.cfg.goals == "p2p":
            out = out | (state.ts.aux["since"] >= round(10.0 / self.cfg.control_dt))
        return out

    def wm_action(self, state, action):
        import jax.numpy as jnp
        lo, hi = jnp.asarray(self.task.ctrl_lo), jnp.asarray(self.task.ctrl_hi)
        return (self._targets(state, action) - 0.5 * (lo + hi)) / (0.5 * (hi - lo))

    def wm_next(self, state, x, action=None):
        assert not self.extra_dim and not self.mem_dim and not self.late, (
            "world-model imagination does not carry task.act_hist, obs_lag, memory, or delay_*")
        from nablaengine.envs.env import TaskState
        ts, tk = state.ts, self.task
        nq, nv = ts.qpos.shape[1], ts.qvel.shape[1]
        ts2 = TaskState(x[:, :nq], x[:, nq:nq + nv], ts.warm, ts.t + 1, ts.aux)
        aux = tk.spec.after(tk, ts2, self._targets(state, action), ts.aux["tipc"])
        return state._replace(ts=ts2._replace(aux=aux))

    def survival(self, state, tau=(0.02, 0.04)):
        import jax
        import jax.numpy as jnp
        if self.cfg.robot == "g1" and self.cfg.g1_base == "free":
            tz, tt = tau
            F = self.task.frames(state.ts)
            dz, tilt = self.task.spec.fall_state(self.task, state.ts, F)
            h, t = float(self.cfg.g1_fall_height), float(self.cfg.g1_fall_tilt)
            sz = jax.nn.sigmoid((h - jnp.abs(dz)) / tz) / jax.nn.sigmoid(h / tz)
            st = jax.nn.sigmoid((t - tilt) / tt) / jax.nn.sigmoid(t / tt)
            return jnp.minimum(sz, 1.0) * jnp.minimum(st, 1.0)
        return jnp.ones(state.ts.qpos.shape[0])

    def hazard_features(self, state):
        import jax.numpy as jnp
        if self.cfg.robot == "g1" and self.cfg.g1_base == "free":
            tk, ts = self.task, state.ts
            L = tk.spec.consts(tk)["L"]
            F = tk.frames(ts)
            dz, tilt = tk.spec.fall_state(tk, ts, F)
            rv = L["root_v"]
            g = -F.xmat[:, L["pelvis_body"], 2, :]
            et = g[:, 2] + 1.0
            gdot = jnp.cross(g, ts.qvel[:, rv + 3:rv + 6])[:, 2]
            h, t = float(self.cfg.g1_fall_height), float(self.cfg.g1_fall_tilt)
            return jnp.stack([h - jnp.abs(dz), jnp.sign(dz) * ts.qvel[:, rv + 2],
                              t - tilt, jnp.sign(et) * gdot], -1)
        return super().hazard_features(state)

    @property
    def row_groups(self):
        """learner.window.group_stats: row groups for independent gradient-clip median and step size (kind: per object
        kind; progress: 2 general groups goals==0 vs goals>=1)."""
        if self.cfg.row_group_mode == "progress":
            return 2 if self.cfg.goals == "p2p" else 0
        pool = getattr(self.task.spec, "pool", None)
        return int(np.max(pool["kind"])) + 1 if isinstance(pool, dict) and "kind" in pool else 0

    def row_group(self, state):
        """One world's row group (learner.window.group_stats, called per world under vmap)."""
        import jax
        import jax.numpy as jnp
        if self.cfg.row_group_mode == "progress":
            return (jax.lax.stop_gradient(state.ts.aux["goals"]) >= 1.0).astype(jnp.int32)
        kind = jnp.asarray(np.asarray(self.task.spec.pool["kind"], np.int32))
        return kind[jax.lax.stop_gradient(state.ts.aux["oid"]).astype(jnp.int32)]

    def contact_cut(self, state, nxt):
        """learner.window.contact_cut (the learner copy NablaPO-asm, from the assembly branch): a fingertip made or broke
        contact with the object in this step (aux tipc, 0/1 per fingertip). An AHAC-style cut point."""
        import jax.numpy as jnp
        return jnp.any(jnp.abs(nxt.ts.aux["tipc"] - state.ts.aux["tipc"]) > 0.5, -1)

    def mirror(self):
        """Exact left-right reflection through y=0 (S = diag(1, -1, 1)) for G1 two-hand play (learner.targets.mirror_loss)."""
        from .ball_play import BALL_GOALS
        assert self.cfg.robot == "g1" and self.cfg.g1_hands == "both" and not self.extra_dim and self.cfg.goals not in BALL_GOALS, (
            "mirror_loss: requires task.robot=g1 (G1Play), g1_hands=both, no act_hist/obs_lag")
        return G1Mirror(self.task, self.cfg)

    def mirror_weight(self, state):
        import jax.numpy as jnp
        return jnp.ones_like(state.ep, dtype=jnp.float32)


class G1Mirror:
    """Exact bilateral y=0 mirror transform (hist, goal, action) for G1Play observations and 58-dim actions."""

    def __init__(self, task, cfg):
        from .so3 import quat_mat
        self._quat_mat = quat_mat
        c = task.spec.consts(task)
        L = c["L"]
        m = task.original

        def _swap_name(name):
            if name.startswith("a_left_"):
                return "right_a_" + name[7:]
            if name.startswith("right_a_"):
                return "a_left_" + name[8:]
            if name.startswith("A_left_"):
                return "A_right_" + name[7:]
            if name.startswith("A_right_"):
                return "A_left_" + name[8:]
            if name.startswith("left_"):
                return "right_" + name[5:]
            if name.startswith("right_"):
                return "left_" + name[6:]
            return name

        # Joint-level mirror (qpos / qvel): roll & yaw flip sign (-S * axis), pitch/elbow/knee/fingers keep +1
        q_by_adr = {int(m.jnt_qposadr[j]): m.joint(j).name for j in range(m.njnt)}
        hq_names = [q_by_adr[int(a)] for a in L["hand_q"]]
        hq_idx = {n: i for i, n in enumerate(hq_names)}
        flip_keys = ("shoulder_roll", "shoulder_yaw", "wrist_roll", "wrist_yaw",
                     "hip_roll", "hip_yaw", "ankle_roll", "waist_yaw", "waist_roll")
        self.q_perm = jnp.asarray([hq_idx[_swap_name(n)] for n in hq_names], jnp.int32)
        self.q_sign = jnp.asarray([-1.0 if any(k in n for k in flip_keys) else 1.0 for n in hq_names], jnp.float32)

        # Actuator-level mirror (prev_action_targets & actions)
        anames = L["names"]
        a_idx = {n: i for i, n in enumerate(anames)}
        self.a_perm = jnp.asarray([a_idx[_swap_name(n)] for n in anames], jnp.int32)
        self.a_sign = jnp.asarray([-1.0 if any(k in n for k in flip_keys) else 1.0 for n in anames], jnp.float32)

        # Finger & arm effort mirror (supports obs_effort, obs_arm_effort, and effort_hist)
        def _act_mirror(ids):
            nms = [anames[int(i)] for i in ids]
            imap = {n: k for k, n in enumerate(nms)}
            perm = jnp.asarray([imap[_swap_name(n)] for n in nms], jnp.int32)
            sign = jnp.asarray([-1.0 if any(k in n for k in flip_keys) else 1.0 for n in nms], jnp.float32)
            return perm, sign

        self.f_perm = self.ae_perm = self.ae_sign = self.eh_perm = self.eh_sign = None
        if cfg.effort_hist == 0:
            if cfg.obs_effort:
                non_fing = np.concatenate([L["base_act"], L.get("leg_act", np.empty(0, np.int32))])
                fm = (np.asarray(c["dscale"]) > 0) & ~np.isin(np.arange(m.nu), non_fing)
                self.f_perm, _ = _act_mirror(np.nonzero(fm)[0])
            if cfg.obs_arm_effort:
                e_ids = task.spec._servo_effort_spec(task, c, fingers=False, arm=True)[0]
                self.ae_perm, self.ae_sign = _act_mirror(e_ids)
        else:
            e_ids = task.spec._servo_effort_spec(task, c)[0]
            self.eh_perm, self.eh_sign = _act_mirror(e_ids)

        # Compute exact observation segment slices matching G1Play.obs() + HandEnv._extra()
        nq, na = len(hq_names), len(anames)
        off = 0
        def _take(k):
            nonlocal off
            s = slice(off, off + k)
            off += k
            return s
        self.sl = {
            "joint_pos": _take(nq), "joint_vel": _take(nq), "prev_action_targets": _take(na),
            "palm_pos": _take(6), "palm_rot": _take(8), "object_rot": _take(4),
            "tips": _take(30), "kp_palm": _take(24), "kp_goal": _take(12), "scale": _take(3),
        }
        if L.get("root_q") is not None:
            self.sl["pelvis_ang_vel"] = _take(3)
            self.sl["pelvis_gravity"] = _take(3)
            self.sl["torso_gravity"] = _take(3)
            self.sl["table_rel_h"] = _take(5)
        if cfg.g1_obs_kind:
            self.sl["kind"] = _take(c["pool"]["kind"].shape[1])
        if cfg.obs_objvel:
            self.sl["obj_vel"] = _take(6)
        if cfg.effort_hist == 0:
            if cfg.obs_effort:
                self.sl["effort"] = _take(len(self.f_perm))
            if cfg.obs_arm_effort:
                self.sl["arm_effort"] = _take(len(self.ae_perm))
        if cfg.obs_mass:
            self.sl["mass"] = _take(1)
        if cfg.act_hist:
            self.sl["act_hist"] = _take(cfg.act_hist * na)
            self.n_ah = int(cfg.act_hist)
        if cfg.effort_hist:
            self.sl["eff_hist"] = _take(cfg.effort_hist * len(self.eh_perm))
            self.n_eh = int(cfg.effort_hist)
        self.obs_dim = off
        self.S = jnp.asarray([1.0, -1.0, 1.0], jnp.float32)
        self.Q = jnp.asarray([-1.0, 1.0, -1.0, 1.0], jnp.float32)      # xyzw under R -> S R S
        self.KS = jnp.asarray([-1.0, -1.0, 1.0, 1.0], jnp.float32)     # sign of y in KP_P2P corners

    def hist(self, h):
        sl, S, Q = self.sl, self.S, self.Q
        sh = h.shape[:-1]
        x = h.reshape(-1, self.obs_dim)
        B = x.shape[0]
        qp = x[:, sl["joint_pos"]][:, self.q_perm] * self.q_sign
        qv = x[:, sl["joint_vel"]][:, self.q_perm] * self.q_sign
        pt = x[:, sl["prev_action_targets"]][:, self.a_perm] * self.a_sign
        pp = x[:, sl["palm_pos"]].reshape(B, 2, 3)[:, ::-1, :] * S
        pr = x[:, sl["palm_rot"]].reshape(B, 2, 4)[:, ::-1, :] * Q
        or_xyzw = x[:, sl["object_rot"]]
        or_m = or_xyzw * Q
        tips = x[:, sl["tips"]].reshape(B, 2, 5, 3)[:, ::-1, :, :] * S

        # Exact KP_P2P corner correction: S(ko) != ko because KP_P2P has sign(x) == sign(y)
        sc = x[:, sl["scale"]]                                          # (B, 3)
        a = 0.03 * sc[:, 0:1]                                           # 0.75 * 0.04 * scale_x
        b = 0.03 * sc[:, 1:2]
        c_ = 0.03 * sc[:, 2:3]
        # Object y-axis from object_rot (xyzw -> wxyz)
        R_obj = self._quat_mat(or_xyzw[:, [3, 0, 1, 2]])                # (B, 3, 3)
        e1_obj = R_obj[:, :, 1]                                         # (B, 3)
        d_obj = (2.0 * b * (e1_obj * S))[:, None, :] * self.KS[None, :, None]   # (B, 4, 3)

        kp_p = x[:, sl["kp_palm"]].reshape(B, 2, 4, 3)                  # [k_obj - p_L, k_obj - p_R]
        kp_g = x[:, sl["kp_goal"]].reshape(B, 4, 3)                     # k_obj - k_goal
        # Recover goal y-axis exactly in closed form from k_goal - p_L = kp_p[:, 0] - kp_g
        cg = kp_p[:, 0] - kp_g                                          # (B, 4, 3)
        u_raw = 0.25 * ((cg[:, 0] + cg[:, 1]) - (cg[:, 2] + cg[:, 3]))  # a*e0 + b*e1
        e2_g = (cg[:, 0] - cg[:, 1]) / (2.0 * c_ + 1e-12)
        e1_g = (b * u_raw + a * jnp.cross(e2_g, u_raw)) / (a * a + b * b + 1e-12)
        d_goal = (2.0 * b * (e1_g * S))[:, None, :] * self.KS[None, :, None]    # (B, 4, 3)

        kp_p_m = kp_p[:, ::-1, :, :] * S + d_obj[:, None, :, :]
        kp_g_m = kp_g * S + d_obj - d_goal

        parts = [qp, qv, pt, pp.reshape(B, 6), pr.reshape(B, 8), or_m,
                 tips.reshape(B, 30), kp_p_m.reshape(B, 24), kp_g_m.reshape(B, 12), sc]
        if "pelvis_ang_vel" in sl:
            parts.append(x[:, sl["pelvis_ang_vel"]] * jnp.asarray([-1.0, 1.0, -1.0], jnp.float32))
            parts.append(x[:, sl["pelvis_gravity"]] * S)
            parts.append(x[:, sl["torso_gravity"]] * S)
            parts.append(x[:, sl["table_rel_h"]] * jnp.asarray([1.0, -1.0, 1.0, -1.0, 1.0], jnp.float32))
        if "kind" in sl:
            parts.append(x[:, sl["kind"]])
        if "obj_vel" in sl:
            parts.append(x[:, sl["obj_vel"]] * jnp.asarray([1.0, -1.0, 1.0, -1.0, 1.0, -1.0], jnp.float32))
        if "effort" in sl:
            parts.append(x[:, sl["effort"]][:, self.f_perm])
        if "arm_effort" in sl:
            parts.append(x[:, sl["arm_effort"]][:, self.ae_perm] * self.ae_sign)
        if "mass" in sl:
            parts.append(x[:, sl["mass"]])
        if "act_hist" in sl:
            ah = x[:, sl["act_hist"]].reshape(B, self.n_ah, -1)[:, :, self.a_perm] * self.a_sign
            parts.append(ah.reshape(B, -1))
        if "eff_hist" in sl:
            eh = x[:, sl["eff_hist"]].reshape(B, self.n_eh, -1)[:, :, self.eh_perm] * self.eh_sign
            parts.append(eh.reshape(B, -1))
        return jnp.concatenate(parts, -1).reshape(sh + (self.obs_dim,))

    def goal(self, g):
        return g

    def action(self, a):
        return a[..., self.a_perm] * self.a_sign


class HandplayTask(BenchTask):
    name = "handplay"
    Config = HandplayConfig
    actor_family = property(lambda self: "lstm" if self.cfg.memory else "mlp")
    reward_terms = (Term("reach"), Term("lift"), Term("goal"), Term("bonus"), Term("act"))
    termination_terms = (Term("terminated", help="the cube left the workspace"),)
    dr_terms = ()
    _task = None

    @property
    def needs_group(self):
        return bool(self.cfg.robot == "g1" and self.cfg.g1_adapt_sample)

    def on_update(self, k, tables, outs):
        if not (self.cfg.robot == "g1" and self.cfg.g1_adapt_sample and "task/oid_probs" in tables):
            return {}, {}
        if outs is None or k % 16 != 0:
            return {}, {}
        assert "group" in outs and "terms" in outs and "gema" in outs["terms"], (
            "task.g1_adapt_sample requires task.log_terms=true (or log_cur=true) and group tracking")
        tk = self.make_task()
        mr = float(tk.max_reward or 1.0)
        gema_w = np.asarray(outs["terms"]["gema"][-1], np.float32) / mr
        grp_w = np.asarray(outs["group"][-1], np.int32)
        pool_kind = np.asarray(tk.spec.pool["kind"], np.int32)
        present = [int(g) for g in np.unique(pool_kind)]
        if len(present) <= 1:
            return {}, {}
        floor = float(self.cfg.g1_adapt_floor)
        g_sat = float(self.cfg.g1_adapt_sat)
        g_scores, w_g = {}, {}
        for g in present:
            m = (grp_w == g) & (gema_w >= 0.0)
            sc = float(np.mean(gema_w[m])) if np.any(m) else 0.0
            g_scores[g] = sc
            if g_sat < 0.0:
                # Scale-free inverse-progress priority: w_g = 1 / (sc + |g_sat|), zero saturation cliff or floor needed
                w_g[g] = 1.0 / (max(sc, 0.0) + abs(g_sat))
            else:
                h = 1.0 - min(max(sc / g_sat, 0.0), 1.0)
                w_g[g] = floor + (1.0 - floor) * (h * h)
        w_tot = sum(w_g.values())
        p_group = {g: w / w_tot for g, w in w_g.items()}
        p_oid = np.zeros(len(pool_kind), np.float32)
        for g, pg in p_group.items():
            mask = (pool_kind == g)
            p_oid[mask] = pg / float(np.sum(mask))
        p_oid /= float(p_oid.sum())
        rec = {
            "adapt_p": {str(g): round(float(p_group[g]), 4) for g in present},
            "adapt_gema": {str(g): round(float(g_scores[g]), 2) for g in present},
        }
        return {"task/oid_probs": jnp.asarray(p_oid, jnp.float32)}, rec

    def _make_spec(self, c):
        return spec_class(c)(c)

    def make_task(self):
        if self._task is None:
            from .env import HandTask
            c = self.cfg
            self._task = HandTask(self._make_spec(c), integrator=c.integrator or None, refine=c.refine or None,
                                  iterations=c.iterations or None)
        return self._task

    def build(self, ctx):
        install_value_grad(float(self.cfg.value_grad))
        task = self.make_task()
        env = HandEnv(task, self.cfg)
        info = task.info if isinstance(task.info, dict) else {}
        rec = {"physics": {"backend": "engine", "engine": str(info.get("engine")), "version": str(info.get("version"))},
               "env": "handplay-cube", "obs_dim": task.obs_dim, "action_dim": task.nu,
               "iterations": task.iterations, "pairs": int(task.model.npair)}
        pol = None
        if self.cfg.remat_names:
            from nablaengine.jax_ffi import remat_policy
            pol = remat_policy("late_draws", "curriculum", "eff_noise")
        return Built(env=env, space=SamplerSpace("env", 0), record=rec, batch_sizes=tuple(ctx["batch_sizes"]),
                     remat_policy=pol)

    def library(self):
        return None

    def make_env(self, lib=None, eval_mode=False):
        if eval_mode and self.cfg.play_timestep > 0:      # task.play_timestep: the playing environment's own step
            from .env import HandTask
            c = dataclasses.replace(self.cfg, timestep=self.cfg.play_timestep)
            return HandEnv(HandTask(self._make_spec(c), integrator=c.integrator or None, refine=c.refine or None,
                                    iterations=c.iterations or None), c)
        return HandEnv(self.make_task(), self.cfg)

    def evaluator(self, protocol, ctx):
        # inside training: the training env (the engine holds one model per process, its timestep compiled in)
        env = ctx.get("env") or self.make_env(eval_mode=True)
        if str(protocol.get("scenario", "")).startswith("p2p_chain"):
            return ChainEvaluator(self, env, protocol, ctx["actor_spec"])
        if protocol.get("physics", "engine") == "mujoco":
            assert not self.cfg.memory and not env.late and not env.extra_dim and not self.cfg.push_force and not self.cfg.push_torque, (
                "the MuJoCo evaluator carries neither LSTM memory, delays, act_hist/obs_lag, nor pushes")
            return MujocoEvaluator(self, env, protocol, ctx["actor_spec"])
        return EngineEvaluator(self, env, protocol, ctx["actor_spec"])


def spec_class(cfg):
    """The task's Spec: HandPlay (task.arm and one hand), G1Throw (task.robot=g1 with ball goals), or G1Play (task.robot=g1)."""
    if cfg.robot == "g1":
        from .env import BALL_GOALS
        if cfg.goals in BALL_GOALS:
            from .g1_throw import G1Throw
            return G1Throw
        from .g1_play import G1Play
        return G1Play
    from .env import HandPlay
    return HandPlay


def install_value_grad(w):
    """Scale the gradient that the trainer's window takes through the critic by w (task.value_grad). The trainer
    builds its window with nablapo.core.trainer.make_window; the critic it is handed is wrapped so that its output
    keeps its value and passes w times its gradient."""
    import jax
    from nablapo.core import trainer
    orig = getattr(trainer.make_window, "_orig", trainer.make_window)
    if w == 1.0:
        trainer.make_window = orig
        return

    def make_window(env, cfg, gamma, actor_fns, critic_apply, *args, **kw):
        def scaled(critic, x, *a):  # (a: the row's group, with learner.critic.multi_head)
            v = critic_apply(critic, x, *a)
            return w * v + (1.0 - w) * jax.lax.stop_gradient(v)
        print(f"handplay: critic gradient in the actor's window scaled by {w}", flush=True)
        return orig(env, cfg, gamma, actor_fns, scaled, *args, **kw)
    make_window._orig = orig
    trainer.make_window = make_window
