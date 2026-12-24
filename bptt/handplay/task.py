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
        self.priv_dim = {"none": 0, "objvel": 6, "p2p": 22}[cfg.critic_extra]
        if self.priv_dim:
            # nablapo's trainer copies the critic's normaliser into the mlp actor ("the mlp actor reads the critic
            # normaliser's statistics"), so a critic input wider than the actor's failed there (job 4197271); the
            # learner copy NablaPO-crit gives the actor the first part of it (the critic's own segment comes last)
            from nablapo.core import trainer as _tr
            if not getattr(_tr, "CRITIC_WIDER_OK", False):
                raise NotImplementedError(f"task.critic_extra={cfg.critic_extra}: needs the learner copy NablaPO-crit "
                                          "(NABLAPO_SRC), whose actor takes the first part of the critic normaliser")
            assert not cfg.memory, "task.critic_extra: not with task.memory"
            assert cfg.robot != "g1", "task.critic_extra: not with task.robot=g1"
        self.mem_dim = 2 * cfg.memory
        if cfg.memory:
            self.obs = lstm_obs(self.obs, cfg.memory)
        self.late = any((cfg.delay_act, cfg.delay_obs, cfg.delay_obj, cfg.noise_obj_pos, cfg.noise_obj_rot))
        assert not self.late or cfg.goals == "p2p", "task.delay_*, noise_obj_*: need task.goals=p2p (the world's seed)"
        # task.act_hist, obs_lag: inputs appended to the one observation segment that actor and critic share (the mlp
        # actor reads the critic normaliser's statistics, so both keep one layout)
        self.n_lag = {"none": 0, "all": 3, "pose": 1}[cfg.obs_lag]
        self.extra_dim = cfg.act_hist * self.action_dim + self.n_lag
        assert not self.n_lag or self.late, "task.obs_lag: needs task.delay_*"
        if self.extra_dim:
            assert not cfg.memory, "task.act_hist, obs_lag: not with task.memory"
            o = self.obs
            assert o.history_len == 1 and not o.goal and not o.current and len(o.history) == 1 and o.critic == o.history, (
                "task.act_hist, obs_lag: written for the bench layout of one shared observation segment", o)
            seg = (Segment("obs", self.obs_dim + self.extra_dim, 1.0, 0.0,
                           "the task's observation, then the last actions (act_hist) and the delays (obs_lag)"),)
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
    def batch_reset(self, key, n):
        s = super().batch_reset(key, n)
        if self.late:
            s = self._late_reset(s)
        if self.cfg.act_hist:
            s = self._with_aux(s, {"ah": jnp.zeros((n, self.cfg.act_hist, self.action_dim))})
        return self._with_mem(s, jnp.zeros((n, self.mem_dim))) if self.mem_dim else s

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
        noise as a quaternion (B, 4)."""
        import jax
        c, f32 = self.cfg, jnp.float32

        def draw(seed, k):
            key = jax.random.fold_in(jax.random.fold_in(jax.random.PRNGKey(29), seed.astype(jnp.int32).astype(jnp.uint32)), k.astype(jnp.uint32))
            k = jax.random.split(key, 6)
            lag = [jax.random.randint(k[i], (), 0, m + 1) for i, m in enumerate((c.delay_act, c.delay_obs, c.delay_obj))]
            ax = jax.random.normal(k[4], (3,), f32)
            half = 0.5 * np.pi / 180.0 * c.noise_obj_rot * jax.random.uniform(k[5], (), f32, -1.0, 1.0)
            q = jnp.concatenate([jnp.cos(half)[None], jnp.sin(half) * ax / jnp.sqrt(jnp.sum(ax * ax) + 1e-12)])
            return (*lag, c.noise_obj_pos * jax.random.normal(k[3], (3,), f32), q)
        return jax.vmap(draw)(aux["gseed"], aux["lq_n"])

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

    def _extra(self, state):
        """(B, extra_dim): the last actions (task.act_hist) and the delays now (task.obs_lag), each over its maximum."""
        aux, c, parts = state.ts.aux, self.cfg, []
        if c.act_hist:
            parts.append(aux["ah"].reshape(aux["ah"].shape[0], -1))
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
            o = jnp.concatenate([o, self._extra(state)], -1)
        return (o, state.ts.aux["mem"]) if self.mem_dim else (o, g)

    def applied(self, action):
        return super().applied(action[..., :self.action_dim])

    def batch_step(self, state, action):
        if self.cfg.act_hist:                          # the action as sent joins the history, newest first
            a = self.applied(action)
            ah = jnp.concatenate([a[:, None], state.ts.aux["ah"][:, :-1]], 1)
            bare = state._replace(ts=state.ts._replace(aux={k: v for k, v in state.ts.aux.items() if k != "ah"}))
            return self._with_aux(self._batch_step(bare, action), {"ah": ah})
        return self._batch_step(state, action)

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
        return row

    def restore(self, row):
        s = super().restore(row)
        if self.late:
            s = self._with_aux(s, {k: s.ts.aux[k].astype(jnp.float32) for k in self.LATE[:3]})
        return self._with_mem(s, s.ts.aux["mem"].astype(jnp.float32)) if self.mem_dim else s

    def critic_obs(self, state):
        import jax.numpy as jnp
        o = self.task.obs(state.ts)
        if self.extra_dim:
            o = jnp.concatenate([o, self._extra(state)], -1)
        if self.cfg.critic_extra == "none":
            return o
        ov, v = self.task.spec.consts(self.task)["L"]["obj_v"], state.ts.qvel
        objv = [v[:, ov:ov + 3], 0.1 * v[:, ov + 3:ov + 6]]
        if self.cfg.critic_extra == "objvel":
            return jnp.concatenate([o, *objv], -1)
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
        if "tol" in a:                                 # the batch's goal tolerance (m; the curriculum's, -1 until known)
            t = jax.lax.stop_gradient(a["tol"])
            known = t > 0
            if c.cur_mode == "batch":
                tb = jnp.where(jnp.any(known), jnp.min(jnp.where(known, t, 1.0)), -1.0)
                info["p2p_tol"] = tb * jnp.ones_like(t) * mr
            else:
                info["p2p_tol"] = jnp.where(known, t, -1.0) * mr
        return r, info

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
        import jax.numpy as jnp
        return jnp.ones(state.ts.qpos.shape[0])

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


class HandplayTask(BenchTask):
    name = "handplay"
    Config = HandplayConfig
    actor_family = property(lambda self: "lstm" if self.cfg.memory else "mlp")
    reward_terms = (Term("reach"), Term("lift"), Term("goal"), Term("bonus"), Term("act"))
    termination_terms = (Term("terminated", help="the cube left the workspace"),)
    dr_terms = ()
    _task = None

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
        if self.cfg.value_grad != 1.0:
            install_value_grad(float(self.cfg.value_grad))
        task = self.make_task()
        env = HandEnv(task, self.cfg)
        info = task.info if isinstance(task.info, dict) else {}
        rec = {"physics": {"backend": "engine", "engine": str(info.get("engine")), "version": str(info.get("version"))},
               "env": "handplay-cube", "obs_dim": task.obs_dim, "action_dim": task.nu,
               "iterations": task.iterations, "pairs": int(task.model.npair)}
        pol = None
        if self.cfg.remat_names:
            import jax
            from nablaengine.jax_ffi import REMAT_NAMES
            pol = jax.checkpoint_policies.save_only_these_names(*REMAT_NAMES)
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
            assert not self.cfg.memory and not env.late and not env.extra_dim, (
                "the MuJoCo evaluator carries neither the LSTM's memory, delays nor task.act_hist / obs_lag")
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

    def make_window(env, cfg, gamma, actor_fns, critic_apply, *args, **kw):
        def scaled(critic, x):
            v = critic_apply(critic, x)
            return w * v + (1.0 - w) * jax.lax.stop_gradient(v)
        print(f"handplay: critic gradient in the actor's window scaled by {w}", flush=True)
        return orig(env, cfg, gamma, actor_fns, scaled, *args, **kw)
    make_window._orig = orig
    trainer.make_window = make_window
