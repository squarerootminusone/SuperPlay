"""Evaluators and force/speed/summary diagnostics for HandplayTask (Engine, MuJoCo C, and ChainEvaluator)."""
import dataclasses
import math

import jax.numpy as jnp
import numpy as np

from . import geom


def _actor(actor_spec, protocol):
    from nablapo.nets import actor as actor_net
    return actor_net.make(dataclasses.replace(actor_spec, precision=protocol.get("precision", actor_spec.precision)))[0]


def summary(m, pool=None):
    """Episode records (dict of (n,) arrays) to the result row (pool: the spec's pool consts, for success per object
    type and per distribution in place of per object)."""
    n = len(m["succ"])
    lifted = m["lifted"] > 0
    f = lambda x: float(np.mean(x))
    return {"success": f(m["succ"]), "lifted": f(lifted), "held_at_end": f(m["z_end"] > m["z_lift"]),
            "dropped": f(lifted & (m["z_end"] <= m["z_lift"])), "kp_err_cm": 100 * f(m["kp_end"]),
            "pos_err_cm": 100 * f(m["pos_end"]), "rot_err_deg": float(np.degrees(np.mean(m["rot_end"]))),
            "rot_err_deg_lifted": float(np.degrees(np.mean(m["rot_end"][lifted]))) if lifted.any() else None,
            "regrasps": f(m["regrasp"]), "tips_on_cube": f(m["tips_mean"]), "return": f(m["ret"]),
            "return_std": float(np.std(m["ret"])), "alive_frac": f(m["alive"]), "episodes": n,
            # several sizes: success per size, in the order of task.sizes
            **({f"success_obj{k}": f(m["succ"][m["oid"] == k]) for k in np.unique(m["oid"]).astype(int)}
               if "oid" in m and pool is None else {}),
            **(_pool_rows(m, pool) if pool is not None else {}),
            "kp_err_cm_median": 100 * float(np.median(m["kp_end"])),
            **(_socket_rows(m) if "stage" in m else {}),
            **({"catches": f(m["ball_goals"]), "table_drop": f(m["dropped_table"]),
                "max_apex_cm": 100.0 * f(m["best_apex"]), "wall_hits": f(m["wall_hits"])}
               if "ball_goals" in m else {})}


def _socket_rows(m):
    """goals=socket: the first stage done (above_socket), the peg off the table at the end (below its rest height by
    over 2 cm: the mean errors then grow with the fall), and jammed (first stage done, not inserted, the peg's centre
    over 5 mm above the seat at the end)."""
    up = m["z_end"] - (m["z_lift"] - 0.03)
    jam = (m["stage"] > 0.5) & (m["succ"] < 0.5) & (up > 0.005)
    return {"above_socket": float(np.mean(m["stage"])), "off_table": float(np.mean(up < -0.02)),
            "jammed": float(np.mean(jam))}


def _pool_rows(m, pool):
    """Success and lift per Play2Perfect object type and distribution (pool objects of the episodes' oid)."""
    from handplay import p2p_objects
    oid = m["oid"].astype(int)
    typ, dist, cyl = pool["P"]["type"][oid], pool["P"]["dist"][oid], pool["P"]["cyl"][oid]
    out = {}
    for k, t in enumerate(pool["P"].get("type_names", p2p_objects.TYPES)):
        if (typ == k).any():
            out[f"success_{t}"] = float(np.mean(m["succ"][typ == k]))
            out[f"lifted_{t}"] = float(np.mean(m["lifted"][typ == k] > 0))
    for d in np.unique(dist):
        out[f"success_dist{int(d)}"] = float(np.mean(m["succ"][dist == d]))
    out["success_cyl_handle"] = float(np.mean(m["succ"][cyl])) if cyl.any() else None
    out["success_box_handle"] = float(np.mean(m["succ"][~cyl])) if (~cyl).any() else None
    out["objects_seen"] = int(len(np.unique(oid)))
    return out


FORCE_BIN, FORCE_NBIN = 0.25, 1200                 # the evaluators' contact-force histogram: 0.25 N bins up to 300 N


def _hand_tool_pairs(tk, roots=None):
    """(npair + 1,) 1 for the contact pairs between the object and the hand (delegates to geom.hand_obj_pairs)."""
    from . import geom
    return geom.hand_obj_pairs(tk, roots)


class _ForceTap:
    """While tracing an evaluator's step: the summed normal force (N) of the hand-object contacts at the step's last
    physics substep, read off the contact table the step hands to tip_contacts (as tools/dropwhy.py does)."""

    def __init__(self, tk):
        self.tk, self.HP, self.box = tk, _hand_tool_pairs(tk), {}

    def __enter__(self):
        if self.HP is not None:
            self.orig = self.tk.tip_contacts

            def tap(con):
                self.box["con"] = con
                return self.orig(con)
            self.tk.tip_contacts = tap
        return self

    def __exit__(self, *exc):
        if self.HP is not None:
            self.tk.tip_contacts = self.orig

    def side_forces(self, HS):
        """(B, k) the summed normal force (N) on the object of each of the k hands whose pairs HS (k, npair + 1) marks,
        at the step's last substep."""
        import jax.numpy as jnp
        con = self.box["con"]
        pair = jnp.where(con["pair"] >= 0, con["pair"], HS.shape[1] - 1)
        fn = jnp.where(con["valid"], jnp.maximum(con["force_normal"], 0.0), 0.0)
        return jnp.einsum("bc,kbc->bk", fn, HS[:, pair])

    def add(self, hist, live):
        """hist (FORCE_NBIN,) plus one count per live world whose hand touches the object, at its force's bin."""
        import jax.numpy as jnp
        if self.HP is None:
            return hist
        con = self.box["con"]
        HP = jnp.asarray(self.HP)
        pair = jnp.where(con["pair"] >= 0, con["pair"], HP.shape[0] - 1)
        fn = jnp.where(con["valid"], jnp.maximum(con["force_normal"], 0.0), 0.0)
        hfn = jnp.sum(fn * HP[pair], -1)
        idx = jnp.clip((hfn / FORCE_BIN).astype(jnp.int32), 0, FORCE_NBIN - 1)
        return hist.at[idx].add((live & (hfn > 0)).astype(jnp.float32))


def force_percentiles(hist):
    """p5, p50 and p95 (N, bin centres) of the hand-object normal force over touching steps, from the histogram; {}
    without one, Nones when nothing touched."""
    if hist is None:
        return {}
    h = np.asarray(hist, np.float64)
    if h.sum() <= 0:
        return {"force_p5": None, "force_p50": None, "force_p95": None, "force_steps": 0}
    c = np.cumsum(h) / h.sum()
    q = lambda x: float((np.searchsorted(c, x) + 0.5) * FORCE_BIN)
    return {"force_p5": q(0.05), "force_p50": q(0.5), "force_p95": q(0.95), "force_steps": int(h.sum())}


class EngineEvaluator:
    """The deterministic policy in the training simulator from table starts, for one episode."""

    def __init__(self, task, env, protocol, actor_spec):
        import jax
        import jax.numpy as jnp
        self.env, self.n = env, int(protocol.get("envs", 256))
        self.key = jax.random.PRNGKey(int(protocol.get("seed", 1)))
        self.names = ["handplay-cube"]
        act = _actor(actor_spec, protocol)
        sp, tk, n = env.task.spec, env.task, self.n

        tap = _ForceTap(tk)
        self.has_force = tap.HP is not None

        @jax.jit
        def run(actor, key):
            s = env.batch_reset(key, n)

            def body(c, _):
                s, ret, alive, tips, hist = c
                o, g = env.policy_obs(s)
                a = act(actor, o, g)
                s2 = env.batch_step(s, a)
                hist = tap.add(hist, alive)
                r = jnp.nan_to_num(env.reward(s, s2, a)[0])
                ret = ret + jnp.where(alive, r, 0.0)
                tips = tips + jnp.where(alive, s2.ts.aux["tipc"].sum(-1), 0.0)
                finite = jnp.all(jnp.isfinite(s2.ts.qpos), -1) & jnp.all(jnp.isfinite(s2.ts.qvel), -1)
                keep = alive & finite
                s_next = jax.tree.map(
                    lambda nv, ov: jnp.where(keep.reshape((n,) + (1,) * (nv.ndim - 1)), nv, ov)
                    if hasattr(nv, "ndim") and nv.ndim > 0 and nv.shape[0] == n else nv, s2, s)
                alive = alive & finite & ~env.terminated(s2) & ~env.truncated(s2)
                return (s_next, ret, alive, tips, hist), None
            z0 = jnp.zeros(n)
            with tap:
                (s, ret, alive, tips, hist), _ = jax.lax.scan(body, (s, z0, jnp.ones(n, bool), z0, jnp.zeros(FORCE_NBIN)),
                                                             None, length=env.time_limit)
            F = tk.frames(s.ts)
            kp, _, pos, rot = sp.errors(tk, s.ts, F)
            a = s.ts.aux
            return dict(succ=a["succ"], lifted=a["lifted"], regrasp=a["regrasp"], kp_end=kp, pos_end=pos, rot_end=rot,
                        z_end=sp.obj_pose(tk, F)[0][:, 2], z_lift=a["rest_z"] + 0.03, ret=ret,
                        alive=alive.astype(jnp.float32), tips_mean=tips / env.time_limit, force_hist=hist,
                        **({"oid": a["oid"]} if "oid" in a else {}), **({"stage": a["stage"]} if "stage" in a else {}),
                        **({"ball_goals": a["goals"], "dropped_table": a["dropped_table"],
                            "best_apex": a["best_apex"], "wall_hits": a["wall_hits"]}
                           if "dropped_table" in a else {}))
        self.fn = run

    def evaluate(self, actor):
        import jax
        m = {k: np.asarray(v) for k, v in jax.device_get(self.fn(actor, self.key)).items()}
        hist = m.pop("force_hist")
        return {**summary(m, self.env.task.spec.consts(self.env.task)["pool"]),
                **force_percentiles(hist if self.has_force else None)}


class MujocoEvaluator:
    """The same policy in MuJoCo C on the source model (the engine's reference): the same starts, observation code,
    target update and counters; MuJoCo does the physics, one world at a time on the CPU."""

    def __init__(self, task, env, protocol, actor_spec):
        import jax
        self.env, self.n = env, int(protocol.get("envs", 64))
        self.key = jax.random.PRNGKey(int(protocol.get("seed", 1)))
        self.names = ["handplay-cube"]
        act = _actor(actor_spec, protocol)
        tk, sp = env.task, env.task.spec

        @jax.jit
        def policy(actor, s):
            o, g = env.policy_obs(s)
            a = act(actor, o, g)
            tgt = tk.targets(s.ts, env.applied(a))
            return a, tgt, tk.command(s.ts, tgt, env.applied(a))

        @jax.jit
        def after(s, q, v, tgt, tipc, a, hforce, wall_in, table_in, side_in):
            from nablaengine.envs.env import TaskState
            from .env import BALL_GOALS
            ts = TaskState(q, v, s.ts.warm, s.ts.t + 1, s.ts.aux)
            if sp.cfg.goals in BALL_GOALS:
                kw = dict(hand_in=(hforce > 0.0).astype(jnp.float32),
                          wall_in=wall_in if sp.cfg.goals == "wall" else None, table_in=table_in)
                if len(sp.hand_roots()) == 2:
                    kw["side_in"] = side_in
                a2 = sp.after(tk, ts, tgt, tipc, **kw)
            else:
                a2 = sp.after(tk, ts, tgt, tipc)
            if sp.cfg.w_band > 0 or sp.cfg.grip_r0 > 0:
                a2 = {**a2, "hforce": hforce}
            s2 = s._replace(ts=ts._replace(aux=a2))
            done = env.terminated(s2) | env.truncated(s2)
            return s2, env.reward(s, s2, a)[0], done

        @jax.jit
        def final(s):
            F = tk.frames(s.ts)
            kp, _, pos, rot = sp.errors(tk, s.ts, F)
            return kp, pos, rot, sp.obj_pose(tk, F)[0][:, 2]
        self.policy, self.after, self.final = policy, after, final

    def evaluate(self, actor):
        import jax
        import jax.numpy as jnp
        import mujoco
        env, tk, n = self.env, self.env.task, self.n
        m = tk.original
        assert not any((m.text(i).name or "").startswith("nablaengine_surface_") for i in range(m.ntext)), \
            "MuJoCo has no smooth surfaces (task.hand_shapes=exact) and would use the boxes around them: evaluate in the engine"
        c = tk.spec.consts(tk)
        ob, tips = c["L"]["obj_body"], c["L"]["tip_bodies"]
        from . import geom
        roots = tk.spec.hand_roots()
        hand_sets = [geom.body_subtree(m, (r,)) or set() for r in roots]
        hand_all = set().union(*hand_sets)
        table_g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "table")
        wall_g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "wall")
        s = jax.jit(lambda k: env.batch_reset(k, n))(self.key)
        # several sizes: each world on the copy of the model with its box; pool objects: with its object
        if c["pool"] is not None:
            from handplay import scene as _scene
            cache = c["pool"]["cache"]
            for k in np.unique(np.asarray(s.ts.aux["oid"]).astype(int)):
                if int(k) not in cache:
                    cache[int(k)] = _scene.p2p_model(m, c["pool"]["P"], int(k))
            ms = [cache[int(k)] for k in np.asarray(s.ts.aux["oid"]).astype(int)]
        elif c["models"] is None:
            ms = [m] * n
        else:
            ms = [c["models"][int(k)] for k in np.asarray(s.ts.aux["oid"])]
        datas = [mujoco.MjData(mi) for mi in ms]
        q, v = np.array(s.ts.qpos, np.float64), np.array(s.ts.qvel, np.float64)
        for i, d in enumerate(datas):
            d.qpos[:], d.qvel[:] = q[i], v[i]
        ret, alive, tsum = np.zeros(n), np.ones(n, bool), np.zeros(n)
        f6 = np.zeros(6)
        for _ in range(env.time_limit):
            a, tgt, u = self.policy(actor, s)
            u = np.asarray(u, np.float64)
            tipc = np.zeros((n, len(tips)), np.float32)
            hforce = np.zeros(n, np.float32)
            wall_in = np.zeros(n, np.float32)
            table_in = np.zeros(n, np.float32)
            side_in = np.zeros((n, max(len(hand_sets), 1)), np.float32)
            for i, d in enumerate(datas):
                if not alive[i]:
                    continue
                d.ctrl[:] = u[i]
                mujoco.mj_step(ms[i], d, tk.n_sub)
                q[i], v[i] = d.qpos, d.qvel
                for j in range(d.ncon):
                    con = d.contact[j]
                    g1, g2 = int(con.geom[0]), int(con.geom[1])
                    b1, b2 = int(m.geom_bodyid[g1]), int(m.geom_bodyid[g2])
                    other = b1 if b2 == ob else b2 if b1 == ob else -1
                    if other < 0:
                        continue
                    mujoco.mj_contactForce(ms[i], d, j, f6)
                    if f6[0] <= 0:
                        continue
                    if other in tips:
                        tipc[i, tips.index(other)] = 1.0
                    if other in hand_all:
                        hforce[i] += float(f6[0])
                        for si, hset in enumerate(hand_sets):
                            if other in hset:
                                side_in[i, si] = 1.0
                    og = g1 if b2 == ob else g2
                    if og == table_g:
                        table_in[i] = 1.0
                    if wall_g >= 0 and og == wall_g:
                        wall_in[i] = 1.0
            fin = np.all(np.isfinite(q), axis=-1) & np.all(np.isfinite(v), axis=-1)
            keep = alive & fin
            s2, r, term = self.after(s, jnp.asarray(np.where(fin[:, None], q, np.asarray(s.ts.qpos)), jnp.float32),
                                     jnp.asarray(np.where(fin[:, None], v, np.asarray(s.ts.qvel)), jnp.float32), tgt,
                                     jnp.asarray(tipc), a, jnp.asarray(hforce), jnp.asarray(wall_in),
                                     jnp.asarray(table_in), jnp.asarray(side_in))
            keep_j = jnp.asarray(keep)
            s = jax.tree.map(lambda nv, ov: jnp.where(keep_j.reshape((n,) + (1,) * (nv.ndim - 1)), nv, ov)
                             if hasattr(nv, "ndim") and nv.ndim > 0 and nv.shape[0] == n else nv, s2, s)
            ret += np.where(keep, np.nan_to_num(np.asarray(r)), 0.0)
            tsum += np.where(keep, tipc.sum(-1), 0.0)
            alive &= fin & ~np.asarray(term)
        kp, pos, rot, z = (np.asarray(x) for x in self.final(s))
        a = {k: np.asarray(x) for k, x in s.ts.aux.items()}
        return summary(dict(succ=a["succ"], lifted=a["lifted"], regrasp=a["regrasp"], kp_end=kp, pos_end=pos,
                            rot_end=rot, z_end=z, z_lift=a["rest_z"] + 0.03, ret=ret,
                            alive=alive.astype(np.float32), tips_mean=tsum / env.time_limit,
                            **({"oid": a["oid"]} if "oid" in a else {}), **({"stage": a["stage"]} if "stage" in a else {}),
                            **({"ball_goals": a["goals"], "dropped_table": a["dropped_table"],
                                "best_apex": a["best_apex"], "wall_hits": a["wall_hits"]}
                               if "dropped_table" in a else {})), c["pool"])


def _joint_groups(tk):
    """dof indices of the arm's seven joints (bodies link1..link7, in order) and of the hand's joints (every other hinge;
    not the object's free joint or the inert padding slides some scenes carry), from the task's model."""
    import re
    m = tk.original
    arm = sorted((int(m.body(m.jnt_bodyid[j]).name[-1]), int(m.jnt_dofadr[j])) for j in range(m.njnt)
                 if re.fullmatch(r"link[1-7]", m.body(m.jnt_bodyid[j]).name) and m.jnt_type[j] == 3)
    assert not arm or [k for k, _ in arm] == list(range(1, 8)), arm      # no arm: hand joints only (no speed keys)
    arm_d = [d for _, d in arm]
    hand_d = [int(m.jnt_dofadr[j]) for j in range(m.njnt) if m.jnt_type[j] == 3 and int(m.jnt_dofadr[j]) not in arm_d]   # hinges: not the inert padding slides
    assert hand_d, "no hand joints"
    return np.asarray(arm_d, np.int32), np.asarray(hand_d)


def joint_speeds(mot):
    """Eval keys from the summed |joint speed| over live world-steps (sums per arm joint, the hand's mean, the count):
    rad/s per arm joint, the groups (joints 1-3 should stay low, the wrist 5-7 and the hand do the turning) and the
    wrist's and hand's speed over joints 1-3's."""
    mot = np.asarray(mot, np.float64)
    if len(mot) != 9:                                  # no 7-joint arm
        return {}
    c = max(mot[-1], 1.0); j = mot[:7] / c; h = float(mot[7] / c)
    a, w = float(j[:3].mean()), float(j[4:7].mean())
    return {**{f"speed_j{k + 1}": round(float(j[k]), 4) for k in range(7)}, "speed_arm123": round(a, 4),
            "speed_wrist567": round(w, 4), "speed_hand": round(h, 4), "wrist_over_arm": round(w / max(a, 1e-9), 3),
            "hand_over_arm": round(h / max(a, 1e-9), 3)}


class ChainEvaluator:
    """Play2Perfect's play protocol in NablaEngine (upstream isaacsimenvs/tasks/play: reset_utils._reset_goal_pose,
    goal_sampling, obs_utils, termination_utils), for policies of either learner to be scored alike:
      - the first goal anywhere in P2P's target volume with a uniformly random orientation ("absolute");
      - on each goal reached, the next one 10 cm per axis at most from the last (clamped to the volume) and turned by
        up to 90 deg about a random axis ("delta");
      - a goal is reached once the farthest of P2P's fixed-size keypoints (run with task.obj_kp_reward=fixed) has
        been within keypoint_scale (1.5) x the tolerance of its goal for 10 control steps, counted in total, not in a
        row (force_consecutive_near_goal_steps = False); the tolerance is pinned (P2P's eval_success_tolerance);
      - the episode ends 10 s after the last goal reached (the timer restarts on each), at 50 goals, or when the
        object leaves the workspace (P2P: falls below the table).
    P2P's volume, x +-0.35, y +-0.2, z 0.6-0.95 in a frame with the robot at +y and the table top at z 0.53, becomes
    x +-0.2 (towards the arm), y +-0.35, z 0.07-0.42 above the table top here. Starts are this task's (on the table),
    not P2P's (dropped from 10 cm with a random orientation). One episode per world, run until all have ended."""

    def __init__(self, task, env, protocol, actor_spec):
        import math
        import jax
        import jax.numpy as jnp
        from .env import mm, mv, norm, quat_mat, rodrigues
        self.env, self.n = env, int(protocol.get("envs", 256))
        self.key = jax.random.PRNGKey(int(protocol.get("seed", 1)))
        self.names = ["handplay-p2pchain"]
        act = _actor(actor_spec, protocol)
        sp, tk, n, cfg = env.task.spec, env.task, self.n, task.cfg
        assert not (sp.consts(tk)["pool"] or {}).get("kp_scaled", False), "run with --set task.obj_kp_reward=fixed"
        dt = cfg.episode_s / env.time_limit
        self.dt = dt
        T = int(round(10.0 / dt))                      # P2P: 600 steps of 16.7 ms
        K, need = 50, 10                               # max_consecutive_successes, success_steps
        tol = float(protocol["scenario"].split(":")[1]) * 1.5      # scenario "p2p_chain:<tolerance m>"; keypoint_scale
        cap = K * T
        lo = jnp.asarray([-0.2, -0.35, 0.07], jnp.float32)
        hi = jnp.asarray([0.2, 0.35, 0.42], jnp.float32)
        dd, drot = 0.1, math.radians(90.0)

        def with_goal(a, gpos, Rg):
            ko = sp.kp_world(tk, a["oid"]) if "oid" in a else None
            gkp = (gpos[:, None, :] + mv(Rg[:, None], ko) if ko is not None
                   else gpos[:, None, :] + mv(Rg[:, None], jnp.asarray(sp.consts(tk)["kp"])[None]))
            return {**a, "goal_pos": gpos, "goal_R": Rg.reshape(-1, 9), "goal_kp": gkp.reshape(-1, 12)}

        def set_aux(s, a):
            return s._replace(ts=s.ts._replace(aux=a))

        chained = cfg.goals == "p2p"                   # the env chains the goals itself: pin its tolerance, read its count
        tap = _ForceTap(tk)
        arm_d, hand_d = _joint_groups(tk)              # mean |joint speed| per arm joint and over the hand, while live
        na = len(arm_d)
        self.has_force = tap.HP is not None
        roots = sp.hand_roots()                        # two hands: live steps with the left only, the right only, both on
        HS = (np.stack([_hand_tool_pairs(tk, (r,)) for r in roots]) if len(roots) == 2 else None)   # the object
        self.two = HS is not None
        sc_parts = str(protocol.get("scenario", "")).split(":")
        self.rot_tol = float(sc_parts[2]) if len(sc_parts) > 2 else 0.0

        @jax.jit
        def run(actor, key):
            k0, k1, k2, key = jax.random.split(key, 4)
            s = env.batch_reset(k0, n)
            if chained:
                s = set_aux(s, {**s.ts.aux, "tol": jnp.full((n,), tol / 1.5), "clk": jnp.full((n,), -1e9)})
                if sp.goal_bank is not None:           # the chains kept for scoring
                    a = {**s.ts.aux, "gseed": -1.0 - jnp.arange(n, dtype=jnp.float32) % 512}
                    if hasattr(sp, "bank_start"):      # G1: the object at the chain's own start as well
                        s = sp.bank_start(tk, s, a)
                    else:
                        g0, R0 = sp.bank_goal(a["gseed"], jnp.zeros(n))
                        s = set_aux(s, with_goal(a, sp.clear_table(tk, a, g0, R0), R0))
            else:
                s = set_aux(s, with_goal(s.ts.aux, lo + (hi - lo) * jax.random.uniform(k1, (n, 3)),
                                         quat_mat(jax.random.normal(k2, (n, 4)))))
            if env.late and (not chained or sp.goal_bank is not None):
                s = env._late_reset(s)
            z = jnp.zeros(n)
            zi = jnp.zeros(n, jnp.int32)
            c0 = (s, key, z, z, z, jnp.zeros(n, bool), z - 1.0, z, jnp.int32(0), jnp.zeros(FORCE_NBIN), jnp.zeros(na + 2),
                  jnp.zeros(3), zi, zi, z, z)

            def cond(c):
                return (c[8] < cap) & ~jnp.all(c[5])

            def body(c):
                s, key, goals, near, timer, done, t1, length, i, hist, mot, touch, last_sole, cur_sole, real_ho, lifted = c
                o, g = env.policy_obs(s)
                s2 = env.batch_step(s, act(actor, o, g))
                live = ~done
                fin = jnp.all(jnp.isfinite(s2.ts.qpos), -1) & jnp.all(jnp.isfinite(s2.ts.qvel), -1)
                ok = live & fin
                lifted = jnp.where(ok, s2.ts.aux["lifted"], lifted)
                hist = tap.add(hist, ok)
                v = jnp.where(fin[:, None], jnp.abs(s2.ts.qvel), 0.0)
                lf = ok.astype(jnp.float32)
                mot = mot + jnp.concatenate([lf @ v[:, arm_d], (lf @ jnp.mean(v[:, hand_d], 1))[None], jnp.sum(lf)[None]])
                sole = jnp.zeros(n, jnp.int32)
                if HS is not None:                     # the object touched by the left hand only, the right only, both
                    on = tap.side_forces(jnp.asarray(HS)) > 0                      # (B, 2)
                    touch = touch + jnp.stack([lf @ (on[:, 0] & ~on[:, 1]), lf @ (on[:, 1] & ~on[:, 0]),
                                               lf @ (on[:, 0] & on[:, 1])])
                    sole = jnp.where(on[:, 0] & ~on[:, 1], 1, jnp.where(on[:, 1] & ~on[:, 0], 2, 0))
                    # Record initial pickup hand once lifted so Goal-0 handovers are counted too
                    last_sole = jnp.where((last_sole == 0) & ok & (sole > 0) & (lifted > 0.5), sole, last_sole)
                if chained:
                    a = s2.ts.aux
                    goals = jnp.where(ok, a["goals"], goals)
                    hit = ok & (a["since"] == 0)
                    # Carry sole hand across the hold window so a 1-step graze on the final hold step doesn't drop rHO
                    eff_sole = jnp.where(sole > 0, sole, cur_sole)
                    ho_step = hit & (((last_sole == 1) & (eff_sole == 2)) | ((last_sole == 2) & (eff_sole == 1)))
                    real_ho = real_ho + ho_step.astype(jnp.float32)
                    last_sole = jnp.where(hit & (eff_sole > 0), eff_sole, last_sole)
                    cur_sole = jnp.where(hit | (a["near"] <= 0.0), jnp.zeros(n, jnp.int32), eff_sole)
                    t1 = jnp.where((t1 < 0) & hit, (i + 1) * dt, t1)
                    end = live & ((~fin) | env.terminated(s2) | (a["since"] >= T) | (goals >= K))
                    length = jnp.where(ok, (i + 1) * dt, length)
                    s_next = jax.tree.map(lambda nv, ov: jnp.where(ok.reshape((n,) + (1,) * (nv.ndim - 1)), nv, ov)
                                          if hasattr(nv, "ndim") and nv.ndim > 0 and nv.shape[0] == n else nv, s2, s)
                    return (s_next, key, goals, near, a["since"], done | end, t1, length, i + 1, hist, mot, touch,
                            last_sole, cur_sole, real_ho, lifted)
                F = tk.frames(s2.ts)
                _, dmax, _, rot = sp.errors(tk, s2.ts, F)
                rot_ok = (rot <= math.radians(self.rot_tol)) if self.rot_tol > 0 else True
                near = near + ((dmax <= tol) & rot_ok)
                hit = (near >= need) & ok
                eff_sole = jnp.where(sole > 0, sole, cur_sole)
                ho_step = hit & (((last_sole == 1) & (eff_sole == 2)) | ((last_sole == 2) & (eff_sole == 1)))
                real_ho = real_ho + ho_step.astype(jnp.float32)
                last_sole = jnp.where(hit & (eff_sole > 0), eff_sole, last_sole)
                cur_sole = jnp.where(hit | (near <= 0.0), jnp.zeros(n, jnp.int32), eff_sole)
                goals = goals + hit
                t1 = jnp.where((t1 < 0) & hit, (i + 1) * dt, t1)
                timer = jnp.where(hit, 0.0, timer + 1.0)
                near = jnp.where(hit, 0.0, near)
                key, ka, kb, kc = jax.random.split(key, 4)
                a = s2.ts.aux
                Rp = a["goal_R"].reshape(-1, 3, 3)
                npos = jnp.clip(a["goal_pos"] + jax.random.uniform(ka, (n, 3), minval=-dd, maxval=dd), lo, hi)
                ax = jax.random.normal(kb, (n, 3))
                nR = mm(rodrigues(ax / norm(ax)[:, None], jax.random.uniform(kc, (n,), minval=-drot, maxval=drot)), Rp)
                s2 = set_aux(s2, with_goal(a, jnp.where(hit[:, None], npos, a["goal_pos"]),
                                           jnp.where(hit[:, None, None], nR, Rp)))
                if env.late:
                    obs_new = env.task.obs(s2.ts)
                    s2 = set_aux(s2, {**s2.ts.aux, "lq_obs": s2.ts.aux["lq_obs"].at[:, 0].set(
                        jnp.where(hit[:, None], obs_new, s2.ts.aux["lq_obs"][:, 0]))})
                end = live & ((~fin) | env.terminated(s2) | (timer >= T) | (goals >= K))
                length = jnp.where(ok, (i + 1) * dt, length)
                s_next = jax.tree.map(lambda nv, ov: jnp.where(ok.reshape((n,) + (1,) * (nv.ndim - 1)), nv, ov)
                                      if hasattr(nv, "ndim") and nv.ndim > 0 and nv.shape[0] == n else nv, s2, s)
                return (s_next, key, goals, near, timer, done | end, t1, length, i + 1, hist, mot, touch,
                        last_sole, cur_sole, real_ho, lifted)

            with tap:
                s, _, goals, _, _, done, t1, length, i, hist, mot, touch, _, _, real_ho, lifted = jax.lax.while_loop(cond, body, c0)
            a = s.ts.aux
            return dict(goals=goals, ended=done.astype(jnp.float32), t_first=t1, length=length,
                        lifted=lifted, steps=i, force_hist=hist, motion=mot, **({"oid": a["oid"]} if "oid" in a else {}),
                        **({"touch": touch, "gseed": a["gseed"], "real_ho": real_ho} if HS is not None else {}))
        self.fn = run

    def evaluate(self, actor):
        import jax
        sp = self.env.task.spec
        orig_cfg = sp.cfg
        try:
            if self.rot_tol > 0 and (abs(orig_cfg.p2p_rot_tol - self.rot_tol) > 1e-3 or orig_cfg.p2p_rot_tol1 > 0):
                sp.cfg = dataclasses.replace(orig_cfg, p2p_rot_tol=self.rot_tol, p2p_rot_tol1=0.0)
            m = {k: np.asarray(v) for k, v in jax.device_get(self.fn(actor, self.key)).items()}
        finally:
            sp.cfg = orig_cfg
        hist = m.pop("force_hist")
        mot = m.pop("motion")
        touch = m.pop("touch", None)
        g = m["goals"]
        f = lambda x: float(np.mean(x))
        out = {"goals_per_episode": f(g), "goals_median": float(np.median(g)), "goals_max": float(np.max(g)),
               "share_1_goal": f(g >= 1), "share_5_goals": f(g >= 5), "share_50_goals": f(g >= 50),
               "first_goal_s": f(m["t_first"][g >= 1]) if (g >= 1).any() else None,
               "episode_s": f(m["length"]), "lifted": f(m["lifted"] > 0), "ended": f(m["ended"]),
               "steps": int(m["steps"]), "episodes": len(g), "goals_hist": np.bincount(g.astype(int)).tolist(),
               **force_percentiles(hist if self.has_force else None), **joint_speeds(mot)}
        pool = self.env.task.spec.consts(self.env.task)["pool"]
        if pool is not None and "oid" in m:
            from handplay import p2p_objects
            typ = pool["P"]["type"][m["oid"].astype(int)]
            for k, t in enumerate(pool["P"].get("type_names", p2p_objects.TYPES)):
                if (typ == k).any():
                    out[f"goals_{t}"] = f(g[typ == k])
        if touch is not None:                          # two hands: per object kind, handovers reached, hands on the object
            live = max(float(mot[-1]), 1.0)
            out.update(touch_left_only=float(touch[0]) / live, touch_right_only=float(touch[1]) / live,
                       touch_both=float(touch[2]) / live, **(sp.eval_rows(m) if hasattr(sp, "eval_rows") else {}))
        return out
