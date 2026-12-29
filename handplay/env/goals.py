"""Reset clearance, Play2Perfect goal banks, goal filtering, and tolerance curriculum chaining for HandPlay."""
import math

import jax
import jax.numpy as jnp
import numpy as np
from jax.ad_checkpoint import checkpoint_name

from .. import geom, scene
from ..so3 import F32, mm, mv, norm, quat_mat, rodrigues
from .constants import (BANK_EVAL, GOAL_DRAWS, IIWA_SHOULDER_Z, P2P_DELTA_DEG, P2P_DELTA_M, P2P_MAX_GOALS,
                        P2P_VOL_HI, P2P_VOL_LO)


def _gpu_max(*xs):
    """Each scalar's largest value over the GPUs (pmap axis "dp"), as float32, in one collective."""
    v = jax.lax.pmax(jnp.stack([x.astype(F32) for x in jax.lax.optimization_barrier(xs)]), "dp")
    return jax.lax.optimization_barrier(tuple(v))


def _gpu_sum(*xs):
    """Each scalar's sum over the GPUs (pmap axis "dp"), all in one collective of one array: XLA then runs a small kernel of
    its own, where several scalars go through NCCL and hold up every step. Each GPU gets every GPU's values and adds them
    here, in NCCL's ring order (1, 2, ..., 0): the digits don't depend on who carries them."""
    v = jnp.stack([x.astype(F32) for x in jax.lax.optimization_barrier(xs)])    # whole numbers are exact to 2^24
    n = jax.lax.axis_size("dp")
    v = jax.lax.psum(jnp.zeros((n, len(xs)), F32).at[jax.lax.axis_index("dp")].set(v), "dp")
    tot = v[1 % n]
    for k in range(2, n + 1):
        tot = tot + v[k % n]
    return jax.lax.optimization_barrier(tuple(s.astype(x.dtype) for s, x in zip(tot, xs)))


class GoalsMixin:
    BANK_EVAL = BANK_EVAL

    def _clear_geometry(self, m):
        """task.reset_clear: the hand's enclosing shapes (scene.sharpa_enclosing) as points with radii in their bodies'
        frames (capsules: 7 points along the axis; boxes: a 3x3x3 grid of radius 0, and the box itself for the object's
        corners), and per pool object its handle and head as boxes in the object's frame (a lying cylinder or capsule by
        its bounding box)."""
        import mujoco
        sh = scene.sharpa_enclosing(self.cfg.hand)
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
        if "tool_rows" in P:
            cen = P["tool_rows"].reshape(N, 2, 7)[:, :, 3:6]
        f = lambda x: np.asarray(x, np.float32)
        return dict(pts=f(pts), pb=np.array(pb, np.int32), pr=f(pr),
                    boxes=[(b, f(c0), f(R), f(h)) for b, c0, R, h in boxes], cen=f(cen), half=f(half), on=on)

    def _clear_pick(self, env, c, q, oxy, yaw, rest, oid, q_rest=None):
        """The first of the K candidate placements (oxy (K, B, 2), yaw (K, B)) that keeps task.reset_clear between the
        hand at q (B, nq) and the object (the first one when none does): (B, 2), (B,)."""
        cl, gap = c["clear"], self.cfg.reset_clear
        Fr = env.kin.fk(env.o, q)
        xpos, xmat = Fr.xpos, Fr.xmat                  # (B, nbody, 3), (B, nbody, 3, 3)
        pb = cl["pb"]
        X = xpos[:, pb] + jnp.einsum("bnij,nj->bni", xmat[:, pb], jnp.asarray(cl["pts"]))      # (B, Np, 3)
        K = oxy.shape[0]
        dz = 1e-4 if q_rest is not None else 1e-3
        opos = jnp.concatenate([oxy, jnp.broadcast_to(rest[None, :, None] + dz, (K,) + rest.shape + (1,))], -1)
        cs, sn = jnp.cos(yaw), jnp.sin(yaw)                                                       # (K, B)
        d = X[None] - opos[:, :, None, :]                                                        # (K, B, Np, 3)
        if q_rest is not None:
            R_rest = quat_mat(q_rest)                                                             # (B, 3, 3)
            z0 = jnp.zeros_like(cs); o1 = jnp.ones_like(cs)
            R_yaw = jnp.stack([jnp.stack([cs, -sn, z0], -1),
                               jnp.stack([sn, cs, z0], -1),
                               jnp.stack([z0, z0, o1], -1)], -2)                                  # (K, B, 3, 3)
            R_obj = mm(R_yaw, R_rest[None])                                                       # (K, B, 3, 3)
            xo = jnp.einsum("kbji,kbpj->kbpi", R_obj, d)                                          # (K, B, Np, 3)
        else:
            xo = jnp.stack([cs[..., None] * d[..., 0] + sn[..., None] * d[..., 1],
                            -sn[..., None] * d[..., 0] + cs[..., None] * d[..., 1], d[..., 2]], -1)
        cen, half = jnp.asarray(cl["cen"])[oid], jnp.asarray(cl["half"])[oid]                     # (B, 2, 3)
        on = jnp.asarray(cl["on"])[oid]                                                            # (B, 2)
        rel = jnp.abs(xo[:, :, :, None, :] - cen[None, :, None]) - half[None, :, None]           # (K, B, Np, 2, 3)
        out = jnp.sqrt(jnp.sum(jnp.maximum(rel, 0.0) ** 2, -1))                                  # (K, B, Np, 2)
        bad = jnp.any((out < jnp.asarray(cl["pr"])[None, None, :, None] + gap) & on[None, :, None, :], (2, 3))
        sg = np.stack(np.meshgrid(*[[-1.0, 1.0]] * 3, indexing="ij"), -1).reshape(-1, 3).astype(np.float32)
        co = cen[:, :, None, :] + half[:, :, None, :] * sg[None, None]                             # (B, 2, 8, 3)
        if q_rest is not None:
            cw = jnp.einsum("kbij,bpcj->kbpci", R_obj, co) + opos[:, :, None, None, :]
        else:
            cw = jnp.stack([cs[..., None, None] * co[None, ..., 0] - sn[..., None, None] * co[None, ..., 1],
                            sn[..., None, None] * co[None, ..., 0] + cs[..., None, None] * co[None, ..., 1],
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
        if self.cfg.p2p_rot_tol1 > 0 and self.cfg.p2p_tol0 > self.cfg.p2p_tol1 + 1e-6:
            span = self.cfg.p2p_tol0 - self.cfg.p2p_tol1
            frac = jnp.clip((tol - self.cfg.p2p_tol1) / span, 0.0, 1.0)
            rot_deg = self.cfg.p2p_rot_tol1 + frac * (self.cfg.p2p_rot_tol - self.cfg.p2p_rot_tol1)
            return rot_deg * (math.pi / 180.0)
        return math.radians(self.cfg.p2p_rot_tol if self.cfg.p2p_rot_tol > 0 else self.cfg.p2p_rot_tol1)

    def _near_goal(self, dmax, rot, tol, scale=1.0):
        """Play2Perfect's test (the farthest keypoint within 1.5 x the tolerance), and the angle limit if there is one.
        scale < 1.0 tightens the threshold (used for reward-only tightening via task.near_rew_scale)."""
        near = dmax <= 1.5 * tol * scale
        return near & (rot <= self._rot_tol_rad(tol) * scale) if (self.cfg.p2p_rot_tol > 0 or self.cfg.p2p_rot_tol1 > 0) else near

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
            # (barriers here and at any(hit): XLA otherwise computes the per-world work inside these small reductions,
            # whose kernels run on one block of the GPU)
            tol_w = jax.lax.optimization_barrier(a["tol"])
            known = tol_w > 0
            try:
                jax.lax.axis_index("dp")
                in_dp = True
            except NameError:
                in_dp = False
            if in_dp:
                k_any, neg_min, clk_max = _gpu_max(jnp.any(known), -jnp.min(jnp.where(known, tol_w, 1.0)), jnp.max(a["clk"]))
                tol = jnp.where(k_any > 0, -neg_min, cfg.p2p_tol0)
            else:
                tol = jnp.where(jnp.any(known), jnp.min(jnp.where(known, tol_w, 1.0)), cfg.p2p_tol0)
            tol = jax.lax.optimization_barrier(tol)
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

        any_hit = jax.lax.optimization_barrier(jnp.any(jax.lax.optimization_barrier(hit)))
        gpos, Rg, gkp = jax.lax.cond(any_hit, _draw_next, lambda _: (a["goal_pos"], Rp, a["goal_kp"]), None)
        # the curriculum: episodes that end now (10 s since the last goal, 50 goals, episode_s limit, or out of workspace)
        p = self.obj_pose(env, env.frames(s2))[0]
        out = self._out(p)
        ep_lim = s2.t >= round(cfg.episode_s / cfg.control_dt)
        end = (since >= round(10.0 / cfg.control_dt)) | (goals >= P2P_MAX_GOALS) | ep_lim | jax.lax.stop_gradient(out)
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
            # Track true batch goals-per-finished-episode EMA (not per-episode goals) so grip_ramp / vib_ramp work properly
            nend = jnp.sum(end)
            g_known = a["gema"] >= 0
            g_sum = jnp.sum(jnp.where(g_known, a["gema"], 0.0))
            g_cnt = jnp.sum(g_known)
            ge_sum = jnp.sum(goals * end)
            try:
                jax.lax.axis_index("dp")
                nend, g_sum, g_cnt, ge_sum = _gpu_sum(nend, g_sum, g_cnt, ge_sum)
            except NameError:
                pass
            has_g = g_cnt > 0
            gema_prev = jnp.where(has_g, g_sum / jnp.maximum(g_cnt, 1), 0.0)
            mean_end = ge_sum / jnp.maximum(nend, 1)
            w = 1.0 - 0.999 ** nend
            gema = jnp.where(nend > 0, (1.0 - w) * jnp.where(has_g, gema_prev, mean_end) + w * mean_end, gema_prev)
            gema_out = jnp.where(has_g | (nend > 0), gema, -1.0) * jnp.ones((B,), F32)
            clk_out = jnp.where(pinned, a["clk"], a["clk"] + 1.0)
        else:
            nend = jnp.sum(end)
            g_known = a["gema"] >= 0
            g_sum = jnp.sum(jnp.where(g_known, a["gema"], 0.0))
            g_cnt = jnp.sum(g_known)
            ge_sum = jnp.sum(goals * end)
            if in_dp:
                nend, g_sum, g_cnt, ge_sum = _gpu_sum(nend, g_sum, g_cnt, ge_sum)
            else:
                clk_max = jnp.max(a["clk"])
            has_g = g_cnt > 0
            gema = jnp.where(has_g, g_sum / jnp.maximum(g_cnt, 1), 0.0)
            w = 1.0 - 0.999 ** nend                        # each finished episode moves the mean by about 0.1%
            mean_end = ge_sum / jnp.maximum(nend, 1)
            gema = jnp.where(nend > 0, (1.0 - w) * jnp.where(has_g, gema, mean_end) + w * mean_end, gema)
            clk = clk_max + 1.0
            tighten = (clk >= round(cfg.p2p_cur_s / cfg.control_dt)) & (gema >= cfg.p2p_cur_goals)
            tol = jnp.where(tighten, jnp.maximum(0.9 * tol, cfg.p2p_tol1), tol)
            clk = jnp.where(tighten, 0.0, clk)
            one = jnp.ones((B,), F32)
            tol_out, gema_out, clk_out = tol * one, jnp.where(has_g | (nend > 0), gema, -1.0) * one, clk * one
        if cfg.reward == "p2p":                        # a new goal clears the distances' records, not the lift
            _, up_, kp_, tip_ = self._p2p_records(env, s2, a)
            a = {**a, "rec_lift": up_, "rec_kp": jnp.where(hit, -1.0, kp_), "rec_tip": jnp.where(hit[:, None], -1.0, tip_)}
        extra_zone = ({"goal_zone": jnp.where(hit, self._bank_zone(a, goals), a["goal_zone"])} if "goal_zone" in a else {})
        # the reward reads these: named, so that the backward pass keeps them (HandplayTask.build) instead of computing the
        # curriculum a second time, on several GPUs with all its collectives
        tol_out, gema_out = (checkpoint_name(x, "curriculum") for x in (tol_out, gema_out))
        return {**a, "tgt": tgt, "tipc": tipc, "hold": near, "since": since, "goals": goals.astype(F32), "near": near,
                "tol": tol_out, "gema": gema_out, "clk": clk_out,
                "goal_pos": gpos, "goal_R": Rg.reshape(B, 9), "goal_kp": gkp.reshape(B, 12), **extra_zone,
                "succ": jnp.maximum(a["succ"], hit.astype(F32)),
                "lifted": jnp.maximum(a["lifted"], (z > a["rest_z"] + 0.03).astype(F32)),
                **({"plift": jnp.maximum(a["plift"], (z > a["rest_z"] + 0.15).astype(F32))} if "plift" in a else {}),
                **({"push_w": env.lasting_push(a, s2.t - 1)} if "push_w" in a else {}),   # what the step to s2 used
                "regrasp": a["regrasp"] + up * jnp.sum(jnp.maximum(tipc - a["tipc"], 0.0), -1)}
