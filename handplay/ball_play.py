"""Single-arm ball catching, vertical toss-and-catch, and wall rebound mixin for HandPlay."""
import jax
import jax.numpy as jnp
import numpy as np

from .so3 import F32, mv, norm

BALL_GOALS = ("catch", "toss", "juggle", "wall")


class BallPlayMixin:
    """Mixin supplying reset, state-machine bookkeeping, and differentiable reward for single-arm ball tasks."""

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
        if cfg.w_band > 0 or cfg.grip_r0 > 0:
            aux["hforce"] = zero
        return q, v, aux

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
                             jnp.where(p1 | (p2 & (~in_hand)), jnp.maximum(apex, op[:, 2] - z_rel),
                                       jnp.where(p2, apex, 0.0)))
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
