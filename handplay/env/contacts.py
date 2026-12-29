"""Fingertip, keypoint, contact-gap, and object surface geometry helpers for HandPlay."""
import jax
import jax.numpy as jnp
import numpy as np

from .. import geom
from ..so3 import F32, mv, norm


class ContactsMixin:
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

    def tool_in_palm(self, env, F, s):
        """(B, 12) the tool's four keypoints in the palm body's frame."""
        m = env.original
        pb = [m.body(i).name for i in range(m.nbody)].index(self.hand_roots()[0])
        pp, R = F.xpos[:, pb], F.xmat[:, pb]
        kp = self.obj_kp(env, F, s)
        return jnp.einsum("bji,bkj->bki", R, kp - pp[:, None, :]).reshape(kp.shape[0], 12)

    def tip_caps(self, env):
        """The fingertips' collision capsules, in L["tip_bodies"] order: (C, 3, 3) points along each capsule's axis (both
        ends of the segment and its middle) in the body's frame, its radius (C,), its body (C,), and per fingertip the
        indices of its capsules (K, most per tip; a tip with fewer repeats its first), None with one capsule per tip."""
        c = self.consts(env)
        if c.get("_tipcap") is None:
            import mujoco
            m = env.original
            offs, rads, body, own = [], [], [], []
            for tb in c["L"]["tip_bodies"]:
                # (<body>_x: the shape for contacts with the robot itself, task.hand_proxy; it never touches the object)
                gs = [g for g in range(m.ngeom) if m.geom_bodyid[g] == tb and m.geom_contype[g] + m.geom_conaffinity[g] > 0
                      and not m.geom(g).name.endswith("_x")]
                n0 = len(body)
                # hand_shapes=exact: a surface's geom is the box around it, so the reach keeps to the tight2c level's capsules
                if any(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_TEXT, "nablaengine_surface_" + m.geom(g).name) >= 0 for g in gs):
                    from handplay import sharpa
                    for ends, r in sharpa.tip_capsules(self.cfg.hand, m.body(tb).name):
                        offs.append(ends); rads.append(r); body.append(tb)
                    own.append(list(range(n0, len(body))))
                    continue
                assert gs and all(m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CAPSULE for g in gs), (
                    f"task.reach_to=surface/inset needs capsules on the fingertip {m.body(tb).name} (task.hand_shapes=tight2c)")
                own.append(list(range(n0, n0 + len(gs))))
                for g in gs:
                    Rg = np.zeros(9); mujoco.mju_quat2Mat(Rg, m.geom_quat[g])
                    ax = Rg.reshape(3, 3)[:, 2] * m.geom_size[g, 1]
                    offs.append(np.stack([m.geom_pos[g] - ax, m.geom_pos[g], m.geom_pos[g] + ax]))
                    rads.append(m.geom_size[g, 0]); body.append(tb)
            k = max(map(len, own))
            c["_tipcap"] = (np.asarray(offs, np.float32), np.asarray(rads, np.float32), np.asarray(body),
                            np.asarray([o + o[:1] * (k - len(o)) for o in own]) if k > 1 else None)
        return c["_tipcap"]

    def tip_gaps(self, env, s, F, inset=0.0):
        """(B, K) gap (m) between each fingertip's collision capsules and the tool's surface (0 touching or inside),
        from three points on each capsule's axis (the nearest of them, less its radius)."""
        off, rad, b, own = self.tip_caps(env)
        n = len(b)
        pts = F.xpos[:, b][:, :, None, :] + jnp.einsum("bkij,kpj->bkpi", F.xmat[:, b], jnp.asarray(off))
        d = self.surface_dist(env, s, F, pts.reshape(pts.shape[0], 3 * n, 3), jnp.repeat(jnp.asarray(rad), 3), inset=inset)
        d = jnp.min(d.reshape(-1, n, 3), -1)
        return d if own is None else jnp.min(d[:, own], -1)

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
        rows = "tool_rows" in P                        # (real_tools: the boxes' centres)
        if rows and inset > 0:                         # scanned AABBs contain empty air on wide/L-shaped tools: cap transverse core
            box_h = box_h.at[:, 1:].set(jnp.minimum(box_h[:, 1:], 0.015))
        at = lambda k: g("tool_rows")[:, None, 7 * k + 3:7 * k + 6]
        box = sq(jnp.abs(p - at(0) if rows else p) - box_h[:, None, :])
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
        ph = p - (at(1) if rows else jnp.stack([g("head_x"), jnp.zeros_like(oid, F32), jnp.zeros_like(oid, F32)], -1)[:, None, :])
        head_h = jnp.maximum(g("head") - inset, 0.0) if inset > 0 else g("head")
        if rows and inset > 0:
            head_h = head_h.at[:, 1:].set(jnp.minimum(head_h[:, 1:], 0.015))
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
