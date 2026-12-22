"""Check of task.reward=p2p, task.near=curve and task.mu_rest over 60 steps from 256 starts with the tool thrown up next to
its goal (so that tools get lifted, pass their goals, reach some and fall).
  p2p:      every reward and the records the policy sees against upstream's reward_utils, followed step by step in numpy
  p2pstep:  the same with task.p2p_progress=step: each step's change of distance, both signs, and last step's distances seen
  curve:    near and closer against the formula in numpy; closer adds up to 10 steps' worth of the curve's change per goal
  variants: the angle term (w_rot), the change of the angle-aware near payment (near_rot, term rotin) and the goal, bonus and far
            terms on sphere keypoints (reward_kp; sphere12 unless --set task.reward_kp=sphere6), against numpy, from starts
            turned up to 40 deg off the goal
  friction: a tool sliding on the table slows down as in MuJoCo C, where the table's impulses give mu with the elliptic cone; the friction of every contact pair of the model
  all:      the gradient of 8 steps' reward with respect to the actions is finite and not zero

  python tools/rewardcheck.py configs/p2p_tools.toml --which p2p|p2pstep|curve|friction [--set task.x=y ...]
"""
import argparse
import json
import math

import numpy as np

N, T = 256, 60
SETS = {"p2p": ["task.reward=p2p"], "p2pstep": ["task.reward=p2p", "task.p2p_progress=step"], "curve": ["task.near=curve", "task.w_near=40"], "friction": ["task.mu_rest=0.5"],
        "variants": ["task.w_rot=1", "task.near_rot=30", "task.reward_kp=sphere12"]}
KP = 0.75 * np.array([0.141, 0.03025, 0.0271]) * np.array([[1, 1, 1], [1, 1, -1], [-1, -1, 1], [-1, -1, -1]])   # upstream's fixed size x 1.5 / 2


def mat(q):
    w, x, y, z = np.moveaxis(q / np.linalg.norm(q, axis=-1, keepdims=True), -1, 0)
    return np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y), 2 * (x * y + w * z), 1 - 2 * (x * x + z * z),
                     2 * (y * z - w * x), 2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1).reshape(*w.shape, 3, 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--which", choices=tuple(SETS), required=True)
    ap.add_argument("--set", nargs="+", default=[])
    a = ap.parse_args()
    import jax
    import jax.numpy as jnp
    import mujoco
    from nablapo.config import resolve
    from nablapo.core.trainer import jax_setup
    from nablapo.tasks import registry
    jax_setup()
    cfg = resolve(a.config, [*SETS[a.which], *a.set]).config.task
    env = registry.get(cfg.family)(cfg).build({"batch_sizes": (N,)}).env
    tk = env.task
    sp, m = tk.spec, tk.original
    c = sp.consts(tk)
    L, oq, ov = c["L"], c["L"]["obj_q"], c["L"]["obj_v"]
    rng = np.random.default_rng(0)
    s = env.batch_reset(jax.random.PRNGKey(0), N)
    aux = s.ts.aux
    out, ok = {}, {}

    def place(pos, quat, vel, **new):
        q = s.ts.qpos.at[:, oq:oq + 3].set(jnp.asarray(pos, jnp.float32)).at[:, oq + 3:oq + 7].set(jnp.asarray(quat, jnp.float32))
        v = (0 * s.ts.qvel).at[:, ov:ov + 3].set(jnp.asarray(vel, jnp.float32))
        return s._replace(ts=tk._attach(s.ts._replace(qpos=q, qvel=v, aux={**aux, **new})))
    gR = np.asarray(aux["goal_R"], np.float64).reshape(N, 3, 3)
    gq = np.zeros((N, 4))
    for i in range(N):
        mujoco.mju_mat2Quat(gq[i], gR[i].ravel())
    up = np.zeros((N, 3))
    up[:, 2] = rng.uniform(0.2, 1.0, N)
    off = rng.uniform(-0.02, 0.02, (N, 3))
    if a.which == "variants":                          # start turned 0-40 deg about a random axis
        ax_ = rng.normal(size=(N, 3)); ax_ /= np.linalg.norm(ax_, axis=-1, keepdims=True); th = np.radians(rng.uniform(0, 40, N))
        dq = np.concatenate([np.cos(th / 2)[:, None], np.sin(th / 2)[:, None] * ax_], -1)
        w0, x0, w1, x1 = dq[:, :1], dq[:, 1:], gq[:, :1], gq[:, 1:]
        gq = np.concatenate([w0 * w1 - (x0 * x1).sum(-1, keepdims=True), w0 * x1 + w1 * x0 + np.cross(x0, x1)], -1)
    start = place(np.asarray(aux["goal_pos"]) + off, gq, up, near=jnp.asarray(rng.integers(0, 9, N), jnp.float32), tol=jnp.full(N, 0.02))
    A = 0.3 * jax.random.normal(jax.random.PRNGKey(1), (T, N, tk.nu))
    keys, o = {}, 0
    for k, shape in tk.obs_keys:
        w = int(np.prod(shape))
        keys[k] = slice(o, o + w)
        o += w

    def body(s, u):
        s2 = env.batch_step(s, u)
        _, terms = tk.reward(s2.ts, u, s.ts)
        pick = lambda x: dict(q=x.qpos, v=x.qvel, gp=x.aux["goal_pos"], gR=x.aux["goal_R"], tol=x.aux["tol"], goals=x.aux["goals"], rest=x.aux["rest_z"],
                              tip=tk.frames(x).xpos[:, np.asarray(L["tip_bodies"])])
        return s2, dict(a=pick(s.ts), b=pick(s2.ts), terms=terms, obs=tk.obs(s2.ts))
    if a.which != "friction":
        _, r = jax.jit(lambda s: jax.lax.scan(body, s, A))(start)
        r = jax.tree.map(lambda x: np.asarray(x, np.float64), r)

        def dist(x, gp, gr):                           # (T, N, 4) keypoint distances, (T, N) angles to the goal
            R, G = mat(x["q"][..., oq + 3:oq + 7]), gr.reshape(T, N, 3, 3)
            d = x["q"][..., None, oq:oq + 3] + np.einsum("...ij,kj->...ki", R, KP) - gp[..., None, :] - np.einsum("...ij,kj->...ki", G, KP)
            return np.linalg.norm(d, axis=-1), np.degrees(np.arccos(np.clip((np.einsum("...ij,...ij->...", R, G) - 1) / 2, -1, 1)))
        d0, _ = dist(r["a"], r["a"]["gp"], r["a"]["gR"])
        d1, ang = dist(r["b"], r["a"]["gp"], r["a"]["gR"])
        near = (d1.max(-1) <= 1.5 * r["b"]["tol"]) & (ang <= cfg.p2p_rot_tol)
        sure = (np.abs(d1.max(-1) - 1.5 * r["b"]["tol"]) > 1e-5) & (np.abs(ang - cfg.p2p_rot_tol) > 0.05)      # not on an edge
        hit = r["b"]["goals"] > r["a"]["goals"]
        out.update(counted_steps=int(near.sum()), goals=int(hit.sum()))
        assert near.sum() > (50 if a.which == "variants" else 200) and hit.sum() > (5 if a.which == "variants" else 20)
    if a.which == "curve":
        f = lambda d: np.maximum(np.log(cfg.near_from / np.maximum(d, cfg.near_full)) / math.log(cfg.near_from / cfg.near_full), 0) ** cfg.near_pow
        y0, y1 = f(d0.mean(-1)), f(d1.mean(-1))
        e1 = np.abs(r["terms"]["near"] - 40 * near * y1)[sure].max()
        e2 = np.abs(r["terms"]["closer"] - 400 * (y1 - y0)).max()
        ok["near"], ok["closer"] = bool(e1 < 0.02), bool(e2 < 0.2)
        first = np.cumsum(hit, 0) - hit == 0           # the steps up to each world's first goal
        tot = (r["terms"]["closer"] * first).sum(0)
        last = np.where(hit.any(0), hit.argmax(0), T - 1)
        ok["adds_up"] = bool(np.abs(tot - 400 * (y1[last, np.arange(N)] - y0[0])).max() < 1.0)
        out.update(err=[float(e1), float(e2)], curve={str(x): round(float(40 * f(x / 100)), 1) for x in (5, 4, 3, 2, 1, 0.5)})
    if a.which in ("p2p", "p2pstep"):
        k, step = cfg.p2p_rew_scale, a.which == "p2pstep"
        lo = -np.inf if step else 0.0
        rec_k, rec_t, lifted = -np.ones(N), -np.ones((N, 5)), np.zeros(N, bool)
        err, seen = {}, 0.0
        for t in range(T):
            b = {x: v[t] for x, v in r["b"].items()}
            op = b["q"][:, oq:oq + 3]
            tip, dm = np.linalg.norm(b["tip"] - op[:, None], axis=-1), d1[t].max(-1)
            rec_k, rec_t = np.where(rec_k < 0, dm, rec_k), np.where(rec_t < 0, tip, rec_t)
            z = 0.05 + op[:, 2] - b["rest"]
            was, lifted = lifted, lifted | (z > 0.15)
            want = dict(lift=20 * np.clip(z, 0, 0.5) * ~lifted, lifted=300.0 * (lifted & ~was), reach=50 * np.clip(rec_t - tip, lo, 10).sum(-1) * ~lifted,
                        closer=200 * np.clip(rec_k - dm, lo, 100) * lifted, near=100.0 * near[t])
            rec_k, rec_t = (dm, tip) if step else (np.minimum(rec_k, dm), np.minimum(rec_t, tip))
            edge = (np.abs(z - 0.15) > 1e-5) & sure[t]
            for n, v in want.items():
                err[n] = max(err.get(n, 0.0), float(np.abs(r["terms"][n][t] - k * v)[edge].max()))
            ob = r["obs"][t]
            keep = ~hit[t]
            seen = max(seen, np.abs(ob[:, keys["closest_keypoint_max_dist"]][:, 0] - rec_k)[keep].max(),
                       np.abs(ob[:, keys["closest_fingertip_dist"]] - rec_t)[keep].max(), np.abs(ob[:, keys["lifted_object"]][:, 0] - lifted).max())
            rec_k, rec_t = np.where(hit[t], -1.0, rec_k), np.where(hit[t][:, None], -1.0, rec_t)
        ok["reward"], ok["records"] = bool(max(err.values()) < 0.01), bool(seen < 1e-4)
        out.update(err=err, records_err=float(seen), paid={n: round(float(v.sum() / N), 2) for n, v in r["terms"].items()})
    if a.which == "variants":
        R, G = mat(r["b"]["q"][..., oq + 3:oq + 7]), r["a"]["gR"].reshape(T, N, 3, 3)
        sh = np.sqrt(np.maximum((3 - np.einsum("...ij,...ij->...", R, G)) / 4, 0) + 1e-6)
        want_rot = cfg.w_rot * (1 - np.tanh(sh / math.sin(math.radians(cfg.rot_scale) / 2)))
        _, ang0 = dist(r["a"], r["a"]["gp"], r["a"]["gR"])
        gfun = lambda dd, aa, tol: (dd.max(-1) <= 1.5 * tol) * np.exp(-(np.maximum(aa - cfg.p2p_rot_tol, 0) / cfg.near_rot) ** 2)
        want_rotin = cfg.w_near * (gfun(d1, ang, r["b"]["tol"]) - gfun(d0, ang0, r["b"]["tol"]))
        kedge = (np.abs(d1.max(-1) - 1.5 * r["b"]["tol"]) > 1e-5) & (np.abs(d0.max(-1) - 1.5 * r["b"]["tol"]) > 1e-5)
        rr = 0.02 * np.asarray(c["pool"]["scale"])[np.asarray(aux["oid"]).astype(int), 0]
        K = np.concatenate([np.eye(3), -np.eye(3)])
        K = np.concatenate([K, 0.5 * K]) if cfg.reward_kp == "sphere12" else K
        k = rr[:, None, None] * K[None]                                              # (N, n, 3)
        dvec = (r["b"]["q"][..., oq:oq + 3] - r["a"]["gp"])[..., None, :] + np.einsum("tnij,nkj->tnki", R - G, k)
        dr = np.linalg.norm(dvec, axis=-1).mean(-1)
        want = dict(rot=want_rot, goal=cfg.w_goal * (1 - np.tanh(dr / 0.1)), bonus=cfg.w_bonus * np.exp(-(dr / 0.02) ** 2),
                    far=cfg.w_far * np.maximum(0.6 - dr, 0))
        err = {n: float(np.abs(r["terms"][n] - v).max()) for n, v in want.items()}
        err["rotin"] = float(np.abs(r["terms"]["rotin"] - want_rotin)[kedge].max())
        err["near"] = float(np.abs(r["terms"]["near"] - cfg.w_near * near)[sure].max())
        ok["terms"] = bool(max(err.values()) < 2e-3)
        dk = np.linalg.norm(r["b"]["q"][..., None, oq:oq + 3] + np.einsum("...ij,kj->...ki", R, KP) - r["a"]["gp"][..., None, :] - np.einsum("...ij,kj->...ki", G, KP), axis=-1).mean(-1)
        out.update(err=err, keypoints=cfg.reward_kp, radius_cm=[round(float(100 * rr.min()), 1), round(float(100 * np.median(rr)), 1), round(float(100 * rr.max()), 1)],
                   angle_deg=[round(float(np.percentile(ang, q)), 1) for q in (5, 50, 95)],
                   rotin_paid_steps=int((np.abs(want_rotin) > 1e-3).sum()),
                   sphere_vs_box_mean_cm=[round(float(100 * np.median(dr)), 2), round(float(100 * np.median(dk)), 2)])
    if a.which == "friction":
        yaw = rng.uniform(0, 2 * np.pi, N)
        pos = np.stack([np.zeros(N), np.zeros(N), np.asarray(aux["rest_z"]) + 2e-4], -1)
        vel = np.zeros((N, 3))
        vel[:, 1] = 0.6
        q = place(pos, np.stack([np.cos(yaw / 2), 0 * yaw, 0 * yaw, np.sin(yaw / 2)], -1), vel)
        still = jnp.asarray(np.where(c["fabs"], 2 * (np.asarray(aux["tgt"][0]) - c["lo"]) / np.maximum(np.asarray(c["hi"]) - c["lo"], 1e-6) - 1, 0.0), jnp.float32)
        _, V = jax.jit(lambda x: jax.lax.scan(lambda x, _: (lambda y: (y, y.qvel[:, ov:ov + 2]))(tk.step(x, jnp.broadcast_to(still, (N, tk.nu)))), x, None, length=4))(q.ts)
        sp_ = np.linalg.norm(np.asarray(V), axis=-1)
        acc = np.median((sp_[0] - sp_[3]) / (3 * cfg.control_dt))
        out["slowdown over g"] = round(float(acc / 9.81), 3)
        # MuJoCo C from the same starts, with the scene's pyramidal cone (weaker along its diagonals) and the elliptic one
        from handplay import scene
        W, v_c, mu_c = 96, {}, {}
        for cone, k in (("pyramidal", mujoco.mjtCone.mjCONE_PYRAMIDAL), ("elliptic", mujoco.mjtCone.mjCONE_ELLIPTIC)):
            v, com = np.zeros((4, W, 2)), np.zeros((4, W, 3))
            for i in range(W):
                mk = scene.p2p_model(m, c["pool"]["P"], int(aux["oid"][i]))
                mk.opt.cone = k
                d = mujoco.MjData(mk)
                d.qpos[:], d.qvel[:], d.ctrl[:] = np.asarray(q.ts.qpos[i]), np.asarray(q.ts.qvel[i]), np.asarray(aux["tgt"][i])
                for t in range(4):
                    mujoco.mj_step(mk, d, nstep=tk.n_sub)
                    v[t, i] = d.qvel[ov:ov + 2]
                    mujoco.mj_comVel(mk, d)
                    mujoco.mj_subtreeVel(mk, d)
                    com[t, i] = d.subtree_linvel[L["obj_body"]]
            v_c[cone] = v
            # the tool tips while it slides and does not press with its whole weight, so mu is the horizontal over the
            # vertical impulse of the table, at the centre of mass, and not the slowdown over g
            dv = com[3] - com[0]
            mu_c[cone] = float(np.median(np.linalg.norm(dv[:, :2], axis=-1) / (9.81 * 3 * cfg.control_dt + dv[:, 2])))
        out["mu from MuJoCo C's impulses"] = {k: round(x, 3) for k, x in mu_c.items()}
        gap = np.linalg.norm(np.asarray(V)[:, :W] - v_c["pyramidal"], axis=-1)
        out["speed gap to C, m/s"] = {"median": float(np.median(gap)), "p95": float(np.percentile(gap, 95))}
        ok["slide"] = bool(np.median(gap) < 0.01 and abs(mu_c["elliptic"] - cfg.mu_rest) < 0.03)
        mm_ = tk.model
        tips = set(int(x) for x in L["tip_bodies"])
        b1, b2 = (m.geom_bodyid[np.asarray(g)] for g in (mm_.pair_geom1, mm_.pair_geom2)) if mm_.ngeom == m.ngeom else (None, None)
        g_tip = np.isin(m.geom_bodyid, list(tips)) & (m.geom_contype + m.geom_conaffinity > 0)
        ok["geoms"] = bool(np.allclose(m.geom_friction[g_tip, 0], cfg.mu_tip) and np.allclose(m.geom_friction[~g_tip & (m.geom_contype + m.geom_conaffinity > 0), 0], cfg.mu_rest)
                           and g_tip.sum() == 5)
        if b1 is not None:
            want = np.where(np.isin(b1, list(tips)) | np.isin(b2, list(tips)), cfg.mu_tip, cfg.mu_rest)
            ok["pairs"] = bool(np.allclose(np.asarray(mm_.pair_friction)[:, 0], want))
        out["pair frictions"] = {str(k): int(v) for k, v in zip(*np.unique(np.asarray(mm_.pair_friction)[:, 0].round(4), return_counts=True))}
        start = place(np.asarray(aux["goal_pos"]) + off, gq, up, tol=jnp.full(N, 0.02))

    def total(A):
        def f(s, u):
            s2 = env.batch_step(s, u)
            return s2, tk.reward(s2.ts, u, s.ts)[0]
        return jnp.sum(jax.lax.scan(f, start, A)[1])
    g = np.asarray(jax.jit(jax.grad(total))(A[:8]))
    ok["gradient"] = bool(np.isfinite(g).all() and np.abs(g).max() > 0)
    out["gradient rms"] = float(np.sqrt((g ** 2).mean()))
    print(json.dumps({"check": a.which, "pass": all(ok.values()), **ok, **out}), flush=True)


if __name__ == "__main__":
    main()
