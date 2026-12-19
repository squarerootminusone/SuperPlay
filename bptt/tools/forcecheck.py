"""Checks of the force options: task.reach_to=surface, w_ftrack, grip_ctrl, and the contact_cut hook.
 1. surface distance: points placed at known distances outside each tool's handle (along -x and +y in its body frame)
    must read back those distances (< 0.5 mm off); fingertips touching the tool after random actions must read < 1 cm;
 2. w_ftrack: the term within [0, w_ftrack], finite action gradient over 3 steps;
 3. grip_ctrl: every touching finger servo's commanded push kp |target - angle| / limit at most its world's cap; the cap
    within [grip_ctrl, 1]; reports the cap's mean and p99;
 4. contact_cut: a (B,) boolean, and true where some tip's contact flag changed.
  python tools/forcecheck.py configs/p2p_tools.toml"""
import json
import sys

import numpy as np

N = 128


def main():
    import jax
    import jax.numpy as jnp
    from nablapo.config import resolve
    from nablapo.core.trainer import jax_setup
    from nablapo.tasks import registry
    jax_setup()
    out, ok = {}, True
    base = ["task.push_force=0", "task.push_torque=0"]

    def build(extra):
        cfg = resolve(sys.argv[1], base + extra).config.task
        b = registry.get(cfg.family)(cfg).build({"batch_sizes": (N,)})
        return cfg, b.env

    def fmask(env):                                   # the finger servos' actions (absolute targets), not the arm's
        fa = np.asarray(env.task.spec.consts(env.task)["fabs"], bool)
        assert fa.shape == (env.action_dim,) and fa.sum() > 0, (fa.shape, env.action_dim)
        return jnp.asarray(fa)

    def roll(env, k0, steps=25):
        s = env.batch_reset(jax.random.PRNGKey(k0), N)
        step = jax.jit(env.batch_step)
        fm = fmask(env)
        for k in range(steps):
            a = jax.random.uniform(jax.random.PRNGKey(100 * k0 + k), (N, env.action_dim), minval=-1, maxval=1)
            a = jnp.where(fm, jnp.abs(a), 0.0)                      # arm still, fingers closing at random: contacts
            s = step(s, a)
        return s
    # 1. surface distance
    cfg, env = build(["task.reach_to=surface"])
    tk = env.task; sp = tk.spec; c = sp.consts(tk); P = c["pool"]["P"]
    s = roll(env, 0, 60)
    F = tk.frames(s.ts); op, R = sp.obj_pose(tk, F)
    oid = np.asarray(s.ts.aux["oid"]).astype(int)
    hx = np.where(P["cyl"][oid], P["cyl_size"][oid, 1], P["box"][oid, 0])
    hy = np.where(P["cyl"][oid], P["cyl_size"][oid, 0], P["box"][oid, 1])
    want = np.array([0.003, 0.01, 0.03], np.float32)                 # along -x: the head (at +x) is farther
    loc = np.stack([np.stack([-(hx + w), 0.3 * hy, 0 * hx], -1) for w in want], 1).astype(np.float32)   # (B, 3, 3), off axis
    pts = op[:, None, :] + jnp.einsum("bij,bkj->bki", R, jnp.asarray(loc))
    d = np.asarray(sp.surface_dist(tk, s.ts, F, pts))
    exp = np.broadcast_to(want[None], d.shape).astype(np.float64)
    if cfg.obj_capsule:                               # a round handle's end is a half sphere of its radius past hx
        cyl = P["cyl"][oid][:, None]; r = P["cyl_size"][oid, 0][:, None]
        exp = np.where(cyl, np.maximum(np.sqrt(want[None] ** 2 + (0.3 * r) ** 2) - r, 0.0), exp)
    out["capsule_rows"] = int(P["cyl"][oid].sum()) if cfg.obj_capsule else 0
    err = np.abs(d - exp).max()
    out["surf_err_mm"] = round(float(err) * 1e3, 3); ok &= err < 5e-4
    tipd = np.asarray(sp.surface_dist(tk, s.ts, F, sp.tips(tk, F), cfg.reach_tip_r))
    tc = np.asarray(s.ts.aux["tipc"]) > 0
    out["touch_tip_dist_mm"] = [round(float(np.percentile(tipd[tc], p)) * 1e3, 2) for p in (50, 90)] if tc.any() else None
    out["touch_tips"] = int(tc.sum())
    m = tk.original
    out["tip_geoms"] = {m.body(tb).name: [(int(m.geom_type[g]), [round(float(x), 4) for x in m.geom_size[g]],
                                            [round(float(x), 4) for x in m.geom_pos[g]]) for g in range(m.ngeom)
                                           if m.geom_bodyid[g] == tb and m.geom_contype[g] + m.geom_conaffinity[g] > 0]
                        for tb in c["L"]["tip_bodies"]}
    out["tip_offset"] = np.asarray(c["L"]["tip_offset"]).round(4).tolist()
    raw = np.asarray(sp.surface_dist(tk, s.ts, F, sp.tips(tk, F)))
    out["touch_tip_raw_mm"] = [round(float(np.percentile(raw[tc], p)) * 1e3, 2) for p in (5, 50, 90, 99)] if tc.any() else None
    out["free_tip_raw_mm"] = [round(float(np.percentile(raw[~tc], p)) * 1e3, 2) for p in (5, 50)]
    ok &= tc.any() and np.percentile(tipd[tc], 90) < 0.005
    # 2. w_ftrack
    cfg, env = build(["task.w_ftrack=1.0", "task.ftrack_e=0.1"])
    tk = env.task
    s = roll(env, 1)
    s = s._replace(ts=s.ts._replace(aux={**s.ts.aux, "rest_z": s.ts.aux["rest_z"] - 0.2}))   # counted as lifted
    a0 = jax.random.uniform(jax.random.PRNGKey(7), (3, N, env.action_dim), minval=-1, maxval=1)

    def f(a):
        x, tot = s, 0.0
        for t in range(3):
            x2 = env.batch_step(x, a[t]); _, terms = tk.reward(x2.ts, a[t], x.ts); tot = tot + jnp.sum(terms["ftrack"]); x = x2
        return tot
    g = np.asarray(jax.grad(f)(a0))
    x2 = env.batch_step(s, a0[0]); _, terms = tk.reward(x2.ts, a0[0], s.ts); v = np.asarray(terms["ftrack"])
    out["ftrack_range"] = [round(float(v.min()), 4), round(float(v.max()), 4)]; out["ftrack_grad_finite"] = bool(np.isfinite(g).all())
    out["ftrack_grad_norm"] = float(np.linalg.norm(g))
    ok &= v.min() >= 0 and v.max() <= 1.0 + 1e-6 and v.max() > 0 and out["ftrack_grad_finite"] and out["ftrack_grad_norm"] > 0
    # 3. grip_ctrl
    for name, extra in (("default", []), ("gripctrl", ["task.grip_ctrl=0.15"])):
        cfg, env = build(extra)
        tk = env.task; sp = tk.spec; c = sp.consts(tk)
        s = roll(env, 2, 15)
        step = jax.jit(env.batch_step)
        viol, caps = [], []
        for k in range(15):
            a = jax.random.uniform(jax.random.PRNGKey(900 + k), (N, env.action_dim), minval=-1, maxval=1)
            a = jnp.broadcast_to(jnp.where(fmask(env), 1.0, 0.0), (N, env.action_dim))   # arm still, fingers closing hard
            s2 = step(s, a)
            if name == "gripctrl":
                fof, kk = tk.finger_servos()
                q = np.asarray(s.ts.qpos @ jnp.asarray(c["read"]).T)
                push = np.abs(np.asarray(s2.ts.aux["tgt"]) - q) * np.asarray(kk)[None]
                touch = np.asarray(tk._touching_servos(s.ts))
                cap = np.asarray(s.ts.aux["gc_cap"])[:, None]
                viol.append(float(np.max(np.where(touch, push - cap, -1.0))))
                caps.append(np.asarray(s2.ts.aux["gc_cap"]))
            s = s2
        if name == "gripctrl":
            cs = np.concatenate(caps)
            out["gc_max_over_cap"] = round(max(viol), 6); out["gc_cap_mean_p99"] = [round(float(cs.mean()), 3), round(float(np.percentile(cs, 99)), 3)]
            ok &= max(viol) < 1e-4 and cs.min() >= 0.15 - 1e-6 and cs.max() <= 1.0 + 1e-6
    # 4. contact_cut
    from nablapo.tasks import registry as reg
    cfg = resolve(sys.argv[1], base).config.task
    b = reg.get(cfg.family)(cfg).build({"batch_sizes": (N,)})
    e = b.env
    s = e.batch_reset(jax.random.PRNGKey(3), N)
    st = jax.jit(e.batch_step)
    flips = 0
    for k in range(20):
        a = jax.random.uniform(jax.random.PRNGKey(300 + k), (N, e.action_dim), minval=-1, maxval=1)
        s2 = st(s, a)
        cut = np.asarray(e.contact_cut(s, s2)) if hasattr(e, "contact_cut") else None
        if cut is None:
            out["contact_cut"] = "no hook on " + type(e).__name__; ok = False; break
        ch = np.any(np.abs(np.asarray(s2.ts.aux["tipc"]) - np.asarray(s.ts.aux["tipc"])) > 0.5, -1)
        ok &= cut.shape == (N,) and bool((cut == ch).all()); flips += int(cut.sum()); s = s2
    out["contact_cut_events"] = flips
    print(json.dumps({"check": "force", "pass": bool(ok), **out}))
    sys.exit(0 if ok else 1)


main()
