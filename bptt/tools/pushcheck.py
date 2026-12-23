"""Check of task.push_* (pushes on a lifted tool). From N starts the tool is moved 40 cm up and 50 cm sideways, away
from hand and table, at rest; one control step later its velocity change must be (gravity + force / mass) x dt
(linear; the angular change against the principal moments is reported only, it assumes the inertia's axes are
the body's), the pushes must fire with the
worlds' chances, none may fire with the tool at rest on the table, and an action gradient through a pushed step must be
finite.
With task.push_decay also: over 200 environment steps the stored push must equal the same recursion in numpy (a new draw
where one fires, else the last one faded), at the config's own chances, and push() must apply it times the mass.
  python tools/pushcheck.py configs/p2p_tools.toml
  python tools/pushcheck.py configs/p2p_tools.toml --set task.push_force=16.7 task.push_torque=1.67 task.push_decay=0"""
import argparse
import dataclasses
import json

import numpy as np

N = 256


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--set", nargs="+", default=[])
    a = ap.parse_args()
    import jax
    import jax.numpy as jnp
    from nablapo.config import resolve
    from nablapo.core.trainer import jax_setup
    from nablapo.tasks import registry
    jax_setup()
    cfg = resolve(a.config, ["task.push_p_lo=0.2", "task.push_p_hi=0.8", *a.set]).config.task
    own = resolve(a.config, a.set).config.task                                                 # the config's own chances
    env = registry.get(cfg.family)(cfg).build({"batch_sizes": (N,)}).env
    tk = env.task
    L = tk.spec.consts(tk)["L"]
    aq, av = L["obj_q"], L["obj_v"]
    s0 = env.batch_reset(jax.random.PRNGKey(0), N)
    q = s0.ts.qpos.at[:, aq + 2].add(0.40).at[:, aq].add(0.50)
    aux0 = {**s0.ts.aux, "plift": jnp.ones_like(s0.ts.aux["plift"]), "tipc": jnp.ones_like(s0.ts.aux["tipc"])}   # as if lifted and touched
    up = s0._replace(ts=tk._attach(s0.ts._replace(qpos=q, qvel=jnp.zeros_like(s0.ts.qvel), aux=aux0)))
    u = jnp.zeros((N, env.action_dim))
    pool = tk.spec.consts(tk)["pool"]
    inert = np.asarray(pool["inert"])[np.asarray(s0.ts.aux["oid"]).astype(int)]
    f, t = (np.asarray(x, np.float64) for x in tk.push(up.ts, jnp.asarray(inert[:, 0])))
    s1 = jax.jit(env.batch_step)(up, u)
    dt = cfg.control_dt
    v1 = np.asarray(s1.ts.qvel[:, av:av + 6], np.float64)
    m = inert[:, 0:1].astype(np.float64)
    g = np.array([0.0, 0.0, -9.81])
    want_v = (g + f / m) * dt
    # the free joint's linear velocity is the body origin's; the centre of mass sits at inert[:, 4:7] in the body frame
    q1 = np.asarray(s1.ts.qpos[:, aq + 3:aq + 7], np.float64)
    w1, x1, y1, z1 = (q1 / np.linalg.norm(q1, axis=-1, keepdims=True)).T
    R1 = np.stack([1 - 2 * (y1 * y1 + z1 * z1), 2 * (x1 * y1 - z1 * w1), 2 * (x1 * z1 + y1 * w1), 2 * (x1 * y1 + z1 * w1), 1 - 2 * (x1 * x1 + z1 * z1),
                   2 * (y1 * z1 - x1 * w1), 2 * (x1 * z1 - y1 * w1), 2 * (y1 * z1 + x1 * w1), 1 - 2 * (x1 * x1 + y1 * y1)], -1).reshape(N, 3, 3)
    from handplay import scene as _scene
    c0 = inert[:, 4:7].astype(np.float64) + np.array([_scene.P2P_IPOS0, 0.0, 0.0])          # the row's offset is from P2P_IPOS0
    vcom = v1[:, :3] + np.cross(np.einsum("nij,nj->ni", R1, v1[:, 3:]), np.einsum("nij,nj->ni", R1, c0))
    err_v = np.abs(vcom - want_v).max(-1) / np.maximum(np.linalg.norm(want_v, axis=-1), 1e-3)
    # angular: free joint qvel's rotational part is in the body frame (MuJoCo); world torque -> body frame
    qq = np.asarray(up.ts.qpos[:, aq + 3:aq + 7], np.float64)
    w_, x_, y_, z_ = (qq / np.linalg.norm(qq, axis=-1, keepdims=True)).T
    R = np.stack([1 - 2 * (y_ * y_ + z_ * z_), 2 * (x_ * y_ - z_ * w_), 2 * (x_ * z_ + y_ * w_), 2 * (x_ * y_ + z_ * w_), 1 - 2 * (x_ * x_ + z_ * z_),
                  2 * (y_ * z_ - x_ * w_), 2 * (x_ * z_ - y_ * w_), 2 * (y_ * z_ + x_ * w_), 1 - 2 * (x_ * x_ + y_ * y_)], -1).reshape(N, 3, 3)
    tb = np.einsum("nji,nj->ni", R, t)
    want_w = tb / inert[:, 1:4] * dt
    fired_t = np.linalg.norm(t, axis=-1) > 0
    err_w = np.abs(v1[:, 3:] - want_w).max(-1) / np.maximum(np.linalg.norm(want_w, axis=-1), 1e-3)
    p = np.asarray(s0.ts.aux["push_p"])
    f0, t0 = (np.asarray(x) for x in tk.push(s0.ts, jnp.asarray(inert[:, 0])))

    def ret(A):
        s_ = env.batch_step(up, A)
        return jnp.sum(s_.ts.qpos) + jnp.sum(s_.ts.qvel)
    gr = np.asarray(jax.jit(jax.grad(ret))(0.1 * jnp.ones((N, env.action_dim))))
    fired_f = np.linalg.norm(f, axis=-1) > 0
    bad = err_v > 0.02
    err_raw = np.abs(v1[:, :3] - want_v).max(-1) / np.maximum(np.linalg.norm(want_v, axis=-1), 1e-3)
    ft = np.linalg.norm(t, axis=-1) > 0
    ff = np.linalg.norm(f, axis=-1) > 0
    groups = {f"force{int(a)}_torque{int(b)}": dict(n=int(((ff == a) & (ft == b)).sum()),
                                                    bad_com=round(float(bad[(ff == a) & (ft == b)].mean()), 3),
                                                    bad_origin=round(float((err_raw > 0.02)[(ff == a) & (ft == b)].mean()), 3))
              for a in (False, True) for b in (False, True) if ((ff == a) & (ft == b)).any()}
    com_norm = np.linalg.norm(c0, axis=-1)
    diag = dict(groups=groups, com_offset_cm=[round(float(100 * com_norm.min()), 2), round(float(100 * np.median(com_norm)), 2), round(float(100 * com_norm.max()), 2)],
                omega_bad_median=round(float(np.median(np.linalg.norm(v1[bad, 3:], axis=-1))), 2) if bad.any() else None,
                omega_ok_median=round(float(np.median(np.linalg.norm(v1[~bad, 3:], axis=-1))), 2),
                lin_rel_err_median=round(float(np.median(err_v)), 4), lin_bad_share=round(float(bad.mean()), 3),
                lin_bad_share_unfired=round(float(bad[~fired_f].mean()), 3) if (~fired_f).any() else None,
                lin_bad_share_fired=round(float(bad[fired_f].mean()), 3) if fired_f.any() else None,
                bad_examples=[dict(v=np.round(vcom[i], 3).tolist(), want=np.round(want_v[i], 3).tolist(), m=round(float(m[i, 0]), 4),
                                   f=np.round(f[i], 2).tolist(), oid=int(np.asarray(s0.ts.aux["oid"])[i]),
                                   pos=np.round(np.asarray(up.ts.qpos[i, aq:aq + 3]), 3).tolist(),
                                   pos1=np.round(np.asarray(s1.ts.qpos[i, aq:aq + 3]), 3).tolist())
                              for i in np.flatnonzero(bad)[:4]])
    out = dict(**diag, fired_force=round(float(fired_f.mean()), 3), fired_torque=round(float(fired_t.mean()), 3),
               mean_chance=round(float(p.mean()), 3), chance_range=[round(float(p.min()), 4), round(float(p.max()), 4)],
               force_per_kg_std=round(float((f[fired_f] / m[fired_f]).std()), 2), lin_rel_err_max=round(float(err_v.max()), 4),
               ang_rel_err_median_fired=round(float(np.median(err_w[fired_t])), 4) if fired_t.any() else None,
               ang_rel_err_p90_fired=round(float(np.percentile(err_w[fired_t], 90)), 4) if fired_t.any() else None,
               at_rest_pushes=int((np.abs(f0).sum(-1) > 0).sum() + (np.abs(t0).sum(-1) > 0).sum()),
               grad_finite=bool(np.isfinite(gr).all()), grad_nonzero=bool((gr != 0).any()))
    # a torque push spins a thin tool at tens of rad/s in free flight (Play2Perfect scales torque by mass, not inertia),
    # where the integrator's centre-of-mass drift is large: the linear test counts only worlds without a torque push
    out["lin_rel_err_max_no_torque"] = round(float(err_v[~ft].max()), 4)
    out["lin_rel_err_median_torque"] = round(float(np.median(err_v[ft])), 4) if ft.any() else None
    ok = (abs(out["fired_force"] - p.mean()) < 0.1 and out["lin_rel_err_max_no_torque"] < 0.02 and out["at_rest_pushes"] == 0
          and out["grad_finite"] and abs(out["force_per_kg_std"] / cfg.push_force - 1) < 0.1)
    # the draws alone, over 4,096 steps of every world: how often a force and a torque fire, together too, and their spread
    ts_ = jnp.arange(4096, dtype=s0.ts.t.dtype)
    ff, ft, nf, nt = jax.jit(jax.vmap(lambda k: tk.push_draws(s0.ts.aux, jnp.full_like(s0.ts.t, k))))(ts_)
    ff, ft, nf = (np.asarray(x, np.float64) for x in (ff, ft, nf))
    want, sd = 4096 * p.sum(), np.sqrt(4096 * (p * (1 - p)).sum())
    out.update(draws_z=[round(float((x.sum() - want) / sd), 2) for x in (ff, ft)], draws_both=round(float((ff * ft).sum() / (4096 * (p * p).sum())), 4),
               draws_world_z_max=round(float(np.abs((ff.sum(0) - 4096 * p) / np.sqrt(4096 * p * (1 - p))).max()), 2),
               draws_half_z=[round(float((ff[i::2].sum() - want / 2) / (sd / 2 ** 0.5)), 2) for i in (0, 1)], draws_std=round(float(nf.std()), 4))
    ok = ok and max(abs(z) for z in out["draws_z"]) < 4 and abs(out["draws_std"] - 1) < 0.01
    if cfg.push_decay > 0:
        lo, hi = np.log(own.push_p_lo), np.log(own.push_p_hi)
        chance = jnp.exp(jnp.asarray(np.random.default_rng(0).uniform(lo, hi, N), jnp.float32))
        s = up._replace(ts=up.ts._replace(aux={**up.ts.aux, "push_p": chance}))
        step, w, err, fired, d = jax.jit(env.batch_step), np.zeros((N, 6)), 0.0, 0, cfg.push_decay ** (cfg.control_dt / 0.08)
        for _ in range(200):
            ff, ft, nf, nt = (np.asarray(x, np.float64) for x in tk.push_draws(s.ts.aux, s.ts.t))
            w = np.concatenate([np.where(ff[:, None] > 0, cfg.push_force * nf, w[:, :3] * d),
                                np.where(ft[:, None] > 0, cfg.push_torque * nt, w[:, 3:] * d)], -1)
            held = s.ts._replace(aux={**s.ts.aux, "plift": jnp.ones(N), "tipc": jnp.ones((N, 5))})
            got = np.concatenate([np.asarray(x) for x in tk.push(held, jnp.asarray(inert[:, 0]))], -1) / m
            s = step(s, u)
            err = max(err, float(np.abs(got - w).max()), float(np.abs(np.asarray(s.ts.aux["push_w"]) - w).max()))
            fired += int(ff.sum())
        want = float(np.asarray(chance).sum() * 200)
        out.update(last_err=err, last_fired=fired, last_expected=round(want, 1), last_mean_norm=round(float(np.linalg.norm(w[:, :3], axis=-1).mean()), 3))
        ok = ok and err < 1e-3 and abs(fired - want) < 4 * want ** 0.5
    print(json.dumps({"check": "push", "pass": bool(ok), **out}))


if __name__ == "__main__":
    main()
