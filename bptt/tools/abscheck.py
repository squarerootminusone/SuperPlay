"""Check of task.finger_action: the servo-target rule against its closed form, its slope with respect to the action,
and a short rollout. One JSON line per check.

  python tools/abscheck.py configs/bptt.toml --set task.finger_action=absolute ...

rule     60 steps of a constant action a in {-1, 0, 0.5, 1} on the targets alone. absolute: a finger target tends to
         lo + (a + 1) / 2 x (hi - lo) by the factor (1 - finger_ema) per step; an arm target moves d_arm x a per step
slope    d target / d action after those 60 steps at a = 0.9 (delta: zero for every finger pinned at its range end;
         absolute: finger_ema x (hi - lo) / 2 for every finger)
rollout  50 control steps of random actions: finite states and rewards, the action cost
"""
import argparse
import json

import numpy as np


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
    res = resolve(a.config, list(a.set))
    cfg = res.config.task
    env = registry.get(cfg.family)(cfg).build({"batch_sizes": (64,)}).env
    tk = env.task
    c = tk.spec.consts(tk)
    lo, hi, fabs, ds = (np.asarray(c[k]) for k in ("lo", "hi", "fabs", "dscale"))
    fing = (ds > 0) & ~np.isin(np.arange(tk.nu), c["L"]["base_act"])
    arm = np.isin(np.arange(tk.nu), c["L"]["base_act"])
    emit = lambda name, **kw: print(json.dumps({"check": name, **kw}), flush=True)
    emit("build", finger_action=cfg.finger_action, finger_ema=cfg.finger_ema, nu=tk.nu, fingers=int(fing.sum()),
         absolute=int(fabs.sum()), arm=int(arm.sum()))
    assert (fabs == fing).all() if cfg.finger_action == "absolute" else not fabs.any()
    m, ai = tk.original, c["L"]["base_act"]
    emit("arm_servo", arm_servo=cfg.arm_servo, kp=np.round(m.actuator_gainprm[ai, 0], 2).tolist(),
         kd=np.round(-m.actuator_biasprm[ai, 2], 2).tolist(), forcelimited=m.actuator_forcelimited[ai].tolist(),
         forcerange=m.actuator_forcerange[ai].tolist(), d_arm=cfg.d_arm)
    if cfg.arm:
        from handplay import scene
        M, q = scene.arm_inertia(tk.spec.xml, 0.5 * (cfg.hand_z_lo + cfg.hand_z_hi), tk.spec._arm_pose())
        kp, kd = m.actuator_gainprm[ai, 0], -m.actuator_biasprm[ai, 2]
        z = lambda p, d: np.round(d / (2 * np.sqrt(p * np.diag(M))), 3).tolist()
        emit("arm_damping", inertia=np.round(np.diag(M), 4).tolist(), ratio=z(kp, kd),
             ratio_p2p=z(np.array(scene.P2P_ARM_KP), np.array(scene.P2P_ARM_KD)), ratio_old=z(np.full(7, 2000.0), np.full(7, 200.0)),
             modes=scene.arm_modes(M, kp, kd), modes_p2p=scene.arm_modes(M, scene.P2P_ARM_KP, scene.P2P_ARM_KD),
             modes_old=scene.arm_modes(M, np.full(7, 2000.0), np.full(7, 200.0)))
    if tk.spec.pool is not None:
        g = 1e3 * tk.spec.pool["mass"]
        emit("objects", mass_scale=cfg.obj_mass_scale, mass_g=[float(g.min()), float(np.median(g)), float(g.max())])
    s = env.batch_reset(jax.random.PRNGKey(0), 64)
    tgt0 = np.asarray(s.ts.aux["tgt"])
    o, _ = env.policy_obs(s)
    emit("obs", actor=int(o.shape[1]), critic=int(env.critic_obs(s).shape[1]), critic_layout=int(env.obs.critic_dim),
         critic_extra=cfg.critic_extra, quat_sign=cfg.quat_sign)
    step = jax.jit(lambda ts, u: tk.targets(ts, env.applied(u)))
    jac = jax.jit(lambda ts, u: jax.grad(lambda x: jnp.sum(tk.targets(ts, env.applied(x))))(u))
    rows = []
    for av in (-1.0, 0.0, 0.5, 1.0, 0.9):
        ts, u = s.ts, jnp.full((64, tk.nu), av, jnp.float32)
        for _ in range(60):
            ts = ts._replace(aux={**ts.aux, "tgt": step(ts, u)})
        t = np.asarray(ts.aux["tgt"])
        row = {"a": av, "inside_range": bool(((t >= lo - 1e-6) & (t <= hi + 1e-6)).all()),
               "fingers_at_range_end": float(((np.abs(t - lo) < 1e-6) | (np.abs(t - hi) < 1e-6))[:, fing].mean()),
               "arm_err": float(np.abs(t - np.clip(tgt0 + 60 * ds * av, lo, hi))[:, arm].max())}
        if cfg.finger_action == "absolute":
            want = lo + 0.5 * (av + 1) * (hi - lo)
            exact = want + (1 - cfg.finger_ema) ** 60 * (tgt0 - want)
            row["finger_err"] = float(np.abs(t - exact)[:, fing].max())
        else:
            row["finger_err"] = float(np.abs(t - np.clip(tgt0 + 60 * ds * av, lo, hi))[:, fing].max())
        if av == 0.9:
            g = np.asarray(jac(ts, u))
            row["slope_fingers"] = [float(g[:, fing].min()), float(g[:, fing].max())]
            row["slope_fingers_zero_share"] = float((g[:, fing] == 0).mean())
            row["slope_arm"] = [float(g[:, arm].min()), float(g[:, arm].max())]
            if cfg.finger_action == "absolute":
                row["slope_err"] = float(np.abs(g - cfg.finger_ema * 0.5 * (hi - lo))[:, fing].max())
        rows.append(row)
    emit("rule", rows=rows)
    emit("slope", ok=bool(rows[-1]["slope_fingers_zero_share"] == 0.0) if cfg.finger_action == "absolute" else None,
         zero_share=rows[-1]["slope_fingers_zero_share"])

    def body(st, u):
        s2 = env.batch_step(st, u)
        r, terms = tk.reward(s2.ts, env.applied(u), st.ts)
        return s2, (r, terms["act"], s2.ts.qvel)

    A = 0.7 * jax.random.normal(jax.random.PRNGKey(1), (50, 64, tk.nu))
    s2, (r, act, qv) = jax.jit(lambda st, A: jax.lax.scan(body, st, A))(s, A)
    cl = np.asarray(env.applied(A)) ** 2              # the cost is on the action as the policy gave it
    want = -cfg.w_act * (np.where(fabs, 0.0, cl).sum(-1) / tk.nu if fabs.any() else cl.mean(-1))
    speed = 0.0
    if c["arm_v"] is not None:
        sab = lambda v: np.sqrt(v * v + 0.05 ** 2) - 0.05
        qv = np.asarray(qv)
        speed = cfg.w_vel_arm * sab(qv[..., c["arm_v"]]).sum(-1) + cfg.w_vel_hand * sab(qv[..., c["fing_v"]]).sum(-1)
        emit("speed_cost", w_vel_arm=cfg.w_vel_arm, w_vel_hand=cfg.w_vel_hand, mean=float(np.mean(speed)),
             arm_speed_mean=float(np.abs(qv[..., c["arm_v"]]).mean()),
             finger_speed_mean=float(np.abs(qv[..., c["fing_v"]]).mean()))
    want = want - speed
    # quaternions the policy sees after the rollout: the same rotations as the w >= 0 form, and how many differ in sign
    from handplay.env import mat2quat
    sp, L = tk.spec, c["L"]
    F = tk.frames(s2.ts)
    oR, pR = F.xmat[:, L["obj_body"]], F.site_xmat(L["palm_site"])
    qo, qp = np.asarray(sp._obj_quat(L, s2.ts, oR)), np.asarray(sp._palm_quat(c, pR))
    ro, rp = np.asarray(mat2quat(oR)), np.asarray(mat2quat(pR))
    emit("quat", obj_same_rotation_err=float(np.abs(np.abs((qo * ro).sum(-1)) - 1).max()),
         palm_same_rotation_err=float(np.abs(np.abs((qp * rp).sum(-1)) - 1).max()),
         obj_sign_differs=float(((qo * ro).sum(-1) < 0).mean()), palm_sign_differs=float(((qp * rp).sum(-1) < 0).mean()),
         obj_w_negative=float((qo[:, 0] < 0).mean()), palm_w_negative=float((qp[:, 0] < 0).mean()))
    emit("rollout", finite=bool(np.isfinite(np.asarray(s2.ts.qpos)).all() and np.isfinite(np.asarray(r)).all()),
         reward_mean=float(np.asarray(r).mean()), act_cost_mean=float(np.asarray(act).mean()),
         act_cost_err=float(np.abs(np.asarray(act) - want).max()),
         target_moved_fingers=float(np.abs(np.asarray(s2.ts.aux["tgt"]) - tgt0)[:, fing].mean()))


if __name__ == "__main__":
    main()
