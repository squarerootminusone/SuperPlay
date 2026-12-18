"""Check of task.delay_act, delay_obs, delay_obj, noise_obj_pos, noise_obj_rot over 80 random steps from 64 starts.
  lags:  without noise, every observation must be the true one of 0..delay_obs steps ago with the object pose of another
         0..delay_obj steps before that, and every servo target the one that an action of 0..delay_act steps ago gives
  noise: without lags, the observed object pose against the true one: standard deviation and largest angle
  all:   the critic's input is the true state's, a replay round trip keeps the observation, the action gradient is finite

  python tools/delaycheck.py configs/p2p_tools.toml --set task.delay_act=2 task.delay_obs=2 task.delay_obj=9 \\
      task.noise_obj_pos=0.01 task.noise_obj_rot=5
"""
import argparse
import dataclasses
import json

import numpy as np

N, T = 64, 80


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
    from handplay.task import HandEnv
    jax_setup()
    cfg = resolve(a.config, ["task.p2p_tol0=1.0", *a.set]).config.task      # tolerance 1 m: a new goal every hold_steps steps
    env0 = registry.get(cfg.family)(cfg).build({"batch_sizes": (N,)}).env
    tk, sp = env0.task, env0.task.spec
    keys, o = {}, 0                                                         # the fields' columns
    for k, shape in tk.obs_keys:
        w = int(np.prod(shape))
        keys[k] = slice(o, o + w)
        o += w
    aq = tk.spec.consts(tk)["L"]["obj_q"]
    A = 0.5 * jax.random.normal(jax.random.PRNGKey(1), (T, N, tk.nu))
    B0 = tk.obs_dim                                                         # task.act_hist, obs_lag: inputs after the task's

    def roll(**kw):
        env = HandEnv(tk, dataclasses.replace(cfg, **kw, memory=0))

        def body(s, u):
            lagged = jnp.concatenate([u[None], past(s)], 0) if cfg.delay_act else u[None]
            s2 = env.batch_step(s, u)
            t = jnp.stack([tk.targets(s.ts, env.applied(x)) for x in lagged])
            po, co = env.policy_obs(s)[0], env.critic_obs(s)
            return s2, dict(seen=po[:, :B0], extra=po[:, B0:], cextra=co[:, B0:], true=tk.obs(s.ts), critic=co[:, :B0],
                            pose=s.ts.qpos[:, aq:aq + 7], tgt=s2.ts.aux["tgt"], cand=t, act=u)

        def past(s):                                                        # the queue's older actions, as the step sees them
            q = s.ts.aux["lq_act"] if env.late else jnp.zeros((N, cfg.delay_act + 1, tk.nu))
            return jnp.swapaxes(q[:, :-1], 0, 1)
        s = env.batch_reset(jax.random.PRNGKey(0), N)
        s2, out = jax.jit(lambda s, A: jax.lax.scan(body, s, A))(s, A)
        return env, s, s2, {k: np.asarray(v, np.float64) for k, v in out.items()}
    res = {}
    # ---- lags
    env, s, s2, r = roll(noise_obj_pos=0.0, noise_obj_rot=0.0)
    obj = [k for k in ("object_rot", "keypoints_rel_palm", "keypoints_rel_goal")]
    robot = np.ones(r["seen"].shape[-1], bool)
    for k in obj:
        robot[keys[k]] = False
    hist_obs, hist_obj, hist_act = np.zeros(cfg.delay_obs + 1), np.zeros(cfg.delay_obj + 1), np.zeros(cfg.delay_act + 1)
    bad_obs = bad_obj = bad_act = 0
    quat = r["pose"][..., 3:] / np.linalg.norm(r["pose"][..., 3:], axis=-1, keepdims=True)
    W = np.arange(N)
    for t in range(T):
        e = np.stack([np.abs(r["seen"][t] - r["true"][max(t - l, 0)])[:, robot].max(-1) for l in range(cfg.delay_obs + 1)])
        l1 = e.argmin(0)
        bad_obs += int((e.min(0) > 1e-5).sum())
        t1 = np.maximum(t - l1, 0)
        palm = r["true"][t1, W][:, keys["palm_pos"]]
        sr = r["seen"][t][:, keys["object_rot"]][:, [3, 0, 1, 2]]
        sp_ = r["seen"][t][:, keys["keypoints_rel_palm"]].reshape(N, 4, 3).mean(1) + palm      # the keypoints' mean is the centre
        e = np.stack([np.maximum(np.abs(sr - quat[np.maximum(t1 - l, 0), W]).max(-1),
                                 np.abs(sp_ - r["pose"][np.maximum(t1 - l, 0), W, :3]).max(-1)) for l in range(cfg.delay_obj + 1)])
        l2 = e.argmin(0)
        bad_obj += int((e.min(0) > 1e-5).sum())
        e = np.abs(r["cand"][t] - r["tgt"][t]).max(-1)
        l0 = e.argmin(0)
        bad_act += int((e.min(0) > 1e-5).sum())
        if t >= 12:
            hist_obs += np.bincount(l1, minlength=len(hist_obs))
            hist_act += np.bincount(l0, minlength=len(hist_act))
            moved = np.abs(quat[t1, W] - quat[np.maximum(t1 - cfg.delay_obj, 0), W]).max(-1) > 1e-3   # else the lag does not show
            hist_obj += np.bincount(l2[moved], minlength=len(hist_obj))
    sh = lambda h: (h / max(h.sum(), 1)).round(3).tolist()
    # ---- task.act_hist, obs_lag: the history against the actions sent, the delays against the lags found above
    K, nl = cfg.act_hist, {"none": 0, "all": 3, "pose": 1}[cfg.obs_lag]
    if K or nl:
        A_np, ex, e_h, e_l = np.asarray(A, np.float64), r["extra"], 0.0, 0
        for t in range(T):
            if K:
                want = np.stack([np.clip(A_np[t - 1 - j], -1, 1) if t - 1 - j >= 0 else np.zeros((N, tk.nu)) for j in range(K)], 1)
                e_h = max(e_h, float(np.abs(ex[t][:, :K * tk.nu] - want.reshape(N, -1)).max()))
        res["extras"] = dict(hist_err=e_h, extra_critic_equal=float(np.abs(r["extra"] - r["cextra"]).max()), n_lag=nl)
        if nl:                                                              # recompute the lags the way the step finds them
            L0, L1, L2, OKP = [], [], [], []
            for t in range(T):
                e = np.stack([np.abs(r["seen"][t] - r["true"][max(t - l, 0)])[:, robot].max(-1) for l in range(cfg.delay_obs + 1)])
                l1 = e.argmin(0); t1 = np.maximum(t - l1, 0)
                sr = r["seen"][t][:, keys["object_rot"]][:, [3, 0, 1, 2]]
                palm = r["true"][t1, W][:, keys["palm_pos"]]
                sp_ = r["seen"][t][:, keys["keypoints_rel_palm"]].reshape(N, 4, 3).mean(1) + palm
                e2 = np.stack([np.maximum(np.abs(sr - quat[np.maximum(t1 - l, 0), W]).max(-1),
                                          np.abs(sp_ - r["pose"][np.maximum(t1 - l, 0), W, :3]).max(-1)) for l in range(cfg.delay_obj + 1)])
                l0 = np.abs(r["cand"][t] - r["tgt"][t]).max(-1).argmin(0)
                moved = np.abs(quat[t1, W] - quat[np.maximum(t1 - cfg.delay_obj, 0), W]).max(-1) > 1e-3
                L0.append(l0); L1.append(l1); L2.append(np.where(moved & (t >= 12), e2.argmin(0), -1))
                claim = np.rint(ex[t][:, K * tk.nu + nl - 1] * (cfg.delay_obs + cfg.delay_obj)).astype(int) - l1
                inr = (claim >= 0) & (claim <= cfg.delay_obj)                 # the pose shown is the true one of the claimed age
                OKP.append(np.where(inr, e2[np.clip(claim, 0, cfg.delay_obj), W] < 1e-5, False)[None] if t >= 12 else np.ones((1, N), bool))
            L0, L1, L2 = np.array(L0), np.array(L1), np.array(L2)
            age = ex[:, :, K * tk.nu + nl - 1] * (cfg.delay_obs + cfg.delay_obj)
            ok_p = L2 >= 0
            res["extras"].update(pose_age_argmin_match=float((np.abs(age - (L1 + L2))[ok_p] < 1e-3).mean()), pose_rows=int(ok_p.sum()),
                                 pose_age_match=float(np.concatenate(OKP).mean()))
            if nl == 3:
                res["extras"].update(act_lag_match=float((np.abs(ex[:, :, K * tk.nu] * cfg.delay_act - L0)[12:] < 1e-3).mean()),
                                     obs_lag_match=float((np.abs(ex[:, :, K * tk.nu + 1] * cfg.delay_obs - L1)[12:] < 1e-3).mean()))
    res["lags"] = dict(unmatched_obs=bad_obs, unmatched_obj=bad_obj, unmatched_act=bad_act, share_obs=sh(hist_obs),
                       share_obj=sh(hist_obj), share_act=sh(hist_act), moving_rows=int(hist_obj.sum()),
                       critic_true=float(np.abs(r["critic"] - r["true"]).max()))
    # ---- noise
    _, _, _, r = roll(delay_act=0, delay_obs=0, delay_obj=0)
    quat = r["pose"][..., 3:] / np.linalg.norm(r["pose"][..., 3:], axis=-1, keepdims=True)
    d = r["seen"][..., keys["keypoints_rel_palm"]].reshape(T, N, 4, 3).mean(2) + r["true"][..., keys["palm_pos"]] - r["pose"][..., :3]
    dot = np.abs((r["seen"][..., keys["object_rot"]][..., [3, 0, 1, 2]] * quat).sum(-1))
    ang = np.degrees(2 * np.arccos(np.clip(dot, 0, 1)))
    c = np.corrcoef(d[:-1].ravel(), d[1:].ravel())[0, 1]
    res["noise"] = dict(pos_std=d.std((0, 1)).round(5).tolist(), pos_mean=d.mean((0, 1)).round(5).tolist(),
                        step_to_step_corr=float(round(c, 4)), rot_max_deg=float(ang.max().round(3)),
                        rot_mean_deg=float(ang.mean().round(3)), robot_fields=float(np.abs(r["seen"] - r["true"])[..., robot].max()))
    # ---- everything together
    env, s, s2, r = roll()
    back = env.restore(env.compact(s2))
    o1, o2 = np.asarray(env.policy_obs(s2)[0]), np.asarray(env.policy_obs(back)[0])
    e = np.abs(o1 - o2) / np.maximum(np.abs(o1), 1.0)

    def ret(A):
        s_, r_ = jax.lax.scan(lambda s, u: (lambda z: (z, (env.reward(s, z, u)[0], env.policy_obs(z)[0])))(env.batch_step(s, u)), s, A)
        return jnp.sum(jnp.where(jnp.isfinite(r_[0]), r_[0], 0.0)) + 1e-3 * jnp.sum(r_[1])
    g = np.asarray(jax.jit(jax.grad(ret))(A[:16]))
    res["all"] = dict(replay_err=float(e.max()), seen_finite=bool(np.isfinite(r["seen"]).all()), grad_finite=float(np.isfinite(g).mean()),
                      grad_zero_share=float((g == 0).mean()))
    L, no = res["lags"], res["noise"]
    flat = lambda h, n: max(abs(x * len(h) - 1) for x in h) / np.sqrt((len(h) - 1) / n)       # worst bin, standard errors
    rows = (T - 12) * N
    ok = (L["unmatched_obs"] == L["unmatched_obj"] == L["unmatched_act"] == 0 and L["critic_true"] == 0
          and flat(L["share_obs"], rows) < 4 and flat(L["share_act"], rows) < 4 and flat(L["share_obj"], L["moving_rows"]) < 4
          and all(abs(x / cfg.noise_obj_pos - 1) < 0.05 for x in no["pos_std"]) and abs(no["step_to_step_corr"]) < 0.05
          and no["rot_max_deg"] < cfg.noise_obj_rot + 0.05 and abs(no["rot_mean_deg"] / cfg.noise_obj_rot - 0.5) < 0.03
          and no["robot_fields"] < 1e-5 and res["all"]["replay_err"] < 2e-3 and res["all"]["seen_finite"]
          and res["all"]["grad_finite"] == 1.0)
    if "extras" in res:
        X = res["extras"]
        ok = ok and X["hist_err"] < 1e-5 and X["extra_critic_equal"] < 1e-6 and all(
            X.get(k, 1.0) > 0.98 for k in ("pose_age_match", "act_lag_match", "obs_lag_match"))
    for k, v in res.items():
        print(json.dumps({"check": k, **v}), flush=True)
    print(json.dumps({"check": "delay", "pass": bool(ok)}), flush=True)


if __name__ == "__main__":
    main()
