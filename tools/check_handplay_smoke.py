"""Checks of the handplay task before any training. Prints one JSON line per check and writes them to --out.

  python tools/check_handplay_smoke.py configs/bptt.toml --out DIR [--checks geom,mujoco,speed,script,grad,guards] [--set task.x=v ...]

geom    the scene at reset: palm direction, heights, contacts
mujoco  the engine against MuJoCo C on the same model: random actions from the same starts, state differences
speed   control steps per second forward (several batch sizes) and one backward pass of a 16-step window
script  an open-loop grasp (lower, close, lift): how many cubes leave the table; its states feed the gradient check
grad    the exact gradient of a window's return with respect to the actions against central differences along random
        directions, at free-space states and at grasp states
guards  JAX safety checks: transfer_guard_device_to_host="disallow" during rollout+grad and debug_key_reuse=True
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--out", required=True)
    ap.add_argument("--checks", default="geom,mujoco,speed,script,grad,guards")
    ap.add_argument("--set", nargs="+", default=[])
    ap.add_argument("--envs", type=int, nargs="+", default=[1024, 4096], help="batch sizes of the forward speed check")
    a = ap.parse_args()
    import jax
    import jax.numpy as jnp
    from nablapo.config import resolve
    from nablapo.core.trainer import jax_setup
    from nablapo.tasks import registry
    jax_setup()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "smoke.jsonl", "a")

    def emit(name, **kw):
        rec = {"check": name, **kw}
        print(json.dumps(rec), flush=True)
        logf.write(json.dumps(rec) + "\n")
        logf.flush()

    res = resolve(a.config, list(a.set))
    task = registry.get(res.config.task.family)(res.config.task)
    t0 = time.time()
    env = task.build({"batch_sizes": (64,)}).env
    tk, sp = env.task, env.task.spec
    c = sp.consts(tk)
    L = c["L"]
    emit("build", seconds=round(time.time() - t0, 1), nq=tk.nq, nv=tk.nv, nu=tk.nu, npair=int(tk.model.npair),
         nbody=[int(tk.original.nbody), int(tk.model.nbody)],
         obs_dim=tk.obs_dim, iterations=tk.iterations, n_sub=tk.n_sub, time_limit=tk.time_limit,
         info={k: str(v) for k, v in tk.info.items() if k in ("engine", "version", "arch", "maxcon", "nefc",
                                                                "com_words", "com_layout")},
         sizes=None if c["sizes"] is None else np.round(c["sizes"], 4).tolist())
    checks = a.checks.split(",")
    key = jax.random.PRNGKey(0)
    names = L["names"]
    act = lambda **kw: np.array([next((v for k, v in kw.items() if k in n), 0.0) for n in names], np.float32)

    def frames_stats(s):
        F = tk.frames(s.ts)
        op, _ = sp.obj_pose(tk, F)
        tips = sp.tips(tk, F)
        palm = F.site_xpos(L["palm_site"])
        return op, tips, palm

    if "geom" in checks:
        s = env.batch_reset(key, 64)
        op, tips, palm = (np.asarray(x) for x in jax.jit(frames_stats)(s))
        o, _ = env.policy_obs(s)
        emit("geom", palm_site_at_rest=c["site0"].tolist(), palm_normal_axes=np.round(c["palm_normal"], 3).tolist(),
             cube_z=[float(op[:, 2].min()), float(op[:, 2].max())], palm_z=[float(palm[:, 2].min()),
             float(palm[:, 2].max())], tip_z=[float(tips[..., 2].min()), float(tips[..., 2].max())],
             tip_x_minus_palm_x=float((tips[..., 0] - palm[:, None, 0]).mean()),
             palm_minus_cube_xy=float(np.abs(palm[:, :2] - op[:, :2]).max()), obs_finite=bool(np.isfinite(o).all()),
             obs_absmax=float(np.abs(o).max()), joints=L["joint_names"], actuators=names, arm_home=c["home"],
             rest_z=c["rest_z"])

    def rollout(s, A):
        def body(s, u):
            s2 = env.batch_step(s, u)
            r, _ = env.reward(s, s2, u)
            return s2, (r, s2.ts.aux["tipc"].sum(-1), s2.ts.qpos[:, L["obj_q"] + 2])
        return jax.lax.scan(body, s, A)

    if "mujoco" in checks:
        import mujoco
        n, T = (8 if c["models"] is None else 4 * len(c["models"])), 50
        s = env.batch_reset(jax.random.fold_in(key, 1), n)
        A = 0.5 * jax.random.normal(jax.random.fold_in(key, 2), (T, n, tk.nu))
        m = tk.original
        def _step_and_ctrl(s, u):
            s2 = env.batch_step(s, u)
            app = env.applied(u)
            if env.late and env.cfg.delay_act > 0:
                app = s2.ts.aux["lq_act"][:, 0]
            return s2, tk.command(s.ts, s2.ts.aux["tgt"], app)
        step = jax.jit(_step_and_ctrl)
        # several sizes: each world against the copy of the model with its box; the differences per size
        oid = np.zeros(n, int) if "oid" not in s.ts.aux else np.asarray(s.ts.aux["oid"]).astype(int)
        if c["pool"] is not None:                      # Play2Perfect's objects: each world's own MuJoCo copy
            from handplay import scene as _scene
            ms = [_scene.p2p_model(m, c["pool"]["P"], int(k)) for k in oid]
        else:
            ms = [m] * n if c["models"] is None else [c["models"][k] for k in oid]
        datas = [mujoco.MjData(mi) for mi in ms]
        q0, v0 = np.array(s.ts.qpos, np.float64), np.array(s.ts.qvel, np.float64)
        for i, d in enumerate(datas):
            d.qpos[:], d.qvel[:] = q0[i], v0[i]
        rows = []
        for t in range(T):
            s2, tgt = step(s, A[t])
            u = np.asarray(tgt, np.float64)
            for i, d in enumerate(datas):
                d.ctrl[:] = u[i]
                mujoco.mj_step(ms[i], d, tk.n_sub)
            qe = np.asarray(s2.ts.qpos)
            qm = np.stack([d.qpos for d in datas])
            oq = L["obj_q"]
            if t in (0, 4, 19, 49):
                dpos = 1e3 * np.abs(qe[:, oq:oq + 3] - qm[:, oq:oq + 3]).max(1)
                rows.append({"step": t + 1, "cube_pos_diff_mm": float(dpos.max()),
                             "by_size_mm": [round(float(dpos[oid == k].max()), 4) for k in sorted(set(oid.tolist()))],
                             "hand_joint_diff_max": float(np.abs(qe[:, L["hand_q"]] - qm[:, L["hand_q"]]).max()),
                             "ncon_mujoco": float(np.mean([d.ncon for d in datas]))})
            s = s2
        emit("mujoco", rows=rows, note="engine (config iterations) against MuJoCo C (50 iterations), random actions")

    if "speed" in checks:
        rows = []
        for n in a.envs:
            s = env.batch_reset(jax.random.fold_in(key, 3), n)
            A = 0.3 * jax.random.normal(jax.random.fold_in(key, 4), (20, n, tk.nu))
            f = jax.jit(rollout)
            t0 = time.time()
            jax.block_until_ready(f(s, A))
            tc = time.time() - t0
            t0 = time.time()
            for _ in range(3):
                jax.block_until_ready(f(s, A))
            dt = (time.time() - t0) / 3
            rows.append({"envs": n, "compile_s": round(tc, 1), "control_steps_per_s": round(20 * n / dt)})
        n, H = 1024, 16
        s = env.batch_reset(jax.random.fold_in(key, 5), n)
        A = 0.3 * jax.random.normal(jax.random.fold_in(key, 6), (H, n, tk.nu))
        g = jax.jit(jax.grad(lambda A, s: rollout(s, A)[1][0].sum()))
        t0 = time.time()
        jax.block_until_ready(g(A, s))
        tc = time.time() - t0
        t0 = time.time()
        for _ in range(3):
            out_g = jax.block_until_ready(g(A, s))
        dt = (time.time() - t0) / 3
        mem = jax.devices()[0].memory_stats() or {}
        emit("speed", forward=rows, backward={"envs": n, "horizon": H, "compile_s": round(tc, 1),
             "window_s": round(dt, 3), "control_steps_per_s": round(H * n / dt), "grad_finite": bool(jnp.isfinite(out_g).all()),
             "peak_gb": round(mem.get("peak_bytes_in_use", 0) / 2 ** 30, 2)})

    grasp_state = None
    if "script" in checks or "grad" in checks:
        n = 256
        s = env.batch_reset(jax.random.fold_in(key, 7), n)
        flex = dict(FFJ3=1, MFJ3=1, RFJ3=1, LFJ3=1, FFJ0=1, MFJ0=1, RFJ0=1, LFJ0=1, THJ2=1, THJ1=1, THJ5=0.5)
        down, close, up = act(base_az=-1.0), act(**flex), act(base_az=1.0, **{k: 0.3 * v for k, v in flex.items()})
        best = None
        for n_down in (4, 6, 8):
            seq = [down] * n_down + [close] * 22 + [up] * 12 + [act()] * 10
            A = jnp.broadcast_to(jnp.asarray(np.stack(seq))[:, None, :], (len(seq), n, tk.nu))
            s_end, (r, tipc, z) = jax.jit(rollout)(s, A)
            z = np.asarray(z)
            row = {"down_steps": n_down, "lifted_frac": float((z[-1] > np.asarray(s.ts.aux["rest_z"]) + 0.03).mean()),
                   "cube_z_end_mean": float(z[-1].mean()), "tips_on_cube_after_close": float(np.asarray(tipc)[n_down + 21].mean()),
                   "reward_mean": float(np.asarray(r).mean())}
            if best is None or row["lifted_frac"] > best[0]["lifted_frac"]:
                best = (row, n_down)
                grasp_state = jax.jit(lambda s, A: rollout(s, A)[0])(s, A[:n_down + 22])
            if "script" in checks:
                emit("script", **row)

    if "grad" in checks:
        H, n = 8, 256

        def ret(A, s):
            return rollout(s, A)[1][0].sum(0)
        gfn = jax.jit(jax.grad(lambda A, s: ret(A, s).sum()))
        rfn = jax.jit(ret)
        for label, s in (("free space (reset states)", env.batch_reset(jax.random.fold_in(key, 8), n)),
                         ("grasp (after the scripted close)", grasp_state)):
            A = 0.2 * jax.random.normal(jax.random.fold_in(key, 9), (H, n, tk.nu))
            g = gfn(A, s)
            d = jax.random.normal(jax.random.fold_in(key, 10), A.shape)
            d = d / jnp.sqrt((d ** 2).sum((0, 2), keepdims=True))
            dd = np.asarray((g * d).sum((0, 2)))
            gn = np.asarray(jnp.sqrt((g ** 2).sum((0, 2))))
            rows = []
            for eps in (1e-3, 1e-2, 5e-2):
                fd = np.asarray((rfn(A + eps * d, s) - rfn(A - eps * d, s)) / (2 * eps))
                ok = np.isfinite(fd) & np.isfinite(dd)
                rel = np.abs(dd - fd)[ok] / (np.abs(fd[ok]) + 1e-6)
                rows.append({"eps": eps, "corr": float(np.corrcoef(dd[ok], fd[ok])[0, 1]),
                             "sign_agree": float((np.sign(dd[ok]) == np.sign(fd[ok])).mean()),
                             "rel_err_median": float(np.median(rel)), "rel_err_p90": float(np.percentile(rel, 90))})
            emit("grad", states=label, horizon=H, finite=bool(np.isfinite(gn).all()),
                 grad_norm_median=float(np.median(gn)), grad_norm_p99=float(np.percentile(gn, 99)),
                 grad_norm_max=float(gn.max()), rows=rows)

    if "guards" in checks:
        n, H = 64, 4
        s_g = env.batch_reset(jax.random.fold_in(key, 11), n)
        A_g = 0.2 * jax.random.normal(jax.random.fold_in(key, 12), (H, n, tk.nu))
        g_fn = jax.jit(jax.value_and_grad(lambda A, s: rollout(s, A)[1][0].sum()))
        val_w, grad_w = g_fn(A_g, s_g)  # compile outside the transfer guard
        jax.block_until_ready((val_w, grad_w))
        raised_tg = False
        with jax.transfer_guard_device_to_host("disallow"):
            val_g, grad_g = g_fn(A_g, s_g)
            try:
                float(val_g)
            except Exception:
                raised_tg = True
        assert raised_tg, "transfer_guard_device_to_host('disallow') did not fire on float()"
        raised_kr = False
        with jax.debug_key_reuse(True):
            tk_key = jax.random.key(99)
            _ = jax.random.normal(tk_key)
            try:
                _ = jax.random.normal(tk_key)
            except Exception:
                raised_kr = True
            s_kr = env.batch_reset(jax.random.key(100), n)
            jax.block_until_ready(g_fn(A_g, s_kr))
        assert raised_kr, "debug_key_reuse(True) did not fire on duplicate key use"
        emit("guards", transfer_guard="ok", debug_key_reuse="ok", grad_finite=bool(jnp.isfinite(grad_g).all()))
    emit("done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
