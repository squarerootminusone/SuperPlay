"""Check of task.w_vib (the vibration penalty) and the sizes to set its scale.
 1. velocities: the 12 points' velocities (HandPlay.point_vel) against the finite difference of their positions over a
    control step, on worlds stepped with random actions (an angular velocity in the wrong frame shows here);
 2. smooth vs jitter: the tool lifted 40 cm and moved 50 cm away from hand and table, given a steady linear and
    angular velocity, flies smoothly (gravity only): both measures must stay far below vib_scale; with an alternating
    kick of +-5 cm/s on its velocity at every step they must be large;
 3. the gradient of the penalty over 3 steps with respect to the actions must be finite;
 4. sizes on a trained policy's recording (REC, tools/record.py rollout, first 20 s, tool lifted): median, p90, p99 of
    both measures, from which vib_scale is set.
  python tools/vibcheck.py configs/p2p_tools.toml REC_DIR"""
import json
import sys
from pathlib import Path

import numpy as np

N = 128


def quat_R(q):
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
                     np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
                     np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)], -2)


def measures(dv, prev):
    jerk = np.mean(np.linalg.norm(dv - prev, axis=-1), -1)
    rev = np.mean(np.sqrt(np.maximum(-np.sum(dv * prev, -1), 0.0)), -1)
    return jerk, rev


def main():
    import jax
    import jax.numpy as jnp
    from nablapo.config import resolve
    from nablapo.core.trainer import jax_setup
    from nablapo.tasks import registry
    jax_setup()
    out, ok = {}, True
    cfg = resolve(sys.argv[1], ["task.w_vib=1.0", "task.vib_ramp=", "task.push_force=0", "task.push_torque=0"]).config.task   # no pushes in free flight
    env = registry.get(cfg.family)(cfg).build({"batch_sizes": (N,)}).env
    tk = env.task; sp = tk.spec; L = sp.consts(tk)["L"]; aq, av = L["obj_q"], L["obj_v"]
    step = jax.jit(env.batch_step)
    pv = jax.jit(lambda s: sp.point_vel(tk, s))

    def ppos(s):
        F = tk.frames(s); p, R = sp.obj_pose(tk, F)
        v = sp.point_vel(tk, s)                                   # for r: positions = p + R k, k from the same r
        pool = sp.consts(tk)["pool"]
        r = 0.5 * 0.04 * jnp.asarray(pool["scale"])[s.aux["oid"].astype(jnp.int32), 0]
        K = np.concatenate([np.eye(3), -np.eye(3)]).astype(np.float32)
        k = r[:, None, None] * jnp.asarray(np.concatenate([K, 0.5 * K]))[None]
        return p[:, None, :] + jnp.einsum("bij,bkj->bki", R, k)
    ppos = jax.jit(ppos)
    # 1. velocities against finite differences, in free flight (no contact: no jumps within a step), random spin
    s0 = env.batch_reset(jax.random.PRNGKey(1), N)
    q = s0.ts.qpos.at[:, aq + 2].add(0.40).at[:, aq].add(0.50)
    wr = 2.0 * jax.random.normal(jax.random.PRNGKey(3), (N, 3))
    v = jnp.zeros_like(s0.ts.qvel).at[:, av].set(0.3).at[:, av + 3:av + 6].set(wr)
    u = jnp.zeros((N, env.action_dim))
    s = s0._replace(ts=tk._attach(s0.ts._replace(qpos=q, qvel=v)))

    def pv_world(st):                                 # the alternative: angular velocity in the world frame
        F = tk.frames(st); _, R = sp.obj_pose(tk, F)
        pool = sp.consts(tk)["pool"]
        r = 0.5 * 0.04 * jnp.asarray(pool["scale"])[st.aux["oid"].astype(jnp.int32), 0]
        K = np.concatenate([np.eye(3), -np.eye(3)]).astype(np.float32)
        k = jnp.einsum("bij,bkj->bki", R, r[:, None, None] * jnp.asarray(np.concatenate([K, 0.5 * K]))[None])
        return st.qvel[:, None, av:av + 3] + jnp.cross(jnp.broadcast_to(st.qvel[:, None, av + 3:av + 6], k.shape), k)
    pv_world = jax.jit(pv_world)
    el, ew = [], []
    for k in range(6):
        s2 = step(s, u)
        fd = (np.asarray(ppos(s2.ts)) - np.asarray(ppos(s.ts))) / cfg.control_dt
        n_ = np.linalg.norm(fd, axis=-1) + 1e-9
        el.append(np.linalg.norm(fd - 0.5 * (np.asarray(pv(s.ts)) + np.asarray(pv(s2.ts))), axis=-1) / n_)
        ew.append(np.linalg.norm(fd - 0.5 * (np.asarray(pv_world(s.ts)) + np.asarray(pv_world(s2.ts))), axis=-1) / n_)
        s = s2
    out["vel_rel_err_local"] = round(float(np.median(np.concatenate(el))), 4)
    out["vel_rel_err_world"] = round(float(np.median(np.concatenate(ew))), 4)
    ok &= out["vel_rel_err_local"] < 0.1 and out["vel_rel_err_local"] < 0.5 * out["vel_rel_err_world"]   # tumbling: midpoint error
    # 2. smooth flight vs jitter
    for name, kick in (("smooth", 0.0), ("jitter", 0.05)):
        s = s0._replace(ts=tk._attach(s0.ts._replace(qpos=q, qvel=v)))
        xs = []
        for t in range(8):
            if kick:
                s = s._replace(ts=s.ts._replace(qvel=s.ts.qvel.at[:, av].add(kick * (-1) ** t)))
            s2 = step(s, u)
            _, terms = tk.reward(s2.ts, u, s.ts)
            if t >= 3:
                xs.append(-np.asarray(terms["vib"]))
            s = s2
        out[f"pen_{name}"] = round(float(np.mean(xs)), 5)
    ok &= out["pen_smooth"] < 0.05 and out["pen_jitter"] > 20 * max(out["pen_smooth"], 1e-3)   # (scale = vib_scale's default)
    # 3. gradient
    s = env.batch_reset(jax.random.PRNGKey(2), N)
    for k in range(5):
        s = step(s, jax.random.uniform(jax.random.PRNGKey(50 + k), (N, env.action_dim), minval=-1, maxval=1))

    def f(a):
        x, tot = s, 0.0
        for t in range(3):
            x2 = env.batch_step(x, a[t]); _, terms = tk.reward(x2.ts, a[t], x.ts); tot = tot + jnp.sum(terms["vib"]); x = x2
        return tot
    g = jax.grad(f)(jax.random.uniform(jax.random.PRNGKey(9), (3, N, env.action_dim), minval=-1, maxval=1))
    out["grad_finite"] = bool(np.isfinite(np.asarray(g)).all()); ok &= out["grad_finite"]
    # 4. sizes on a recording
    if len(sys.argv) > 2:
        import mujoco
        from handplay import p2p_objects
        d = Path(sys.argv[2]); z = np.load(d / "record.npz"); meta = json.loads((d / "record.json").read_text())
        m = mujoco.MjModel.from_binary_path(str(d / "model.mjb"))
        j = [i for i in range(m.njnt) if m.jnt_type[i] == 0][0]; qa, da = int(m.jnt_qposadr[j]), int(m.jnt_dofadr[j])
        rc = resolve(Path(meta["run"]) / "config.resolved.toml").config.task
        P = p2p_objects.pool(per_type=rc.obj_per_type, cylinders=rc.obj_cyl,
                             types=p2p_objects.TYPES if rc.obj_cuboids else p2p_objects.P2P_TYPES)
        oid = np.array([e["oid"] for e in meta["episodes"]]).astype(int)
        r = 0.5 * 0.04 * np.asarray(P["scale"])[oid, 0]
        T = 1000; Q = z["qpos"][:T + 1]; V = z["qvel"][:T + 1]
        Rm = quat_R(Q[:, :, qa + 3:qa + 7]); K = np.concatenate([np.eye(3), -np.eye(3)]); K = np.concatenate([K, 0.5 * K])
        kk = r[None, :, None, None] * K[None, None]
        w = V[:, :, da + 3:da + 6]
        vk = V[:, :, None, da:da + 3] + np.einsum("tbij,tbkj->tbki", Rm, np.cross(w[:, :, None, :], kk))
        dv = np.diff(vk, axis=0)
        jerk, rev = measures(dv[1:], dv[:-1])
        zz = Q[2:, :, qa + 2]; lifted = zz > Q[0, :, qa + 2][None] + 0.03
        for nm, x in (("jerk", jerk), ("reversal", rev)):
            sel = x[lifted]
            out[f"rec_{nm}"] = {p: round(float(np.percentile(sel, p)), 5) for p in (50, 90, 99)}
        out["rec_lifted_steps"] = int(lifted.sum())
    print(json.dumps({"check": "vib", "pass": bool(ok), **out}))
    sys.exit(0 if ok else 1)


main()
