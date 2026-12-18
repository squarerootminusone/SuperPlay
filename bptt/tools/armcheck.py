"""Check of task.arm_d, arm_ff and p2p_rot_tol.
  caps:  at full command every arm target moves by its own arm_d per step (or d_arm on every joint)
  ff:    the servo's command against the formula in numpy, with the model's own gains; and each of joints 1, 2, 4, 6 moving
         at half its limit for 0.6 s in the simulator: the time the angle trails the target by, with and without arm_ff
  angle: tools put at their goals, turned about the handle by less and by more than p2p_rot_tol: only the first count

  python tools/armcheck.py configs/p2p_tools.toml [--set task.x=y ...]
"""
import argparse
import dataclasses
import json

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--set", nargs="+", default=[])
    a = ap.parse_args()
    import jax
    import jax.numpy as jnp
    import mujoco
    from nablapo.config import resolve
    from nablapo.core.trainer import jax_setup
    from nablapo.tasks import registry
    jax_setup()
    cfg = resolve(a.config, list(a.set)).config.task
    assert cfg.arm_ff > 0 and cfg.p2p_rot_tol > 0
    N = 64
    env = registry.get(cfg.family)(cfg).build({"batch_sizes": (N,)}).env
    tk = env.task
    sp, m = tk.spec, tk.original
    c = sp.consts(tk)
    L, lo, hi = c["L"], np.asarray(c["lo"]), np.asarray(c["hi"])
    act = np.asarray(L["base_act"])
    J = m.actuator_trnid[act, 0]
    kp, kd = m.actuator_gainprm[act, 0], -m.actuator_biasprm[act, 2]
    want = np.array([float(x) for x in cfg.arm_d.split(",")] if cfg.arm_d else [cfg.d_arm] * len(act))  # one d_arm: every joint
    out, ok = {}, {}
    ts = env.batch_reset(jax.random.PRNGKey(0), N).ts
    t0 = np.asarray(ts.aux["tgt"], np.float64)
    # ---- caps, command
    t1 = np.asarray(tk.targets(ts, jnp.ones((N, tk.nu))), np.float64)
    moved = (t1 - t0)[:, act]
    free = t0[:, act] + want < hi[act]
    ok["caps"] = bool(np.abs(moved - want)[free].max() < 1e-6 and free.mean() > 0.9)
    u = 2 * jax.random.uniform(jax.random.PRNGKey(1), (N, tk.nu)) - 1
    t2 = tk.targets(ts, u)
    cmd, t2 = np.asarray(tk.command(ts, t2, u), np.float64), np.asarray(t2, np.float64)
    ref = t2.copy()
    ref[:, act] = np.clip(t2[:, act] + cfg.arm_ff * kd / kp * (t2 - t0)[:, act] / cfg.control_dt, lo[act], hi[act])
    ok["command"] = bool(np.abs(cmd - ref).max() < 1e-5)
    out["names"] = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, int(j)) for j in J]
    out["rad_s"] = (want / cfg.control_dt).round(3).tolist()
    # ---- lag of a moving joint
    q = jnp.broadcast_to(jnp.asarray(c["pose0"]), ts.qpos.shape)
    oq = L["obj_q"]
    q = q.at[:, oq:oq + 7].set(ts.qpos[:1, oq:oq + 7]).at[:, oq].set(0.1).at[:, oq + 1].set(0.18)
    q = q.at[:, oq + 2].add(0.0)
    tgt = jnp.clip(q @ jnp.asarray(c["read"]).T, jnp.asarray(lo), jnp.asarray(hi))
    s0 = tk._attach(ts._replace(qpos=q, qvel=0 * ts.qvel, aux={**ts.aux, "tgt": tgt}))
    still = np.zeros(tk.nu, np.float32)
    fabs = np.asarray(c["fabs"])
    still[fabs] = 2 * (np.asarray(tgt[0])[fabs] - lo[fabs]) / (hi - lo)[fabs] - 1
    A = np.tile(still, (30, N, 1))
    js = [0, 1, 3, 5]
    for i, j in enumerate(js):
        A[:, 2 * i, act[j]], A[:, 2 * i + 1, act[j]] = 0.5, -0.5
    trail = {}
    for ff in (0.0, cfg.arm_ff):
        sp.cfg = dataclasses.replace(cfg, arm_ff=ff)
        Q, U = jax.jit(lambda s: jax.lax.scan(lambda s, x: (lambda s2: (s2, (s2.qpos, s2.aux["tgt"])))(tk.step(s, x)), s, jnp.asarray(A))[1])(s0)
        Q, U = np.asarray(Q), np.asarray(U)
        trail[ff] = [float(np.mean([(sg * (U[25:, b, act[j]] - Q[25:, b, m.jnt_qposadr[J[j]]])).mean() / (0.5 * want[j] / cfg.control_dt)
                                    for b, sg in ((2 * i, 1), (2 * i + 1, -1))])) for i, j in enumerate(js)]
    sp.cfg = cfg
    out["trail_ms"] = {str(k): [round(1000 * x, 1) for x in v] for k, v in trail.items()}
    out["trail_ms_expected"] = {str(ff): [round(float(1000 * (1 - ff) * kd[j] / kp[j]), 1) for j in js] for ff in trail}
    ok["lag"] = bool(all(abs(trail[cfg.arm_ff][i]) < 0.5 * trail[0.0][i] for i in range(4)))
    # ---- angle limit
    gR = np.asarray(ts.aux["goal_R"], np.float64).reshape(N, 3, 3)
    near = {}
    for d in (0.0, cfg.p2p_rot_tol - 2, cfg.p2p_rot_tol + 2, 40.0):
        x = np.radians(d)
        R = gR @ np.array([[1, 0, 0], [0, np.cos(x), -np.sin(x)], [0, np.sin(x), np.cos(x)]])
        qq = np.zeros((N, 4))
        for i in range(N):
            mujoco.mju_mat2Quat(qq[i], R[i].ravel())
        s = tk._attach(ts._replace(qpos=ts.qpos.at[:, oq:oq + 3].set(ts.aux["goal_pos"]).at[:, oq + 3:oq + 7].set(jnp.asarray(qq, jnp.float32)),
                                   aux={**ts.aux, "near": jnp.zeros(N), "tol": jnp.full(N, 0.02)}))
        n1 = np.asarray(sp.after(tk, s, s.aux["tgt"], s.aux["tipc"])["near"])
        r = np.asarray(tk.reward(s, jnp.zeros((N, tk.nu)), s)[1]["near"]) / cfg.w_near
        kmax = float(np.asarray(sp.errors(tk, s, tk.frames(s))[1]).max())
        near[d] = (float(n1.mean()), float(r.mean()), round(100 * kmax, 2))
        assert kmax <= 0.03, "this turn fails the keypoint test by itself"
    out["angle_deg: counted, paid, farthest keypoint cm"] = {str(k): v for k, v in near.items()}
    ok["angle"] = all(v[:2] == ((1.0, 1.0) if d < cfg.p2p_rot_tol else (0.0, 0.0)) for d, v in near.items())
    print(json.dumps({"check": "arm", "pass": all(ok.values()), **ok, **out}), flush=True)


if __name__ == "__main__":
    main()
