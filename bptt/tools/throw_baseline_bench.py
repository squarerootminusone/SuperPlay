"""Benchmark the zero-engine-change ball throw/catch baseline on NablaEngine (m28, DK_SPEC_PRED=0).

Measures on the actual Sharpa hand + iiwa 14 + tennis ball (r=33.5 mm, m=58 g, P2P arm/table/self_pairs/enclose):
  1. catch_scan:   issue-#6 style 1024-world line scan across a 2.5 m/s ball catch (secant slope vs adjoint mean)
  2. tunnel:       fraction of balls passing through the cupped Sharpa hand at 2, 3, 4 m/s
  3. throw_clamp:  throw-swing gradient accuracy (clamp_kv=1 vs 0) against central finite differences
  4. speed:        GH200 wall-clock ms for a 32-step remat BPTT fwd+bwd window at B=1024 and B=2048
  5. parity:       (when DK_FP64=1) MuJoCo C forward match + float64 central-FD gradcheck

Run one model configuration per process (jax_ffi holds one model per process).
"""
import argparse
import dataclasses
import json
import os
import time
from pathlib import Path

import numpy as np

R = 0.0335
MASS = 0.058
DT = 0.02
CUP = (0.4, 0.5, 0.8, 0.0)


def palm_up(scene):
    return np.diag([1.0, -1.0, -1.0]) @ scene.palm_down()


def fingers(m, L, cmd):
    u = np.zeros(m.nu)
    for i, n in enumerate(L["names"]):
        if "thumb" in n:
            u[i] = cmd[2] if n.endswith("CMC_FE") else cmd[3] if n.endswith(("MCP_FE", "IP")) else 0.0
        elif n.endswith("MCP_FE"):
            u[i] = cmd[0]
        elif n.endswith(("PIP", "DIP")):
            u[i] = cmd[1] * (1.0 if n.endswith("PIP") else 0.7)
    return np.clip(u, m.actuator_ctrlrange[:, 0], m.actuator_ctrlrange[:, 1])


def make_cup_state(m, L, scene, mujoco):
    """Palm-up arm pose + settled ball-in-cup state (also returns palm site position and holding ctrl)."""
    q = scene.pose0(m, L).astype(np.float64)
    a, ep, er = scene.arm_home(m, L, q, np.array([-0.05, 0.0, 0.30]), palm_up(scene))
    q[L["base_q"]] = a
    u = fingers(m, L, CUP)
    base_set = set(L["base_act"].tolist())
    for i, n in enumerate(L["names"]):
        j = int(m.actuator_trnid[i, 0])
        if i not in base_set and not n.startswith("pad"):
            q[m.jnt_qposadr[j]] = u[i]
    u[L["base_act"]] = (L["read"] @ q)[L["base_act"]]
    d = mujoco.MjData(m)
    d.qpos[:] = q
    d.ctrl[:] = u
    mujoco.mj_kinematics(m, d)
    palm_p = d.site_xpos[L["palm_site"]].copy()
    # settle ball in cupped hand for 0.6 s
    d.qpos[L["obj_q"]:L["obj_q"] + 7] = [palm_p[0], palm_p[1], palm_p[2] + R + 0.025, 1.0, 0.0, 0.0, 0.0]
    d.qvel[:] = 0.0
    n_settle = int(round(0.6 / m.opt.timestep))
    mujoco.mj_step(m, d, n_settle)
    q_hold = d.qpos.copy()
    v_hold = d.qvel.copy()
    # refresh palm_p at initial empty cup pose
    d.qpos[:] = q
    d.qvel[:] = 0.0
    mujoco.mj_kinematics(m, d)
    palm_p = d.site_xpos[L["palm_site"]].copy()
    return dict(q_cup=q, u_hold=u, palm_p=palm_p, q_hold=q_hold, v_hold=v_hold, ik_err=(float(ep), float(er)))


def scan_stats(L, g, span):
    L = np.asarray(L, np.float64)
    g = np.asarray(g, np.float64)
    B = len(L)
    sec = float((L[-1] - L[0]) / span)
    gmean = float(np.mean(g))
    un = np.diff(L) - 0.5 * (g[1:] + g[:-1]) * span / (B - 1)
    med = float(np.median(np.abs(un)))
    thr = max(50.0 * med, 1e-12)
    jump = np.abs(un) > thr
    tot = float(L[-1] - L[0])
    adj = float(tot - np.sum(un))
    jsum = float(np.sum(un[jump]))
    rel_err = float(abs(gmean - sec) / max(abs(sec), 1e-6))
    return dict(secant=sec, adj_mean=gmean, sign_ok=bool(np.sign(gmean) == np.sign(sec) or abs(sec) < 1e-4),
                rel_err=rel_err, delta_L=tot, adj_part=adj, n_jumps=int(jump.sum()), jump_part=jsum,
                rest_part=float(np.sum(un[~jump])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--cone", default="elliptic", choices=("pyramidal", "elliptic"))
    ap.add_argument("--impratio", type=float, default=5.0)
    ap.add_argument("--timestep", type=float, default=0.02 / 6)
    ap.add_argument("--obj_solimp", default="0,0.97,0.002,0.5,2")
    ap.add_argument("--obj_solref", default="0.02,1")
    ap.add_argument("--obj_solmix", type=float, default=10000.0)
    ap.add_argument("--clamp_kv", type=int, default=1)
    ap.add_argument("--iterations", type=int, default=10)
    ap.add_argument("--scan_B", type=int, default=1024)
    ap.add_argument("--skip_speed", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    fp64 = os.environ.get("DK_FP64", "0").strip() not in ("", "0")
    import jax
    if fp64:
        jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    import mujoco
    from handplay import scene
    from handplay.task import HandplayConfig, HandplayTask

    RD = jnp.float64 if fp64 else jnp.float32
    kw = dict(
        arm="iiwa14", hand="sharpa", arm_x=-0.8, arm_z=-0.53, arm_pose="p2p", arm_table=True, table="p2p",
        self_pairs="env", hand_shapes="enclose", mu_tip=1.0, mu_rest=0.5,
        arm_servo="p2p", arm_damping_ratio=0.8, arm_damping_joints=4, arm_torque="real",
        shape="sphere", half=R, mass=MASS, invweight="model",
        cone=a.cone, impratio=a.impratio, timestep=a.timestep, control_dt=DT,
        obj_solimp=a.obj_solimp, obj_solref=a.obj_solref, obj_solmix=a.obj_solmix,
        iterations=a.iterations, adj_clamp_kv=a.clamp_kv,
        goal_angle_min=0.0, goal_angle_max=180.0,
    )
    t_build0 = time.perf_counter()
    cfg = dataclasses.replace(HandplayConfig(), **kw)
    task = HandplayTask(cfg)
    env = task.make_env()
    tk = env.task
    c = tk.spec.consts(tk)
    L = c["L"]
    m0 = tk.original
    n_sub = int(tk.n_sub)
    build_s = time.perf_counter() - t_build0
    print(f"[{a.name}] built in {build_s:.1f}s | fp64={fp64} cone={a.cone} imp={a.impratio} "
          f"dt={m0.opt.timestep*1e3:.3f}ms x{n_sub} solimp={a.obj_solimp!r} solref={a.obj_solref!r} "
          f"clamp_kv={a.clamp_kv} npair={tk.model.npair}", flush=True)

    st = make_cup_state(m0, L, scene, mujoco)
    oq, ov = int(L["obj_q"]), int(L["obj_v"])
    com_w = int(tk._com_words)
    step_ck1 = tk._ffi.make_step(iterations=a.iterations, substeps=n_sub, clamp_kv=a.clamp_kv)
    step_ck0 = tk._ffi.make_step(iterations=a.iterations, substeps=n_sub, clamp_kv=0)

    out = dict(name=a.name, fp64=fp64, cone=a.cone, impratio=a.impratio, timestep_ms=float(m0.opt.timestep * 1e3),
               n_sub=n_sub, obj_solimp=a.obj_solimp, obj_solref=a.obj_solref, obj_solmix=a.obj_solmix,
               clamp_kv=a.clamp_kv, build_s=float(build_s), npair=int(tk.model.npair), ik_err=st["ik_err"])

    # ------------------------------------------------------------------ 1. Catch-onset line scan (issue #6 style)
    B = a.scan_B
    q_cup = jnp.tile(jnp.asarray(st["q_cup"], RD), (B, 1))
    u_hold = jnp.tile(jnp.asarray(st["u_hold"], RD), (B, 1))
    v_zero = jnp.zeros((B, m0.nv), RD)
    w_zero = jnp.zeros((B, m0.nv), RD)
    fr = jnp.ones((B,), RD)
    com = jnp.zeros((B, com_w), RD)
    palm_p = jnp.asarray(st["palm_p"], RD)
    span_d = 0.02  # 20 mm height sweep across impact phase

    def catch_roll(d):
        q = q_cup.at[:, oq].set(palm_p[0]).at[:, oq + 1].set(palm_p[1]).at[:, oq + 2].set(palm_p[2] + R + 0.045 + d)
        q = q.at[:, oq + 3].set(1.0).at[:, oq + 4:oq + 7].set(0.0)
        v = v_zero.at[:, ov + 2].set(-2.5)
        w = w_zero
        e = jnp.zeros((B,), RD)
        for _ in range(8):
            q, v, w = step_ck1(q, v, w, u_hold, fr, com)
            e = e + v[:, ov + 2] ** 2
        dist = jnp.linalg.norm(q[:, oq:oq + 3] - palm_p[None, :], axis=-1)
        return {"ball_vz": v[:, ov + 2], "ball_z": q[:, oq + 2], "sum_vz2": e, "palm_dist": dist}

    d_grid = jnp.linspace(0.0, span_d, B, dtype=RD)
    vals = jax.jit(catch_roll)(d_grid)
    scan_res = {}
    for k in ("ball_vz", "ball_z", "sum_vz2", "palm_dist"):
        g = jax.jit(jax.grad(lambda x, kk=k: catch_roll(x)[kk].sum()))(d_grid)
        s = scan_stats(vals[k], g, span_d)
        scan_res[k] = s
        print(f"  [catch_scan {k:10s}] sec={s['secant']:+9.4f} adj={s['adj_mean']:+9.4f} "
              f"rel={s['rel_err']:.3f} sign={s['sign_ok']} jumps={s['n_jumps']} "
              f"(adj={s['adj_part']:+.4f} jmp={s['jump_part']:+.4f})", flush=True)

    # Also control-input scan: vary vertical arm catching velocity command u_z over [0, 0.25] rad offset on joints 1,3
    span_a = 0.25
    d_mid = jnp.full((B,), 0.01, dtype=RD)
    arm_idx = L["base_act"]

    def catch_ctrl_roll(alpha):
        q = q_cup.at[:, oq].set(palm_p[0]).at[:, oq + 1].set(palm_p[1]).at[:, oq + 2].set(palm_p[2] + R + 0.045 + d_mid)
        q = q.at[:, oq + 3].set(1.0).at[:, oq + 4:oq + 7].set(0.0)
        v = v_zero.at[:, ov + 2].set(-2.5)
        w = w_zero
        u = u_hold.at[:, int(arm_idx[1])].add(alpha).at[:, int(arm_idx[3])].add(-alpha)
        for _ in range(8):
            q, v, w = step_ck1(q, v, w, u, fr, com)
        dist = jnp.linalg.norm(q[:, oq:oq + 3] - palm_p[None, :], axis=-1)
        return {"ball_vz": v[:, ov + 2], "palm_dist": dist}

    a_grid = jnp.linspace(0.0, span_a, B, dtype=RD)
    avals = jax.jit(catch_ctrl_roll)(a_grid)
    ctrl_scan = {}
    for k in ("ball_vz", "palm_dist"):
        g = jax.jit(jax.grad(lambda x, kk=k: catch_ctrl_roll(x)[kk].sum()))(a_grid)
        s = scan_stats(avals[k], g, span_a)
        ctrl_scan[k] = s
        print(f"  [ctrl_scan  {k:10s}] sec={s['secant']:+9.4f} adj={s['adj_mean']:+9.4f} "
              f"rel={s['rel_err']:.3f} sign={s['sign_ok']} jumps={s['n_jumps']}", flush=True)
    out["catch_scan"] = scan_res
    out["ctrl_scan"] = ctrl_scan

    # ------------------------------------------------------------------ 2. Tunneling check on actual Sharpa hand
    Bt = 128
    q_t0 = jnp.tile(jnp.asarray(st["q_cup"], RD), (Bt, 1))
    u_t0 = jnp.tile(jnp.asarray(st["u_hold"], RD), (Bt, 1))
    v_t0 = jnp.zeros((Bt, m0.nv), RD)
    w_t0 = jnp.zeros((Bt, m0.nv), RD)
    fr_t = jnp.ones((Bt,), RD)
    com_t = jnp.zeros((Bt, com_w), RD)

    @jax.jit
    def tunnel_roll(v_down):
        ph = jnp.linspace(0.0, 1.0, 64, dtype=RD)
        dz = jnp.concatenate([ph, ph]) * (v_down * m0.opt.timestep)
        dx = jnp.concatenate([jnp.full((64,), -0.005, RD), jnp.full((64,), 0.005, RD)])
        q = q_t0.at[:, oq].set(palm_p[0] + dx).at[:, oq + 1].set(palm_p[1]).at[:, oq + 2].set(palm_p[2] + R + 0.06 + dz)
        q = q.at[:, oq + 3].set(1.0).at[:, oq + 4:oq + 7].set(0.0)
        v = v_t0.at[:, ov + 2].set(-v_down)
        w = w_t0
        min_z = q[:, oq + 2]
        for _ in range(15):
            q, v, w = step_ck1(q, v, w, u_t0, fr_t, com_t)
            min_z = jnp.minimum(min_z, q[:, oq + 2])
        passed = min_z < (palm_p[2] - 0.025)
        return jnp.mean(passed.astype(RD)), jnp.min(min_z - palm_p[2])

    tun_res = {}
    for v0 in (2.0, 3.0, 4.0):
        frac, worst = tunnel_roll(RD(v0))
        tun_res[f"v{int(v0)}"] = dict(passed_frac=float(frac), min_dz_mm=float(worst * 1e3))
        print(f"  [tunnel v={v0:.0f}m/s] passed={float(frac):.3f} min_dz={float(worst*1e3):+.1f}mm", flush=True)
    out["tunnel"] = tun_res

    # ------------------------------------------------------------------ 3. Throw swing clamp_kv=1 vs 0 check
    # Fast upward toss command hitting arm torque limits; compare analytic grad vs central FD
    Bth = 16
    q_h0 = jnp.tile(jnp.asarray(st["q_hold"], RD), (Bth, 1))
    v_h0 = jnp.tile(jnp.asarray(st["v_hold"], RD), (Bth, 1))
    w_h0 = jnp.zeros((Bth, m0.nv), RD)
    fr_h = jnp.ones((Bth,), RD)
    com_h = jnp.zeros((Bth, com_w), RD)
    # aggressive upward command that saturates wrist/elbow torques
    u_toss = np.tile(st["u_hold"], (Bth, 1))
    rng = np.random.default_rng(7)
    u_toss[:, arm_idx] += rng.uniform(-0.8, 0.8, (Bth, len(arm_idx)))
    u_toss = np.clip(u_toss, m0.actuator_ctrlrange[:, 0], m0.actuator_ctrlrange[:, 1])
    u_toss_j = jnp.asarray(u_toss, RD)
    dirs = rng.standard_normal((4, m0.nu))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    eps_fd = 1e-6 if fp64 else 1e-3

    def throw_obj(u_in, stp):
        q, v, w = q_h0, v_h0, w_h0
        for _ in range(4):
            q, v, w = stp(q, v, w, u_in, fr_h, com_h)
        return (v[:, ov + 2] + 2.0 * q[:, oq + 2]).sum()

    f_eval = jax.jit(lambda u_in: throw_obj(u_in, step_ck1))
    g1 = np.asarray(jax.jit(jax.grad(lambda u_in: throw_obj(u_in, step_ck1)))(u_toss_j), np.float64)
    g0 = np.asarray(jax.jit(jax.grad(lambda u_in: throw_obj(u_in, step_ck0)))(u_toss_j), np.float64)
    e1, e0 = [], []
    for dv in dirs:
        dj = jnp.tile(jnp.asarray(dv, RD), (Bth, 1))
        fd = float(f_eval(u_toss_j + eps_fd * dj) - f_eval(u_toss_j - eps_fd * dj)) / (2.0 * eps_fd)
        p1 = float(np.sum(g1 * dv[None, :]))
        p0 = float(np.sum(g0 * dv[None, :]))
        e1.append(abs(p1 - fd) / max(abs(fd), 1e-6))
        e0.append(abs(p0 - fd) / max(abs(fd), 1e-6))
    out["throw_clamp"] = dict(clamp_kv1_rel_err=e1, clamp_kv0_rel_err=e0,
                              clamp_kv1_med=float(np.median(e1)), clamp_kv0_med=float(np.median(e0)))
    print(f"  [throw_clamp] clamp_kv=1 med_err={np.median(e1):.2e} max={np.max(e1):.2e} | "
          f"clamp_kv=0 med_err={np.median(e0):.2e} max={np.max(e0):.2e}", flush=True)

    # ------------------------------------------------------------------ 4. GPU wall-clock speed (32-step remat BPTT)
    if not fp64 and not a.skip_speed:
        speed_res = {}
        for Bs in (1024, 2048):
            qs = jnp.tile(jnp.asarray(st["q_hold"], RD), (Bs, 1))
            vs = jnp.tile(jnp.asarray(st["v_hold"], RD), (Bs, 1))
            # mix half hold + half catch-in-flight so contacts are representative
            qs = qs.at[:Bs // 2, oq].set(palm_p[0]).at[:Bs // 2, oq + 1].set(palm_p[1])
            qs = qs.at[:Bs // 2, oq + 2].set(palm_p[2] + R + 0.05)
            vs = vs.at[:Bs // 2, ov + 2].set(-2.5)
            ws = jnp.zeros((Bs, m0.nv), RD)
            us = jnp.tile(jnp.asarray(st["u_hold"], RD)[None, None, :], (32, Bs, 1))
            frs = jnp.ones((Bs,), RD)
            coms = jnp.zeros((Bs, com_w), RD)

            def bptt_loss(u_seq):
                @jax.checkpoint
                def body(carry, u_t):
                    q, v, w = carry
                    q2, v2, w2 = step_ck1(q, v, w, u_t, frs, coms)
                    rew = -jnp.sum((q2[:, oq:oq + 3] - palm_p[None, :]) ** 2, axis=-1)
                    return (q2, v2, w2), rew
                _, rews = jax.lax.scan(body, (qs, vs, ws), u_seq)
                return -jnp.mean(rews)

            vg = jax.jit(jax.value_and_grad(bptt_loss))
            for _ in range(3):
                lv, gu = vg(us)
                jax.block_until_ready(gu)
            ts = []
            for _ in range(10):
                t0 = time.perf_counter()
                lv, gu = vg(us)
                jax.block_until_ready(gu)
                ts.append((time.perf_counter() - t0) * 1e3)
            med_ms = float(np.median(ts))
            steps_per_s = float(Bs * 32 / (med_ms * 1e-3))
            speed_res[f"B{Bs}"] = dict(window32_ms=med_ms, min_ms=float(np.min(ts)), steps_per_s=steps_per_s)
            print(f"  [speed B={Bs:4d}] 32-step fwd+bwd = {med_ms:6.1f} ms ({steps_per_s/1e3:6.1f}k ctrl-steps/s)", flush=True)
        out["speed"] = speed_res

    # ------------------------------------------------------------------ 5. Float64 MuJoCo C forward parity
    if fp64:
        import copy as _copy
        m_ref = _copy.deepcopy(m0)
        m_ref.opt.iterations, m_ref.opt.tolerance = a.iterations, 1e-12
        d_ref = mujoco.MjData(m_ref)
        Bp = 8
        qp = np.tile(st["q_cup"], (Bp, 1))
        vp = np.zeros((Bp, m0.nv))
        for i in range(Bp):
            qp[i, oq:oq + 3] = st["palm_p"] + np.array([0.0, 0.0, R + 0.045 + 0.0025 * i])
            qp[i, oq + 3:oq + 7] = [1, 0, 0, 0]
            vp[i, ov + 2] = -2.5
        up = np.tile(st["u_hold"], (Bp, 1))
        wp = jnp.zeros((Bp, m0.nv), RD)
        frp = jnp.ones((Bp,), RD)
        comp = jnp.zeros((Bp, com_w), RD)
        q_e, v_e = jnp.asarray(qp, RD), jnp.asarray(vp, RD)
        q_m, v_m = qp.copy(), vp.copy()
        pos_errs, vel_errs = [], []
        for _ in range(8):
            q_e, v_e, _ = jax.jit(step_ck1)(q_e, v_e, wp, jnp.asarray(up, RD), frp, comp)
            for i in range(Bp):
                d_ref.qpos[:] = q_m[i]
                d_ref.qvel[:] = v_m[i]
                d_ref.qacc_warmstart[:] = 0.0
                d_ref.ctrl[:] = up[i]
                mujoco.mj_step(m_ref, d_ref, n_sub)
                q_m[i], v_m[i] = d_ref.qpos, d_ref.qvel
            pos_errs.append(float(np.max(np.abs(np.asarray(q_e)[:, oq:oq + 3] - q_m[:, oq:oq + 3]))))
            vel_errs.append(float(np.max(np.abs(np.asarray(v_e)[:, ov:ov + 3] - v_m[:, ov:ov + 3]))))
        out["parity_f64"] = dict(max_ball_pos_err_m=float(max(pos_errs)), max_ball_vel_err_mps=float(max(vel_errs)))
        print(f"  [parity f64 8-step catch] max_pos_err={max(pos_errs):.2e} m  max_vel_err={max(vel_errs):.2e} m/s", flush=True)

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=2))
    print(f"[{a.name}] wrote {a.out}", flush=True)


if __name__ == "__main__":
    main()
