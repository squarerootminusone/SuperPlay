"""Engine checks of two-hand play on the G1 (task.robot=g1), on one GPU:

  DK_FP64=1 python tools/check_g1_parity.py configs/g1_play.yaml OUT.json --reach ../out/reach_main.npz [--set ...]
            [--per_kind 2] [--grad 8]

One JSON line per check on stdout, all of them in OUT.json:
build    the scene as the engine sees it: bodies (raw and fused), dofs, actuators, pairs, contacts and rows per world;
         actor input and action sizes; the bank (objects, chains, start gaps); the start palms' IK error
rollout  (float32: the env's own reset and step are float32) 64 worlds, 50 control steps of random actions: finite
         states and rewards, the reward terms, fingertip contacts
parity   MuJoCo C (each object on its own model copy, scene.p2p_model) drives tools/g1_ik_demos.py's scripted two-hand
         attempts for --per_kind objects of each kind (balls and boxes squeezed between the palms and lifted, tools
         handed over). From every control step's state both simulators take one control step with the same servo
         targets (zero warm start, --iters solver iterations; MuJoCo at tolerance 1e-12). Differences of the object's
         position (m), orientation (rad) and velocity, of the robot's joints (rad), split by the hands on the object
         (none, one, both)
grad     (float64) at --grad states with both hands on the object (one hand where there are too few), the engine's
         gradient of a random linear function of the next state with respect to the servo targets against its own
         central differences (step 1e-6), along 4 random directions of the controls the policy moves (inside their
         ranges): relative errors
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _common  # noqa: E402
from _common import pct  # noqa: E402


def rollout(env, tk, s, o, B, a, L, emit, jax, pct):
    """64 worlds, 50 control steps of random actions from the task's reset (float32)."""
    def body(st, u):
        s2 = env.batch_step(st, u)
        r, terms = tk.reward(s2.ts, env.applied(u), st.ts)
        return s2, (r, terms, s2.ts.aux["tipc"].sum(-1))
    A = 0.5 * jax.random.normal(jax.random.PRNGKey(a.seed + 1), (50, B, tk.nu))
    s2, (r, terms, tc) = jax.jit(lambda st, A: jax.lax.scan(body, st, A))(s, A)
    q2 = np.asarray(s2.ts.qpos)
    emit("rollout", finite=bool(np.isfinite(q2).all() and np.isfinite(np.asarray(r)).all()), actor_input=int(o.shape[1]),
         reward_mean=float(np.asarray(r).mean()), terms={k: float(np.asarray(v).mean()) for k, v in terms.items()},
         tip_contacts_mean=float(np.asarray(tc).mean()), ended=float(np.asarray(env.terminated(s2)).mean()),
         obj_z_end=pct(q2[:, L["obj_q"] + 2], (0, 50, 100)))



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("out")
    ap.add_argument("--reach", required=True)
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--per_kind", type=int, default=2)
    ap.add_argument("--grad", type=int, default=8)
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--chunk", type=int, default=256, help="engine worlds per call (records padded to it)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--clamp_kv", type=int, default=-1, help="the adjoint's clamp_kv (0: MuJoCo Warp's surrogate, which "
                    "keeps -kv lambda on a servo at its force limit; 1: exact; -1: the engine's default)")
    ap.add_argument("--skip_parity", action="store_true", help="the gradient check only (the parity check still records "
                    "the attempts' states)")
    ap.add_argument("--capacity", action="store_true", help="build with capacity_diag=True and report peak contacts/rows")
    a = ap.parse_args()
    ckw = {} if a.clamp_kv < 0 else {"clamp_kv": a.clamp_kv}
    fp64 = os.environ.get("DK_FP64", "0").strip() not in ("", "0")
    import jax
    if fp64:
        jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    import mujoco
    from nablapo.config import resolve
    import check_g1_scene as g1check
    import g1_ik_demos as gs
    from handplay import g1, g1_goals as gg, geom, scene, two_hand_objects as tho
    from handplay.task import HandplayTask

    rows = []

    def emit(name, **kw):
        rows.append({"check": name, **kw})
        print(json.dumps(rows[-1]), flush=True)

    cfg = resolve(a.config, list(a.set)).config.task
    if a.capacity:
        from handplay.env import HandTask
        from handplay.task import HandEnv, spec_class
        tk = HandTask(spec_class(cfg)(cfg), integrator=cfg.integrator or None, refine=cfg.refine or None,
                      iterations=cfg.iterations or None, capacity_diag=True)
        env = HandEnv(tk, cfg)
    else:
        task = HandplayTask(cfg)
        env = task.make_env()
        tk = env.task
    sp = tk.spec
    c = sp.consts(tk)
    L, P = c["L"], sp.pool
    m0 = tk.original
    RD = np.float64 if fp64 else np.float32
    info = tk.info if isinstance(tk.info, dict) else {}
    z = np.load(Path(__file__).resolve().parents[1] / "handplay" / "data" / cfg.g1_bank)
    emit("build", fp64=fp64, counts=g1.counts(m0), engine_nq=int(tk.nq), engine_nv=int(tk.nv), nu=int(tk.nu),
         engine_npair=int(tk.model.npair), maxcon=info.get("maxcon"), rows=info.get("nefc", info.get("rows")),
         engine=str(info.get("engine")), obs_dim=int(env.obs_dim), action_dim=int(tk.nu), bank=sp.bank_info,
         start_gap_cm=[round(100 * x, 2) for x in pct(z["start_gap"], (0, 1, 10, 50))],
         start_gap_below_1cm=float((z["start_gap"] < 0.01).mean()), home=c["home"], notes=sp.notes(tk),
         n_sub=int(tk.n_sub), timestep=float(m0.opt.timestep), iterations=int(tk.iterations))

    # ---- rollout: random actions from the task's reset
    B = 64
    s = env.batch_reset(jax.random.PRNGKey(a.seed), B)
    o, _ = env.policy_obs(s)
    if not fp64:
        rollout(env, tk, s, o, B, a, L, emit, jax, pct)

    # ---- parity: scripted attempts in MuJoCo C, every control step's state stepped by both simulators
    reach = gg.Reach(a.reach)
    sub = int(tk.n_sub)
    dt = sub * float(m0.opt.timestep)
    oa, ov = L["obj_q"], L["obj_v"]
    hq, hv = np.asarray(L["hand_q"]), np.asarray(L["hand_v"])
    ob = L["obj_body"]
    hand_bodies = _common.hand_bodies(m0)
    W, o_size, o_inert = tk._com
    blk, inert = scene.p2p_block(P, sp.p2p_g, dtype=np.float64)
    recs = []                                           # (q, v, ctrl, k, q_ref, v_ref, hands on the object)
    attempts = []
    for kind in ("ball", "bigbox", "tool"):
        if kind not in cfg.g1_kinds.split(","):
            continue
        ks = np.flatnonzero(P["kind"] == tho.KINDS.index(kind))[:a.per_kind]
        for k in ks:
            k = int(k)
            rng = np.random.RandomState(1000 * a.seed + k)
            goal = first = None
            if kind == "tool":
                p0, R0, first = gs.tool_start(reach, P, k, rng)
                goal = gs.own_zone_goal(reach, "right" if first == "left" else "left")
            else:
                p0, R0, _ = gg.start(reach, P, k, tho.KINDS.index(kind), rng)
            mk = scene.p2p_model(m0, P, k)
            mk.opt.iterations, mk.opt.tolerance = a.iters, 1e-12
            d, dr = mujoco.MjData(mk), mujoco.MjData(mk)
            d.qpos[:] = c["pose0"]
            g1check.put_obj(mk, d, p0 + np.array([0, 0, 0.002]), geom.mat_to_quat(R0))
            d.ctrl[:] = np.clip(d.qpos @ np.asarray(c["read"], np.float64).T, c["lo"], c["hi"])
            for _ in range(int(round(0.3 / mk.opt.timestep))):
                mujoco.mj_step(mk, d)
            hands = [gs.Hand(mk, side, ph) for side, ph in gs.plans(tho.KINDS.index(kind), P, k, "two", goal, first).items()]
            T = max(int(round(sum(p[0] for p in h.phases) / dt)) for h in hands)
            ctrl = d.ctrl.copy()
            z0, zmax, n0 = float(d.xpos[ob][2]), 0.0, len(recs)
            for t in range(T):
                for h in hands:
                    h.step(t * dt, d, ctrl)
                d.ctrl[:] = ctrl
                q, v = d.qpos.copy(), d.qvel.copy()
                dr.qpos[:], dr.qvel[:], dr.ctrl[:] = q, v, ctrl
                dr.qacc_warmstart[:] = 0
                mujoco.mj_step(mk, dr, sub)
                on = {s_: False for s_ in g1.SIDES}
                for i in range(dr.ncon):
                    cc = dr.contact[i]
                    b1, b2 = mk.geom_bodyid[cc.geom1], mk.geom_bodyid[cc.geom2]
                    if ob in (b1, b2):
                        other = b2 if b1 == ob else b1
                        for s_ in g1.SIDES:
                            on[s_] |= other in hand_bodies[s_]
                recs.append((q, v, ctrl.copy(), k, dr.qpos.copy(), dr.qvel.copy(), int(on["left"]) + int(on["right"])))
                for _ in range(sub):                    # the attempt goes on with MuJoCo's own warm start
                    mujoco.mj_step(mk, d)
                zmax = max(zmax, float(d.xpos[ob][2]) - z0)
            attempts.append(dict(kind=kind, k=k, steps=T, lift_max_cm=round(100 * zmax, 1),
                                 both_hands_steps=int(sum(r_[6] == 2 for r_ in recs[n0:]))))
    emit("attempts", rows=attempts)
    N = len(recs)
    Q = np.stack([r_[0] for r_ in recs]); V = np.stack([r_[1] for r_ in recs]); U = np.stack([r_[2] for r_ in recs])
    K = np.array([r_[3] for r_ in recs]); QR = np.stack([r_[4] for r_ in recs]); VR = np.stack([r_[5] for r_ in recs])
    cls = np.array([r_[6] for r_ in recs])
    C = a.chunk
    warm0 = jnp.zeros((C,) + tuple(s.ts.warm.shape[1:]), RD)
    fr = jnp.ones((C,), RD)

    def com_rows(ks):
        x = np.zeros((len(ks), W))
        x[:, o_size:o_size + blk.shape[1]] = blk[ks]
        x[:, o_inert[0]:o_inert[0] + 7] = inert[ks]
        return x

    @jax.jit
    def eng(q, v, u, com):
        if a.capacity:
            q1, v1, _w, sinfo = tk._ffi.forward(q, v, warm0, u, fr, com, iterations=a.iters, substeps=sub)
            return q1, v1, sinfo
        q1, v1, _w = tk._ffi.step(q, v, warm0, u, fr, com, iterations=a.iters, substeps=sub)
        return q1, v1, None

    QE, VE = np.zeros_like(Q), np.zeros_like(V)
    cap_con, cap_row = [], []
    for i0 in range(0, N, C):
        idx = np.arange(i0, i0 + C) % N
        q1, v1, sinfo = eng(jnp.asarray(Q[idx], RD), jnp.asarray(V[idx], RD), jnp.asarray(U[idx], RD),
                            jnp.asarray(com_rows(K[idx]), RD))
        n = min(C, N - i0)
        QE[i0:i0 + n], VE[i0:i0 + n] = np.asarray(q1, np.float64)[:n], np.asarray(v1, np.float64)[:n]
        if a.capacity:
            from nablaengine import jax_ffi
            cf, rn = jax_ffi.capacity_counts(sinfo)
            cap_con.append(np.asarray(cf)[:n])
            cap_row.append(np.asarray(rn)[:n])

    if a.capacity and cap_con:
        cf_all, rn_all = np.concatenate(cap_con), np.concatenate(cap_row)
        emit("capacity", maxcon=info.get("maxcon"), rows=info.get("nefc", info.get("rows")),
             contacts_found=pct(cf_all, (50, 99, 100)), rows_needed=pct(rn_all, (50, 99, 100)),
             overflow_contacts=int((cf_all > int(info.get("maxcon", 0))).sum()),
             overflow_rows=int((rn_all > int(info.get("nefc", info.get("rows", 0)))).sum()))

    diff = dict(obj_pos_m=np.linalg.norm(QE[:, oa:oa + 3] - QR[:, oa:oa + 3], axis=1),
                obj_rot_rad=geom.quat_angle(QE[:, oa + 3:oa + 7], QR[:, oa + 3:oa + 7]),
                obj_vel=np.linalg.norm(VE[:, ov:ov + 6] - VR[:, ov:ov + 6], axis=1),
                joints_rad=np.abs(QE[:, hq] - QR[:, hq]).max(1), joint_vel=np.abs(VE[:, hv] - VR[:, hv]).max(1))
    if L.get("root_q") is not None:
        rq, rv = L["root_q"], L["root_v"]
        diff["root_pos_m"] = np.linalg.norm(QE[:, rq:rq + 3] - QR[:, rq:rq + 3], axis=1)
        diff["root_rot_rad"] = geom.quat_angle(QE[:, rq + 3:rq + 7], QR[:, rq + 3:rq + 7])
        diff["root_vel"] = np.linalg.norm(VE[:, rv:rv + 6] - VR[:, rv:rv + 6], axis=1)
    out = {"records": N}
    for nm, m_ in (("all", cls >= 0), ("no_hand", cls == 0), ("one_hand", cls == 1), ("both_hands", cls == 2)):
        out[nm] = {"n": int(m_.sum()), **({k_: pct(v_[m_]) for k_, v_ in diff.items()} if m_.any() else {})}
    worst = np.argsort(-diff["obj_vel"])[:6]           # the largest object velocity differences: which attempt, when
    out["worst"] = [dict(record=int(i), kind=tho.KINDS[int(P["kind"][K[i]])], k=int(K[i]), hands=int(cls[i]),
                         **{k_: float(v_[i]) for k_, v_ in diff.items()}) for i in worst]
    emit("parity", quantiles="p50, p99, max", **out)

    # ---- grad: the engine's gradient against its own central differences
    if fp64 and a.grad > 0:
        rs = np.random.RandomState(a.seed + 7)
        pick = np.flatnonzero(cls == 2)
        if len(pick) < a.grad:
            pick = np.concatenate([pick, np.flatnonzero(cls == 1)])
        pick = rs.choice(pick, min(a.grad, len(pick)), replace=False) if len(pick) else []
        acted = (np.asarray(c["dscale"]) > 0)
        lo, hi = np.asarray(c["lo"], np.float64), np.asarray(c["hi"], np.float64)
        h = 1e-6
        res = []
        for i in pick:
            idx = np.full(C, i)
            Qi, Vi = jnp.asarray(Q[idx], RD), jnp.asarray(V[idx], RD)
            comi = jnp.asarray(com_rows(K[idx]), RD)
            wq, wv = rs.normal(size=tk.nq), rs.normal(size=tk.nv)

            def f(u):
                q1, v1, _w = tk._ffi.step(Qi, Vi, warm0, jnp.broadcast_to(u, (C, tk.nu)), fr, comi,
                                          iterations=a.iters, substeps=sub, **ckw)
                return jnp.sum(q1[0] * wq) + jnp.sum(v1[0] * wv)
            fj = jax.jit(f)
            u0 = jnp.asarray(U[i], RD)
            g = np.asarray(jax.jit(jax.grad(f))(u0), np.float64)
            free = acted & (U[i] > lo + 1e-3) & (U[i] < hi - 1e-3)
            errs = []
            for _ in range(4):
                dv = rs.normal(size=tk.nu) * free
                dv /= max(np.linalg.norm(dv), 1e-12)
                fp_, fm_ = float(fj(u0 + h * dv)), float(fj(u0 - h * dv))
                fd, an = (fp_ - fm_) / (2 * h), float(g @ dv)
                errs.append(abs(an - fd) / max(abs(fd), abs(an), 1e-12))
            mk = scene.p2p_model(m0, P, int(K[i]))          # servos at their force limit at this state (MuJoCo C)
            ds = mujoco.MjData(mk)
            ds.qpos[:], ds.qvel[:], ds.ctrl[:] = Q[i], V[i], U[i]
            mujoco.mj_forward(mk, ds)
            sat = [mk.actuator(k_).name for k_ in range(mk.nu) if mk.actuator_forcelimited[k_]
                   and min(abs(ds.actuator_force[k_] - mk.actuator_forcerange[k_][0]),
                           abs(ds.actuator_force[k_] - mk.actuator_forcerange[k_][1])) < 1e-9]
            res.append(dict(record=int(i), kind=tho.KINDS[int(P["kind"][K[i]])], hands=int(cls[i]),
                            rel_err=[float(e) for e in errs], gnorm=float(np.linalg.norm(g)), saturated=sat))
        allr = [e for r_ in res for e in r_["rel_err"]]
        emit("grad", clamp_kv=a.clamp_kv, states=len(res), rel_err=pct(allr, (50, 90, 100)) if allr else None,
             dirs_below_1e3=int(sum(e < 1e-3 for e in allr)), dirs=len(allr), rows=res)
    Path(a.out).write_text(json.dumps(rows))
    print("G1ENVCHECK_DONE", flush=True)


if __name__ == "__main__":
    main()
