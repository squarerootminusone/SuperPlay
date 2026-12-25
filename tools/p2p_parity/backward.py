"""Backward / gradient parity against central differences (including kink/roughness scans and tight-build worker)."""
import json
import os
import subprocess
import sys
import tempfile

import numpy as np


def _trend(fun, an):
    """Where the step is rough below 1e-6: the least-squares slope of fun(t) over wider windows (the trend; the
    roughness is ~1e-5 in f), and the analytic gradient's error against it (the better window)."""
    res = {}
    for w in (1e-5, 1e-4):
        ts_ = np.linspace(-w, w, 101)
        sl_ = float(np.polyfit(ts_, np.asarray([fun(t) for t in ts_]), 1)[0])
        res[f"slope_{w:g}"] = sl_
        res[f"err_{w:g}"] = abs(an - sl_) / max(abs(an), abs(sl_), 1e-9)
    res["err"] = min(res["err_1e-05"], res["err_0.0001"])
    return res


def _scan_roughness(fj, u0, dvec, ms_i, qq, vv, uu, n_sub, wq, wv, sc, an):
    """1e-8 grid scan comparing engine vs MuJoCo C roughness along dvec."""
    import mujoco
    ts = np.linspace(-1e-6, 1e-6, 201)
    sl = np.diff(np.asarray([float(fj(u0 + t * dvec)) for t in ts])) / np.diff(ts)
    dm = mujoco.MjData(ms_i)
    wqn, wvn = np.asarray(wq, np.float64), np.asarray(wv, np.float64)

    def fmj(u):
        mujoco.mj_resetData(ms_i, dm)
        dm.qpos[:], dm.qvel[:], dm.ctrl[:] = np.asarray(qq), np.asarray(vv), u
        mujoco.mj_step(ms_i, dm, n_sub)
        return float(dm.qpos @ wqn + dm.qvel @ wvn)

    u0n = np.asarray(uu, np.float64)
    slm = np.diff(np.asarray([fmj(u0n + t * dvec) for t in ts])) / np.diff(ts)
    je, jm = np.abs(np.diff(sl)) / sc > 1e-3, np.abs(np.diff(slm)) / sc > 1e-3
    status = "mujoco_rough" if int(jm.sum()) >= 100 else "fail"
    tr_e = _trend(lambda t: float(fj(u0 + t * dvec)), an)
    tr_m = _trend(lambda t: fmj(u0n + t * dvec), an)
    if status == "mujoco_rough" and tr_e["err"] <= 0.05:
        status = "pass_trend"
    return status, sl, slm, je, jm, tr_e, tr_m


def run_grad(ctx, eng, pnames, grad_states, rng, cli_script):
    """Check analytic gradients against central differences on up to ctx['a'].grad contact states."""
    import jax
    import jax.numpy as jnp
    import mujoco

    a, tk, B, RD, fp64 = ctx["a"], ctx["tk"], ctx["B"], ctx["RD"], ctx["fp64"]
    ms, dists, lo, hi, dscale = ctx["ms"], ctx["dists"], ctx["lo"], ctx["hi"], ctx["dscale"]
    com, warm0, fr, n_sub, ckw = ctx["com"], ctx["warm0"], ctx["fr"], ctx["n_sub"], ctx["ckw"]

    key = jax.random.PRNGKey(11)
    wq = jax.random.normal(key, (tk.nq,), RD)
    wv = 0.1 * jax.random.normal(jax.random.fold_in(key, 1), (tk.nv,), RD)
    sel = grad_states[:: max(1, len(grad_states) // a.grad)][:a.grad]
    h = 1e-6 if fp64 else 1e-3
    dvecs = np.zeros((len(sel), 4, tk.nu))       # drawn up front (the same draws, in the same order, as before)
    for si, (_qq, _vv, uu, _i) in enumerate(sel):
        free_u = (np.asarray(uu) > np.asarray(lo) + 1e-9) & (np.asarray(uu) < np.asarray(hi) - 1e-9)
        for di in range(4):
            dvec = rng.normal(size=tk.nu)
            if a.grad_free:      # only the controls inside their range (a clamped one is a kink at u itself)
                dvec = dvec * free_u
            if a.grad_dirs != "all":
                dvec = dvec * ((dscale > 0) == (a.grad_dirs == "acted"))
                if not np.any(dvec):
                    dvec = ((dscale > 0) == (a.grad_dirs == "acted")).astype(np.float64)
            nrm = np.linalg.norm(dvec)
            dvecs[si, di] = dvec / nrm if nrm > 0 else dvec

    fd_tight = None
    if a.grad_ref_tight:   # central differences of the tight build (GJK/EPA 1e-12, 200 iterations), own process
        with tempfile.TemporaryDirectory() as tmp:
            req = os.path.join(tmp, "req.npz")
            np.savez(req, q=np.stack([x[0] for x in sel]), v=np.stack([x[1] for x in sel]),
                     u=np.stack([x[2] for x in sel]), i=np.asarray([x[3] for x in sel]), dvec=dvecs, h=h,
                     wq=np.asarray(wq), wv=np.asarray(wv), com=np.asarray(com), warm=np.asarray(warm0),
                     fr=np.asarray(fr), iters=a.iters, n_sub=n_sub)
            subprocess.run([sys.executable, str(cli_script), *sys.argv[1:], "--tight_worker", req], check=True)
            fd_tight = np.load(os.path.join(tmp, "req_out.npz"))["fd"]

    gres, scans = [], []
    for si, (qq, vv, uu, i) in enumerate(sel):
        Q = jnp.broadcast_to(jnp.asarray(qq, RD), (B, tk.nq))
        V = jnp.broadcast_to(jnp.asarray(vv, RD), (B, tk.nv))

        def _step(U):
            out = tk._ffi.step(Q, V, warm0, U, fr, com, iterations=a.iters, substeps=n_sub, **ckw)
            return out[0], out[1]

        def f(u):
            U = jnp.broadcast_to(u, (B, tk.nu))
            q1, v1 = _step(U)
            return jnp.sum(q1[i] * wq) + jnp.sum(v1[i] * wv)

        u0 = jnp.asarray(uu, RD)
        g = np.asarray(jax.jit(jax.grad(f))(u0), np.float64)
        _q, _v, _n, cp_, cd_, _x = eng(Q, V, jnp.broadcast_to(u0, (B, tk.nu)))
        cp_, cd_ = np.asarray(cp_)[i], np.asarray(cd_)[i]
        pairs = sorted(("/".join(sorted(pnames[int(cp_[k])])), round(float(cd_[k]) * 1e3, 4))
                       for k in range(len(cp_)) if cp_[k] >= 0)
        dsat = mujoco.MjData(ms[i])      # actuators at their force limit in MuJoCo at this state (first substep)
        dsat.qpos[:], dsat.qvel[:], dsat.ctrl[:] = np.asarray(qq), np.asarray(vv), np.asarray(uu)
        mujoco.mj_forward(ms[i], dsat)
        mi_ = ms[i]
        sat = [mi_.actuator(k).name for k in range(mi_.nu) if mi_.actuator_forcelimited[k]
               and min(abs(dsat.actuator_force[k] - mi_.actuator_forcerange[k][0]),
                       abs(dsat.actuator_force[k] - mi_.actuator_forcerange[k][1])) < 1e-9]
        sat_dir = [bool(np.any(np.abs(dvecs[si, di][[mi_.actuator(nm).id for nm in sat]]) > 0)) for di in range(4)]
        fj = jax.jit(f)
        errs, side, kink, status, tight = [], [], [], [], []
        free_u = (np.asarray(uu) > np.asarray(lo) + 1e-9) & (np.asarray(uu) < np.asarray(hi) - 1e-9)
        for di in range(4):
            dvec = dvecs[si, di]
            f0, fp_, fm = float(fj(u0)), float(fj(u0 + h * dvec)), float(fj(u0 - h * dvec))
            fd = (fp_ - fm) / (2 * h)
            fwd, bwd = (fp_ - f0) / h, (f0 - fm) / h
            an = float(g @ dvec)
            sc = max(abs(fwd), abs(bwd), abs(an), 1e-9)
            errs.append(abs(an - fd) / max(abs(fd), abs(an), 1e-9))
            k = abs(fwd - bwd) / sc > 1e-3
            kink.append(bool(k))
            status.append("pass" if errs[-1] <= 1e-3 else "fail")
            if fd_tight is not None:
                fd2 = float(fd_tight[si, di])
                tight.append(abs(an - fd2) / max(abs(fd2), abs(an), 1e-9))
                if status[-1] == "fail" and not k and tight[-1] <= 1e-3:
                    status[-1] = "pass_vs_tight"
            if k and fp64:
                best = min(abs(an - fwd), abs(an - bwd)) / sc
                for hh in (1e-7, 1e-8, 1e-9):
                    fpp, fmm = float(fj(u0 + hh * dvec)), float(fj(u0 - hh * dvec))
                    best = min(best, abs(an - (fpp - f0) / hh) / sc, abs(an - (f0 - fmm) / hh) / sc)
                if best > 0.05:
                    for hh in (1e-10, 1e-11):
                        fpp, fmm = float(fj(u0 + hh * dvec)), float(fj(u0 - hh * dvec))
                        best = min(best, abs(an - (fpp - f0) / hh) / sc, abs(an - (f0 - fmm) / hh) / sc)
                    st_, sl, slm, je, jm, tr_e, tr_m = _scan_roughness(
                        fj, u0, dvec, ms[i], qq, vv, uu, n_sub, wq, wv, sc, an)
                    status[-1] = st_
                    scans.append({"world": int(i), "best": float(best), "kinks_in_2e-6": int(je.sum()),
                                  "trend_engine": tr_e, "trend_mujoco": tr_m,
                                  "slope_left": float(sl[99]), "slope_right": float(sl[100]), "analytic": an,
                                  "mj_kinks_in_2e-6": int(jm.sum()), "mj_slope_spread": float(slm.std()),
                                  "eng_slope_spread": float(sl.std()),
                                  "mj_slope_median": float(np.median(slm)), "eng_slope_median": float(np.median(sl))})
                if best <= 0.05:
                    status[-1] = "pass"
                side.append(best)
            else:
                side.append(min(abs(an - fwd), abs(an - bwd)) / sc)
                if status[-1] == "fail" and fp64:
                    st_, sl, slm, je, jm, tr_e, tr_m = _scan_roughness(
                        fj, u0, dvec, ms[i], qq, vv, uu, n_sub, wq, wv, sc, an)
                    status[-1] = st_
                    scans.append({"world": int(i), "smooth_at_h": True, "best": errs[-1],
                                  "trend_engine": tr_e, "trend_mujoco": tr_m,
                                  "kinks_in_2e-6": int(je.sum()), "mj_kinks_in_2e-6": int(jm.sum()),
                                  "eng_slope_spread": float(sl.std()), "mj_slope_spread": float(slm.std()),
                                  "eng_slope_median": float(np.median(sl)), "mj_slope_median": float(np.median(slm)),
                                  "analytic": an})
        gres.append({"world": int(i), "dist": None if dists is None else int(dists[i]), "clamped": int((~free_u).sum()),
                     "rel_err": [float(x) for x in errs], "kink": kink, "status": status,
                     "rel_err_vs_tight": [float(x) for x in tight], "rel_err_one_sided": [float(x) for x in side],
                     "gnorm": float(np.linalg.norm(g)), "pairs": pairs, "saturated": sat,
                     "dir_moves_saturated": sat_dir})

    sm = [e for r in gres for e, k in zip(r["rel_err"], r["kink"]) if not k]
    return {"states": len(gres), "rel_err_median": float(np.median([e for r in gres for e in r["rel_err"]])),
            "rel_err_max": float(np.max([e for r in gres for e in r["rel_err"]])),
            "pass_1e-3": int(sum(max(r["rel_err"]) < 1e-3 for r in gres)),
            "smooth_dirs": int(sum(not k for r in gres for k in r["kink"])),
            "kink_dirs": int(sum(k for r in gres for k in r["kink"])),
            "smooth_rel_err_max": max(sm, default=None),
            "smooth_rel_err_median": float(np.median(sm)) if sm else None,
            "kink_one_sided_max": max([e for r in gres for e, k in zip(r["rel_err_one_sided"], r["kink"]) if k],
                                      default=None),
            "outlier_scans": scans, "rows": gres}


def tight_worker(req, tk, jax, jnp, RD):
    """The child of --grad_ref_tight: this process holds only the tight build. Central differences of the parent's
    scalar (same states, worlds, directions and step) through it, written next to the request."""
    r = np.load(req)
    com, warm0, fr = (jnp.asarray(r[k], RD) for k in ("com", "warm", "fr"))
    assert com.shape[1] == int(tk._com_words), (com.shape, int(tk._com_words))
    B, h, wq, wv = com.shape[0], float(r["h"]), jnp.asarray(r["wq"], RD), jnp.asarray(r["wv"], RD)
    iters, n_sub = int(r["iters"]), int(r["n_sub"])
    fd = np.zeros(r["dvec"].shape[:2])
    for si in range(len(r["i"])):
        Q = jnp.broadcast_to(jnp.asarray(r["q"][si], RD), (B, tk.nq))
        V = jnp.broadcast_to(jnp.asarray(r["v"][si], RD), (B, tk.nv))
        i = int(r["i"][si])

        def f2(u, Q=Q, V=V, i=i):
            out = tk._ffi.step(Q, V, warm0, jnp.broadcast_to(u, (B, tk.nu)), fr, com, iterations=iters, substeps=n_sub)
            return jnp.sum(out[0][i] * wq) + jnp.sum(out[1][i] * wv)

        fj2 = jax.jit(f2)
        u0 = jnp.asarray(r["u"][si], RD)
        for di in range(fd.shape[1]):
            d = jnp.asarray(r["dvec"][si, di], RD)
            fd[si, di] = (float(fj2(u0 + h * d)) - float(fj2(u0 - h * d))) / (2 * h)
    np.savez(req.replace(".npz", "_out.npz"), fd=fd)
    print(json.dumps(dict(tight_worker=len(r["i"]))), flush=True)
