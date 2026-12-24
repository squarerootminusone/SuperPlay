"""Forward one-step rollout parity against MuJoCo C (with optional floor/tolfloor baselines and contact checks)."""
import numpy as np

from .contacts import compare_contacts


def _stats(R, mask, has_floor, has_tol):
    out = {"n": int(mask.sum())}
    keys = ("pos", "ang", "vel", "hand") + (("fpos", "fhand") if has_floor else ()) + (("tpos", "thand") if has_tol else ())
    for k in keys:
        x = R[k][mask]
        out[k] = [float(np.median(x)), float(np.percentile(x, 99)), float(x.max())] if x.size else None
    if mask.any():   # contacts of the last substep: engine (valid rows) and MuJoCo (ncon)
        out["ncon_equal"] = float(np.mean(R["nce"][mask] == R["ncm"][mask]))
        out["ncon_engine_mujoco_max"] = [float(R["nce"][mask].max()), float(R["ncm"][mask].max())]
    return out


def verdict_one_step(st, ratio=3.0, absol=1e-9):
    """One step: the engine's p99 (object position, hand joints) within ratio x the larger floor (a nudged state;
    MuJoCo's own GJK/EPA tolerance) or below absol."""
    if not st["n"]:
        return None
    out = {}
    for e, fl in (("pos", ("fpos", "tpos")), ("hand", ("fhand", "thand"))):
        fl99 = max([st[f][1] for f in fl if st.get(f)] + [0.0])
        out[e] = {"engine_p99": st[e][1], "floor_p99": fl99,
                  "pass": bool(st[e][1] <= max(ratio * fl99, absol))}
    out["pass"] = all(v["pass"] for v in out.values() if isinstance(v, dict))
    return out


def run_forward(ctx, eng, pnames):
    """Step MuJoCo C and NablaEngine from identical states for ctx['a'].steps control steps.
    Returns (summary_dict, grad_states, cstat, dump, rng)."""
    import jax.numpy as jnp
    import mujoco

    a, cfg, tk, c, L = ctx["a"], ctx["cfg"], ctx["tk"], ctx["c"], ctx["L"]
    B, m0, ms, ms_t, RD = ctx["B"], ctx["m0"], ctx["ms"], ctx["ms_t"], ctx["RD"]
    P, oids, dists, n_sub = ctx["P"], ctx["oids"], ctx["dists"], ctx["n_sub"]
    q, v = ctx["q"].copy(), ctx["v"].copy()
    lo, hi, dscale = ctx["lo"], ctx["hi"], ctx["dscale"]
    tgt = ctx["tgt"].copy()
    bz = int(L["base_act"][2]) if not L["arm"] else None

    datas = [mujoco.MjData(mi) for mi in ms]
    datas_f = [mujoco.MjData(mi) for mi in ms]
    datas_t = [mujoco.MjData(mi) for mi in ms_t]
    rng_f = np.random.default_rng(a.seed + 100)
    rng = np.random.default_rng(a.seed)
    rng_s = np.random.default_rng(a.seed + 7)
    ob, oq, ov = L["obj_body"], L["obj_q"], L["obj_v"]
    hand_q = np.asarray(L["hand_q"])

    cstat = {"pairs_compared": 0, "mismatch": {}, "detail": []}
    dump = {"q": [], "cpair": [], "cdist": [], "cpos": []}
    recs, grad_states = [], []

    for t in range(a.steps):
        if a.lpeg >= 0 and t % a.reseat == 0:   # the peg into (or just above) the hole, at rest
            S = c["socket"]
            off = rng_s.uniform(-1.2, 1.2, (B, 2)) * a.lpeg
            axl = rng_s.normal(size=(B, 2))
            axl = np.c_[axl / np.linalg.norm(axl, axis=1, keepdims=True), np.zeros(B)]
            th = np.radians(rng_s.uniform(0.0, 4.0, B))
            up = cfg.socket_depth + 0.005 if (t // a.reseat) % 2 else 0.0
            q = q.copy(); v = v.copy()
            q[:, oq:oq + 3] = np.c_[S["in_pos"][0] + off[:, 0], S["in_pos"][1] + off[:, 1],
                                    S["in_pos"][2] + up + rng_s.uniform(0.0, 0.005, B)]
            q[:, oq + 3:oq + 7] = np.c_[np.cos(th / 2), axl * np.sin(th / 2)[:, None]]
            v[:, ov:ov + 6] = 0.0
        act = rng.uniform(-1, 1, (B, tk.nu))
        if t < a.steps // 3 and bz is not None:
            act[:, bz] = -1.0
        tgt = np.clip(tgt + dscale * act, lo, hi)
        if a.penetrate:      # step 2's narrow-phase test: the object level, its head 3 mm into the table, at rest
            tg = mujoco.mj_name2id(m0, mujoco.mjtObj.mjOBJ_GEOM, "table")
            d0 = mujoco.MjData(m0)
            mujoco.mj_forward(m0, d0)
            top = float(d0.geom_xpos[tg][2]) + (0.0 if m0.geom_type[tg] == mujoco.mjtGeom.mjGEOM_PLANE
                                                else float(m0.geom_size[tg][2]))
            q = q.copy(); v = v.copy()
            q[:, oq + 2] = top + P["head"][oids][:, 2] - 0.003
            q[:, oq + 3:oq + 7] = [1.0, 0.0, 0.0, 0.0]
            v[:, ov:ov + 6] = 0.0
        if a.free:
            q = q.copy(); v = v.copy()
            q[:, oq + 2] = 0.5
            v[:, ov:ov + 3] = 0.0
            v[:, ov + 3:ov + 6] = a.free * rng.standard_normal((B, 3))
        q1e, v1e, nce, cpair, cdist, cpos = (np.asarray(x, np.float64) for x in
                                             eng(jnp.asarray(q, RD), jnp.asarray(v, RD), jnp.asarray(tgt, RD)))
        if a.dump:
            dump["q"].append(q.copy()); dump["cpair"].append(cpair); dump["cdist"].append(cdist); dump["cpos"].append(cpos)
        ncm = np.zeros(B)
        q1m, v1m = np.zeros_like(q), np.zeros_like(v)
        q1f, v1f = np.zeros_like(q), np.zeros_like(v)
        q1t = np.array(q, copy=True)
        cls = np.zeros(B, np.int32)                 # 0 free, 1 object on the table only, 2 hand on the object
        for i, (mi, d) in enumerate(zip(ms, datas)):
            d.qpos[:], d.qvel[:], d.ctrl[:] = q[i], v[i], tgt[i]
            d.qacc_warmstart[:] = 0.0
            mujoco.mj_forward(mi, d)
            for j in range(d.ncon):
                b1, b2 = int(mi.geom_bodyid[d.contact[j].geom[0]]), int(mi.geom_bodyid[d.contact[j].geom[1]])
                if ob in (b1, b2):
                    cls[i] = max(cls[i], 1 if 0 in (b1, b2) else 2)
            for k in range(n_sub):
                if a.cdump and k == n_sub - 1:   # the engine's contact table is its last substep's
                    mujoco.mj_forward(mi, d)
                    compare_contacts(cstat, pnames, a.cdump, i, t, mi, d, cpair[i], cdist[i], cpos[i])
                mujoco.mj_step(mi, d)
            q1m[i], v1m[i] = d.qpos, d.qvel
            ncm[i] = d.ncon
            if a.floor:      # the same step from the state moved by --floor (MuJoCo's own sensitivity)
                df = datas_f[i]
                df.qpos[:] = q[i] + a.floor * rng_f.standard_normal(len(q[i]))
                df.qvel[:] = v[i] + a.floor * rng_f.standard_normal(len(v[i]))
                df.ctrl[:] = tgt[i]
                df.qacc_warmstart[:] = 0.0
                for _ in range(n_sub):
                    mujoco.mj_step(mi, df)
                q1f[i], v1f[i] = df.qpos, df.qvel
            if ms_t:
                dt_ = datas_t[i]
                dt_.qpos[:], dt_.qvel[:], dt_.ctrl[:] = q[i], v[i], tgt[i]
                dt_.qacc_warmstart[:] = 0.0
                for _ in range(n_sub):
                    mujoco.mj_step(ms_t[i], dt_)
                q1t[i] = dt_.qpos
        qe, qm = q1e[:, oq + 3:oq + 7], q1m[:, oq + 3:oq + 7]
        ang = 2 * np.arccos(np.clip(np.abs(np.sum(qe * qm, -1)), 0, 1))
        recs.append(dict(
            fpos=np.abs(q1f[:, oq:oq + 3] - q1m[:, oq:oq + 3]).max(-1),
            fhand=np.abs(q1f[:, hand_q] - q1m[:, hand_q]).max(-1),
            tpos=np.abs(q1t[:, oq:oq + 3] - q1m[:, oq:oq + 3]).max(-1) if ms_t else np.zeros(B),
            thand=np.abs(q1t[:, hand_q] - q1m[:, hand_q]).max(-1) if ms_t else np.zeros(B),
            pos=np.abs(q1e[:, oq:oq + 3] - q1m[:, oq:oq + 3]).max(-1), ang=ang,
            vel=np.abs(v1e[:, ov:ov + 6] - v1m[:, ov:ov + 6]).max(-1),
            hand=np.abs(q1e[:, hand_q] - q1m[:, hand_q]).max(-1), cls=cls, nce=nce, ncm=ncm))
        for i in np.nonzero(cls == 2)[0][:2]:
            grad_states.append((q[i].copy(), v[i].copy(), tgt[i].copy(), i))
        q, v = q1m, v1m

    R = {k: np.stack([r[k] for r in recs], 1) for k in recs[0]}   # (B, steps)
    st = lambda mask: _stats(R, mask, bool(a.floor), bool(ms_t))
    summ = {"maxcon": int(tk.info.get("maxcon", -1)), "fp64": ctx["fp64"], "invweight": a.invweight, "arm": a.arm,
            "iters": a.iters, "mjinvw": a.mjinvw, "timestep": a.timestep, "n_sub": n_sub, "worlds": B, "steps": a.steps,
            "all": st(np.ones_like(R["cls"], bool)), "free": st(R["cls"] == 0), "table": st(R["cls"] == 1),
            "hand": st(R["cls"] == 2),
            "table_same_ncon": st((R["cls"] == 1) & (R["nce"] == R["ncm"])),
            "hand_same_ncon": st((R["cls"] == 2) & (R["nce"] == R["ncm"]))}
    if dists is not None:
        summ["per_dist"] = {int(d): {"all": st(np.broadcast_to((dists == d)[:, None], R["cls"].shape)),
                                     "hand": st((dists == d)[:, None] & (R["cls"] == 2)),
                                     "hand_same_ncon": st((dists == d)[:, None] & (R["cls"] == 2)
                                                          & (R["nce"] == R["ncm"]))}
                            for d in np.unique(dists)}
    return summ, grad_states, cstat, dump, rng
