"""How many Newton iterations the engine's solver takes per substep, against MuJoCo C on the same states.

  DK_FP64=0 python tools/nitprobe.py OUT.json [--capsule | --cube] [--per 8] [--steps 60] [--iters 10]

Worlds: --per objects of every pool distribution of Play2Perfect's tools (capsule handles with --capsule, else the
task's default handles), or 12 * --per cube worlds (--cube); the hand on the KUKA arm over the table. MuJoCo C (float64,
each world on its own model copy, the model's own solver tolerance) drives the trajectory with random servo targets,
as tools/p2pcheck.py. At every control step both simulators start from the same state (rounded to float32, zero warm
start) and take the control step one substep at a time; per substep the engine's iteration count (info[:, 0]) and
MuJoCo's (solver_niter) are recorded with the engine's contact and row counts and the world's contact class (0 free,
1 object on the table only, 2 hand on the object).

OUT.json: per simulator, the histogram of iterations per substep, the share at the cap, mean; the engine's per-launch
maximum over worlds (what sets k_post's time); the same split by contact class; and the engine's against MuJoCo's
count on the same substep.
"""
import argparse
import copy
import dataclasses
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--per", type=int, default=8)
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--capsule", action="store_true")
    ap.add_argument("--cube", action="store_true")
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--mj_iters", type=int, default=0, help="MuJoCo C's iteration cap (default --iters); 100: run to its "
                    "tolerance, the reference for --acc")
    ap.add_argument("--acc", default="", help="engine iteration caps, comma separated (e.g. 10,6): each one's whole "
                    "control step against MuJoCo C's from the same state (object position mm, orientation deg, hand "
                    "joints mrad: median / p90 / p99 per contact class)")
    a = ap.parse_args()
    a.mj_iters = a.mj_iters or a.iters
    if os.environ.get("DK_FP64", "1").strip() not in ("", "0"):
        sys.exit("run with DK_FP64=0: the question is the float32 engine")
    import jax
    import jax.numpy as jnp
    import mujoco
    from handplay import scene
    from handplay.task import HandplayConfig, HandplayTask

    kw = dict(cone="pyramidal", timestep=0.02 / 3, control_dt=0.02, goal_angle_min=0.0, goal_angle_max=180.0,
              arm="iiwa14", arm_table=True, arm_x=-1.1, iterations=a.iters)
    if a.cube:
        kw.update(invweight="model")
    else:
        kw.update(objects="p2p", invweight="per_world_mass", obj_capsule=bool(a.capsule))
    cfg = dataclasses.replace(HandplayConfig(), **kw)
    task = HandplayTask(cfg)
    env = task.make_env()
    tk = env.task
    c = tk.spec.consts(tk)
    L = c["L"]
    m0 = tk.original
    if a.cube:
        oids, B = None, 12 * a.per
    else:
        P = c["pool"]["P"]
        oids = np.concatenate([np.nonzero(P["dist"] == d)[0][:a.per] for d in np.unique(P["dist"])])
        B = len(oids)
    s = env.batch_reset(jax.random.PRNGKey(a.seed), B)
    q = np.array(s.ts.qpos, np.float64)
    v = np.zeros((B, tk.nv))
    if oids is not None:
        q[:, L["obj_q"] + 2] = c["pool"]["rest_z"][oids] + 1e-3
        ms = [copy.deepcopy(scene.p2p_model(m0, P, int(k))) for k in oids]
        blk, inert = scene.p2p_block(P, tk.spec.p2p_g, dtype=np.float64)
        W, o_size, o_inert = tk._com
        com = np.zeros((B, W))
        com[:, o_size:o_size + blk.shape[1]] = blk[oids]
        com[:, o_inert[0]:o_inert[0] + 7] = inert[oids]
    else:
        ms = [copy.deepcopy(m0) for _ in range(B)]
        com = np.zeros((B, int(tk._com_words)))
    for mi in ms:
        mi.opt.iterations = a.mj_iters     # the model's own tolerance stays
    tol = float(ms[0].opt.tolerance)
    datas = [mujoco.MjData(mi) for mi in ms]
    com = jnp.asarray(com, jnp.float32)
    fr = jnp.ones((B,), jnp.float32)
    lo, hi, dscale = (np.asarray(c[k], np.float64) for k in ("lo", "hi", "dscale"))
    tgt = np.clip(q @ np.asarray(c["read"], np.float64).T, lo, hi)
    n_sub, ob = int(tk.n_sub), L["obj_body"]

    @jax.jit
    def eng(qq, vv, ww, uu):
        r = tk._ffi.forward(qq, vv, ww, uu, fr, com, iterations=a.iters, substeps=1)
        return r[0], r[1], r[2], r[3]

    caps = [int(x) for x in a.acc.split(",")] if a.acc else []
    steps_c = {}
    for cap in caps:
        steps_c[cap] = jax.jit(lambda qq, vv, ww, uu, cap=cap: tk._ffi.forward(qq, vv, ww, uu, fr, com, iterations=cap,
                                                                             substeps=n_sub)[:2])
    oq, hq = L["obj_q"], np.asarray(L["hand_q"])
    ERR = {cap: {"pos_mm": [], "rot_deg": [], "hand_mrad": [], "cls": []} for cap in caps}

    def qangle(qa, qb):
        d = np.abs(np.sum(qa * qb, -1)) / (np.linalg.norm(qa, axis=-1) * np.linalg.norm(qb, axis=-1))
        return np.degrees(2 * np.arccos(np.clip(d, -1, 1)))

    rng = np.random.default_rng(a.seed)
    E, M, NC, NE, CL = [], [], [], [], []     # per (step, substep, world)
    for t in range(a.steps):
        tgt = np.clip(tgt + dscale * rng.uniform(-1, 1, (B, tk.nu)), lo, hi)
        q32, v32 = q.astype(np.float32), v.astype(np.float32)
        cls = np.zeros(B, np.int32)
        mit = np.zeros((n_sub, B), np.int32)
        q1, v1 = np.zeros_like(q), np.zeros_like(v)
        for i, (mi, d) in enumerate(zip(ms, datas)):
            d.qpos[:], d.qvel[:], d.ctrl[:] = q32[i], v32[i], tgt[i]
            d.qacc_warmstart[:] = 0.0
            mujoco.mj_forward(mi, d)
            for j in range(d.ncon):
                b1, b2 = int(mi.geom_bodyid[d.contact[j].geom[0]]), int(mi.geom_bodyid[d.contact[j].geom[1]])
                if ob in (b1, b2):
                    cls[i] = max(cls[i], 1 if 0 in (b1, b2) else 2)
            for k in range(n_sub):
                mujoco.mj_step(mi, d)
                mit[k, i] = int(d.solver_niter[0])
            q1[i], v1[i] = d.qpos, d.qvel
        qq, vv = jnp.asarray(q32), jnp.asarray(v32)
        ww = jnp.zeros((B, int(s.ts.warm.shape[-1])), jnp.float32)
        uu = jnp.asarray(tgt, jnp.float32)
        for cap in caps:
            qe = np.asarray(steps_c[cap](qq, vv, jnp.zeros((B, int(s.ts.warm.shape[-1])), jnp.float32), uu)[0], np.float64)
            e = ERR[cap]
            e["pos_mm"].append(1e3 * np.linalg.norm(qe[:, oq:oq + 3] - q1[:, oq:oq + 3], axis=1))
            e["rot_deg"].append(qangle(qe[:, oq + 3:oq + 7], q1[:, oq + 3:oq + 7]))
            e["hand_mrad"].append(1e3 * np.abs(qe[:, hq] - q1[:, hq]).max(1))
            e["cls"].append(cls.copy())
        for k in range(n_sub):
            qq, vv, ww, info = eng(qq, vv, ww, uu)
            info = np.asarray(info)
            E.append(info[:, 0]); NC.append(info[:, 1]); NE.append(info[:, 2]); M.append(mit[k]); CL.append(cls)
        q, v = q1, v1
    E, M, NC, NE, CL = (np.stack(x) for x in (E, M, NC, NE, CL))   # (steps * n_sub, B)

    def hist(x):
        return {int(k): int(n) for k, n in zip(*np.unique(x, return_counts=True))}

    def summ(x):
        return dict(mean=float(x.mean()), at_cap=float((x >= a.iters).mean()), hist=hist(x))

    out = dict(scene="cube" if a.cube else ("capsule" if a.capsule else "default handles"), worlds=B, steps=a.steps,
               substeps=n_sub, iters=a.iters, mujoco_tolerance=tol,
               engine=summ(E), mujoco=summ(M), engine_launch_max=summ(E.max(1)), mujoco_launch_max=summ(M.max(1)),
               engine_minus_mujoco=dict(mean=float((E - M).mean()), hist=hist(E - M)),
               ncon_mean=float(NC.mean()), nefc_mean=float(NE.mean()),
               by_class={str(k): dict(share=float((CL == k).mean()), engine=summ(E[CL == k]), mujoco=summ(M[CL == k]))
                         for k in (0, 1, 2) if (CL == k).any()})
    def pct(x):
        return dict(median=float(np.median(x)), p90=float(np.percentile(x, 90)), p99=float(np.percentile(x, 99)),
                    max=float(x.max())) if len(x) else None
    out["mj_iters"] = a.mj_iters
    out["accuracy"] = {}
    for cap in caps:
        e = {k: np.concatenate(v) for k, v in ERR[cap].items()}
        out["accuracy"][str(cap)] = {
            cl: {k: pct(e[k][sel]) for k in ("pos_mm", "rot_deg", "hand_mrad")}
            for cl, sel in (("all", np.ones_like(e["cls"], bool)), ("hand_on_object", e["cls"] == 2),
                            ("object_on_table", e["cls"] == 1))}
    Path(a.out).write_text(json.dumps(out, indent=1))
    for cap in caps:
        for cl in ("all", "hand_on_object"):
            x = out["accuracy"][str(cap)][cl]
            print("cap", cap, cl, " ".join("%s med %.3g p99 %.3g" % (k, x[k]["median"], x[k]["p99"]) for k in x if x[k]))
    print(json.dumps({k: out[k] for k in ("scene", "worlds", "mujoco_tolerance", "ncon_mean", "nefc_mean")}))
    for k in ("engine", "mujoco", "engine_launch_max", "mujoco_launch_max"):
        print(k, "mean %.2f at cap %.1f%%" % (out[k]["mean"], 100 * out[k]["at_cap"]), out[k]["hist"])
    for k, x in out["by_class"].items():
        print("class", k, "share %.2f" % x["share"], "engine %.2f / mujoco %.2f mean iterations" % (x["engine"]["mean"],
                                                                                             x["mujoco"]["mean"]))


if __name__ == "__main__":
    main()
