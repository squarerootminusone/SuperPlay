"""CLI and scene/model setup for Play2Perfect engine-vs-MuJoCo-C parity checks."""
import argparse
import copy
import dataclasses
import json
import os
from pathlib import Path

import numpy as np

from .backward import run_grad, tight_worker
from .contacts import pair_names
from .forward import run_forward, verdict_one_step


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--per", type=int, default=4)
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--cyl", type=int, default=1)
    ap.add_argument("--cube", action="store_true")
    ap.add_argument("--grad", type=int, default=8)
    ap.add_argument("--timestep", type=float, default=0.02 / 3)
    ap.add_argument("--control_dt", type=float, default=0.02, help="control step (= --timestep: one substep per step, "
                    "so the engine's contact table is the start state's)")
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--cone", default="pyramidal", choices=("pyramidal", "elliptic"), help="task.cone")
    ap.add_argument("--impratio", type=float, default=0.0, help="task.impratio (0: the hand MJCF's, 10)")
    ap.add_argument("--invweight", default="", help="task.invweight (model, per_world, per_world_mass); default: "
                    "per_world with the pool objects (which require it), else model")
    ap.add_argument("--arm", action="store_true", help="the hand on the KUKA arm (links touching the table)")
    ap.add_argument("--table", default="plane", choices=("plane", "p2p"), help="task.table")
    ap.add_argument("--hand", default="shadow", choices=("shadow", "sharpa"), help="task.hand (sharpa: arm_x -0.9)")
    ap.add_argument("--self_pairs", default="", help="task.self_pairs (Sharpa hand-hand contact pairs: p2p, env)")
    ap.add_argument("--self_margin", type=float, default=0.0, help="task.self_margin")
    ap.add_argument("--hand_shapes", default="fit", help="task.hand_shapes (fit, enclose)")
    ap.add_argument("--hand_margin", type=float, default=0.0, help="task.hand_margin")
    ap.add_argument("--hand_pad", type=float, default=0.0, help="task.hand_pad")
    ap.add_argument("--sizes", default="", help="boxes through the per-world object path (task.sizes, mm), not p2p")
    ap.add_argument("--cdump", type=int, default=0, help="contact comparison per pair at the last substep "
                    "(the engine's contact table); N detailed object-pair mismatches kept")
    ap.add_argument("--mjexact", action="store_true", help="with --sizes: MuJoCo on models compiled for each box "
                    "(scene.compose) in place of scene.sized_models' copies")
    ap.add_argument("--floor", type=float, default=1e-12, help="MuJoCo against itself from the state moved by this "
                    "much (random, qpos and qvel): the comparison's floor (0: off)")
    ap.add_argument("--free", type=float, default=0.0, help="each step from the object put at z = 0.5 m, at rest "
                    "linearly and spinning at this many rad/s (std per axis): free flight, no contacts (dynamics alone)")
    ap.add_argument("--boxdims", default="", help="with --cube: the box's half extents 'x,y,z' (m), compiled into the "
                    "build (no per-world fields)")
    ap.add_argument("--shape", default="", help="with --cube: task.shape (box, cylinder, capsule, ...), compiled into "
                    "the build (with --boxdims: half, half_y, half_z)")
    ap.add_argument("--dump", default="", help="directory: the start states, the engine's contact tables and each "
                    "world's MuJoCo model (for tools/mjwcheck.py; use with --timestep = --control_dt)")
    ap.add_argument("--nativeccd", action="store_true", help="task.nativeccd: native CCD on in both simulators")
    ap.add_argument("--mjnative", action="store_true", help="MuJoCo C with its native CCD on (its default) while the "
                    "engine keeps the build's setting (box-box by separating axes, cylinder pairs by native CCD)")
    ap.add_argument("--grad_free", action="store_true", help="gradient directions only along the controls inside "
                    "their range (the random walk leaves some at the range's ends, where the clamp is a kink)")
    ap.add_argument("--ccd_tol", type=float, default=0.0, help="task.ccd_tol (GJK/EPA tolerance, both simulators)")
    ap.add_argument("--ccd_iters", type=int, default=0, help="task.ccd_iters (GJK/EPA iterations, both simulators)")
    ap.add_argument("--grad_ref_tight", action="store_true", help="also central differences of the same engine built "
                    "with a tight GJK/EPA (1e-12, 200 iterations): a smooth direction that fails against its own build "
                    "but passes against the tight one is the default tolerance's slope error (pass_vs_tight). The "
                    "tight build runs in a child process: the engine holds one model per process (jax_ffi's _STATE)")
    ap.add_argument("--tight_worker", default="", help=argparse.SUPPRESS)
    ap.add_argument("--penetrate", action="store_true", help="each step from the object level with its head 3 mm into "
                    "the table, at rest (with --switch_off head: the narrow phase must give no head contact)")
    ap.add_argument("--switch_off", default="", choices=("", "head"), help="switch the head geom off in every world "
                    "(step 2's direct test: no engine contact on it, and the step still matches MuJoCo with it off)")
    ap.add_argument("--tolfloor", action="store_true", help="also step MuJoCo C with a tight GJK/EPA (1e-12, 200 "
                    "iterations) from the same state: the floor of its own tolerance (tpos, thand)")
    ap.add_argument("--dists", default="", help="only these pool distributions, comma separated (default all)")
    ap.add_argument("--lpeg", type=float, default=-1.0, help="with --cube: the L-peg and its socket (task.shape=lpeg, "
                    "goals=socket) at this clearance, m; the peg is put into the hole every --reseat steps")
    ap.add_argument("--reseat", type=int, default=10, help="with --lpeg: every this many steps the peg is put in the hole "
                    "(offset up to 1.2 x the clearance, tilted up to 4 deg, up to 5 mm high; every other time 5 mm "
                    "above the socket's top instead), at rest; MuJoCo drives it in between")
    ap.add_argument("--clamp_kv", type=int, default=-1, help="the engine adjoint's clamp_kv (0: MuJoCo Warp's, keeps "
                    "-kv lambda on a dof whose actuator force is clamped; 1: drops it, exact; -1: the engine's default)")
    ap.add_argument("--grad_dirs", default="all", choices=("all", "acted", "unacted"), help="gradient directions only "
                    "along the controls the policy moves (dscale > 0: acted) or only the others (the Sharpa's pad servo)")
    ap.add_argument("--iters", type=int, default=50, help="solver iterations of both simulators (engine and MuJoCo)")
    ap.add_argument("--mjinvw", default="own", choices=("own", "build"),
                    help="MuJoCo copies' constraint inverse weights: their own (mj_setConst) or the build model's (as "
                         "the engine with task.invweight=model)")
    return ap.parse_args(argv)


def _build_config(a):
    from handplay.task import HandplayConfig
    if not a.invweight:
        a.invweight = "model" if (a.cube or a.sizes) else "per_world"
    kw = dict(ccd_tol=a.ccd_tol, ccd_iters=a.ccd_iters, nativeccd=bool(a.nativeccd), cone=a.cone, impratio=a.impratio,
              timestep=a.timestep, control_dt=a.control_dt, goal_angle_min=0.0, goal_angle_max=180.0,
              invweight=a.invweight, table=a.table, hand=a.hand, self_pairs=a.self_pairs, self_margin=a.self_margin,
              hand_shapes=a.hand_shapes, hand_margin=a.hand_margin, hand_pad=a.hand_pad)
    if a.tight_worker:
        kw.update(ccd_tol=1e-12, ccd_iters=200)
    if a.arm:
        kw.update(arm="iiwa14", arm_table=True, arm_x=-0.9 if a.hand == "sharpa" else -1.1)
    if a.arm and a.table == "p2p" and a.hand == "sharpa":
        kw.update(arm_x=-0.8, arm_z=-0.53, arm_pose="p2p")
    if a.cube and a.shape:
        kw.update(shape=a.shape)
    if a.lpeg >= 0:
        assert a.cube, "--lpeg: with --cube"
        kw.update(shape="lpeg", goals="socket", socket_clear=a.lpeg)
    if a.cube and a.boxdims:
        hx, hy, hz = (float(x) for x in a.boxdims.split(","))
        kw.update(half=hx, half_y=hy, half_z=hz)
    if a.sizes:
        kw.update(sizes=a.sizes, inertia="body")
    elif not a.cube:
        kw.update(objects="p2p", obj_cyl=bool(a.cyl))
    return dataclasses.replace(HandplayConfig(), **kw)


def main(argv=None, cli_script=None):
    a = parse_args(argv)
    fp64 = os.environ.get("DK_FP64", "1").strip() not in ("", "0")
    import jax
    if fp64:
        jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    import mujoco
    from handplay import scene
    from handplay.task import HandplayTask

    cfg = _build_config(a)
    task = HandplayTask(cfg)
    env = task.make_env()
    tk = env.task
    c = tk.spec.consts(tk)
    L = c["L"]
    m0 = tk.original
    RD = np.float64 if fp64 else np.float32
    if a.tight_worker:
        return tight_worker(a.tight_worker, tk, jax, jnp, RD)

    P = None
    if a.cube or a.sizes:
        oids, dists = None, None
        B = 12 * a.per
    else:
        P = c["pool"]["P"]
        if a.switch_off == "head":
            P = dict(P)
            P["head_on"] = np.zeros_like(P["head_on"])
        keep = [int(x) for x in a.dists.split(",")] if a.dists else list(np.unique(P["dist"]))
        oids = np.concatenate([np.nonzero(P["dist"] == d)[0][:a.per] for d in np.unique(P["dist"]) if int(d) in keep])
        dists = P["dist"][oids]
        B = len(oids)

    s = env.batch_reset(jax.random.PRNGKey(a.seed), B)
    ts = s.ts
    q = np.array(ts.qpos, np.float64)
    v = np.zeros((B, tk.nv))
    aux = dict(ts.aux)
    if oids is not None:
        aux["oid"] = jnp.asarray(oids, jnp.float32)
        rz = c["pool"]["rest_z"][oids]
        q[:, L["obj_q"] + 2] = rz + 1e-3
        aux["rest_z"] = jnp.asarray(rz, jnp.float32)
        ms = [scene.p2p_model(m0, P, int(k)) for k in oids]
    elif a.sizes and a.mjexact:
        szs = np.asarray(c["sizes"], np.float64)
        exact = [mujoco.MjModel.from_xml_string(scene.compose(**dict(tk.spec.compose_kw, half=float(x[0]),
                                                                     half_y=float(x[1]), half_z=float(x[2]))))
                 for x in szs]
        ms = [exact[int(k)] for k in np.asarray(aux["oid"]).astype(int)]
    elif a.sizes:
        ms = [c["models"][int(k)] for k in np.asarray(aux["oid"]).astype(int)]
    else:
        ms = [m0] * B
    ms = [copy.deepcopy(mi) for mi in ms]
    if a.mjnative:
        for mi in ms:
            mi.opt.disableflags &= ~int(mujoco.mjtDisableBit.mjDSBL_NATIVECCD)
    for mi in ms:
        mi.opt.iterations, mi.opt.tolerance = a.iters, 1e-12
        if a.mjinvw == "build":
            mi.body_invweight0[:] = m0.body_invweight0
            mi.dof_invweight0[:] = m0.dof_invweight0

    if oids is not None:
        blk, inert = scene.p2p_block(P, tk.spec.p2p_g, dtype=np.float64)
        W, o_size, o_inert = tk._com
        com = np.zeros((B, W))
        com[:, o_size:o_size + blk.shape[1]] = blk[oids]
        com[:, o_inert[0]:o_inert[0] + 7] = inert[oids]
        com = jnp.asarray(com, RD)
    elif a.sizes:
        W, o_size, o_inert = tk._com
        sz = np.asarray(c["sizes"], np.float64)[np.asarray(aux["oid"]).astype(int)]
        com = np.zeros((B, W))
        com[:, o_size:o_size + 3] = sz
        com[:, o_inert[0]:o_inert[0] + 4] = np.concatenate([np.full((B, 1), cfg.mass), scene.box_inertia(cfg.mass, sz)], 1)
        com = jnp.asarray(com, RD)
    else:
        com = jnp.zeros((B, int(tk._com_words)), RD)

    ms_t = []
    if a.tolfloor:
        for mi in ms:
            mt = copy.deepcopy(mi)
            mt.opt.ccd_tolerance, mt.opt.ccd_iterations = 1e-12, 200
            ms_t.append(mt)

    lo, hi, dscale = (np.asarray(c[k], np.float64) for k in ("lo", "hi", "dscale"))
    read = np.asarray(c["read"], np.float64)
    tgt = np.clip(q @ read.T, lo, hi)
    n_sub = int(tk.n_sub)
    warm0 = jnp.zeros(ts.warm.shape, RD)
    fr = jnp.ones((B,), RD)
    ckw = {} if a.clamp_kv < 0 else {"clamp_kv": a.clamp_kv}

    @jax.jit
    def eng(qq, vv, uu):
        q1, v1, _w, ctab = tk._ffi.step(qq, vv, warm0, uu, fr, com, iterations=a.iters, substeps=n_sub, contacts=True, **ckw)
        con = tk._ffi.contact_table(ctab)
        return q1, v1, jnp.sum(con["valid"], -1), con["pair"], con["dist"], con["pos"]

    pnames = pair_names(tk.model)
    ctx = dict(a=a, cfg=cfg, tk=tk, c=c, L=L, B=B, m0=m0, ms=ms, ms_t=ms_t, RD=RD, fp64=fp64, P=P, oids=oids,
               dists=dists, q=q, v=v, lo=lo, hi=hi, dscale=dscale, tgt=tgt, com=com, warm0=warm0, fr=fr,
               n_sub=n_sub, ckw=ckw)
    summ, grad_states, cstat, dump, rng = run_forward(ctx, eng, pnames)
    if a.grad and grad_states:
        script_path = cli_script or (Path(__file__).resolve().parents[1] / "check_p2p_parity.py")
        summ["grad"] = run_grad(ctx, eng, pnames, grad_states, rng, script_path)

    V = {"one_step": {k: verdict_one_step(summ[k]) for k in ("table", "hand")}}
    if dists is not None:
        V["one_step_per_dist"] = {d: {k: verdict_one_step(v[k]) for k in ("all", "hand")} for d, v in summ["per_dist"].items()}
    if "grad" in summ:
        sts = [x for r in summ["grad"]["rows"] for x in r["status"]]
        V["grad"] = {k: sts.count(k) for k in ("pass", "pass_vs_tight", "pass_trend", "mujoco_rough", "fail")}
    flat = ([x["pass"] for x in V["one_step"].values() if x]
            + [x["pass"] for d in V.get("one_step_per_dist", {}).values() for x in d.values() if x])
    V["pass"] = all(flat) and V.get("grad", {}).get("fail", 0) == 0 and V.get("grad", {}).get("mujoco_rough", 0) == 0
    summ["verdict"] = V
    summ["nbody"] = int(tk.model.nbody)
    arm_ = np.asarray(tk.model.dof_armature)
    summ["armature"] = {"dofs_nonzero": int((arm_ > 0).sum()), "nv": int(len(arm_)), "max": float(arm_.max()),
                        "min_nonzero": float(arm_[arm_ > 0].min()) if (arm_ > 0).any() else 0.0}
    if a.cdump:
        summ["contacts"] = cstat
    if a.dump:
        dd = Path(a.dump)
        dd.mkdir(parents=True, exist_ok=True)
        np.savez(dd / "states.npz", **{k: np.asarray(v) for k, v in dump.items()})
        for i, mi in enumerate(ms):
            mujoco.mj_saveModel(mi, str(dd / f"w{i}.mjb"), None)
        (dd / "pairs.json").write_text(json.dumps({"pnames": pnames, "n_sub": n_sub}))
    Path(a.out).write_text(json.dumps(summ, indent=1))
    print(json.dumps({"verdict_pass": summ["verdict"]["pass"], "grad_status": summ["verdict"].get("grad")}), flush=True)
    print(json.dumps({k: summ[k] for k in ("fp64", "worlds", "all", "table", "hand")} |
                     ({"grad": {k: v for k, v in summ["grad"].items() if k != "rows"}} if "grad" in summ else {})),
          flush=True)
    return 0
