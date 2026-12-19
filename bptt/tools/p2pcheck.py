"""The engine against MuJoCo C on Play2Perfect's objects (task.objects=p2p), one control step at a time.

  DK_FP64=1 python tools/p2pcheck.py OUT.json [--per 4] [--steps 60] [--cyl 0|1] [--cube] [--grad 8]

Worlds: --per objects of every pool distribution (the cube with --cube, as the floor of the comparison). Each world
starts from the task's reset; MuJoCo C (each world on its own model copy, scene.p2p_model) drives the trajectory:
the hand moves down onto the object for the first third of the steps, then takes random actions. At every control
step the engine takes the same state (qpos, qvel, zero warm start, as MuJoCo's warm start is also zeroed) and the
same servo targets, and both simulate one control step (n_sub substeps); the object's position (m), orientation
(rad) and velocity differences and the hand's joint difference are recorded with the contacts MuJoCo had (object on
the table, a hand part on the object).

--grad G: at G states (with a hand-object contact where there is one), the engine's gradient of a fixed random
linear function of the next state with respect to the servo targets against central differences of the engine
itself (step 1e-6 in float64), as the relative error of the projected gradient along random directions.

One JSON object to OUT.json and a summary line to stdout: per distribution and overall, median / p99 / max of each
difference, split by contact class.
"""
import argparse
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
    ap.add_argument("--per", type=int, default=4)
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--cyl", type=int, default=1)
    ap.add_argument("--cube", action="store_true")
    ap.add_argument("--grad", type=int, default=8)
    ap.add_argument("--timestep", type=float, default=0.02 / 3)
    ap.add_argument("--control_dt", type=float, default=0.02, help="control step (= --timestep: one substep per step, "
                    "so the engine's contact table is the start state's)")
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--invweight", default="", help="task.invweight (model, per_world, per_world_mass); default: "
                    "per_world with the pool objects (which require it), else model")
    ap.add_argument("--arm", action="store_true", help="the hand on the KUKA arm (links touching the table)")
    ap.add_argument("--table", default="plane", choices=("plane", "p2p"), help="task.table")
    ap.add_argument("--hand", default="shadow", choices=("shadow", "sharpa"), help="task.hand (sharpa: arm_x -0.9)")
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
    ap.add_argument("--cone", default="pyramidal", choices=("pyramidal", "elliptic"), help="task.cone (elliptic with "
                    "per-world parameters: an engine with feat/elliptic-world-params and $P2P_ELLIPTIC_PARAMS=1)")
    ap.add_argument("--soft", default="", choices=("", "tproll", "stressball", "spatula"), help="with --cube: "
                    "task.soft, the deformable object (handplay.soft_objects) in place of the box")
    ap.add_argument("--soft_params", default="", help="with --soft: task.soft_params")
    ap.add_argument("--noslip", type=int, default=0, help="task.noslip (MuJoCo's noslip_iterations, both simulators)")
    ap.add_argument("--noslip_tol", type=float, default=-1.0, help="task.noslip_tol (0: every sweep, converged)")
    ap.add_argument("--noslip_pairs", default="", choices=("", "objects"), help="task.noslip_pairs")
    ap.add_argument("--mj_ls_tight", action="store_true", help="MuJoCo C reference with a tight line search (200 "
                    "iterations, tolerance 1e-8): its default stops Newton early at some elliptic states")
    ap.add_argument("--probe", default="", help="WORLD:STEP: that world's step substep by substep, engine against "
                    "MuJoCo C (each substep from MuJoCo's state), with MuJoCo's contact forces")
    ap.add_argument("--obj_condim", type=int, default=3, help="task.obj_condim (4: torsional friction on the tool)")
    ap.add_argument("--obj_torsion", type=float, default=0.005, help="task.obj_torsion, m")
    ap.add_argument("--torsion_on", default="obj", choices=("obj", "tips"), help="task.torsion_on")
    ap.add_argument("--grad_ref_tight", action="store_true", help="also central differences of the same engine built "
                    "with a tight GJK/EPA (1e-12, 200 iterations): a smooth direction that fails against its own build "
                    "but passes against the tight one is the default tolerance's slope error (pass_vs_tight). The "
                    "tight build runs in a child process: the engine holds one model per process (jax_ffi's _STATE)")
    ap.add_argument("--tight_worker", default="", help=argparse.SUPPRESS)   # internal: the child of --grad_ref_tight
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
    a = ap.parse_args()
    fp64 = os.environ.get("DK_FP64", "1").strip() not in ("", "0")
    import jax
    if fp64:
        jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    import mujoco
    from handplay import scene
    from handplay.task import HandplayConfig, HandplayTask
    from nablaengine.envs.env import TaskState

    if not a.invweight:
        a.invweight = "model" if (a.cube or a.sizes) else "per_world"
    kw = dict(ccd_tol=a.ccd_tol, ccd_iters=a.ccd_iters, nativeccd=bool(a.nativeccd), cone=a.cone, timestep=a.timestep, control_dt=a.control_dt, goal_angle_min=0.0, goal_angle_max=180.0, invweight=a.invweight, noslip=a.noslip, noslip_tol=a.noslip_tol, noslip_pairs=a.noslip_pairs, obj_condim=a.obj_condim, obj_torsion=a.obj_torsion, torsion_on=a.torsion_on)
    if a.tight_worker:
        kw.update(ccd_tol=1e-12, ccd_iters=200)
    if a.arm:
        kw.update(arm="iiwa14", arm_table=True, arm_x=-0.9 if a.hand == "sharpa" else -1.1)
    if a.arm and a.table == "p2p" and a.hand == "sharpa":   # Play2Perfect's arm base and configuration
        kw.update(arm_x=-0.8, arm_z=-0.53, arm_pose="p2p")
    kw.update(table=a.table, hand=a.hand)
    if a.cube and a.shape:
        kw.update(shape=a.shape)
    if a.soft:
        assert a.cube and not a.shape and not a.boxdims, "--soft: with --cube, not with --shape or --boxdims"
        kw.update(soft=a.soft, soft_params=a.soft_params)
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
    cfg = dataclasses.replace(HandplayConfig(), **kw)
    task = HandplayTask(cfg)
    env = task.make_env()
    tk = env.task
    c = tk.spec.consts(tk)
    L = c["L"]
    m0 = tk.original
    RD = np.float64 if fp64 else np.float32
    if a.tight_worker:
        return _tight_worker(a.tight_worker, tk, jax, jnp, RD)

    # worlds: --per objects of every distribution (or B cube worlds)
    if a.cube or a.sizes:
        oids, dists = None, None
        B = 12 * a.per
    else:
        P = c["pool"]["P"]
        if a.switch_off == "head":   # step 2's direct test: every world's head off, engine (per-world block) and MuJoCo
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
    if oids is not None:                            # put the chosen objects in, resting on the table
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
    import copy as _copy
    ms = [_copy.deepcopy(mi) for mi in ms]
    if a.mjnative:
        for mi in ms:
            mi.opt.disableflags &= ~int(mujoco.mjtDisableBit.mjDSBL_NATIVECCD)
    for mi in ms:
        mi.opt.iterations, mi.opt.tolerance = a.iters, 1e-12
        if a.mj_ls_tight:    # MuJoCo's default line search (50 iterations, 0.01) stops Newton early on some elliptic
            mi.opt.ls_iterations, mi.opt.ls_tolerance = 200, 1e-8   # states; the engine's solve reaches the minimum
        if a.mjinvw == "build":
            mi.body_invweight0[:] = m0.body_invweight0
            mi.dof_invweight0[:] = m0.dof_invweight0
    if oids is not None:   # the per-world rows in float64 from the pool itself (the task's tables are float32)
        blk, inert = scene.p2p_block(P, tk.spec.p2p_g, dtype=np.float64)
        W, o_size, o_inert = tk._com
        com = np.zeros((B, W))
        com[:, o_size:o_size + blk.shape[1]] = blk[oids]
        com[:, o_inert[0]:o_inert[0] + 7] = inert[oids]
        com = jnp.asarray(com, RD)
    elif a.sizes:          # float64 rows: each world's box and its uniform-box inertia
        W, o_size, o_inert = tk._com
        sz = np.asarray(c["sizes"], np.float64)[np.asarray(aux["oid"]).astype(int)]   # the values sized_models used
        com = np.zeros((B, W))
        com[:, o_size:o_size + 3] = sz
        com[:, o_inert[0]:o_inert[0] + 4] = np.concatenate([np.full((B, 1), cfg.mass), scene.box_inertia(cfg.mass, sz)], 1)
        com = jnp.asarray(com, RD)
    else:
        com = jnp.zeros((B, int(tk._com_words)), RD)
    datas = [mujoco.MjData(mi) for mi in ms]
    datas_f = [mujoco.MjData(mi) for mi in ms]
    ms_t = []
    if a.tolfloor:      # MuJoCo C with a tight GJK/EPA (tolerance 1e-12, 200 iterations): its own tolerance's effect
        for mi in ms:
            mt = _copy.deepcopy(mi)
            mt.opt.ccd_tolerance, mt.opt.ccd_iterations = 1e-12, 200
            ms_t.append(mt)
    datas_t = [mujoco.MjData(mi) for mi in ms_t]
    rng_f = np.random.default_rng(a.seed + 100)
    lo, hi, dscale = (np.asarray(c[k], np.float64) for k in ("lo", "hi", "dscale"))
    read = np.asarray(c["read"], np.float64)
    tgt = np.clip(q @ read.T, lo, hi)
    bz = int(L["base_act"][2]) if not L["arm"] else None
    n_sub = int(tk.n_sub)
    warm0 = jnp.zeros(ts.warm.shape, RD)
    fr = jnp.ones((B,), RD)

    ckw = {} if a.clamp_kv < 0 else {"clamp_kv": a.clamp_kv}

    @jax.jit
    def eng1(qq, vv, uu):   # one substep (--probe); the warm buffer out is the substep's qacc
        q1, v1, w1 = tk._ffi.step(qq, vv, warm0, uu, fr, com, iterations=a.iters, substeps=1, **ckw)
        return q1, v1, w1

    @jax.jit
    def eng(qq, vv, uu):
        q1, v1, _w, ctab = tk._ffi.step(qq, vv, warm0, uu, fr, com, iterations=a.iters, substeps=n_sub, contacts=True, **ckw)
        con = tk._ffi.contact_table(ctab)
        return q1, v1, jnp.sum(con["valid"], -1), con["pair"], con["dist"], con["pos"]

    # engine pair -> (geom name, geom name) in the engine's order
    from nablaengine.forest_engine.step import pair_order
    me = tk.model
    pnames = []
    for pp in range(me.npair):
        g1, g2 = pair_order(me, int(me.pair_geom1[pp]), int(me.pair_geom2[pp]))
        pnames.append((me.geom(g1).name, me.geom(g2).name))
    cstat = {"pairs_compared": 0, "mismatch": {}, "detail": []}

    def compare_contacts(i, t, mi, d, cp, cd, cx):
        """Per geom pair: the engine's contacts (count, sorted depths) against MuJoCo's at the same state."""
        eng_c, mj_c = {}, {}
        for k in range(len(cp)):
            if cp[k] >= 0:
                key = tuple(sorted(pnames[int(cp[k])]))
                eng_c.setdefault(key, []).append((cd[k], cx[k].tolist()))
        for j in range(d.ncon):
            cc = d.contact[j]
            key = tuple(sorted((mi.geom(cc.geom[0]).name, mi.geom(cc.geom[1]).name)))
            mj_c.setdefault(key, []).append((float(cc.dist), cc.pos.tolist()))
        for key in set(eng_c) | set(mj_c):
            e, mj = sorted(x[0] for x in eng_c.get(key, [])), sorted(x[0] for x in mj_c.get(key, []))
            cstat["pairs_compared"] += 1
            bad = len(e) != len(mj) or (len(e) and max(abs(x - y) for x, y in zip(e, mj)) > 1e-9)
            if bad:
                kind = "/".join(sorted(str(mujoco.mjtGeom(int(mi.geom_type[mi.geom(nm).id]))).split(".")[-1].replace(
                    "mjGEOM_", "") for nm in key))
                cstat["mismatch"][kind] = cstat["mismatch"].get(kind, 0) + 1
                if len(cstat["detail"]) < a.cdump and any(nm.startswith("obj") for nm in key):
                    cstat["detail"].append({"world": i, "step": t, "pair": key, "engine": eng_c.get(key, []),
                                            "mujoco": mj_c.get(key, [])})

    dump = {"q": [], "cpair": [], "cdist": [], "cpos": []}
    rng = np.random.default_rng(a.seed)
    ob = L["obj_body"]
    oq, ov = L["obj_q"], L["obj_v"]
    hand_q = np.asarray(L["hand_q"])
    recs = []
    grad_states = []
    rng_s = np.random.default_rng(a.seed + 7)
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
                                                 else float(m0.geom_size[tg][2]))   # a plane's surface is its origin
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
                    compare_contacts(i, t, mi, d, cpair[i], cdist[i], cpos[i])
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
        if a.probe and t == int(a.probe.split(":")[1]):   # one world, substep by substep, engine against MuJoCo C
            W = int(a.probe.split(":")[0])
            qs, vs = jnp.asarray(q, RD), jnp.asarray(v, RD)
            dpr = mujoco.MjData(ms[W])
            dpr.qpos[:], dpr.qvel[:], dpr.ctrl[:] = q[W], v[W], tgt[W]
            dpr.qacc_warmstart[:] = 0.0
            def objective(m_, d_, qacc):   # MuJoCo's solver cost at an acceleration (parity/hoi/contacts_check.py)
                Ma = np.zeros(m_.nv)
                mujoco.mj_mulM(m_, d_, Ma, qacc)
                cost = np.zeros(1)
                if d_.nefc:
                    jar = np.zeros(d_.nefc)
                    mujoco.mj_mulJacVec(m_, d_, jar, qacc)
                    jar -= d_.efc_aref
                    mujoco.mj_constraintUpdate(m_, d_, jar, cost, 0)
                return float(cost[0] + 0.5 * (Ma - d_.qfrc_smooth) @ (qacc - d_.qacc_smooth))
            for k in range(n_sub):
                qs, vs, ws = eng1(qs, vs, jnp.asarray(tgt, RD))
                mujoco.mj_forward(ms[W], dpr)
                qa_m = dpr.qacc.copy()
                qa_e = np.asarray(ws, np.float64)[W][:ms[W].nv]
                c_m, c_e = objective(ms[W], dpr, qa_m), objective(ms[W], dpr, qa_e)
                alt = {}
                o0 = (ms[W].opt.solver, ms[W].opt.iterations, ms[W].opt.ls_iterations, ms[W].opt.ls_tolerance)
                for nm_, sv, it_, lsi, lst in (("newton_ls200", mujoco.mjtSolver.mjSOL_NEWTON, 1000, 200, 1e-8),
                                               ("cg_5000", mujoco.mjtSolver.mjSOL_CG, 5000, 200, 1e-8)):
                    ms[W].opt.solver, ms[W].opt.iterations, ms[W].opt.ls_iterations, ms[W].opt.ls_tolerance = sv, it_, lsi, lst
                    dalt = mujoco.MjData(ms[W])
                    dalt.qpos[:], dalt.qvel[:], dalt.ctrl[:] = dpr.qpos, dpr.qvel, dpr.ctrl
                    dalt.act[:] = dpr.act
                    dalt.qacc_warmstart[:] = 0.0
                    mujoco.mj_forward(ms[W], dalt)
                    alt[nm_] = dict(cost=objective(ms[W], dalt, dalt.qacc.copy()), niter=int(dalt.solver_niter[0]),
                                    dq_engine=float(np.abs(dalt.qacc - qa_e).max()))
                ms[W].opt.solver, ms[W].opt.iterations, ms[W].opt.ls_iterations, ms[W].opt.ls_tolerance = o0
                print("PROBE_ALT", json.dumps(dict(substep=k, mujoco_default_niter=int(dpr.solver_niter[0]), **alt)), flush=True)
                mujoco.mj_forward(ms[W], dpr)
                print("PROBE_COST", json.dumps(dict(substep=k, cost_mujoco=c_m, cost_engine=c_e,
                                                    qacc_maxdiff=float(np.abs(qa_m - qa_e).max()),
                                                    nefc=int(dpr.nefc), efc_type=[int(x) for x in dpr.efc_type],
                                                    efc_D=[float(x) for x in dpr.efc_D],
                                                    efc_aref=[float(x) for x in dpr.efc_aref])), flush=True)
                mujoco.mj_forward(ms[W], dpr)
                mujoco.mj_step(ms[W], dpr)
                mujoco.mj_forward(ms[W], dpr)
                qe_, ve_ = np.asarray(qs, np.float64)[W], np.asarray(vs, np.float64)[W]
                cons = []
                for j in range(dpr.ncon):
                    cc = dpr.contact[j]
                    f6 = np.zeros(6)
                    mujoco.mj_contactForce(ms[W], dpr, j, f6)
                    cons.append([ms[W].geom(cc.geom[0]).name, ms[W].geom(cc.geom[1]).name, round(float(cc.dist), 7),
                                 [round(x, 5) for x in f6[:3]]])
                print("PROBE", json.dumps(dict(world=W, step=t, substep=k,
                      obj_pos_engine=qe_[oq:oq + 3].round(7).tolist(), obj_pos_mujoco=dpr.qpos[oq:oq + 3].round(7).tolist(),
                      obj_vel_engine=ve_[ov:ov + 6].round(5).tolist(), obj_vel_mujoco=dpr.qvel[ov:ov + 6].round(5).tolist(),
                      hand_err=float(np.abs(qe_[hand_q] - dpr.qpos[hand_q]).max()),
                      mujoco_contacts=cons, mujoco_iters=int(dpr.solver_niter[0]))), flush=True)
                qs, vs = jnp.asarray(np.tile(dpr.qpos, (B, 1)), RD), jnp.asarray(np.tile(dpr.qvel, (B, 1)), RD)
                if k == 0:
                    pass
            print("PROBE_START", json.dumps(dict(q=q[W].round(9).tolist(), v=v[W].round(9).tolist(),
                                                 u=tgt[W].round(9).tolist())), flush=True)
        qe, qm = q1e[:, oq + 3:oq + 7], q1m[:, oq + 3:oq + 7]
        ang = 2 * np.arccos(np.clip(np.abs(np.sum(qe * qm, -1)), 0, 1))
        rec = dict(fpos=np.abs(q1f[:, oq:oq + 3] - q1m[:, oq:oq + 3]).max(-1),
                   fhand=np.abs(q1f[:, hand_q] - q1m[:, hand_q]).max(-1),
                   tpos=np.abs(q1t[:, oq:oq + 3] - q1m[:, oq:oq + 3]).max(-1) if ms_t else np.zeros(B),
                   thand=np.abs(q1t[:, hand_q] - q1m[:, hand_q]).max(-1) if ms_t else np.zeros(B),
                   pos=np.abs(q1e[:, oq:oq + 3] - q1m[:, oq:oq + 3]).max(-1), ang=ang,
                   vel=np.abs(v1e[:, ov:ov + 6] - v1m[:, ov:ov + 6]).max(-1),
                   hand=np.abs(q1e[:, hand_q] - q1m[:, hand_q]).max(-1), cls=cls, nce=nce, ncm=ncm)
        recs.append(rec)
        for i in np.nonzero(cls == 2)[0][:2]:
            grad_states.append((q[i].copy(), v[i].copy(), tgt[i].copy(), i))
        q, v = q1m, v1m
    R = {k: np.stack([r[k] for r in recs], 1) for k in recs[0]}   # (B, steps)
    _w = np.argsort(-(R["pos"] + R["hand"]), axis=None)[:8]          # the worst steps, for a look at the state
    worst = [dict(world=int(i), step=int(t), pos=float(R["pos"][i, t]), hand=float(R["hand"][i, t]),
                  cls=int(R["cls"][i, t]), nce=int(R["nce"][i, t]), ncm=int(R["ncm"][i, t]))
             for i, t in zip(*np.unravel_index(_w, R["pos"].shape))]

    def stats(mask):
        out = {"n": int(mask.sum())}
        for k in ("pos", "ang", "vel", "hand") + (("fpos", "fhand") if a.floor else ()) + (("tpos", "thand") if ms_t else ()):
            x = R[k][mask]
            out[k] = [float(np.median(x)), float(np.percentile(x, 99)), float(x.max())] if x.size else None
        if mask.any():   # contacts of the last substep: engine (valid rows) and MuJoCo (ncon)
            out["ncon_equal"] = float(np.mean(R["nce"][mask] == R["ncm"][mask]))
            out["ncon_engine_mujoco_max"] = [float(R["nce"][mask].max()), float(R["ncm"][mask].max())]
        return out
    summ = {"maxcon": int(tk.info.get("maxcon", -1)), "fp64": fp64, "invweight": a.invweight, "arm": a.arm, "iters": a.iters, "mjinvw": a.mjinvw, "timestep": a.timestep, "n_sub": n_sub, "worlds": B, "steps": a.steps,
            "all": stats(np.ones_like(R["cls"], bool)), "free": stats(R["cls"] == 0), "table": stats(R["cls"] == 1), "hand": stats(R["cls"] == 2),
            # the same classes where both simulators had the same contact count in the last substep
            "table_same_ncon": stats((R["cls"] == 1) & (R["nce"] == R["ncm"])),
            "hand_same_ncon": stats((R["cls"] == 2) & (R["nce"] == R["ncm"]))}
    if dists is not None:
        summ["per_dist"] = {int(d): {"all": stats(np.broadcast_to((dists == d)[:, None], R["cls"].shape)),
                                     "hand": stats((dists == d)[:, None] & (R["cls"] == 2)),
                                     "hand_same_ncon": stats((dists == d)[:, None] & (R["cls"] == 2)
                                                             & (R["nce"] == R["ncm"]))}
                            for d in np.unique(dists)}

    # gradient of a random linear function of the next state against central differences of the engine
    gres, scans = [], []

    def trend(fun, an):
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
    if a.grad and grad_states:
        key = jax.random.PRNGKey(11)
        wq = jax.random.normal(key, (tk.nq,), RD)
        wv = 0.1 * jax.random.normal(jax.random.fold_in(key, 1), (tk.nv,), RD)
        sel = grad_states[:: max(1, len(grad_states) // a.grad)][:a.grad]
        h = 1e-6 if fp64 else 1e-3
        dvecs = np.zeros((len(sel), 4, tk.nu))       # drawn up front (the same draws, in the same order, as before)
        for si, (qq, vv, uu, i) in enumerate(sel):
            free_u = (np.asarray(uu) > np.asarray(lo) + 1e-9) & (np.asarray(uu) < np.asarray(hi) - 1e-9)
            for di in range(4):
                dvec = rng.normal(size=tk.nu)
                if a.grad_free:      # only the controls inside their range (a clamped one is a kink at u itself)
                    dvec = dvec * free_u
                if a.grad_dirs != "all":
                    dvec = dvec * ((dscale > 0) == (a.grad_dirs == "acted"))
                    if not np.any(dvec):
                        dvec = ((dscale > 0) == (a.grad_dirs == "acted")).astype(np.float64)
                dvecs[si, di] = dvec / np.linalg.norm(dvec)
        fd_tight = None
        if a.grad_ref_tight:   # central differences of the tight build (GJK/EPA 1e-12, 200 iterations), own process
            import subprocess
            import tempfile
            with tempfile.TemporaryDirectory() as tmp:
                req = os.path.join(tmp, "req.npz")
                np.savez(req, q=np.stack([x[0] for x in sel]), v=np.stack([x[1] for x in sel]),
                         u=np.stack([x[2] for x in sel]), i=np.asarray([x[3] for x in sel]), dvec=dvecs, h=h,
                         wq=np.asarray(wq), wv=np.asarray(wv), com=np.asarray(com), warm=np.asarray(warm0),
                         fr=np.asarray(fr), iters=a.iters, n_sub=n_sub)
                subprocess.run([sys.executable, str(Path(__file__).resolve()), *sys.argv[1:], "--tight_worker", req],
                               check=True)
                fd_tight = np.load(os.path.join(tmp, "req_out.npz"))["fd"]
        for si, (qq, vv, uu, i) in enumerate(sel):
            Q = jnp.broadcast_to(jnp.asarray(qq, RD), (B, tk.nq))
            V = jnp.broadcast_to(jnp.asarray(vv, RD), (B, tk.nv))

            def f(u):
                U = jnp.broadcast_to(u, (B, tk.nu))
                q1, v1 = _step(U)
                return jnp.sum(q1[i] * wq) + jnp.sum(v1[i] * wv)

            def _step(U):
                out = tk._ffi.step(Q, V, warm0, U, fr, com, iterations=a.iters, substeps=n_sub, **ckw)
                return out[0], out[1]
            u0 = jnp.asarray(uu, RD)
            g = np.asarray(jax.jit(jax.grad(f))(u0), np.float64)
            _q, _v, _n, cp_, cd_, _x = eng(Q, V, jnp.broadcast_to(u0, (B, tk.nu)))   # contacts at the last substep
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
                fwd, bwd = (fp_ - f0) / h, (f0 - fm) / h      # one-sided slopes: unequal at a kink
                an = float(g @ dvec)
                sc = max(abs(fwd), abs(bwd), abs(an), 1e-9)
                errs.append(abs(an - fd) / max(abs(fd), abs(an), 1e-9))
                k = abs(fwd - bwd) / sc > 1e-3                 # (smooth: |fwd - bwd| ~ h |f''| << 1e-3 |f'|)
                kink.append(bool(k))
                status.append("pass" if errs[-1] <= 1e-3 else "fail")
                if fd_tight is not None:   # the default build's gradient against central differences of the tight build
                    fd2 = float(fd_tight[si, di])
                    tight.append(abs(an - fd2) / max(abs(fd2), abs(an), 1e-9))
                    if status[-1] == "fail" and not k and tight[-1] <= 1e-3:
                        status[-1] = "pass_vs_tight"    # the default GJK/EPA's own slope error, not the gradient's
                if k and fp64:      # at a kink: one-sided slopes at shrinking steps (several kinks within h blur them)
                    best = min(abs(an - fwd), abs(an - bwd)) / sc
                    for hh in (1e-7, 1e-8, 1e-9):
                        fpp, fmm = float(fj(u0 + hh * dvec)), float(fj(u0 - hh * dvec))
                        best = min(best, abs(an - (fpp - f0) / hh) / sc, abs(an - (f0 - fmm) / hh) / sc)
                    if best > 0.05:   # an outlier: smaller steps, and the kinks within +-1e-6 on a 1e-8 grid
                        for hh in (1e-10, 1e-11):
                            fpp, fmm = float(fj(u0 + hh * dvec)), float(fj(u0 - hh * dvec))
                            best = min(best, abs(an - (fpp - f0) / hh) / sc, abs(an - (f0 - fmm) / hh) / sc)
                        ts = np.linspace(-1e-6, 1e-6, 201)
                        fs = np.asarray([float(fj(u0 + t * dvec)) for t in ts])
                        sl = np.diff(fs) / np.diff(ts)
                        jumps = np.abs(np.diff(sl)) / sc > 1e-3
                        # the same scalar through MuJoCo C's own step (its copy of world i) on the same grid: is the
                        # fine-scale roughness the engine's, or MuJoCo's too?
                        dm = mujoco.MjData(ms[i])
                        wqn, wvn = np.asarray(wq, np.float64), np.asarray(wv, np.float64)

                        def fmj(u):
                            mujoco.mj_resetData(ms[i], dm)
                            dm.qpos[:], dm.qvel[:], dm.ctrl[:] = np.asarray(qq), np.asarray(vv), u
                            mujoco.mj_step(ms[i], dm, n_sub)
                            return float(dm.qpos @ wqn + dm.qvel @ wvn)
                        u0n = np.asarray(uu, np.float64)
                        fsm = np.asarray([fmj(u0n + t * dvec) for t in ts])
                        slm = np.diff(fsm) / np.diff(ts)
                        jm = np.abs(np.diff(slm)) / sc > 1e-3
                        # MuJoCo's own step as rough as the engine's on this grid: finite differences cannot check it
                        status[-1] = "mujoco_rough" if int(jm.sum()) >= 100 else "fail"
                        tr_e = trend(lambda t: float(fj(u0 + t * dvec)), an)
                        tr_m = trend(lambda t: fmj(u0n + t * dvec), an)
                        if status[-1] == "mujoco_rough" and tr_e["err"] <= 0.05:
                            status[-1] = "pass_trend"
                        scans.append({"world": int(i), "best": float(best), "kinks_in_2e-6": int(jumps.sum()),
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
                        # no kink seen at h, yet off: roughness finer than h (both one-sided slopes then average
                        # over many kinks and can agree): the same 1e-8 grid scan, the engine's and MuJoCo C's
                        ts = np.linspace(-1e-6, 1e-6, 201)
                        sl = np.diff(np.asarray([float(fj(u0 + t * dvec)) for t in ts])) / np.diff(ts)
                        dm = mujoco.MjData(ms[i])
                        wqn, wvn = np.asarray(wq, np.float64), np.asarray(wv, np.float64)

                        def fmj(u):
                            mujoco.mj_resetData(ms[i], dm)
                            dm.qpos[:], dm.qvel[:], dm.ctrl[:] = np.asarray(qq), np.asarray(vv), u
                            mujoco.mj_step(ms[i], dm, n_sub)
                            return float(dm.qpos @ wqn + dm.qvel @ wvn)
                        u0n = np.asarray(uu, np.float64)
                        slm = np.diff(np.asarray([fmj(u0n + t * dvec) for t in ts])) / np.diff(ts)
                        je, jm = np.abs(np.diff(sl)) / sc > 1e-3, np.abs(np.diff(slm)) / sc > 1e-3
                        status[-1] = "mujoco_rough" if int(jm.sum()) >= 100 else "fail"
                        tr_e = trend(lambda t: float(fj(u0 + t * dvec)), an)
                        tr_m = trend(lambda t: fmj(u0n + t * dvec), an)
                        if status[-1] == "mujoco_rough" and tr_e["err"] <= 0.05:
                            status[-1] = "pass_trend"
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
        summ["grad"] = {"states": len(gres), "rel_err_median": float(np.median([e for r in gres for e in r["rel_err"]])),
                        "rel_err_max": float(np.max([e for r in gres for e in r["rel_err"]])),
                        "pass_1e-3": int(sum(max(r["rel_err"]) < 1e-3 for r in gres)),
                        "smooth_dirs": int(sum(not k for r in gres for k in r["kink"])),
                        "kink_dirs": int(sum(k for r in gres for k in r["kink"])),
                        "smooth_rel_err_max": max([e for r in gres for e, k in zip(r["rel_err"], r["kink"]) if not k],
                                                  default=None),
                        "smooth_rel_err_median": (float(np.median(_sm)) if (_sm := [e for r in gres for e, k in
                                                  zip(r["rel_err"], r["kink"]) if not k]) else None),
                        "kink_one_sided_max": max([e for r in gres for e, k in zip(r["rel_err_one_sided"], r["kink"])
                                                   if k], default=None),
                        "outlier_scans": scans, "rows": gres}
    def verdict(st, ratio=3.0, absol=1e-9):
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
    V = {"one_step": {c: verdict(summ[c]) for c in ("table", "hand")}}
    if dists is not None:
        V["one_step_per_dist"] = {d: {c: verdict(v[c]) for c in ("all", "hand")} for d, v in summ["per_dist"].items()}
    if "grad" in summ:
        sts = [x for r in summ["grad"]["rows"] for x in r["status"]]
        V["grad"] = {k: sts.count(k) for k in ("pass", "pass_vs_tight", "pass_trend", "mujoco_rough", "fail")}
    flat = [x["pass"] for x in V["one_step"].values() if x] + [x["pass"] for d in V.get("one_step_per_dist", {}).values()
                                                              for x in d.values() if x]
    V["pass"] = all(flat) and V.get("grad", {}).get("fail", 0) == 0 and V.get("grad", {}).get("mujoco_rough", 0) == 0
    summ["verdict"] = V
    summ["nbody"] = int(tk.model.nbody)
    summ["worst"] = worst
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


def _tight_worker(req, tk, jax, jnp, RD):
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
            out = tk._ffi.step(Q, V, warm0, jnp.broadcast_to(u, (B, tk.nu)), fr, com, iterations=iters,
                               substeps=n_sub)
            return jnp.sum(out[0][i] * wq) + jnp.sum(out[1][i] * wv)
        fj2 = jax.jit(f2)
        u0 = jnp.asarray(r["u"][si], RD)
        for di in range(fd.shape[1]):
            d = jnp.asarray(r["dvec"][si, di], RD)
            fd[si, di] = (float(fj2(u0 + h * d)) - float(fj2(u0 - h * d))) / (2 * h)
    np.savez(req.replace(".npz", "_out.npz"), fd=fd)
    print(json.dumps(dict(tight_worker=len(r["i"]))), flush=True)


if __name__ == "__main__":
    sys.exit(main())
