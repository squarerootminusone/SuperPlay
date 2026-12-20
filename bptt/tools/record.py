"""Recordings of policy rollouts for the interactive replay viewer (play2perfect-timing timing/bench/replay.js).
Copied from play2perfect-adapt bptt/tools/record.py, with Play2Perfect's objects (task.objects = p2p): each episode
keeps its own object, so it gets its own physics model (scene.p2p_model) for the contacts, and its object geoms go
into its episode file (extra_geoms, goal_geoms) instead of the shared robot drawing.

  python tools/record.py rollout RUN OUT [--episodes 3] [--fail 3] [--envs 256] [--seed 1] [--steps T] [--set task.x=y ...]
  python tools/record.py export OUT [--every 1]

rollout (needs the engine): RUN's last light checkpoint (the actor the evals score), deterministic, from the
evaluator's starts (same envs and seed as the run's eval protocol give the same worlds). Per control step: qpos, qvel,
the servo targets applied from that state (ctrl), the goal, the reward terms, the errors, the success latch and, with
chained goals (task.goals = p2p), the goals reached so far. Successes and failures are picked with distinct object
kinds where possible. Writes OUT/record.npz, OUT/record.json, OUT/model.mjb (the scene at the pool's bounds),
OUT/model_vis.mjb and OUT/model_e<k>.mjb (episode k's object).

export (MuJoCo C only): per frame the body poses of the drawing model, and every contact of episode k's physics
model with its world force (mj_forward at qpos, qvel, ctrl with a converged solver). Writes OUT/replay/scene.json +
scene.bin (the robot and table, without the object) and ep<k>.json + ep<k>.bin.
"""
import argparse
import dataclasses
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
TIGHT = dict(iterations=300, ls_iterations=100, tolerance=1e-12, ls_tolerance=1e-4)


def rollout(a):
    import jax
    import jax.numpy as jnp
    import mujoco
    from nablapo.config import resolve
    from nablapo.core import checkpoint
    from nablapo.core.trainer import actor_spec_for, jax_setup
    from nablapo.eval.runner import light_checkpoints
    from nablapo.nets import actor as actor_net
    from nablapo.tasks import registry
    from handplay.task import _actor
    jax_setup()
    run, out = Path(a.run), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = resolve(run / "config.resolved.toml").config
    tcfg = cfg.task
    for kv in a.set:
        k, v = kv.split("=", 1)
        k = k[5:]
        cur = getattr(tcfg, k)
        tcfg = dataclasses.replace(tcfg, **{k: (v.lower() in ("1", "true")) if isinstance(cur, bool) else type(cur)(v)})
    task = registry.get(tcfg.family)(tcfg)
    env = task.make_env()
    spec = actor_spec_for(env, cfg, task.actor_family)
    act = _actor(spec, {})
    cks = dict(light_checkpoints(run))
    u = max(cks)
    arrays, _ = checkpoint.read(cks[u])
    actor = checkpoint.restore(arrays, "actor", actor_net.init(jax.random.PRNGKey(0), spec))
    tk, sp, n = env.task, env.task.spec, a.envs
    pool = sp.consts(tk)["pool"]
    chain = getattr(tcfg, "goals", "") == "p2p"

    names = []                                         # the reward terms' names, filled while tracing

    @jax.jit
    def run_fn(actor, key):
        s = env.batch_reset(key, n)

        def body(s, _):
            o, g = env.policy_obs(s)
            full = act(actor, o, g)                       # with task.memory: [command, new memory]
            s2 = env.batch_step(s, full)
            act_ = full[..., :env.action_dim]
            r, _ = env.reward(s, s2, act_)
            _, terms = tk.reward(s2.ts, act_, s.ts)       # the task's own terms (reach, lift, goal, ...)
            names[:] = sorted(terms)
            F = tk.frames(s.ts)
            kp, kpmax, pos, rot = sp.errors(tk, s.ts, F)
            x = s.ts
            return s2, dict(qpos=x.qpos, qvel=x.qvel, ctrl=tk.command(x, s2.ts.aux["tgt"], env.applied(full)), goal_pos=x.aux["goal_pos"],
                            goal_R=x.aux["goal_R"], act=act_, rew=r, terms=jnp.stack([terms[k] for k in sorted(terms)], -1),
                            kp=kp, kpmax=kpmax, pos=pos, rot=rot, succ=x.aux["succ"], tipc=x.aux["tipc"].sum(-1),
                            goals=x.aux["goals"] if chain else x.aux["succ"])
        s2, tr = jax.lax.scan(body, s, None, length=a.steps or env.time_limit)
        F = tk.frames(s2.ts)
        kp, kpmax, pos, rot = sp.errors(tk, s2.ts, F)
        last = dict(qpos=s2.ts.qpos, qvel=s2.ts.qvel, goal_pos=s2.ts.aux["goal_pos"], goal_R=s2.ts.aux["goal_R"],
                    kp=kp, kpmax=kpmax, pos=pos, rot=rot, succ=s2.ts.aux["succ"], tipf=s2.ts.aux["tipc"],
                    tipp=sp.tips(tk, F), objR=sp.obj_pose(tk, F)[1], objp=sp.obj_pose(tk, F)[0],
                    goals=s2.ts.aux["goals"] if chain else s2.ts.aux["succ"],
                    lifted=s2.ts.aux["lifted"], oid=s.ts.aux["oid"] if "oid" in s.ts.aux else jnp.zeros(n))
        return tr, last
    tr, last = jax.device_get(run_fn(actor, jax.random.PRNGKey(a.seed)))
    tr = {k: np.asarray(v) for k, v in tr.items()}
    last = {k: np.asarray(v) for k, v in last.items()}
    ok = (last["goals"] > 0) if chain else (last["succ"] > 0)
    oid = last["oid"].astype(int)
    kind = pool["P"]["type"][oid] if pool is not None else np.zeros(n, int)

    def distinct(cands, k):                            # the first k, one per object kind where possible
        out, seen = [], set()
        for e in cands:
            if kind[e] not in seen:
                out.append(e); seen.add(kind[e])
            if len(out) == k:
                return out
        return out + [e for e in cands if e not in out][:k - len(out)]
    if a.pick:
        idx = np.asarray(a.pick)
    elif a.fail is None:
        idx = np.arange(a.episodes)
    else:
        idx = np.asarray(distinct(np.flatnonzero(ok), a.episodes) + distinct(np.flatnonzero(~ok), a.fail), int)
    T = tr["qpos"].shape[0]
    cat = lambda k: np.concatenate([tr[k][:, idx], last[k][None, idx]], 0) if k in last and k in tr else tr[k][:, idx]
    m = tk.original
    mujoco.mj_saveModel(m, str(out / "model.mjb"), None)
    mv = mujoco.MjModel.from_xml_string(sp.visual_xml())
    assert (mv.nq, mv.nv) == (m.nq, m.nv), "the visual model changed the state layout"
    mujoco.mj_saveModel(mv, str(out / "model_vis.mjb"), None)
    c = sp.consts(tk)
    if pool is not None:
        from handplay import scene as _scene
        from handplay.p2p_objects import TYPES
        for i, e in enumerate(idx):
            mujoco.mj_saveModel(_scene.p2p_model(m, pool["P"], int(oid[e])), str(out / f"model_e{i}.mjb"), None)
        kpts_e = (pool["kp_obs"][oid[idx]] if pool["kp_scaled"] else np.broadcast_to(np.asarray(c["kp"]), (len(idx), 4, 3)))
    else:
        kpts_e = np.broadcast_to(np.asarray(c["kp"]), (len(idx), 4, 3))
    extra, pairs = ({}, None)
    if a.engine_contacts:
        extra, pairs = engine_contacts(tk, cat("qpos")[:T], cat("qvel")[:T], tr["ctrl"][:, idx], n)
    np.savez_compressed(out / "record.npz", **extra, qpos=cat("qpos"), qvel=cat("qvel"), ctrl=tr["ctrl"][:, idx],
                        goal_pos=cat("goal_pos"), goal_R=cat("goal_R").reshape(T + 1, len(idx), 3, 3),
                        act=tr["act"][:, idx], rew=tr["rew"][:, idx], terms=tr["terms"][:, idx], kp=cat("kp"),
                        kpmax=cat("kpmax"), pos=cat("pos"), rot=cat("rot"), succ=cat("succ"), goals=cat("goals"),
                        kpts=np.asarray(c["kp"]), kpts_e=np.asarray(kpts_e), env=idx)
    dt = float(m.opt.timestep) * tk.n_sub
    rec = dict(run=str(run), update=int(u), envs=n, seed=a.seed, steps=int(T), dt=dt, term_names=names,
               success_all=float(ok.mean()), chain=chain, obj_body="obj",
               goals_mean=float(last["goals"].mean()),
               episodes=[dict(k=i, env=int(e), success=bool(ok[e]), rot_err_deg=float(np.degrees(last["rot"][e])),
                              kp_err_cm=float(100 * last["kp"][e]), pos_err_cm=float(100 * last["pos"][e]),
                              goals=int(last["goals"][e]), lifted=bool(last["lifted"][e] > 0),
                              oid=int(oid[e]), kind=(TYPES[int(kind[e])] if pool is not None else "cube"),
                              first_success_step=int(np.argmax(tr["succ"][:, e] > 0)) if ok[e] else None)
                         for i, e in enumerate(idx)])
    if pairs is not None:
        rec["engine_pairs"], rec["engine_pair_ids"] = pairs
    (out / "record.json").write_text(json.dumps(rec, indent=1))
    print("RECORD " + json.dumps(rec)[:600], flush=True)


def engine_contacts(tk, Q, V, U, chunk):
    """The engine's contact table of each recorded control step (its last substep): one step from the recorded qpos,
    qvel under ctrl (warm start zero, so the forces of a cold solve). CSR over rows t * E + e: con_start, and flat
    con_pair, con_dist, con_pos, con_normal, con_force(_normal); and each engine pair's geoms (names, ids) in the
    engine's order (normal from the first to the second, force on the second)."""
    import jax
    import jax.numpy as jnp
    from nablaengine.forest_engine.step import pair_order
    T, E = Q.shape[:2]
    q, v, u = (np.asarray(x).reshape(T * E, -1) for x in (Q, V, U))
    W, sub = int(tk._ffi.warm_words()), int(tk.n_sub * getattr(tk, "refine", 1))
    keys = ("pair", "dist", "pos", "normal", "force", "force_normal")

    @jax.jit
    def f(qq, vv, uu):
        con = tk.physics(qq, vv, jnp.zeros((qq.shape[0], W), qq.dtype), uu, sub, contacts=True)[3]
        return {k: con[k] for k in keys if k in con}
    parts = []
    for i in range(0, T * E, chunk):
        j = min(T * E, i + chunk)
        pad = chunk - (j - i)
        sl = lambda x: np.concatenate([x[i:j], np.repeat(x[j - 1:j], pad, 0)]) if pad else x[i:j]
        r = jax.device_get(f(jnp.asarray(sl(q)), jnp.asarray(sl(v)), jnp.asarray(sl(u))))
        parts.append({k: np.asarray(x)[:j - i] for k, x in r.items()})
    con = {k: np.concatenate([p_[k] for p_ in parts]) for k in parts[0]}
    ok = con["pair"] >= 0
    out = dict(con_start=np.concatenate([[0], np.cumsum(ok.sum(1))]).astype(np.int64))
    for k, x in con.items():
        out["con_" + k] = x[ok].astype(np.int32 if k == "pair" else np.float32)
    me = tk.model
    ids = [list(pair_order(me, int(me.pair_geom1[k]), int(me.pair_geom2[k]))) for k in range(me.npair)]
    print("ENGINE_CONTACTS rows", T * E, "contacts", int(ok.sum()), "pairs", me.npair, flush=True)
    return out, ([[me.geom(g).name for g in gg] for gg in ids], [[int(g) for g in gg] for gg in ids])


def geom_rgba(m, g):
    if m.geom_matid[g] >= 0:
        return [float(x) for x in m.mat_rgba[m.geom_matid[g]]]
    return [float(x) for x in m.geom_rgba[g]]


def scene_geoms(mv, keep=lambda g: True):
    """The drawing of a model: geoms of groups 0-2 that are not transparent (and pass keep), meshes once.
    Returns (geoms, meshes, blob bytes, blob size)."""
    import mujoco
    blob, geoms, meshes, mesh_ix = [], [], [], {}
    off = 0
    for g in range(mv.ngeom):
        rgba = geom_rgba(mv, g)
        if mv.geom_group[g] > 2 or rgba[3] <= 0.0 or not keep(g):
            continue
        rec = dict(body=int(mv.geom_bodyid[g]), type=int(mv.geom_type[g]), size=[float(x) for x in mv.geom_size[g]],
                   pos=[float(x) for x in mv.geom_pos[g]], quat=[float(x) for x in mv.geom_quat[g]], rgba=rgba,
                   name=mujoco.mj_id2name(mv, mujoco.mjtObj.mjOBJ_GEOM, g) or "")
        if mv.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            mid = int(mv.geom_dataid[g])
            if mid not in mesh_ix:
                va, vn = mv.mesh_vertadr[mid], mv.mesh_vertnum[mid]
                fa, fn = mv.mesh_faceadr[mid], mv.mesh_facenum[mid]
                v = np.asarray(mv.mesh_vert[va:va + vn], np.float32)
                f = np.asarray(mv.mesh_face[fa:fa + fn], np.uint32)
                mesh_ix[mid] = len(meshes)
                meshes.append(dict(v_off=off, v_n=int(vn), f_off=off + v.nbytes, f_n=int(fn)))
                blob += [v.tobytes(), f.tobytes()]
                off += v.nbytes + f.nbytes
            rec["mesh"] = mesh_ix[mid]
        geoms.append(rec)
    return geoms, meshes, b"".join(blob), off


def export(a):
    import mujoco
    out = Path(a.out)
    rp = out / "replay"
    rp.mkdir(exist_ok=True)
    z = dict(np.load(out / "record.npz"))              # (once: the archive would decompress an array at each access)
    meta = json.loads((out / "record.json").read_text())
    m0 = mujoco.MjModel.from_binary_path(str(out / "model.mjb"))
    mv = mujoco.MjModel.from_binary_path(str(out / "model_vis.mjb"))
    ob_v = mujoco.mj_name2id(mv, mujoco.mjtObj.mjOBJ_BODY, meta.get("obj_body", "obj"))
    ob_p = mujoco.mj_name2id(m0, mujoco.mjtObj.mjOBJ_BODY, meta.get("obj_body", "obj"))
    geoms, meshes, blob, off = scene_geoms(mv, keep=lambda g: mv.geom_bodyid[g] != ob_v)   # the object goes per episode
    (rp / "scene.bin").write_bytes(blob)
    names = [mujoco.mj_id2name(mv, mujoco.mjtObj.mjOBJ_BODY, b) or "" for b in range(mv.nbody)]
    gnames = [mujoco.mj_id2name(m0, mujoco.mjtObj.mjOBJ_GEOM, g) or f"geom{g}" for g in range(m0.ngeom)]
    scene = dict(nbody=int(mv.nbody), bodies=names, geoms=geoms, meshes=meshes, dt=meta["dt"], obj_size=None, kpts=[],
                 geom_names=gnames, obj_body=meta.get("obj_body", "obj"),
                 obj_geoms=[g for g in range(m0.ngeom) if m0.geom_bodyid[g] == ob_p],
                 note="poses: float32 [frames, nbody, 7] (pos, quat w x y z); contacts float32 [N, 10] (pos, normal, "
                      "world force on geom2 from geom1, dist), int32 [N, 2] geoms of the physics model, int32 "
                      "[frames + 1] first contact of each frame; byte offsets in each ep json; the object of each "
                      "episode in its extra_geoms (on the object body) and goal_geoms (in the goal frame)")
    (rp / "scene.json").write_text(json.dumps(scene))
    E = z["qpos"].shape[1]
    T1 = z["qpos"].shape[0]
    frames = list(range(0, T1, max(1, a.every)))
    f6 = np.zeros(6)
    col = [0.15, 0.4, 0.85, 1.0]
    for e in range(E):
        pe = out / f"model_e{e}.mjb"
        m = mujoco.MjModel.from_binary_path(str(pe if pe.exists() else out / "model.mjb"))
        for k, v in TIGHT.items():
            setattr(m.opt, k, v)
        d, dv = mujoco.MjData(m), mujoco.MjData(mv)
        # the episode's object: the geoms of its physics model that collide (the others are switched off)
        og = [g for g in range(m.ngeom) if m.geom_bodyid[g] == ob_p and (m.geom_contype[g] or m.geom_conaffinity[g])]
        obj = [dict(body=int(ob_v), type=int(m.geom_type[g]), size=[float(x) for x in m.geom_size[g]],
                    pos=[float(x) for x in m.geom_pos[g]], quat=[float(x) for x in m.geom_quat[g]], rgba=col,
                    name=gnames[g]) for g in og]
        poses = np.zeros((len(frames), mv.nbody, 7), np.float32)
        cons, cg, start = [], [], [0]
        for i, t in enumerate(frames):
            dv.qpos[:] = z["qpos"][t, e]
            mujoco.mj_kinematics(mv, dv)
            poses[i, :, :3], poses[i, :, 3:] = dv.xpos, dv.xquat
            d.qpos[:], d.qvel[:] = z["qpos"][t, e], z["qvel"][t, e]
            noforce = t >= z["ctrl"].shape[0] or not np.isfinite(z["ctrl"][t, e]).all()
            if not noforce:
                d.ctrl[:] = z["ctrl"][t, e]
            mujoco.mj_forward(m, d)
            for c in range(d.ncon):
                con = d.contact[c]
                if con.efc_address < 0:
                    continue
                mujoco.mj_contactForce(m, d, c, f6)
                if noforce:
                    f6[:] = 0.0
                fr = np.asarray(con.frame).reshape(3, 3)
                fw = fr.T @ f6[:3]
                cons.append(list(con.pos) + list(fr[0]) + list(fw) + [con.dist])
                cg.append([con.geom1, con.geom2])
            start.append(len(cons))
        C = np.asarray(cons, np.float32).reshape(-1, 10)
        G = np.asarray(cg, np.int32).reshape(-1, 2)
        S = np.asarray(start, np.int32)
        parts = [poses.tobytes(), C.tobytes(), G.tobytes(), S.tobytes()]
        offs = np.cumsum([0] + [len(p) for p in parts]).tolist()
        (rp / f"ep{e}.bin").write_bytes(b"".join(parts))
        ep = meta["episodes"][e]
        sel = np.asarray(frames)
        clip = lambda x: [round(float(v), 5) for v in x]
        tn = meta["term_names"]
        terms = z["terms"][:, e]
        info = dict(ep, positions_only=False, frames=len(frames), every=max(1, a.every), dt=meta["dt"] * max(1, a.every),
                    offsets=dict(poses=offs[0], contacts=offs[1], cgeoms=offs[2], cstart=offs[3]), ncontacts=int(len(C)),
                    rot_deg=clip(np.degrees(z["rot"][sel, e])), kp_cm=clip(100 * z["kp"][sel, e]),
                    pos_cm=clip(100 * z["pos"][sel, e]), succ=clip(z["succ"][sel, e]),
                    goals=[int(x) for x in z["goals"][sel, e]] if "goals" in z else None,
                    goal_pos=[clip(x) for x in z["goal_pos"][sel, e]],
                    goal_R=[clip(x.reshape(-1)) for x in z["goal_R"][sel, e]],
                    reward=clip(np.append(z["rew"][:, e], np.nan)[np.minimum(sel, z["rew"].shape[0])]),
                    terms={k: clip(np.append(terms[:, j], np.nan)[np.minimum(sel, terms.shape[0])]) for j, k in enumerate(tn)},
                    act_rms=clip(np.append(np.sqrt((z["act"][:, e] ** 2).mean(-1)), np.nan)[np.minimum(sel, z["act"].shape[0])]),
                    extra_geoms=obj, goal_geoms=[{k: v for k, v in g.items() if k != "body"} for g in obj],
                    kpts=[clip(x) for x in z["kpts_e"][e]] if "kpts_e" in z else None)
        (rp / f"ep{e}.json").write_text(json.dumps(info).replace("NaN", "null"))
        print(f"EXPORT ep{e} {ep.get('kind')} frames {len(frames)} contacts {len(C)} bytes {offs[-1]}", flush=True)
    print(f"EXPORT_OK scene geoms {len(geoms)} meshes {len(meshes)} bytes {off}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("rollout")
    p.add_argument("run")
    p.add_argument("out")
    p.add_argument("--episodes", type=int, default=3)
    p.add_argument("--fail", type=int, default=3)
    p.add_argument("--envs", type=int, default=256)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--set", nargs="*", default=[])
    p.add_argument("--pick", type=int, nargs="*", default=[], help="export these worlds instead")
    p.add_argument("--steps", type=int, default=0, help="roll this many control steps (default: the episode)")
    p.add_argument("--engine_contacts", action="store_true",
                   help="also the engine's own contact table per control step (record.npz con_*; tools/dent_clips.py)")
    p = sub.add_parser("export")
    p.add_argument("out")
    p.add_argument("--every", type=int, default=1)
    a = ap.parse_args()
    {"rollout": rollout, "export": export}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
