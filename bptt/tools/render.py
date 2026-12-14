"""Videos of a trained policy in the training simulator. Two stages, so that the renderer's GL backend can be chosen
per process (MUJOCO_GL is read when mujoco is imported):

  python tools/render.py rollout RUN OUT [--episodes 5] [--envs 64] [--seed 1]     episodes of RUN's last policy
      [--fail K]  keep the first EPISODES successes and the first K failures instead of the first EPISODES episodes
      [--set task.x=y ...]  task changes for the rollout only (e.g. a soft-trained policy in the default physics)
  MUJOCO_GL=egl python tools/render.py render OUT [--size 480 640] [--view AZIMUTH ELEVATION DISTANCE]

rollout writes OUT/rollout.npz (joint positions per control step, goals, outcomes) and OUT/model.mjb; render draws
them with MuJoCo: the goal pose as a translucent cube (white, green once the success counter is set) and the four
keypoints as coloured balls on the cube and on the goal. One mp4 and one contact sheet per episode.
"""
import argparse
import dataclasses
import json
import sys
from pathlib import Path

import numpy as np

COLORS = [(0.95, 0.2, 0.2), (0.95, 0.8, 0.1), (0.2, 0.8, 0.3), (0.8, 0.3, 0.9)]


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
    arrays, meta = checkpoint.read(cks[u])
    init = actor_net.init(jax.random.PRNGKey(0), spec)
    try:                                               # the weights the run's evals score (cfg.eval.actor, ema by default)
        if getattr(cfg.eval, "actor", "ema") != "ema":
            raise KeyError("live")
        actor, which = checkpoint.restore(arrays, "actor_ema", init), "ema"
    except Exception:
        actor, which = checkpoint.restore(arrays, "actor", init), "live"
    print(f"actor: {which}", flush=True)
    tk, sp, n = env.task, env.task.spec, a.envs

    @jax.jit
    def run_fn(actor, key):
        s = env.batch_reset(key, n)

        def body(s, _):
            o, g = env.policy_obs(s)
            s2 = env.batch_step(s, act(actor, o, g))
            return s2, (s2.ts.qpos, s2.ts.aux["succ"])
        s2, (q, succ) = jax.lax.scan(body, s, None, length=env.time_limit)
        kp, _, pos, rot = sp.errors(tk, s2.ts, tk.frames(s2.ts))
        oid = s.ts.aux["oid"] if "oid" in s.ts.aux else jnp.zeros(s.ts.qpos.shape[0])
        return (s.ts.qpos, q, succ, s.ts.aux["goal_pos"], s.ts.aux["goal_R"], s.ts.aux["goal_angle"], kp, pos, rot,
                oid)
    q0, q, succ, gpos, gR, gang, kp, pos, rot, oid = (np.asarray(x) for x in
                                                      jax.device_get(run_fn(actor, jax.random.PRNGKey(a.seed))))
    if a.fail is None:
        idx = np.arange(a.episodes)
    else:
        ok = succ[-1] > 0
        idx = np.concatenate([np.flatnonzero(ok)[:a.episodes], np.flatnonzero(~ok)[:a.fail]])
    q0, q, succ_all, succ, gpos, gR, gang, kp, pos, rot, oid = (q0[idx], q[:, idx], succ, succ[:, idx], gpos[idx],
                                                             gR[idx], gang[idx], kp[idx], pos[idx], rot[idx],
                                                             oid[idx].astype(int))
    e = len(idx)
    m = tk.original
    mujoco.mj_saveModel(m, str(out / "model.mjb"), None)
    if a.visual:                                       # the drawing model: visual meshes, the same joints
        mv = mujoco.MjModel.from_xml_string(sp.visual_xml())
        assert (mv.nq, mv.nv) == (m.nq, m.nv), "the visual model changed the state layout"
        mujoco.mj_saveModel(mv, str(out / "model_vis.mjb"), None)
    pool = sp.consts(tk)["pool"]
    if pool is not None:     # Play2Perfect's objects: each episode's own MuJoCo model and keypoints
        from handplay import scene as _scene
        for i in range(e):
            mujoco.mj_saveModel(_scene.p2p_model(m, pool["P"], int(oid[i])), str(out / f"model_e{i}.mjb"), None)
        kp_e = (pool["kp_obs"][oid] if pool["kp_scaled"]
                else np.broadcast_to(np.asarray(sp.consts(tk)["kp"]), (e, 4, 3)))
    else:
        kp_e = np.broadcast_to(np.asarray(sp.consts(tk)["kp"]), (e, 4, 3))
    np.savez(out / "rollout.npz", q=np.concatenate([q0[None], q], 0), succ=succ, goal_pos=gpos,
             goal_R=gR.reshape(e, 3, 3), kp=np.asarray(kp_e, np.float64), oid=oid, dt=float(m.opt.timestep) * tk.n_sub)
    rec = dict(run=str(run), update=u, envs=n, seed=a.seed, actor=which, success_all=float(succ_all[-1].mean()),
               episodes=[dict(env=int(idx[i]), success=bool(succ[-1, i] > 0), first_success_step=int(np.argmax(succ[:, i] > 0)) if succ[-1, i] > 0 else None,
                              goal_angle_deg=float(np.degrees(gang[i])), kp_err_cm=float(100 * kp[i]),
                              pos_err_cm=float(100 * pos[i]), rot_err_deg=float(np.degrees(rot[i]))) for i in range(e)])
    (out / "rollout.json").write_text(json.dumps(rec, indent=1))
    print(json.dumps(rec), flush=True)


def add_geom(scn, typ, size, pos, mat, rgba):
    import mujoco
    if scn.ngeom >= scn.maxgeom:
        return
    mujoco.mjv_initGeom(scn.geoms[scn.ngeom], typ, np.asarray(size, np.float64), np.asarray(pos, np.float64),
                        np.asarray(mat, np.float64).reshape(9), np.asarray(rgba, np.float32))
    scn.ngeom += 1


def render(a):
    import imageio
    import mujoco
    out = Path(a.out)
    d = np.load(out / "rollout.npz")
    q, succ, gpos, gR, kp_all = d["q"], d["succ"], d["goal_pos"], d["goal_R"], d["kp"]
    if kp_all.ndim == 2:                               # (an older rollout: one keypoint set for every episode)
        kp_all = np.broadcast_to(kp_all, (q.shape[1],) + kp_all.shape)
    H, W = a.size
    vis = out / "model_vis.mjb"
    m = mujoco.MjModel.from_binary_path(str(vis if vis.exists() else out / "model.mjb"))
    m.vis.global_.offheight, m.vis.global_.offwidth = H, W
    r = mujoco.Renderer(m, H, W)
    data = mujoco.MjData(m)
    ob = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "obj")

    def ghost(mm):
        """The object's geoms that collide (the goal ghost): (type, size, pos in the body, rotation in the body)."""
        out_ = []
        for g in range(mm.ngeom):
            if int(mm.geom_bodyid[g]) != ob or (mm.geom_contype[g] == 0 and mm.geom_conaffinity[g] == 0):
                continue
            gq = np.zeros(9)
            mujoco.mju_quat2Mat(gq, mm.geom_quat[g])
            out_.append((int(mm.geom_type[g]), np.array(mm.geom_size[g]), np.array(mm.geom_pos[g]), gq.reshape(3, 3),
                         tuple(float(x) for x in mm.geom_rgba[g])))
        return out_
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.azimuth, cam.elevation, cam.distance = a.view
    eye = np.eye(3)
    fps = int(round(1.0 / float(d["dt"])))
    oq = int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "obj")]) + 3
    S = max(1, a.slow)                                 # frames per control step: S times slower at the same rate

    def pose(t, e):
        """qpos at frame t of the slowed clip: linear between control steps, the object's quaternion renormalised."""
        i, f = divmod(t, S)
        if f == 0 or i + 1 >= q.shape[0]:
            return q[min(i, q.shape[0] - 1), e]
        q0, q1 = q[i, e], np.array(q[i + 1, e])
        if np.dot(q0[oq:oq + 4], q1[oq:oq + 4]) < 0:
            q1[oq:oq + 4] *= -1
        x = q0 + (f / S) * (q1 - q0)
        x[oq:oq + 4] /= np.linalg.norm(x[oq:oq + 4])
        return x
    # Play2Perfect's objects: one renderer on the base model (a second renderer in one process draws garbage), its
    # build-size object hidden, and each episode's own object geoms added to the scene at the body's pose
    own = (out / "model_e0.mjb").exists()
    if own:
        for g in range(m.ngeom):
            if int(m.geom_bodyid[g]) == ob:
                m.geom_rgba[g, 3] = 0.0
    for e in range(q.shape[1]):
        me = out / f"model_e{e}.mjb"
        geoms = ghost(mujoco.MjModel.from_binary_path(str(me)) if me.exists() else m)
        kp = kp_all[e]
        steps = q.shape[0] - 1
        if a.after is not None and succ[-1, e] > 0:    # stop the clip a.after seconds after the first success
            steps = min(steps, int(np.argmax(succ[:, e] > 0)) + 1 + int(round(a.after * fps)))
        T = steps * S + 1
        data.qpos[:] = q[0, e]
        mujoco.mj_forward(m, data)
        look = 0.5 * (np.array(data.xpos[ob]) + gpos[e])
        cam.lookat[:] = a.lookat if a.lookat else [look[0], look[1], 0.5 * gpos[e][2] + 0.03]
        frames = []
        for t in range(T):
            data.qpos[:] = pose(t, e)
            mujoco.mj_forward(m, data)
            r.update_scene(data, cam)
            done = t >= S and succ[t // S - 1, e] > 0
            p, R = np.array(data.xpos[ob]), np.array(data.xmat[ob]).reshape(3, 3)
            for gtype, gsize, gp, gmat, rgba in geoms:
                if own:
                    add_geom(r.scene, gtype, gsize, p + R @ gp, R @ gmat, rgba[:3] + (1.0,))
                add_geom(r.scene, gtype, gsize, gpos[e] + gR[e] @ gp, gR[e] @ gmat,
                         (0.2, 0.9, 0.3, 0.45) if done else (1.0, 1.0, 1.0, 0.3))
            for k, c in enumerate(COLORS):
                add_geom(r.scene, mujoco.mjtGeom.mjGEOM_SPHERE, [0.007] * 3, p + R @ kp[k], eye, c + (1.0,))
                add_geom(r.scene, mujoco.mjtGeom.mjGEOM_SPHERE, [0.009] * 3, gpos[e] + gR[e] @ kp[k], eye, c + (0.5,))
            frames.append(r.render().copy())
        frames = [frames[0]] * (fps // 2) + frames + [frames[-1]] * (fps // 2)
        imageio.mimwrite(out / f"episode_{e}{a.tag}.mp4", frames, fps=fps, quality=8, macro_block_size=1)
        idx = [fps // 2 + int(x) for x in np.linspace(0, T - 1, 6)]
        imageio.imwrite(out / f"sheet_{e}{a.tag}.png", np.concatenate([frames[i][::2, ::2] for i in idx], 1))
        print(f"episode {e}: {len(frames)} frames at {fps} fps", flush=True)
    print("RENDER_OK", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="stage", required=True)
    p = sub.add_parser("rollout")
    p.add_argument("run")
    p.add_argument("out")
    p.add_argument("--episodes", type=int, default=5)
    p.add_argument("--envs", type=int, default=64)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--fail", type=int, default=None)
    p.add_argument("--set", nargs="*", default=[])
    p.add_argument("--visual", action="store_true", help="also save a drawing model with the visual meshes (Sharpa, arm)")
    p = sub.add_parser("render")
    p.add_argument("out")
    p.add_argument("--size", type=int, nargs=2, default=[480, 640])
    p.add_argument("--view", type=float, nargs=3, default=[115.0, -25.0, 0.8])
    p.add_argument("--lookat", type=float, nargs=3, default=None)
    p.add_argument("--slow", type=int, default=1, help="slow motion factor (frames between control steps are interpolated)")
    p.add_argument("--after", type=float, default=None, help="end the clip this many seconds after the first success")
    p.add_argument("--tag", default="", help="suffix of the output file names")
    a = ap.parse_args()
    (rollout if a.stage == "rollout" else render)(a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
