"""Roll out and render MP4 videos + keyframe strips for catch, toss, and wall policies.

Two stages (so JAX GPU init and MUJOCO_GL=egl stay in clean processes):
  python tools/render_throw.py rollout RUN OUT [--envs 32] [--episodes 3] [--seed 1] [--ckpt 0]
  MUJOCO_GL=egl python tools/render_throw.py render OUT [--size 540 720] [--slow 1]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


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
    task = registry.get(tcfg.family)(tcfg)
    env = task.make_env(eval_mode=True)
    spec = actor_spec_for(env, cfg, task.actor_family)
    act = _actor(spec, {})
    cks = dict(light_checkpoints(run))
    u = a.ckpt if (a.ckpt and a.ckpt in cks) else max(cks)
    arrays, meta = checkpoint.read(cks[u])
    actor = checkpoint.restore(arrays, "actor", actor_net.init(jax.random.PRNGKey(0), spec))
    tk, sp, n = env.task, env.task.spec, a.envs

    @jax.jit
    def run_fn(actor, key):
        s = env.batch_reset(key, n)

        def body(carry, _):
            s, alive = carry
            o, g = env.policy_obs(s)
            s2 = env.batch_step(s, act(actor, o, g))
            term = env.terminated(s2)
            # Freeze qpos once terminated so video shows exact episode stop
            q_out = jnp.where(alive[:, None], s2.ts.qpos, s.ts.qpos)
            qv_out = jnp.where(alive[:, None], s2.ts.qvel, jnp.zeros_like(s.ts.qvel))
            ctrl_out = tk.command(s.ts, s2.ts.aux["tgt"], env.applied(act(actor, o, g)))
            alive2 = alive & ~term
            return (s2, alive2), (q_out, qv_out, ctrl_out, s2.ts.aux["phase"], s2.ts.aux["goals"], alive2)

        (sf, alive_f), (qs, qvs, ctrls, ph, gls, alives) = jax.lax.scan(
            body, (s, jnp.ones(n, bool)), None, length=env.time_limit
        )
        af = sf.ts.aux
        return (s.ts.qpos, s.ts.qvel, qs, qvs, ctrls, ph, gls, alives, af["goals"], af["succ"],
                af["best_apex"], af["wall_hits"], af["dropped_table"], af["palm_fwd"])

    q0, qv0, qs, qvs, ctrls, ph, gls, alives, goals, succ, apex, whits, drops, pfwd = (
        np.asarray(x) for x in jax.device_get(run_fn(actor, jax.random.PRNGKey(a.seed)))
    )
    # Pick cleanest episodes (no drop, highest catches, then highest apex/wall hits)
    score = (1.0 - drops) * 100.0 + goals * 10.0 + apex * 5.0 + whits * 2.0
    order = np.argsort(-score)[:a.episodes]
    q_all = np.concatenate([q0[None, order], qs[:, order]], axis=0)  # (T+1, K, nq)
    qv_all = np.concatenate([qv0[None, order], qvs[:, order]], axis=0)
    ctrl_all = np.concatenate([ctrls[:1, order], ctrls[:, order]], axis=0)

    # Save both physics model (for exact MuJoCo contact evaluation) and visual model
    mujoco.mj_saveModel(tk.original, str(out / "model_phys.mjb"), None)
    vxml = sp.visual_xml()
    mv = mujoco.MjModel.from_xml_string(vxml)
    oid = mujoco.mj_name2id(mv, mujoco.mjtObj.mjOBJ_GEOM, "obj")
    if oid >= 0:
        mv.geom_rgba[oid] = [0.85, 0.94, 0.18, 1.0]
    mujoco.mj_saveModel(mv, str(out / "model_vis.mjb"), None)

    ep_stats = []
    for i, e in enumerate(order):
        ep_stats.append(dict(
            clip=i, env=int(e), catches=float(goals[e]), succ=float(succ[e]),
            max_apex_cm=round(float(apex[e] * 100.0), 1), wall_hits=float(whits[e]),
            dropped_table=bool(drops[e] > 0.5), palm_fwd_cm=round(float(pfwd[e] * 100.0), 1),
        ))
    info = dict(
        run=str(run), robot=tcfg.robot or "iiwa", goals=tcfg.goals, wall_x=float(tcfg.wall_x), update=int(u), dt=float(tcfg.control_dt),
        mean_succ=float(np.mean(succ)), mean_catches=float(np.mean(goals)),
        mean_apex_cm=round(float(np.mean(apex) * 100.0), 1), mean_wall_hits=float(np.mean(whits)),
        mean_drop=float(np.mean(drops)), episodes=ep_stats,
    )
    np.savez_compressed(
        out / "rollout.npz",
        q=q_all, qvel=qv_all, ctrl=ctrl_all, phase=ph[:, order], goals=gls[:, order], alive=alives[:, order],
        dt=np.float32(tcfg.control_dt),
    )
    (out / "summary.json").write_text(json.dumps(info, indent=2))
    print(f"[{tcfg.goals} u={u}] mean succ={info['mean_succ']:.3f} catches={info['mean_catches']:.2f} "
          f"apex={info['mean_apex_cm']:.1f}cm wall={info['mean_wall_hits']:.2f} drop={info['mean_drop']:.3f} | "
          f"picked={[(x['catches'], x['max_apex_cm'], x['wall_hits'], x['dropped_table']) for x in ep_stats]}",
          flush=True)


def _write_png(path, rgb):
    """Minimal zero-dependency RGB uint8 PNG writer."""
    import struct
    import zlib
    H, W, _ = rgb.shape
    raw = b"".join(b"\x00" + rgb[y].tobytes() for y in range(H))
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xffffffff)
    ihdr = struct.pack(">IIBBBBB", W, H, 8, 2, 0, 0, 0)
    Path(path).write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


def render(a):
    import shutil
    import subprocess
    import mujoco

    out = Path(a.out)
    d = np.load(out / "rollout.npz")
    info = json.loads((out / "summary.json").read_text())
    q = d["q"]  # (T+1, K, nq)
    dt = float(d["dt"])
    fps = int(round(1.0 / dt))
    H, W = a.size
    m = mujoco.MjModel.from_binary_path(str(out / "model_vis.mjb"))
    m.vis.global_.offheight, m.vis.global_.offwidth = H, W
    r = mujoco.Renderer(m, H, W)
    data = mujoco.MjData(m)

    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    # Camera framing for G1 dual-arm vs iiwa single-arm
    if info.get("robot") == "g1":
        if info["goals"] == "wall":
            far = float(info.get("wall_x", 0.40)) >= 0.55
            cam.lookat[:] = [0.22, 0.0, 0.34] if far else [0.02, 0.0, 0.34]
            cam.azimuth, cam.elevation, cam.distance = (114.0, -16.0, 1.85) if far else (118.0, -16.0, 1.50)
        else:
            cam.lookat[:] = [-0.04, 0.0, 0.34]
            cam.azimuth, cam.elevation, cam.distance = 148.0, -18.0, 1.38
    elif info["goals"] == "wall":
        cam.lookat[:] = [0.02, 0.0, 0.38]
        cam.azimuth, cam.elevation, cam.distance = 115.0, -14.0, 1.35
    elif info["goals"] == "toss":
        cam.lookat[:] = [-0.08, 0.0, 0.48]
        cam.azimuth, cam.elevation, cam.distance = 128.0, -14.0, 1.35
    else:
        cam.lookat[:] = [-0.06, 0.0, 0.42]
        cam.azimuth, cam.elevation, cam.distance = 125.0, -16.0, 1.25

    S = max(1, a.slow)
    oq = int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "obj")]) + 3

    def interp_q(qi, qj, frac):
        x = qi + frac * (qj - qi)
        if np.dot(qi[oq:oq + 4], qj[oq:oq + 4]) < 0:
            qj = qj.copy()
            qj[oq:oq + 4] *= -1
            x = qi + frac * (qj - qi)
        x[oq:oq + 4] /= max(np.linalg.norm(x[oq:oq + 4]), 1e-8)
        return x

    all_frames = []
    strip_frames = []
    for k in range(q.shape[1]):
        ep_frames = []
        # Cap each clip to 6 s for toss/wall (300 steps) so stitched MP4 is crisp (~12 s)
        max_steps = min(q.shape[0] - 1, 300 if info["goals"] in ("toss", "wall", "juggle") else q.shape[0] - 1)
        for t in range(max_steps):
            for s in range(S):
                data.qpos[:] = q[t, k] if s == 0 else interp_q(q[t, k], q[t + 1, k], s / S)
                mujoco.mj_forward(m, data)
                r.update_scene(data, cam)
                ep_frames.append(r.render().copy())
        if k == 0:
            idxs = np.linspace(0, len(ep_frames) - 1, 6, dtype=int)
            strip_frames = [ep_frames[i] for i in idxs]
        all_frames.extend(ep_frames)
        # Brief 8-frame freeze separator between episodes
        if k + 1 < q.shape[1]:
            all_frames.extend([ep_frames[-1]] * 8)

    # 2x3 contact sheet for instant visual check
    row0 = np.concatenate(strip_frames[:3], axis=1)
    row1 = np.concatenate(strip_frames[3:], axis=1)
    strip = np.concatenate([row0, row1], axis=0)
    _write_png(out / f"{out.name}_strip.png", strip)

    mp4_path = out / f"{out.name}.mp4"
    ff = shutil.which("ffmpeg")
    if ff:
        proc = subprocess.Popen(
            [ff, "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(fps),
             "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", str(mp4_path)],
            stdin=subprocess.PIPE, stderr=subprocess.PIPE,
        )
        for fr in all_frames:
            proc.stdin.write(fr.tobytes())
        proc.stdin.close()
        err = proc.stderr.read().decode(errors="ignore")
        rc = proc.wait()
        assert rc == 0, f"ffmpeg failed rc={rc}: {err[-400:]}"
        print(f"[render {out.name}] wrote {mp4_path} ({len(all_frames)} frames @ {fps} fps) + strip.png", flush=True)
    else:
        import gzip
        raw_path = out / f"{out.name}_{W}x{H}_{fps}fps.rgb.gz"
        with gzip.open(raw_path, "wb", compresslevel=3) as f:
            for fr in all_frames:
                f.write(fr.tobytes())
        print(f"[render {out.name}] no ffmpeg; wrote {raw_path} ({len(all_frames)} frames) + strip.png", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p1 = sub.add_parser("rollout")
    p1.add_argument("run")
    p1.add_argument("out")
    p1.add_argument("--envs", type=int, default=32)
    p1.add_argument("--episodes", type=int, default=3)
    p1.add_argument("--seed", type=int, default=1)
    p1.add_argument("--ckpt", type=int, default=0)
    p2 = sub.add_parser("render")
    p2.add_argument("out")
    p2.add_argument("--size", type=int, nargs=2, default=[540, 720])
    p2.add_argument("--slow", type=int, default=1)
    a = ap.parse_args()
    (rollout if a.cmd == "rollout" else render)(a)


if __name__ == "__main__":
    main()
