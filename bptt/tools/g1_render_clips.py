"""Roll out and render MuJoCo EGL clips of a G1 two-hand play policy (any light checkpoint).

Stage 1 (GPU, physics rollout under ChainEvaluator protocol):
  python tools/g1_render_clips.py rollout RUN OUT [--ckpt actor_010250.npz] [--steps 1500] [--per-kind 3]

Stage 2 (GPU EGL, renders raw gzipped RGB24 frames + PNG contact sheets, zero PIL/imageio dependency):
  MUJOCO_GL=egl python tools/g1_render_clips.py render OUT [--size 480 640] [--every 2] [--max-sec 20]
"""
import argparse
import gzip
import json
import struct
import sys
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
COLORS = [(0.95, 0.2, 0.2), (0.95, 0.8, 0.1), (0.2, 0.8, 0.3), (0.8, 0.3, 0.9)]


def write_png(path, rgb):
    """Pure-stdlib RGB24 uint8 PNG writer (H, W, 3)."""
    h, w, _ = rgb.shape
    raw = b"".join(b"\x00" + rgb[y].tobytes() for y in range(h))

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    Path(path).write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


def rollout(a):
    import jax
    import jax.numpy as jnp
    import mujoco
    from nablapo.config import resolve
    from nablapo.core import checkpoint
    from nablapo.core.trainer import actor_spec_for, jax_setup
    from nablapo.eval.runner import light_checkpoints, load_protocol
    from nablapo.nets import actor as actor_net
    from nablapo.tasks import registry
    from handplay import scene
    from handplay import two_hand_objects as tho
    from handplay.task import _actor

    jax_setup()
    run, out = Path(a.run), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = resolve(run / "config.resolved.toml").config
    tcfg = cfg.task
    assert tcfg.robot == "g1" and tcfg.goals == "p2p"
    task = registry.get(tcfg.family)(tcfg)
    env = task.make_env(eval_mode=True)
    spec = actor_spec_for(env, cfg, task.actor_family)
    proto = load_protocol(a.protocol)
    act = _actor(spec, proto)

    if a.ckpt:
        ckp = Path(a.ckpt)
        if not ckp.is_absolute():
            ckp = run / "ckpt" / a.ckpt
        u = int(ckp.stem.split("_")[-1])
    else:
        cks = dict(light_checkpoints(run))
        u = max(cks)
        ckp = cks[u]
    arrays, meta = checkpoint.read(ckp)
    actor = checkpoint.restore(arrays, "actor", actor_net.init(jax.random.PRNGKey(0), spec))

    tk, sp = env.task, env.task.spec
    n = int(proto.get("envs", 256))
    tol = float(proto["scenario"].split(":")[1])
    dt = tcfg.episode_s / env.time_limit
    T, K = int(round(10.0 / dt)), 50
    oq = sp.consts(tk)["L"]["obj_q"]

    def set_aux(s, aux):
        return s._replace(ts=s.ts._replace(aux=aux))

    @jax.jit
    def run_fn(actor, key):
        k0, _, _, key = jax.random.split(key, 4)
        s = env.batch_reset(k0, n)
        s = set_aux(s, {**s.ts.aux, "tol": jnp.full((n,), tol), "clk": jnp.full((n,), -1e9)})
        aux = {**s.ts.aux, "gseed": -1.0 - jnp.arange(n, dtype=jnp.float32) % 512}
        s = sp.bank_start(tk, s, aux)
        z = jnp.zeros(n)

        def body(c, _):
            s, goals, done, length = c
            x = s.ts
            o, g = env.policy_obs(s)
            full = act(actor, o, g)
            s2 = env.batch_step(s, full)
            live = ~done
            a2 = s2.ts.aux
            goals = jnp.where(live, a2["goals"], goals)
            end = live & (env.terminated(s2) | (a2["since"] >= T) | (goals >= K))
            length = jnp.where(live, length + 1, length)
            kp, _, _, _ = sp.errors(tk, x, tk.frames(x))
            rec = dict(
                qpos=x.qpos,
                goal_pos=x.aux["goal_pos"],
                goal_R=x.aux["goal_R"],
                goals=x.aux["goals"],
                live=live,
                kp=kp,
            )
            return (s2, goals, done | end, length), rec

        (s, goals, done, length), tr = jax.lax.scan(body, (s, z, jnp.zeros(n, bool), z), None, length=a.steps)
        return tr, dict(goals=goals, done=done, length=length, oid=s.ts.aux["oid"], gseed=s.ts.aux["gseed"])

    tr, last = jax.device_get(run_fn(actor, jax.random.PRNGKey(int(proto.get("seed", 1)))))
    tr = {k: np.asarray(v) for k, v in tr.items()}
    last = {k: np.asarray(v) for k, v in last.items()}
    P = sp.pool
    oid = last["oid"].astype(int)
    kind = P["kind"][oid]
    typ = P["type"][oid]
    live = tr["live"]
    p = tr["qpos"][:, :, oq:oq + 3]
    err = np.where(live, np.linalg.norm(p - tr["goal_pos"], axis=-1), np.inf).min(0)
    lift = np.where(live, p[..., 2] - p[:1, :, 2], -np.inf).max(0)
    goals = last["goals"].astype(int)
    length = last["length"].astype(int)
    j_chain = np.asarray(sp._chain_index(last["gseed"], np))
    k_clip = np.clip(goals, 0, sp.hand_cum.shape[2] - 1)
    ho = sp.hand_cum[oid, j_chain, k_clip].astype(int)

    # Pick diverse, high-signal worlds per kind:
    # - ball: best, ~75th pct, median
    # - bigbox: best, 2nd best (or 1-goal), 0-goal close miss
    # - tool: any handover episode first, then top diverse tool types, plus median
    keep = []
    for k_, name in enumerate(tho.KINDS):
        w = np.flatnonzero(kind == k_)
        if not len(w):
            continue
        w = w[np.lexsort((err[w], -goals[w]))]
        picked = []
        if name == "tool":
            ho_w = [int(e) for e in w if ho[e] > 0]
            if ho_w:
                picked.append(ho_w[0])
            seen_t = {int(typ[e]) for e in picked}
            for e in w:
                e = int(e)
                if e not in picked and int(typ[e]) not in seen_t and goals[e] >= 2:
                    picked.append(e)
                    seen_t.add(int(typ[e]))
                if len(picked) >= a.per_kind + 1:
                    break
            for e in w:
                e = int(e)
                if len(picked) >= a.per_kind + 1:
                    break
                if e not in picked:
                    picked.append(e)
        elif name == "ball":
            idxs = [0, len(w) // 4, len(w) // 2]
            for ix in idxs[:a.per_kind]:
                e = int(w[min(ix, len(w) - 1)])
                if e not in picked:
                    picked.append(e)
        else:  # bigbox
            idxs = [0, min(5, len(w) - 1), len(w) // 2]
            for ix in idxs[:a.per_kind]:
                e = int(w[min(ix, len(w) - 1)])
                if e not in picked:
                    picked.append(e)
        keep.extend(picked)

    keep = np.asarray(keep, dtype=int)
    m = tk.original
    try:
        mv = mujoco.MjModel.from_xml_string(sp.visual_xml())
    except Exception as ex:
        print(f"visual_xml fallback ({ex}); adding Sharpa visual meshes on G1 capsules", flush=True)
        import xml.etree.ElementTree as ET
        from handplay import bimanual, g1 as _g1
        root = ET.fromstring(sp.xml)
        bodies = {b.get("name"): b for b in root.iter("body")}
        # Hide ALL contact geoms in the entire left & right Sharpa hand subtrees (palm + all finger links)
        for side in _g1.SIDES:
            hroot = bodies.get(_g1.hand_root(side))
            if hroot is not None:
                for b in hroot.iter("body"):
                    for g in b.findall("geom"):
                        g.set("group", "3")
        asset = root.find("asset")
        if asset is None:
            asset = ET.Element("asset")
            root.insert(2, asset)
        hv = ET.fromstring(scene.compose(hand="sharpa", visual=True))
        vis_default = next(d for d in hv.iter("default") if d.get("class") == "sharpa_visual").find("geom").attrib
        hfiles = {mm.get("name"): mm for mm in hv.find("asset").findall("mesh") if mm.get("file")}
        hused = set()
        for b in hv.iter("body"):
            for g in b.findall("geom"):
                if g.get("class") != "sharpa_visual" or g.get("mesh") == "sharpa_mount":
                    continue
                rgba = g.get("rgba", vis_default.get("rgba", "0.85 0.85 0.88 1"))
                pp0 = np.array([float(x) for x in g.get("pos", "0 0 0").split()])
                qq0 = np.array([float(x) for x in g.get("quat", "1 0 0 0").split()])
                for side in _g1.SIDES:
                    nm = b.get("name") if side == "left" else "right_" + b.get("name").replace("left_", "", 1)
                    tgt = bodies.get(nm)
                    if tgt is None:
                        continue
                    pp, qq = (pp0, qq0) if side == "left" else (pp0 * bimanual.S, bimanual.qref(qq0))
                    ET.SubElement(tgt, "geom", type="mesh", mesh=f"shv_{side}_{g.get('mesh')}",
                                  pos=" ".join(f"{x:.9g}" for x in pp), quat=" ".join(f"{x:.9g}" for x in qq),
                                  rgba=rgba, contype="0", conaffinity="0", group="2", density="0")
                hused.add(g.get("mesh"))
        for n_ in sorted(hused):
            mm = hfiles[n_]
            sc = np.array([float(x) for x in mm.get("scale", "1 1 1").split()])
            for side in _g1.SIDES:
                ET.SubElement(asset, "mesh", name=f"shv_{side}_{n_}", file=mm.get("file"),
                              scale=" ".join(f"{x:.9g}" for x in (sc if side == "left" else sc * bimanual.S)))
        mv = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    assert (mv.nq, mv.nv) == (m.nq, m.nv), "visual model layout mismatch"
    mujoco.mj_saveModel(mv, str(out / "model_vis.mjb"), None)
    for e in keep:
        mujoco.mj_saveModel(scene.p2p_model(m, P, int(oid[e])), str(out / f"model_{e}.mjb"), None)

    pool_c = sp.consts(tk)["pool"]
    kp_all = np.asarray(pool_c["kp_obs"][oid[keep]], np.float64)

    np.savez_compressed(
        out / "rollout.npz",
        world=keep,
        kp_local=np.asarray(kp_all, np.float64),
        **{k: tr[k][:, keep] for k in tr},
    )
    t_names = list(tho.TYPES)
    selected = []
    for e in keep:
        kname = tho.KINDS[int(kind[e])]
        tname = t_names[int(typ[e])] if int(typ[e]) < len(t_names) else kname
        selected.append(dict(
            world=int(e),
            kind=kname,
            type=tname,
            oid=int(oid[e]),
            goals=int(goals[e]),
            handovers=int(ho[e]),
            seconds=round(float(length[e] * dt), 2),
            steps=int(length[e]),
            ended=bool(last["done"][e]),
            lift_cm=round(float(100 * lift[e]), 1),
            closest_cm=round(float(100 * err[e]), 1),
            mass_kg=round(float(P["mass"][oid[e]]), 3),
        ))
    summary = {
        name: dict(
            worlds=int((kind == k_).sum()),
            goals_mean=round(float(goals[kind == k_].mean()), 2),
            handovers_mean=round(float(ho[kind == k_].mean()), 3),
        )
        for k_, name in enumerate(tho.KINDS) if (kind == k_).any()
    }
    info = dict(
        run=str(run),
        ckpt=str(ckp),
        update=int(u),
        dt=float(dt),
        steps=int(a.steps),
        per_kind=summary,
        selected=selected,
    )
    (out / "rollout.json").write_text(json.dumps(info, indent=2))
    print("ROLLOUT_OK " + json.dumps(summary), flush=True)
    for s in selected:
        print("  CLIP", s, flush=True)


def add_geom(scn, typ, size, pos, mat, rgba):
    import mujoco
    if scn.ngeom >= scn.maxgeom:
        return
    mujoco.mjv_initGeom(
        scn.geoms[scn.ngeom],
        typ,
        np.asarray(size, np.float64),
        np.asarray(pos, np.float64),
        np.asarray(mat, np.float64).reshape(9),
        np.asarray(rgba, np.float32),
    )
    scn.ngeom += 1


def render(a):
    import mujoco

    out = Path(a.out)
    info = json.loads((out / "rollout.json").read_text())
    z = np.load(out / "rollout.npz")
    H, W = a.size
    m = mujoco.MjModel.from_binary_path(str(out / "model_vis.mjb"))
    m.vis.global_.offheight, m.vis.global_.offwidth = H, W
    ob = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "obj")
    for g in range(m.ngeom):
        if int(m.geom_bodyid[g]) == ob:
            m.geom_rgba[g, 3] = 0.0

    r = mujoco.Renderer(m, H, W)
    data = mujoco.MjData(m)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.azimuth, cam.elevation, cam.distance = a.view
    cam.lookat[:] = a.lookat
    eye = np.eye(3)

    def obj_geoms(mm):
        gs = []
        for g in range(mm.ngeom):
            if int(mm.geom_bodyid[g]) != ob or (mm.geom_contype[g] == 0 and mm.geom_conaffinity[g] == 0):
                continue
            gq = np.zeros(9)
            mujoco.mju_quat2Mat(gq, mm.geom_quat[g])
            gs.append((int(mm.geom_type[g]), np.array(mm.geom_size[g]), np.array(mm.geom_pos[g]), gq.reshape(3, 3),
                       tuple(float(x) for x in mm.geom_rgba[g])))
        return gs

    dt = float(info["dt"])
    every = max(1, a.every)
    fps = int(round(1.0 / (dt * every)))
    max_steps = int(round(a.max_sec / dt))
    clips_meta = []

    for wi, sel in enumerate(info["selected"]):
        e = sel["world"]
        geoms = obj_geoms(mujoco.MjModel.from_binary_path(str(out / f"model_{e}.mjb")))
        kp_loc = z["kp_local"][wi]
        T_live = int(z["live"][:, wi].sum())
        T_use = min(T_live, max_steps)
        g_arr = z["goals"][:, wi]
        # Flash green for 0.35 s after each goal increment
        flash_steps = int(round(0.35 / dt))
        last_goal_step = -10**9

        stem = f"{sel['kind']}_{sel['type']}_w{e}_{sel['goals']}g"
        if sel["handovers"] > 0:
            stem += f"_{sel['handovers']}ho"
        rgb_path = out / f"{stem}.rgb.gz"

        sheet_idxs = set(np.unique(np.round(np.linspace(0, max(0, T_use - 1), 6)).astype(int)).tolist())
        # align sheet indices to rendered steps
        render_ts = list(range(0, T_use, every))
        if not render_ts:
            continue
        sheet_pick = set(render_ts[i] for i in np.unique(np.round(np.linspace(0, len(render_ts) - 1, 6)).astype(int)))
        sheet_frames = []

        nframes = 0
        with gzip.open(rgb_path, "wb", compresslevel=1) as gz:
            prev_g = int(g_arr[0])
            for t in render_ts:
                cur_g = int(g_arr[t])
                if cur_g > prev_g:
                    last_goal_step = t
                    prev_g = cur_g
                flashing = (t - last_goal_step) <= flash_steps
                data.qpos[:] = z["qpos"][t, wi]
                mujoco.mj_forward(m, data)
                r.update_scene(data, cam)
                p = np.array(data.xpos[ob])
                R = np.array(data.xmat[ob]).reshape(3, 3)
                gp = z["goal_pos"][t, wi].astype(np.float64)
                gR = z["goal_R"][t, wi].astype(np.float64).reshape(3, 3)
                for gtype, gsize, lp, lmat, rgba in geoms:
                    add_geom(r.scene, gtype, gsize, p + R @ lp, R @ lmat, rgba[:3] + (1.0,))
                    ghost_rgba = (0.15, 0.95, 0.30, 0.50) if flashing else (0.95, 0.95, 0.95, 0.32)
                    add_geom(r.scene, gtype, gsize, gp + gR @ lp, gR @ lmat, ghost_rgba)
                for k, col in enumerate(COLORS):
                    add_geom(r.scene, mujoco.mjtGeom.mjGEOM_SPHERE, [0.006] * 3, p + R @ kp_loc[k], eye, col + (1.0,))
                    add_geom(r.scene, mujoco.mjtGeom.mjGEOM_SPHERE, [0.008] * 3, gp + gR @ kp_loc[k], eye, col + (0.45,))
                img = r.render()
                gz.write(img.tobytes())
                nframes += 1
                if t in sheet_pick:
                    sheet_frames.append(img[::2, ::2].copy())

        if sheet_frames:
            write_png(out / f"{stem}_sheet.png", np.concatenate(sheet_frames, axis=1))
        meta = dict(**sel, stem=stem, width=W, height=H, fps=fps, nframes=nframes,
                    clip_sec=round(nframes / fps, 2), rgb_gz=rgb_path.name)
        clips_meta.append(meta)
        print(f"RENDERED {stem}: {nframes} frames ({nframes / fps:.1f}s @ {fps}fps), {rgb_path.stat().st_size / 1e6:.1f} MB", flush=True)

    (out / "clips_meta.json").write_text(json.dumps(dict(update=info["update"], per_kind=info["per_kind"], clips=clips_meta), indent=2))
    print("RENDER_ALL_OK", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("rollout")
    p.add_argument("run")
    p.add_argument("out")
    p.add_argument("--ckpt", default="")
    p.add_argument("--protocol", default="configs/eval_p2pchain_2cm.toml")
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--per-kind", type=int, default=3)

    p = sub.add_parser("render")
    p.add_argument("out")
    p.add_argument("--size", type=int, nargs=2, default=[480, 640])
    p.add_argument("--view", type=float, nargs=3, default=[142.0, -22.0, 1.15])
    p.add_argument("--lookat", type=float, nargs=3, default=[-0.05, 0.0, 0.22])
    p.add_argument("--every", type=int, default=2)
    p.add_argument("--max-sec", type=float, default=20.0)
    a = ap.parse_args()
    {"rollout": rollout, "render": render}[a.cmd](a)


if __name__ == "__main__":
    main()
