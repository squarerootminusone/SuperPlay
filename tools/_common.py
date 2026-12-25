"""Shared helpers for bptt/tools scripts: run/checkpoint loading, G1 ChainEvaluator rollouts, MuJoCo rendering &
model inspection, and percentile summaries.

Consolidates boilerplate previously duplicated across 20+ CLI tools in tools/.
"""
from pathlib import Path

import numpy as np

TIGHT = dict(iterations=300, ls_iterations=100, tolerance=1e-12, ls_tolerance=1e-4)
COLORS = [(0.95, 0.2, 0.2), (0.95, 0.8, 0.1), (0.2, 0.8, 0.3), (0.8, 0.3, 0.9)]


def pct(x, q=(50, 99, 100), ndigits=None):
    """Quantile summary of array x (list for iterable q, scalar for numeric q); None if empty."""
    arr = np.asarray(x, np.float64).ravel()
    if not arr.size:
        return None
    if np.ndim(q) == 0:
        v = float(np.percentile(arr, q))
        return round(v, ndigits) if ndigits is not None else v
    vals = [float(np.percentile(arr, k)) for k in q]
    return [round(v, ndigits) for v in vals] if ndigits is not None else vals


def hand_bodies(m):
    """{'left': set[int], 'right': set[int]} of all body IDs under each G1 Sharpa hand root."""
    from handplay import g1, geom
    return {s: geom.body_subtree(m, (g1.hand_root(s),)) for s in g1.SIDES}


def load_run(run, protocol=None, ckpt="", eval_mode=True, sets=()):
    """Load a trained NablaPO run: config, task, env, actor_spec, actor params, checkpoint path, update, meta, protocol."""
    import jax
    from nablapo.config import resolve
    from nablapo.core import checkpoint
    from nablapo.core.trainer import actor_spec_for, jax_setup
    from nablapo.eval.runner import light_checkpoints, load_protocol
    from nablapo.nets import actor as actor_net
    from nablapo.tasks import registry
    from handplay.task import _actor

    jax_setup()
    run = Path(run)
    cfg = resolve(run / "config.resolved.toml", list(sets)).config
    task = registry.get(cfg.task.family)(cfg.task)
    env = task.make_env(eval_mode=eval_mode)
    spec = actor_spec_for(env, cfg, task.actor_family)
    proto = load_protocol(protocol) if protocol else None
    act = _actor(spec, proto) if proto else actor_net.make(spec)[0]

    if ckpt:
        ckp = Path(ckpt)
        if not ckp.is_absolute():
            ckp = run / "ckpt" / ckpt
        u = int(ckp.stem.split("_")[-1])
    else:
        cks = dict(light_checkpoints(run))
        u = max(cks)
        ckp = cks[u]
    arrays, meta = checkpoint.read(ckp)
    actor = checkpoint.restore(arrays, "actor", actor_net.init(jax.random.PRNGKey(0), spec))
    return dict(run=run, cfg=cfg, tcfg=cfg.task, task=task, env=env, spec=spec, proto=proto, act=act,
                actor=actor, ckpt=ckp, update=u, meta=meta)


def g1_rollout_scan(env, actor, act_fn, proto, steps, record_terms=False):
    """Fixed-length JAX rollout under ChainEvaluator's exact protocol (seed, pinned tol & clk=-1e9, bank_start).

    Returns (tr_dict, last_dict, term_names) as host NumPy arrays.
    """
    import jax
    import jax.numpy as jnp

    tk, sp, tcfg = env.task, env.task.spec, env.cfg
    n = int(proto.get("envs", 256))
    tol = float(proto["scenario"].split(":")[1])
    dt = tcfg.episode_s / env.time_limit
    T, K = int(round(10.0 / dt)), 50

    def set_aux(s, aux):
        return s._replace(ts=s.ts._replace(aux=aux))

    names = []

    @jax.jit
    def run_fn(actor_, key):
        k0, _, _, key = jax.random.split(key, 4)
        s = env.batch_reset(k0, n)
        s = set_aux(s, {**s.ts.aux, "tol": jnp.full((n,), tol), "clk": jnp.full((n,), -1e9)})
        aux = {**s.ts.aux, "gseed": -1.0 - jnp.arange(n, dtype=jnp.float32) % 512}
        s = sp.bank_start(tk, s, aux)
        if env.late:
            s = env._late_reset(s)
        z = jnp.zeros(n)

        def body(c, _):
            s_, goals, done, length = c
            x = s_.ts
            o, g = env.policy_obs(s_)
            full = act_fn(actor_, o, g)
            s2 = env.batch_step(s_, full)
            live = ~done
            a2 = s2.ts.aux
            goals = jnp.where(live, a2["goals"], goals)
            end = live & (env.terminated(s2) | (a2["since"] >= T) | (goals >= K))
            length = jnp.where(live, length + 1, length)
            kp, kpmax, _, _ = sp.errors(tk, x, tk.frames(x))
            rec = dict(qpos=x.qpos, goal_pos=x.aux["goal_pos"], goal_R=x.aux["goal_R"],
                       goals=x.aux["goals"], live=live, kp=kp)
            if record_terms:
                act_ = env.applied(full)
                r, _ = env.reward(s_, s2, full[..., :env.action_dim])
                _, terms = tk.reward(s2.ts, act_, s_.ts)
                names[:] = sorted(terms)
                rec.update(qvel=x.qvel, ctrl=tk.command(x, a2["tgt"], act_),
                           rew=r, terms=jnp.stack([terms[k] for k in sorted(terms)], -1), kpmax=kpmax)
            return (s2, goals, done | end, length), rec

        (s, goals, done, length), tr = jax.lax.scan(body, (s, z, jnp.zeros(n, bool), z), None, length=steps)
        return tr, dict(goals=goals, done=done, length=length, oid=s.ts.aux["oid"], gseed=s.ts.aux["gseed"])

    tr, last = jax.device_get(run_fn(actor, jax.random.PRNGKey(int(proto.get("seed", 1)))))
    return {k: np.asarray(v) for k, v in tr.items()}, {k: np.asarray(v) for k, v in last.items()}, list(names)


def visual_model(sp, fallback_g1_capsules=False):
    """Compile G1Play visual model with actual Unitree G1 + Sharpa meshes (raise if Menagerie G1 STL meshes are missing)."""
    import mujoco
    try:
        return mujoco.MjModel.from_xml_string(sp.visual_xml(g1_meshes=True))
    except Exception:
        if not fallback_g1_capsules:
            raise
        return mujoco.MjModel.from_xml_string(sp.visual_xml(g1_meshes=False))


def add_geom(scn, typ, size, pos, mat, rgba):
    """Append one visualization geom to a MuJoCo mjvScene."""
    import mujoco
    if scn.ngeom >= scn.maxgeom:
        return
    mujoco.mjv_initGeom(
        scn.geoms[scn.ngeom], typ, np.asarray(size, np.float64), np.asarray(pos, np.float64),
        np.asarray(mat, np.float64).reshape(9), np.asarray(rgba, np.float32),
    )
    scn.ngeom += 1


def obj_geoms(mm, ob):
    """Active object collision geoms of model `mm` on body `ob` as (type, size, pos, rot_3x3, rgba) tuples."""
    import mujoco
    gs = []
    for g in range(mm.ngeom):
        if int(mm.geom_bodyid[g]) != ob or (mm.geom_contype[g] == 0 and mm.geom_conaffinity[g] == 0):
            continue
        gq = np.zeros(9)
        mujoco.mju_quat2Mat(gq, mm.geom_quat[g])
        gs.append((int(mm.geom_type[g]), np.array(mm.geom_size[g]), np.array(mm.geom_pos[g]),
                   gq.reshape(3, 3), tuple(float(x) for x in mm.geom_rgba[g])))
    return gs


def write_png(path, rgb):
    """Write an RGB24 uint8 image (H, W, 3) to PNG using Pillow, imageio, or a zero-dependency stdlib encoder."""
    arr = np.asarray(rgb, np.uint8)
    try:
        from PIL import Image
        Image.fromarray(arr).save(path)
        return
    except ImportError:
        pass
    try:
        import imageio.v3 as iio
        iio.imwrite(path, arr)
        return
    except ImportError:
        pass
    import struct
    import zlib
    h, w, _ = arr.shape
    raw = b"".join(b"\x00" + arr[y].tobytes() for y in range(h))

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    Path(path).write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


def obj_glb(mk, ghost=False):
    """Build a PhysicalAnalysis Builder for an episode's object body (plus optional goal ghost) from model `mk`."""
    import mujoco
    import physical_analysis as pa
    ob = pa.Builder()
    ob.add_body("obj")
    b = mujoco.mj_name2id(mk, mujoco.mjtObj.mjOBJ_BODY, "obj")
    for g in range(mk.ngeom):
        if mk.geom_bodyid[g] != b or mk.geom_contype[g] == 0 or not np.any(mk.geom_size[g] > 0):
            continue
        args = (int(mk.geom_type[g]), mk.geom_size[g], mk.geom_pos[g], mk.geom_quat[g])
        ob.add_geom(0, *args, rgba=mk.geom_rgba[g], name=mk.geom(g).name)
        if ghost:
            ob.add_geom(-1, *args, rgba=(0.2, 0.75, 0.35, 0.35), name=mk.geom(g).name + "_goal")
    return ob


def tip_contacts(tk, con):
    """Fingertip contact mask (B, K) — thin wrapper delegating to HandTask.tip_contacts."""
    return tk.tip_contacts(con)
