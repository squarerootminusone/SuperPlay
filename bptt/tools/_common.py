"""Shared helpers for bptt/tools scripts: run/checkpoint loading, G1 ChainEvaluator rollouts, MuJoCo rendering &
model inspection, and percentile summaries.

Consolidates boilerplate previously duplicated across 20+ CLI tools in bptt/tools/.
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


def arm_joint_spec(m):
    """Per-side and stacked G1 arm joint/DOF/qpos/actuator/gain/limit metadata from compiled MjModel."""
    import mujoco
    from handplay import g1
    per_side = {}
    all_q, all_v, all_act, all_kp, all_kv, all_flim, all_qlo, all_qhi = [], [], [], [], [], [], [], []
    for s in g1.SIDES:
        dofs, qadrs, acts, flim = [], [], [], []
        for jn in g1.arm_joints(s):
            jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jn)
            qa, va = int(m.jnt_qposadr[jid]), int(m.jnt_dofadr[jid])
            ai = next(i for i in range(m.nu)
                      if m.actuator_trntype[i] == mujoco.mjtTrn.mjTRN_JOINT and int(m.actuator_trnid[i, 0]) == jid)
            fl = float(m.actuator_forcerange[ai, 1]) if m.actuator_forcelimited[ai] else 1e6
            dofs.append(va); qadrs.append(qa); acts.append(ai); flim.append(fl)
            all_q.append(qa); all_v.append(va); all_act.append(ai)
            all_kp.append(float(m.actuator_gainprm[ai, 0]))
            all_kv.append(float(-m.actuator_biasprm[ai, 2]))
            all_flim.append(fl)
            all_qlo.append(float(m.jnt_range[jid, 0]))
            all_qhi.append(float(m.jnt_range[jid, 1]))
        per_side[s] = dict(dofs=dofs, qadrs=qadrs, acts=np.array(acts, np.int32), flim=np.array(flim, np.float64))
    return dict(
        per_side=per_side,
        q=np.array(all_q, np.int32), v=np.array(all_v, np.int32), act=np.array(all_act, np.int32),
        kp=np.array(all_kp, np.float32), kv=np.array(all_kv, np.float32), flim=np.array(all_flim, np.float32),
        qlo=np.array(all_qlo, np.float32), qhi=np.array(all_qhi, np.float32),
    )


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


def visual_model(sp, fallback_g1_capsules=True):
    """Compile G1Play visual model; if Menagerie G1 STL meshes aren't present, fall back to Sharpa meshes on G1 capsules."""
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
    """Write an RGB24 uint8 image (H, W, 3) to PNG using Pillow (falling back to imageio)."""
    arr = np.asarray(rgb, np.uint8)
    try:
        from PIL import Image
        Image.fromarray(arr).save(path)
    except ImportError:
        import imageio.v3 as iio
        iio.imwrite(path, arr)


def tip_contacts(tk, con):
    """Fingertip contact mask (B, K) — thin wrapper delegating to HandTask.tip_contacts."""
    return tk.tip_contacts(con)


def make_policy_step(env, actor, act_fn):
    """Return jitted (policy, advance) callables for MuJoCo/engine parity & gradient tools."""
    import jax
    tk = env.task

    @jax.jit
    def policy(s):
        o, g = env.policy_obs(s)
        a = env.applied(act_fn(actor, o, g))
        tgt = tk.targets(s.ts, a)
        return tgt, tk.command(s.ts, tgt, a)

    @jax.jit
    def advance(s, q, v, tgt, tipc):
        from nablaengine.envs.env import TaskState
        ts = TaskState(q, v, s.ts.warm, s.ts.t + 1, s.ts.aux)
        return s._replace(ts=tk._attach(ts._replace(aux=tk.spec.after(tk, ts, tgt, tipc))))

    return policy, advance


def hist_pct(hist, q, edges):
    """Quantile q in [0, 1] from a log-binned histogram `hist` with bin edges `edges` (geometric bin midpoint)."""
    cs = np.cumsum(hist)
    if cs[-1] == 0:
        return None
    i = int(np.searchsorted(cs, q * cs[-1]))
    return float(np.sqrt(edges[max(i - 1, 0)] * edges[min(i, len(edges) - 1)]))


def tap_contacts(tk):
    """Wrap `tk.tip_contacts` to stash the latest step's contact table in the returned dict under key 'con'."""
    box = {}
    orig = tk.tip_contacts

    def _tip_contacts(con):
        box["con"] = con
        return orig(con)
    tk.tip_contacts = _tip_contacts
    return box


def make_noisy_rollout(env, act_fn, noise, actor=None, steps=None):
    """Return (policy, advance) for noisy policy rollouts (with fixed actor when provided, or per-call actor)."""
    import jax
    if actor is None:
        def policy(actor_, s, k):
            o, g = env.policy_obs(s)
            u = act_fn(actor_, o, g)
            return u + noise * jax.random.normal(k, u.shape)

        def advance(actor_, s, k, n_steps):
            return jax.lax.scan(lambda s_, kk: (env.batch_step(s_, policy(actor_, s_, kk)), None),
                                s, jax.random.split(k, n_steps))[0]
        return policy, advance

    def policy(s, k):
        o, g = env.policy_obs(s)
        u = act_fn(actor, o, g)
        return u + noise * jax.random.normal(k, u.shape)

    @jax.jit
    def advance(s, k):
        return jax.lax.scan(lambda s_, kk: (env.batch_step(s_, policy(s_, kk)), None),
                            s, jax.random.split(k, steps))[0]
    return policy, advance


def parse_task_overrides(tcfg, items):
    """Apply `task.key=value` CLI override strings to a task dataclass config safely."""
    import dataclasses
    for kv in items:
        k, v = kv.split("=", 1)
        if k.startswith("task."):
            k = k[5:]
        cur = getattr(tcfg, k)
        val = (v.lower() in ("1", "true")) if isinstance(cur, bool) else type(cur)(v)
        tcfg = dataclasses.replace(tcfg, **{k: val})
    return tcfg
