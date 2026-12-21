"""Clips of a G1 two-hand play policy under the evaluator's protocol (handplay.task.ChainEvaluator, chained goals):
the same worlds the run's evaluation scores (its envs and seed, the bank's evaluation chains), the run's last light
checkpoint (the actor the evaluations score).

  python tools/g1rollouts.py rollout RUN OUT [--steps 3000] [--per_kind 8]     (needs the engine)
  python tools/g1rollouts.py export CLIPS --run OUT ID TAB KINDS [--run ...] [--per_kind 6] [--every 2]
                                                                              (MuJoCo C and physical_analysis only)

rollout: every world for --steps control steps (episodes end as the evaluator ends them: 10 s after the last goal, at
50 goals, or the object out of the workspace; a world keeps stepping after its end, unrecorded). Per world: goals, the
episode's length, its object, the highest lift, the closest approach to the current goal. Kept per object kind:
--per_kind worlds spread from the most goals to the fewest (ties: the closer approach first), with per control step
qpos, qvel, the servo commands, the goal, the goals reached so far, the reward and its terms and the keypoint
errors (and for every world its goals and whether it was live, for the curves over the episode). Writes OUT/rollout.npz, OUT/rollout.json,
OUT/model.mjb (the scene at the pool's bounds) and OUT/model_<world>.mjb (the world's object).

export: a Physical Analysis recording per --run (CLIPS/index.json, id ID, tab TAB) of --per_kind kept worlds per kind
in KINDS (comma-separated),
spread over the kept ones, each up to its episode's end: every --every-th control step's pose, the contacts of MuJoCo
C's forward at the recorded state and command (converged solver), the goal (a ghost of the object), and series
kp_cm (mean keypoint distance to the goal), reward and its nonzero terms, goals, left/right hand contacts with the
object.
"""
import argparse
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
    assert tcfg.robot == "g1" and tcfg.goals == "p2p", "a G1 run with chained goals"
    task = registry.get(tcfg.family)(tcfg)
    env = task.make_env(eval_mode=True)
    spec = actor_spec_for(env, cfg, task.actor_family)
    proto = load_protocol(a.protocol)
    act = _actor(spec, proto)
    cks = dict(light_checkpoints(run))
    u = max(cks)
    arrays, meta = checkpoint.read(cks[u])
    actor = checkpoint.restore(arrays, "actor", actor_net.init(jax.random.PRNGKey(0), spec))
    tk, sp = env.task, env.task.spec
    n = int(proto.get("envs", 256))
    tol = float(proto["scenario"].split(":")[1])
    dt = tcfg.episode_s / env.time_limit
    T, K = int(round(10.0 / dt)), 50
    oq = sp.consts(tk)["L"]["obj_q"]

    def set_aux(s, aux):
        return s._replace(ts=s.ts._replace(aux=aux))

    names = []                                         # the task's reward terms, filled while tracing

    @jax.jit
    def run_fn(actor, key):                            # ChainEvaluator.run's chained branch, as a fixed-length scan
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
            act_ = full[..., :env.action_dim]
            r, _ = env.reward(s, s2, act_)               # as tools/record.py: the step's reward and the task's terms
            _, terms = tk.reward(s2.ts, act_, s.ts)
            names[:] = sorted(terms)
            kp, kpmax, _, _ = sp.errors(tk, x, tk.frames(x))
            rec = dict(qpos=x.qpos, qvel=x.qvel, ctrl=tk.command(x, a2["tgt"], env.applied(full)),
                       goal_pos=x.aux["goal_pos"], goal_R=x.aux["goal_R"], goals=x.aux["goals"], live=live,
                       rew=r, terms=jnp.stack([terms[k] for k in sorted(terms)], -1), kp=kp, kpmax=kpmax)
            return (s2, goals, done | end, length), rec

        (s, goals, done, length), tr = jax.lax.scan(body, (s, z, jnp.zeros(n, bool), z), None, length=a.steps)
        return tr, dict(goals=goals, done=done, length=length, oid=s.ts.aux["oid"], gseed=s.ts.aux["gseed"])

    tr, last = jax.device_get(run_fn(actor, jax.random.PRNGKey(int(proto.get("seed", 1)))))
    tr = {k: np.asarray(v) for k, v in tr.items()}
    last = {k: np.asarray(v) for k, v in last.items()}
    P = sp.pool
    oid = last["oid"].astype(int)
    kind = P["kind"][oid]
    live = tr["live"]                                  # (T, n)
    p = tr["qpos"][:, :, oq:oq + 3]
    err = np.where(live, np.linalg.norm(p - tr["goal_pos"], axis=-1), np.inf).min(0)
    lift = np.where(live, p[..., 2] - p[:1, :, 2], -np.inf).max(0)
    goals, length = last["goals"].astype(int), last["length"].astype(int)
    keep = []
    for k_, name in enumerate(tho.KINDS):
        w = np.flatnonzero(kind == k_)
        if not len(w):
            continue
        w = w[np.lexsort((err[w], -goals[w]))]         # most goals first, then the closest approach
        keep += [int(w[i]) for i in np.unique(np.round(np.linspace(0, len(w) - 1, min(a.per_kind, len(w)))).astype(int))]
    keep = np.asarray(keep)
    m = tk.original
    mujoco.mj_saveModel(m, str(out / "model.mjb"), None)
    for e in keep:
        mujoco.mj_saveModel(scene.p2p_model(m, P, int(oid[e])), str(out / f"model_{e}.mjb"), None)
    np.savez_compressed(out / "rollout.npz", world=keep, **{k: tr[k][:, keep] for k in tr},
                        goals_all=tr["goals"].astype(np.int8), live_all=live, kind_all=kind.astype(np.int8))
    worlds = [dict(world=int(e), kind=tho.KINDS[int(kind[e])], oid=int(oid[e]), goals=int(goals[e]),
                   seconds=round(float(length[e] * dt), 2), ended=bool(last["done"][e]),
                   lift_cm=round(float(100 * lift[e]), 1), closest_cm=round(float(100 * err[e]), 1),
                   mass_kg=round(float(P["mass"][oid[e]]), 3), kept=bool(e in keep)) for e in range(n)]
    info = dict(run=str(run), update=int(u), actor=meta.get("actor"), envs=n, seed=int(proto.get("seed", 1)), dt=dt,
                steps=int(a.steps), obj_q=int(oq), tol_m=tol, kept=keep.tolist(), term_names=list(names),
                per_kind={name: dict(worlds=int((kind == k_).sum()), goals_mean=round(float(goals[kind == k_].mean()), 2),
                                     truncated=int(((kind == k_) & ~last["done"]).sum()))
                          for k_, name in enumerate(tho.KINDS) if (kind == k_).any()},
                goals_mean=round(float(goals.mean()), 2), worlds=worlds)
    (out / "rollout.json").write_text(json.dumps(info, indent=1))
    print("ROLLOUT " + json.dumps({k: v for k, v in info.items() if k != "worlds"}), flush=True)


def export(a):
    import mujoco
    import physical_analysis as pa
    from physical_analysis import sources
    from handplay import g1
    from g1script import obj_glb                    # (tools/ is the script's own directory)
    idx = pa.Index(a.clips)
    for out, name, label, kinds in a.run:
        src = Path(out)
        z = dict(np.load(src / "rollout.npz"))
        info = json.loads((src / "rollout.json").read_text())
        by = {w["world"]: w for w in info["worlds"]}
        m0 = mujoco.MjModel.from_binary_path(str(src / "model.mjb"))
        ob = mujoco.mj_name2id(m0, mujoco.mjtObj.mjOBJ_BODY, "obj")
        hand_bodies = {}
        for s in g1.SIDES:
            r = mujoco.mj_name2id(m0, mujoco.mjtObj.mjOBJ_BODY, g1.hand_root(s))
            hand_bodies[s] = set()
            for b in range(m0.nbody):
                x = b
                while x > 0 and x != r:
                    x = int(m0.body_parentid[x])
                if x == r:
                    hand_bodies[s].add(b)
        # the drawing: the run's scene with the G1's and the Sharpas' visual meshes (G1Play.visual_xml); contacts and
        # the object from the physics model (same bodies and state layout)
        from nablapo.config import resolve
        from handplay.task import spec_class
        tc = resolve(Path(info["run"]) / "config.resolved.toml").config.task
        mv = mujoco.MjModel.from_xml_string(spec_class(tc)(tc).visual_xml())
        assert (mv.nq, mv.nv, mv.nbody) == (m0.nq, m0.nv, m0.nbody), "the drawing model changed the body tree"
        assert mujoco.mj_name2id(mv, mujoco.mjtObj.mjOBJ_BODY, "obj") == ob
        b, ex = pa.scene_from_mujoco(mv, keep=lambda g: mv.geom_bodyid[g] != ob, contact_model=m0, object_body="obj")
        rec = idx.recording(name, label, scene=idx.add_scene(b.glb(ex)), group=a.group, desc=a.desc)
        col = list(z["world"])
        every, dt, oq = max(1, a.every), info["dt"], info["obj_q"]
        tj = [j for j, t in enumerate(info["term_names"]) if np.abs(z["terms"][..., j]).max() > 0]  # (bonus, grip: 0)
        tn = [info["term_names"][j] for j in tj]
        f6 = np.zeros(6)
        for kind in kinds.split(","):
            ws = [e for e in info["kept"] if by[e]["kind"] == kind]
            ws = [ws[i] for i in np.unique(np.round(np.linspace(0, len(ws) - 1, min(a.per_kind, len(ws)))).astype(int))]
            for e in ws:
                wi, w = col.index(e), by[e]
                mk = mujoco.MjModel.from_binary_path(str(src / f"model_{e}.mjb"))
                for k, v in TIGHT.items():
                    setattr(mk.opt, k, v)
                d = mujoco.MjData(mk)
                T = int(z["live"][:, wi].sum())
                tag = f"{w['goals']} goal{'s' if w['goals'] != 1 else ''}"
                meta = dict(kind=kind, oid=w["oid"], goals=w["goals"], seconds=w["seconds"], mass_kg=w["mass_kg"],
                            lift_cm=w["lift_cm"], closest_cm=w["closest_cm"], world=int(e))
                wr = rec.writer(f"{kind}_w{e}", dt=dt * every, kinematics=ex["kinematics"], contact_source="mujoco",
                                meta=meta, episode_glb=obj_glb(mk, ghost=True).glb(body_ids=[ob]), object_body=ob,
                                series=["kp_cm", "reward", *[f"terms.{t}" for t in tn], "goals",
                                        "left_contacts", "right_contacts"])
                last_g = None
                both = 0
                f = 0
                for t in range(0, T, every):
                    gp = z["goal_pos"][t, wi].astype(np.float64)
                    gq = np.zeros(4)
                    mujoco.mju_mat2Quat(gq, z["goal_R"][t, wi].astype(np.float64).reshape(9))
                    key = tuple(np.round(np.r_[gp, gq], 5))
                    if key != last_g:
                        wr.goal(gp, gq, frame=f)
                        last_g = key
                    d.qpos[:], d.qvel[:], d.ctrl[:] = z["qpos"][t, wi], z["qvel"][t, wi], z["ctrl"][t, wi]
                    mujoco.mj_forward(mk, d)
                    nc = {s: 0 for s in g1.SIDES}
                    for i in range(d.ncon):
                        c = d.contact[i]
                        b1, b2 = mk.geom_bodyid[c.geom1], mk.geom_bodyid[c.geom2]
                        if ob in (b1, b2):
                            o = b2 if b1 == ob else b1
                            for s in g1.SIDES:
                                nc[s] += o in hand_bodies[s]
                    both += nc["left"] > 0 and nc["right"] > 0
                    wr.frame(qpos=d.qpos.copy(), contacts=sources.from_mujoco(mk, d),
                             scalars={"kp_cm": float(100 * z["kp"][t, wi]), "reward": float(z["rew"][t, wi]),
                                      **{f"terms.{n_}": float(z["terms"][t, wi, j]) for n_, j in zip(tn, tj)},
                                      "goals": float(z["goals"][t, wi]),
                                      "left_contacts": nc["left"], "right_contacts": nc["right"]})
                    f += 1
                st = wr.close()
                share = both / max(f, 1)
                ent = rec.entry["episodes"][-1]
                ent.update(ok=w["goals"] >= 1, tag=tag,
                           label=f"{kind.replace('bigbox', 'box')} {w['oid']}, {w['seconds']:.0f} s, both hands on it {100 * share:.0f}%")
                ent["meta"]["both_hands_share"] = round(share, 3)
                print(f"EXPORT {kind} world {e} goals {w['goals']} frames {f} both {share:.2f} bytes {st['bytes']}",
                      flush=True)
    idx.write()
    print("EXPORT_OK", flush=True)


def curves(a):
    """Goals reached and the share of episodes with at least one goal, against seconds into the episode, per run and
    object kind, from rollouts' goals_all / live_all (an ended episode keeps its final count). Writes --out (JSON)."""
    from handplay import two_hand_objects as tho
    t = np.arange(0.0, a.seconds + 1e-9, a.step)
    out = dict(t=t.round(3).tolist(), lines=[])
    for spec in a.runs:
        path, label = spec.split(":", 1)
        z = np.load(Path(path) / "rollout.npz")
        info = json.loads((Path(path) / "rollout.json").read_text())
        g, live, kind = z["goals_all"].astype(float), z["live_all"], z["kind_all"]
        final = np.array([w["goals"] for w in info["worlds"]], float)
        end = live.sum(0)                               # steps each episode lived
        idx = np.minimum(np.round(t / info["dt"]).astype(int), g.shape[0] - 1)
        G = np.where(idx[:, None] < end[None], g[idx], final[None])
        for k in sorted(set(kind.tolist())):
            m = kind == k
            out["lines"].append(dict(run=label, kind=tho.KINDS[int(k)], n=int(m.sum()),
                                     goals=G[:, m].mean(1).round(3).tolist(), share=(G[:, m] >= 1).mean(1).round(4).tolist()))
    Path(a.out).write_text(json.dumps(out))
    print("CURVES " + json.dumps([(l["run"], l["kind"], l["n"], l["goals"][-1]) for l in out["lines"]]), flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("rollout")
    p.add_argument("run")
    p.add_argument("out")
    p.add_argument("--protocol", default="configs/eval_p2pchain_2cm.toml")
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--per_kind", type=int, default=8)
    p = sub.add_parser("export")
    p.add_argument("clips")
    p.add_argument("--run", nargs=4, action="append", required=True, metavar=("OUT", "ID", "TAB", "KINDS"))
    p.add_argument("--group", default="Policy")
    p.add_argument("--desc", default="")
    p.add_argument("--per_kind", type=int, default=6)
    p.add_argument("--every", type=int, default=2)
    p = sub.add_parser("curves")
    p.add_argument("out")
    p.add_argument("runs", nargs="+", help="DIR:label (a rollout folder)")
    p.add_argument("--seconds", type=float, default=40.0)
    p.add_argument("--step", type=float, default=0.25)
    a = ap.parse_args()
    {"rollout": rollout, "export": export, "curves": curves}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
