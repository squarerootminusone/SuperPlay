"""Trained policies under conditions they did not see in training: every command arrives D control steps late, and
(with --set task.obj_mass_scale=...) heavier tools. The standard chained-goal evaluation (2 cm) otherwise.

  python ../damping/transfer.py RUN OUT.jsonl [--delays 0 1 2] [--last 2] [--envs 512] [--set task.x=y ...] [--tag NAME]

The delayed actions are kept in the state as the recurrent memory is (aux["late"], oldest first). One line per
checkpoint and delay."""
import argparse, dataclasses, json, sys, time
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run"); ap.add_argument("out")
    ap.add_argument("--delays", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--last", type=int, default=2)
    ap.add_argument("--envs", type=int, default=512)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    import jax, jax.numpy as jnp
    from nablapo.config import resolve
    from nablapo.core import checkpoint
    from nablapo.core.trainer import actor_spec_for, jax_setup
    from nablapo.eval.runner import light_checkpoints, load_protocol
    from nablapo.nets import actor as actor_net
    from nablapo.tasks import registry
    jax_setup()
    run = Path(a.run)
    cfg = resolve(run / "config.resolved.toml").config
    tcfg = cfg.task
    for kv in a.set:
        k, v = kv.split("=", 1); k = k[5:]; cur = getattr(tcfg, k)
        tcfg = dataclasses.replace(tcfg, **{k: (v.lower() in ("1", "true")) if isinstance(cur, bool) else type(cur)(v)})
    task = registry.get(tcfg.family)(tcfg)
    env = task.make_env()
    spec = actor_spec_for(env, cfg, task.actor_family)
    proto = dict(load_protocol("configs/eval_p2pchain_2cm.toml"), envs=a.envs, seed=a.seed)
    cks = dict(light_checkpoints(run))
    ups = sorted(cks)[-a.last:]
    reset0, step0 = env.batch_reset, env.batch_step
    put = lambda s, b: s._replace(ts=s.ts._replace(aux={**s.ts.aux, "late": b}))
    bare = lambda s: s._replace(ts=s.ts._replace(aux={k: v for k, v in s.ts.aux.items() if k != "late"}))
    for D in a.delays:
        nd = env.action_dim
        if D:
            # the empty queue: a target that stays (arm: 0; absolute fingers: the action whose target is the start)
            def reset(key, n, D=D):
                s = reset0(key, n)
                c = env.task.spec.consts(env.task)
                lo, hi = jnp.asarray(c["lo"]), jnp.asarray(c["hi"])
                still = jnp.where(jnp.asarray(c["fabs"]), 2 * (s.ts.aux["tgt"] - lo) / (hi - lo) - 1, 0.0)
                return put(s, jnp.repeat(still[:, None, :nd], D, 1))

            def step(s, act):
                b = s.ts.aux["late"]
                return put(step0(bare(s), b[:, 0]), jnp.concatenate([b[:, 1:], jnp.clip(act[:, None, :nd], -1, 1)], 1))
            env.batch_reset, env.batch_step = reset, step
        else:
            env.batch_reset, env.batch_step = reset0, step0
        ev = task.evaluator(proto, {"actor_spec": spec, "env": env})
        for u in ups:
            arrays, meta = checkpoint.read(cks[u])
            actor = checkpoint.restore(arrays, "actor", actor_net.init(jax.random.PRNGKey(0), spec))
            t0 = time.time(); r = ev.evaluate(actor)
            rec = dict(run=run.name, tag=a.tag, delay=D, update=u, goals=r["goals_per_episode"], share1=r["share_1_goal"], share5=r["share_5_goals"],
                       first=r["first_goal_s"], eps=r["episode_s"], lifted=r["lifted"], n=r["episodes"], set=a.set, sec=round(time.time() - t0, 1))
            with open(a.out, "a") as f: f.write(json.dumps(rec) + "\n")
            print("TRANSFER", json.dumps(rec), flush=True)


if __name__ == "__main__":
    sys.exit(main())
