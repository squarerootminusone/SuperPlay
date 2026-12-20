"""Evaluate light checkpoints of a learner run (nablapo-train) with a protocol; results merged into
RUN/eval_<protocol name>.json. (nablapo-eval builds an encoder-decoder actor for every task; this one asks the task.)

  python tools/evalrun.py RUN --protocol configs/eval_mujoco.toml [--updates U ...]     (default: the last one)
  [--set task.x=y ...] [--suffix NAME]   (task changes for the evaluation only, e.g. a policy trained with a soft
                                          contact scored in the default physics; results in eval_<protocol>_NAME.json)
"""
import dataclasses
import argparse
import json
import sys
import time
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--protocol", required=True)
    ap.add_argument("--updates", type=int, nargs="+", default=None)
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--suffix", default="")
    a = ap.parse_args()
    import jax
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
        k, v = kv.split("=", 1)
        k = k[5:]
        cur = getattr(tcfg, k)
        tcfg = dataclasses.replace(tcfg, **{k: (v.lower() in ("1", "true")) if isinstance(cur, bool) else type(cur)(v)})
    task = registry.get(tcfg.family)(tcfg)
    env = task.make_env(eval_mode=True)               # task.play_timestep, if set
    spec = actor_spec_for(env, cfg, task.actor_family)
    proto = load_protocol(a.protocol)
    ev = task.evaluator(proto, {"actor_spec": spec, "env": env})
    cks = dict(light_checkpoints(run))
    out = run / f"eval_{proto['name']}{'_' + a.suffix if a.suffix else ''}.json"
    res = json.loads(out.read_text()) if out.exists() else {"run": run.name, "protocol": proto, "results": {}}
    for u in a.updates or [max(cks)]:
        arrays, meta = checkpoint.read(cks[u])
        actor = checkpoint.restore(arrays, "actor", actor_net.init(jax.random.PRNGKey(0), spec))
        t0 = time.time()
        rec = ev.evaluate(actor)
        rec.update(update=u, wall_s=meta["wall_s"], actor=meta.get("actor"), seconds=round(time.time() - t0, 1))
        res["results"][str(u)] = rec
        out.write_text(json.dumps(res))
        print(json.dumps(rec), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
