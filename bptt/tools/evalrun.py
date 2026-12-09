"""Evaluate light checkpoints of a learner run (nablapo-train) with a protocol; results merged into
RUN/eval_<protocol name>.json. (nablapo-eval builds an encoder-decoder actor for every task; this one asks the task.)

  python tools/evalrun.py RUN --protocol configs/eval_mujoco.toml [--updates U ...]     (default: the last one)
"""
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
    task = registry.get(cfg.task.family)(cfg.task)
    env = task.make_env()
    spec = actor_spec_for(env, cfg, task.actor_family)
    proto = load_protocol(a.protocol)
    ev = task.evaluator(proto, {"actor_spec": spec, "env": env})
    cks = dict(light_checkpoints(run))
    out = run / f"eval_{proto['name']}.json"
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
