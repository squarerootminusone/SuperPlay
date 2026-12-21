"""How much of each actor update each object kind of the G1 two-hand pool gets, under the action-target learner
(learner.targets, the NM learner): nablapo.core.targets turns the window's action gradients dJ/da_t into targets
a + eta g, each row (one world at one step) clipped to kappa x the batch's median row norm, one step size eta for all
rows; the regression then pulls the actor toward the targets, each row by its step. Per update and kind this logs:
the share of rows, the median row norm, the share of rows clipped, the share of the step energy (sum over the kind's
rows of |eta g|^2 in action units: how much of the regression's pull is theirs) and the mean step.

The trainer itself runs (nablapo.core.targets.make_update patched; the statistics leave the jitted step through
jax.debug.callback), either resumed from a copy of a finished run for --updates more updates, or fresh from a config
for --minutes. Evaluations and checkpoints are off. The row's kind is the policy observation's object_kind one-hot
(its last four entries).

  python tools/g1gradshare.py --resume RUN --out COPY --updates 60 --log stats.jsonl
  python tools/g1gradshare.py --config CFG.toml --out NEW --minutes 15 --log stats.jsonl [--set k=v ...]
"""
import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

KINDS = ("ball", "bigbox", "bar", "tool")          # handplay.two_hand_objects.KINDS (object_kind's order)


def stats(g, x, kappa, s2, delta):
    """One update's statistics: g = -dJ/da (H, n, nu), x the observed inputs (H, n, d) ending in object_kind."""
    oh = x[..., -4:]
    assert np.all((oh == 0) | (oh == 1)) and np.all(oh.sum(-1) == 1), "the inputs do not end in object_kind"
    kind = oh.argmax(-1)
    nrm = np.sqrt((g ** 2).sum(-1))
    live = nrm > 0
    thr = kappa * np.median(nrm[live]) if kappa > 0 and live.any() else np.inf
    sc = np.minimum(1.0, thr / (nrm + 1e-30))
    e = sc ** 2 * (g ** 2 * s2).sum(-1)              # |g_clipped|^2 in action units (eta common to all rows)
    eta = delta / np.sqrt(e[live].sum() / max(live.sum() * g.shape[-1], 1) + 1e-30)
    out = {}
    for k, name in enumerate(KINDS):
        m = kind == k
        if not m.any():
            continue
        ml = m & live
        out[name] = dict(rows=round(float(m.mean()), 4), live=round(float(ml.sum() / m.sum()), 4),
                         median_norm=float(np.median(nrm[ml])) if ml.any() else 0.0,
                         clipped=round(float((sc[ml] < 1).mean()), 4) if ml.any() else 0.0,
                         energy=round(float(e[ml].sum() / max(e[live].sum(), 1e-30)), 4),
                         mean_step=float(eta * np.sqrt(e[ml]).mean()) if ml.any() else 0.0)
    return dict(median_norm=float(np.median(nrm[live])) if live.any() else 0.0, kinds=out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--resume", default="", help="a finished run: copied to --out and trained --updates more")
    ap.add_argument("--config", default="", help="or a config to train fresh for --minutes")
    ap.add_argument("--out", required=True)
    ap.add_argument("--updates", type=int, default=60)
    ap.add_argument("--minutes", type=float, default=15.0)
    ap.add_argument("--log", required=True)
    ap.add_argument("--set", nargs="*", default=[])
    a = ap.parse_args()
    import jax
    import nablapo.core.targets as T
    from nablapo.config import resolve, write_record
    from nablapo.core import checkpoint
    from nablapo.core.trainer import Trainer
    from nablapo.tasks import registry

    out = Path(a.out)
    logf = open(a.log, "a")
    t0 = time.time()
    count = {"u": 0}
    orig = T.make_update

    def make_update(cfg, horizon, n, cot_clip, decay_steps, action_scale, *args, **kw):
        upd = orig(cfg, horizon, n, cot_clip, decay_steps, action_scale, *args, **kw)
        kappa = cot_clip if cfg.clip < 0 else cfg.clip
        s2 = np.asarray(action_scale, np.float64) ** 2

        def host(grad_a, tail):
            r = stats(-np.asarray(grad_a, np.float64), np.asarray(tail, np.float32), kappa, s2, cfg.step_rms)
            r.update(update=count["u"], wall_s=round(time.time() - t0, 1))
            count["u"] += 1
            logf.write(json.dumps(r) + "\n")
            logf.flush()

        def update(actor, buf, grad_a, outs, key, steps=None):
            x = outs["hist"] if outs["goal"].shape[-1] == 0 else jax.numpy.concatenate([outs["hist"], outs["goal"]], -1)
            jax.debug.callback(host, grad_a, x[..., -4:])           # the inputs' last four: object_kind
            return upd(actor, buf, grad_a, outs, key, steps)
        return update

    T.make_update = make_update
    off = ["eval.every=100000000", "run.ckpt_every=100000000"]
    if a.resume:
        shutil.copytree(a.resume, out, ignore=shutil.ignore_patterns("DONE", "eval_*.json"))
        ck = checkpoint.latest(out / "ckpt")
        u0 = int(json.loads(bytes(np.load(ck)["__meta__"]).decode())["update"])
        count["u"] = u0
        res = resolve(out / "config.resolved.toml", [f'run.out="{out}"', f"run.updates={u0 + a.updates}",
                                                     "run.hours=100", *off])
        resume = ck
    else:
        res = resolve(a.config, [*a.set, f'run.out="{out}"', f"run.hours={a.minutes / 60:g}", "run.updates=100000000",
                                 *off])
        write_record(res, out)
        resume = None
    task = registry.get(res.config.task.family)(res.config.task)
    Trainer(res.config, task, out, resume, log=lambda s: print(s, flush=True)).run()
    logf.close()
    print(f"GRADSHARE_DONE {out} {count['u']} updates", flush=True)


if __name__ == "__main__":
    sys.exit(main())
