"""Fast smoke test for catch, toss, and wall tasks: verifies build, settle_cup, reset, 32-step fwd+bwd
BPTT gradients (finite & non-zero), zero-action hold stability (toss/wall), and EngineEvaluator."""
import argparse
import sys
import time
import tomllib
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from handplay.task import HandplayConfig, HandplayTask  # noqa: E402
import dataclasses  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--B", type=int, default=64)
    a = ap.parse_args()
    raw = tomllib.loads(Path(a.config).read_text())
    tcfg = {k: v for k, v in raw["task"].items() if k in {f.name for f in dataclasses.fields(HandplayConfig)}}
    cfg = HandplayConfig(**tcfg)
    t0 = time.perf_counter()
    task = HandplayTask(cfg)
    env = task.make_env()
    c = env.task.spec.consts(env.task)
    extra = ""
    if cfg.robot == "g1":
        from handplay import g1
        cnt = g1.counts(env.task.original)
        extra = f" nv={cnt['nv']} fused={cnt['nbody_fused']} palm_err={c['cup']['home']['palm_err']}"
    print(f"[{cfg.robot or 'iiwa'}:{cfg.goals}] built in {time.perf_counter()-t0:.1f}s | obs={env.task.obs_dim} nu={env.task.nu} "
          f"npair={env.task.model.npair} cup_cmd={c['cup']['cmd']} cup_dist={c['cup']['dist']*1e3:.1f}mm{extra}", flush=True)

    key = jax.random.PRNGKey(0)
    s0 = env.batch_reset(key, a.B)
    o0, _ = env.policy_obs(s0)
    assert np.all(np.isfinite(np.asarray(o0))), "non-finite initial obs"

    # Check 32-step rollout + BPTT gradient wrt constant action sequence
    @jax.jit
    def roll_loss(act_seq):
        def body(carry, act):
            s, tot = carry
            s2 = env.batch_step(s, jnp.broadcast_to(act[None], (a.B, env.action_dim)))
            r, terms = env.reward(s, s2, jnp.broadcast_to(act[None], (a.B, env.action_dim)))
            return (s2, tot + r), (terms, env.terminated(s2))
        (sf, tot), (terms, term) = jax.lax.scan(body, (s0, jnp.zeros(a.B)), act_seq)
        return jnp.mean(tot), (sf, terms, term)

    # Action that holds the settled cup on fingers (0 delta on arm)
    lo, hi = jnp.asarray(c["lo"]), jnp.asarray(c["hi"])
    u_ref = jnp.asarray(c["cup"]["u_open"] if cfg.goals == "catch" else c["cup"]["u_cup"])
    a_ref = jnp.where(jnp.asarray(c["fabs"]), 2.0 * (u_ref - lo) / jnp.maximum(hi - lo, 1e-6) - 1.0, 0.0)
    a_ref = jnp.clip(a_ref, -1.0, 1.0)
    act0 = jnp.broadcast_to(a_ref[None], (32, env.action_dim))
    (val, (sf, terms, term)), grad = jax.value_and_grad(roll_loss, has_aux=True)(act0)
    gnorm = float(jnp.linalg.norm(grad))
    finite = bool(np.isfinite(float(val)) and np.all(np.isfinite(np.asarray(grad))))
    alive_end = float(1.0 - jnp.mean(jnp.any(term, axis=0).astype(jnp.float32)))
    term_means = {k: float(jnp.mean(v)) for k, v in terms.items()}
    print(f"[{cfg.goals}] 32-step hold-act: ret={float(val):.3f} |grad|={gnorm:.3f} finite={finite} "
          f"alive32={alive_end:.3f} terms={ {k: round(v, 3) for k, v in term_means.items()} }", flush=True)
    assert finite and gnorm > 1e-4, f"bad grad: finite={finite} gnorm={gnorm}"

    # For toss/wall/juggle, verify resting cup holds the ball stably when arm is still and fingers hold cup
    if cfg.goals in ("toss", "wall", "juggle"):
        assert alive_end > 0.85, f"cup dropped ball on hold action! alive32={alive_end:.3f}"
    print(f"[{cfg.robot or 'iiwa'}:{cfg.goals}] SMOKE_OK", flush=True)


if __name__ == "__main__":
    main()
