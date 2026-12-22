"""How large the finger effort cost (task.w_grip) is at the end of a run, next to the other reward terms.
  python tools/effortstat.py RUN [--seconds 20] [--seed 1]
The policy of RUN's last light checkpoint plays its own config, one episode per pool object, for SECONDS. Per live
world-step: the mean of every reward term as the reward computes it, and the effort cost at full weight
(w_grip x mean over the finger servos of (kp (target - angle) / limit)^2). The eval env's own ramp starts at 0 (its gema
starts at -1), so the cost the policy trained against at the end is the full-weight value times the run's last ramp
factor clip((gema - G0) / (G1 - G0), 0, 1), gema read from the last full checkpoint when it holds the collector's state.
Prints EFFORT lines (JSON)."""
import argparse
import json
from pathlib import Path

import numpy as np


def main(a):
    import jax
    import jax.numpy as jnp
    from nablapo.config import resolve
    from nablapo.core import checkpoint
    from nablapo.core.trainer import actor_spec_for, jax_setup
    from nablapo.eval.runner import light_checkpoints
    from nablapo.nets import actor as actor_net
    from nablapo.tasks import registry
    from handplay.task import _actor
    jax_setup()
    run = Path(a.run)
    cfg = resolve(run / "config.resolved.toml").config
    task = registry.get(cfg.task.family)(cfg.task)
    env = task.make_env()
    spec = actor_spec_for(env, cfg, task.actor_family)
    act = _actor(spec, {})
    tk, sp = env.task, env.task.spec
    c = sp.consts(tk)
    n = len(c["pool"]["rest_z"]); T = int(round(a.seconds / cfg.task.control_dt))
    tc = cfg.task

    @jax.jit
    def run_fn(actor, key):
        s = env.batch_reset(key, n)

        def body(carry, t):
            s, acc, ended = carry
            o, g = env.policy_obs(s)
            u = act(actor, o, g)
            s2 = env.batch_step(s, u)
            r, terms = tk.reward(s2.ts, env.applied(u), s.ts)
            alive = (~ended).astype(jnp.float32)
            eff = tc.w_grip * sp._grip_effort(tk, c, s2.ts) if tc.w_grip > 0 else jnp.zeros(n)
            row = {**{k: jnp.sum(v * alive) for k, v in terms.items()}, "reward": jnp.sum(r * alive),
                   "grip_full": jnp.sum(eff * alive), "n": jnp.sum(alive)}
            acc = {k: acc[k] + row[k] for k in acc}
            return (s2, acc, ended | env.terminated(s2)), None
        o, g = env.policy_obs(s)
        u0 = act(actor, o, g)
        s1 = env.batch_step(s, u0)
        _, terms0 = tk.reward(s1.ts, env.applied(u0), s.ts)
        acc0 = {k: jnp.float32(0) for k in [*terms0, "reward", "grip_full", "n"]}
        (s, acc, _), _ = jax.lax.scan(body, (s, acc0, jnp.zeros(n, bool)), jnp.arange(T, dtype=jnp.float32))
        return acc

    cks = sorted(dict(light_checkpoints(run)).items())
    u, path = cks[-1]
    arrays, _ = checkpoint.read(path)
    actor = checkpoint.restore(arrays, "actor", actor_net.init(jax.random.PRNGKey(0), spec))
    acc = {k: float(v) for k, v in jax.device_get(run_fn(actor, jax.random.PRNGKey(a.seed))).items()}
    N = acc.pop("n")
    mean = {k: round(v / N, 5) for k, v in acc.items()}
    ramp, gema = None, None
    fulls = sorted(run.glob("ckpt/full_*.npz"))
    if fulls and tc.grip_ramp:
        z = np.load(fulls[-1], allow_pickle=False)
        ks = [k for k in z.files if "gema" in k]
        if ks:
            gema = float(np.asarray(z[ks[0]]).reshape(-1)[0])
            g0, g1 = (float(x) for x in tc.grip_ramp.split(","))
            ramp = float(np.clip((gema - g0) / (g1 - g0), 0, 1))
        else:
            gema = "no gema in " + fulls[-1].name + " (keys: " + ",".join(z.files[:12]) + ")"
    print("EFFORT", json.dumps({"run": run.name, "update": int(u), "w_grip": tc.w_grip, "grip_ramp": tc.grip_ramp,
                                "max_reward_divisor": getattr(env, "max_reward", None), "per_step_mean": mean,
                                "train_gema": gema, "train_ramp": ramp,
                                "grip_trained_against": None if ramp is None else round(mean["grip_full"] * ramp, 5)}),
          flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("--seconds", type=float, default=20.0)
    p.add_argument("--seed", type=int, default=1)
    main(p.parse_args())
