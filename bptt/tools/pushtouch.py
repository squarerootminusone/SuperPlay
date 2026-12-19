"""task.push_touch check: the recording's rollout (record.py rollout: the run's last light checkpoint, 256 evaluator starts,
seed 1, deterministic) with push_touch off and on. Off must match the recording bit for bit. For each: pushes per episode,
the share that land while no fingertip touches the tool, and the pushes on world ENV after its tool fell (STEP on).
  python tools/pushtouch.py RUN CLIPREC ENV K STEP"""
import dataclasses
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def main():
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
    run, rec, E, K, S = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
    cfg = resolve(run / "config.resolved.toml").config
    Q = np.load(rec / "record.npz")["qpos"]
    for touch in (False, True):
        tcfg = dataclasses.replace(cfg.task, push_touch=touch)
        task = registry.get(tcfg.family)(tcfg)
        env = task.make_env()
        spec = actor_spec_for(env, cfg, task.actor_family)
        act = _actor(spec, {})
        cks = dict(light_checkpoints(run)); u = max(cks)
        actor = checkpoint.restore(checkpoint.read(cks[u])[0], "actor", actor_net.init(jax.random.PRNGKey(0), spec))
        tk = env.task; pool = tk.spec.consts(tk)["pool"]; T = 1000

        @jax.jit
        def go(actor, key):
            s = env.batch_reset(key, 256)

            def body(s, _):
                o, g = env.policy_obs(s)
                s2 = env.batch_step(s, act(actor, o, g))
                f, t = tk.push(s.ts, jnp.asarray(pool["inert"])[s.ts.aux["oid"].astype(jnp.int32)][:, 0])
                fired = (jnp.abs(f).sum(-1) > 0) | (jnp.abs(t).sum(-1) > 0)
                return s2, dict(qpos=s.ts.qpos, fired=fired, touch=s.ts.aux["tipc"].sum(-1) > 0, goals=s.ts.aux["goals"])
            return jax.lax.scan(body, s, None, length=T)[1]
        tr = {k: np.asarray(v) for k, v in jax.device_get(go(actor, jax.random.PRNGKey(1))).items()}
        fired, touch = tr["fired"], tr["touch"]
        n = min(T, Q.shape[0] - 1)
        print(f"push_touch={touch}: world {E} vs recording max |qpos diff| {float(np.abs(tr['qpos'][:n, E] - Q[:n, K]).max()):.3g}; "
              f"pushes per 20 s episode {fired.sum(0).mean():.1f}; share with no fingertip on the tool {(fired & ~touch).sum() / max(fired.sum(), 1):.3f}; "
              f"world {E} pushes from step {S} on {int(fired[S:, E].sum())}; goals in 20 s {tr['goals'][-1].mean():.2f}", flush=True)


if __name__ == "__main__":
    main()
