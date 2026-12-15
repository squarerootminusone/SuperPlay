"""Check of the recurrent actor (task.memory): python tools/memcheck.py CONFIG [KEY=VALUE ...]. One training window with a
random policy and episodes ending inside it, then
  - the regression's pass over the recorded window (nets.actor.make_lstm's sequence) against the actions the window took,
    with the memory zeroed at the episode starts and, as a control, without;
  - the memory after a step and after a reset, and through the replay's half precision;
  - the action gradients: finite, and how much of them runs through the memory;
  - the object's velocity at the end of the observation."""
import dataclasses
import json
import sys

import jax
import jax.numpy as jnp
import numpy as np
from nablapo.config import resolve
from nablapo.core import critic as critic_mod
from nablapo.core.trainer import actor_spec_for, jax_setup
from nablapo.core.windows import make_window
from nablapo.nets import actor as actor_net
from nablapo.tasks import registry

jax_setup()
cfg = resolve(sys.argv[1], sys.argv[2:]).config
n, H, ep = 256, cfg.learner.window.horizon, 60
task = registry.get(cfg.task.family)(cfg.task)
env = task.build({"batch_sizes": (n,)}).env
spec = dataclasses.replace(actor_spec_for(env, cfg, task.actor_family), out_scale=1.0)
actor = actor_net.init(jax.random.PRNGKey(0), spec)
W = dataclasses.replace(cfg.learner.window, max_episode_steps=ep)
apply = actor_net.make(spec)
seq = actor_net.make_lstm(spec)[1]
cnorm = critic_mod.init_norm(env.obs.critic_dim)
start = env.with_age(env.batch_reset(jax.random.PRNGKey(1), n), jax.random.randint(jax.random.PRNGKey(2), (n,), 0, ep))
k = jax.random.PRNGKey(3)
start = env._with_mem(start, 0.5 * jnp.tanh(jax.random.normal(k, (n, env.mem_dim))))
fresh_s = env.batch_reset(jax.random.PRNGKey(4), n)


def window(e, stop):
    if stop:                                           # control: no gradient through the memory
        full = apply[0]
        fns = (lambda p, o, m: (lambda a: jnp.concatenate([a[:, :e.action_dim], jax.lax.stop_gradient(a[:, e.action_dim:])], -1))(full(p, o, m)), None, None)
    else:
        fns = apply
    w = make_window(e, W, cfg.learner.gamma, fns, lambda c, x: jnp.zeros(x.shape[0]), record_obs=True)
    f = jax.value_and_grad(w, argnums=8, has_aux=True)
    return jax.jit(lambda a: f(a, None, cnorm, start, fresh_s, jax.random.PRNGKey(5), {}, None, jnp.zeros((H, n, e.action_dim))))


(loss, (end, outs)), g = window(env, False)(actor)
_, g0 = window(env, True)(actor)
done = np.asarray(outs["done"])
fr = jnp.zeros((H, n), bool).at[1:].set(outs["done"][:-1])
ob, m0, a = outs["hist"].astype(jnp.float32), outs["goal"][0].astype(jnp.float32), np.asarray(outs["a_pi"])
err = lambda f: float(np.sqrt(np.mean((np.asarray(seq(actor, ob, m0, f)) - a) ** 2)))
g, g0 = np.asarray(g), np.asarray(g0)
row = env.compact(end)
back = env.restore(row)
mem = np.asarray(end.ts.aux["mem"])
after = np.asarray(outs["goal"].astype(jnp.float32))[1:][done[:-1]]      # the memory seen at the first step after an end
o = np.asarray(env.policy_obs(end)[0])
L = env.task.spec.consts(env.task)["L"]["obj_v"]
v = np.asarray(end.ts.qvel)[:, L:L + 6] * np.array([1, 1, 1, .1, .1, .1])
res = dict(obs_dim=int(env.obs.hist_dim), mem_dim=int(env.mem_dim), ends_in_window=int(done.sum()), action_rms=float(np.sqrt((a ** 2).mean())),
           seq_err_rms=err(fr), seq_err_rms_without_resets=err(jnp.zeros_like(fr)), mem_rms_end=float(np.sqrt((mem ** 2).mean())),
           mem_after_reset_max=float(np.abs(after).max()) if len(after) else None,
           replay_mem_rel_err=float((np.abs(np.asarray(back.ts.aux["mem"]) - mem) / (np.abs(mem) + 1e-6)).max()), grad_finite=bool(np.isfinite(g).all()),
           grad_rms=float(np.sqrt((g ** 2).mean())), grad_rms_memory_stopped=float(np.sqrt((g0 ** 2).mean())),
           objvel_err=float(np.abs(o[:, -6:] - v).max()) if cfg.task.obs_objvel else None)
res["mem_ok"] = bool(res["ends_in_window"] > 20 and res["seq_err_rms"] < 0.03 * res["action_rms"] and res["seq_err_rms_without_resets"] > 3 * res["seq_err_rms"]
                     and res["mem_after_reset_max"] == 0 and res["replay_mem_rel_err"] < 2.0 ** -7 and res["grad_finite"] and (res["objvel_err"] or 0) < 1e-5)
print(json.dumps({"check": "memory", **res}), flush=True)
