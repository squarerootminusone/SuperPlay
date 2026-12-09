"""Writes ppo_env.py: NablaPO's baselines/ppo.py (commit e5ff5c1) with the reset sampling replaced for tasks that
reset themselves (reset space "env"): every iteration draws one batch of the task's own reset states. Nothing else
changes. Exact text replacements; fails if the source differs.

  python make_ppo_env.py NABLAPO/baselines/ppo.py OUT/ppo_env.py
"""
import sys

EDITS = [
    ('    assert space.kind == "library", "PPO baseline: tasks with a library reset space"\n',
     '    assert space.kind == "env", "ppo_env: tasks that reset themselves"\n'),
    ('''    sampler = reset_mod.make(space, SamplerConfig(reset="std" if cfg.reset_sampling == "std" else "uniform",
                                                  uniform_over="bins"))
    bins = sampler.bins
    n_bins = sampler.n_bins
    has = sampler.bin_count > 0
    valid = sampler.valid
    g_max = env.max_reward * (1 - cfg.gamma ** cfg.max_episode_steps) / (1 - cfg.gamma)
    samp = {**sampler.init(), "fail": jnp.zeros(n_bins)}
''', '''    samp = {"none": jnp.zeros(())}
'''),
    ('''    @jax.jit
    def frame_probs(samp):
        if cfg.reset_sampling == "beyondmimic":  # failure EMA + 0.1 / bins, uniform within a bin
            w = jnp.where(has, samp["fail"] + 0.1 / has.sum(), 0.0)
            w = w / w.sum()
            return jnp.where(valid > 0, w[bins] / jnp.maximum(sampler.bin_count[bins], 1), 0.0)
        return sampler.probs(samp)

    def sample_resets(key, probs, tables):
        k1, k2 = jax.random.split(key)
        idx = jax.random.choice(k1, space.n, (n,), p=probs)
        return batched(env, tables)["reset"](jax.random.split(k2, n), idx)
''', '''    def frame_probs(samp):
        return jnp.zeros(())

    def sample_resets(key, probs, tables):
        return env.bind(tables).batch_reset(key, n)
'''),
    ('''    @jax.jit
    def sampler_update(samp, o):
        st = sampler.update({"stat": samp["stat"], "past": samp["past"]}, o["index"], o["ret"] / g_max)
        fails = jnp.zeros(n_bins).at[bins[o["index"].reshape(-1)]].add(o["term"].reshape(-1).astype(jnp.float32))
        return {**st, "fail": 0.999 ** T * samp["fail"] + 0.001 * fails}
''', '''    def sampler_update(samp, o):
        return samp
'''),
    ('''        samp = checkpoint.restore(arrays, "sampler", samp)
        start_it''', '''        start_it'''),
    ('"cnorm": cnorm, "sampler": samp}, meta)', '"cnorm": cnorm}, meta)'),
]


def main(src, dst):
    s = open(src).read()
    for old, new in EDITS:
        assert s.count(old) == 1, f"expected once in {src}:\\n{old}"
        s = s.replace(old, new)
    open(dst, "w").write(s)


if __name__ == "__main__":
    main(*sys.argv[1:3])
