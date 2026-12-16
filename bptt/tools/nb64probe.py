"""Build the arm scene with per-world box sizes and body_inertial; print where the engine build fails."""
import dataclasses, sys, traceback
sys.path.insert(0, ".")
from handplay.task import HandplayConfig, HandplayTask
cfg = dataclasses.replace(HandplayConfig(), arm="iiwa14", arm_table=True, arm_x=-0.9, sizes="30x30x30+40x30x15",
                          cone="pyramidal", inertia=sys.argv[1] if len(sys.argv) > 1 else "body",
                          timestep=0.02 / 3)
try:
    env = HandplayTask(cfg).make_env()
    import jax
    s = env.batch_reset(jax.random.PRNGKey(0), 8)
    import jax.numpy as jnp
    s2 = env.batch_step(s, jnp.zeros((8, env.task.nu)))
    print("BUILT nbody", env.task.original.nbody, "finite", bool(jnp.isfinite(s2.ts.qpos).all()))
except Exception:
    traceback.print_exc()
