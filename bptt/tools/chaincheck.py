"""Check of the chained goals (task.goals=p2p): python tools/chaincheck.py CONFIG. With a tolerance of 1 m every step
counts, so each world reaches a goal every hold_steps steps. Checked over 45 steps of small random actions: the goal
count, the next goal's distance from the last (10 cm per axis, 90 deg, inside the volume), that each step is rewarded
against the goal in force during it (recomputed from the object's pose), and the payment w_near."""
import json
import sys

import jax
import jax.numpy as jnp
import numpy as np
from nablapo.config import resolve
from nablapo.core.trainer import jax_setup
from nablapo.tasks import registry

jax_setup()
cfg = resolve(sys.argv[1], ["task.p2p_tol0=1.0", "task.reward_kp=goal", "task.p2p_rot_tol=0", "task.w_far=2.0"]).config.task   # goal-test keypoints; no angle limit, so random actions reach goals
from handplay import geom
from handplay.env import P2P_VOL_HI, P2P_VOL_LO
env = registry.get(cfg.family)(cfg).build({"batch_sizes": (64,)}).env
tk, sp = env.task, env.task.spec


def body(s, u):
    s2 = env.batch_step(s, u)
    r, t = tk.reward(s2.ts, env.applied(u), s.ts)
    F = tk.frames(s2.ts)
    return s2, dict(r=r, kp=sp.obj_kp(tk, F, s2.ts), old=s.ts.aux["goal_kp"], new=s2.ts.aux["goal_kp"],
                    g0=s.ts.aux["goals"], g1=s2.ts.aux["goals"], p0=s.ts.aux["goal_pos"], p1=s2.ts.aux["goal_pos"],
                    R0=s.ts.aux["goal_R"], R1=s2.ts.aux["goal_R"], since=s2.ts.aux["since"], **{"t_" + k: v for k, v in t.items()})


s = env.batch_reset(jax.random.PRNGKey(0), 64)
A = 0.3 * jax.random.normal(jax.random.PRNGKey(1), (45, 64, tk.nu))
s2, o = jax.jit(lambda s, A: jax.lax.scan(body, s, A))(s, A)
o = {k: np.asarray(v, np.float64) for k, v in o.items()}
hit = o["g1"] > o["g0"]
d = lambda g: np.linalg.norm(o["kp"] - o[g].reshape(o["kp"].shape), axis=-1).mean(-1)
want = cfg.w_goal * (1 - np.tanh(d("old") / 0.1))
wrong = cfg.w_goal * (1 - np.tanh(d("new") / 0.1))
dp = np.abs(o["p1"] - o["p0"])
ang = np.degrees(geom.rot_angle(o["R0"].reshape(*o["R0"].shape[:-1], 3, 3), o["R1"].reshape(*o["R1"].shape[:-1], 3, 3)))
lo, hi = np.array(P2P_VOL_LO), np.array(P2P_VOL_HI)
res = dict(goals_after_45=[float(o["g1"][-1].min()), float(o["g1"][-1].max())], hits=int(hit.sum()),
           step_max_m=float(dp[hit].max()), step_mean_m=float(dp[hit].mean()), turn_max_deg=float(ang[hit].max()),
           turn_mean_deg=float(ang[hit].mean()), still_between_hits=float(max(dp[~hit].max(), ang[~hit].max())),
           inside=bool(((o["p1"] >= lo - 1e-5) & (o["p1"] <= hi + 1e-5)).all()),
           goal_term_err=float(np.abs(o["t_goal"] - want).max()), goal_term_vs_next_goal_at_hits=float(np.abs(o["t_goal"] - wrong)[hit].max()),
           far_err=float(np.abs(o["t_far"] - cfg.w_far * np.maximum(0.6 - d("old"), 0)).max()),
           near=[float(o["t_near"].min()), float(o["t_near"].max())], since_at_hit=float(o["since"][hit].max()))
res["chain_ok"] = bool(res["goals_after_45"] == [4.0, 4.0] and res["step_max_m"] <= 0.1 + 1e-5 and res["turn_max_deg"] <= 90.01
                       and res["inside"] and res["goal_term_err"] < 1e-3 and res["far_err"] < 1e-3 and res["still_between_hits"] < 0.1
                       and res["near"] == [cfg.w_near] * 2 and res["since_at_hit"] == 0)
print(json.dumps({"check": "chain", **res}), flush=True)
