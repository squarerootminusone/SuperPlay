"""Does the grasp rattle come from the solver? From a recorded episode (subtype.py folder: record.npz, model_e<K>.mjb),
MuJoCo C steps from recorded states with the recorded servo targets for N control steps, under the model's own solver
settings and variants, and reports the frame-to-frame flipping (sawtooth score: 0.5 flips every frame, < 0 smooth) of
the tool's angular velocity and of the summed hand-tool normal force, against the recording's own.
  python tools/chattercheck.py CLIPREC K T0 [T0 ...]"""
import sys
from pathlib import Path

import mujoco
import numpy as np

rec, K, T0 = Path(sys.argv[1]), int(sys.argv[2]), [int(x) for x in sys.argv[3:]]
z = np.load(rec / "record.npz"); Q, V, C = z["qpos"][:, K], z["qvel"][:, K], z["ctrl"][:, K]
m0 = mujoco.MjModel.from_binary_path(str(rec / f"model_e{K}.mjb"))
ob = m0.body("obj").id; table = [g for g in range(m0.ngeom) if mujoco.mj_id2name(m0, mujoco.mjtObj.mjOBJ_GEOM, g) == "table"]
og = {g for g in range(m0.ngeom) if m0.geom_bodyid[g] == ob}
sub = int(round(0.02 / m0.opt.timestep)); N = 50
o = m0.opt
print(f"model: timestep {o.timestep * 1e3:.2f} ms x {sub}, solver {o.solver} (0 PGS 1 CG 2 Newton), iterations {o.iterations}, tolerance {o.tolerance:g}, "
      f"cone {o.cone} (0 pyramidal), noslip {o.noslip_iterations}, impratio {o.impratio}", flush=True)
saw = lambda d: float(-np.mean((d[1:] * d[:-1]).sum(-1)) / max(np.mean((d ** 2).sum(-1)), 1e-12))
f6 = np.zeros(6)


def hand_fn(m, d):
    s = 0.0
    for c in range(d.ncon):
        con = d.contact[c]
        if con.efc_address < 0: continue
        a, b = con.geom1 in og, con.geom2 in og
        other = con.geom2 if a else con.geom1
        if (a or b) and other not in table:
            mujoco.mj_contactForce(m, d, c, f6); s += abs(f6[0])
    return s


def roll(t0, **opt):
    m = mujoco.MjModel.from_binary_path(str(rec / f"model_e{K}.mjb"))
    ts = opt.pop("timestep", None)
    for k, v in opt.items(): setattr(m.opt, k, v)
    s_ = sub
    if ts: m.opt.timestep = ts; s_ = int(round(0.02 / ts))
    d = mujoco.MjData(m); d.qpos[:] = Q[t0]; d.qvel[:] = V[t0]; mujoco.mj_forward(m, d)
    w, f, w_sub = [], [], []
    for t in range(t0, t0 + N):
        d.ctrl[:] = C[t]
        for _ in range(s_):
            mujoco.mj_step(m, d); w_sub.append(d.qvel[-3:].copy())
        w.append(d.qvel[-3:].copy()); f.append(hand_fn(m, d))
    return np.array(w), np.array(f), np.array(w_sub), np.linalg.norm(d.qpos[-7:-4] - Q[t0 + N, -7:-4]) * 100


rm = mujoco.MjModel.from_binary_path(str(rec / f"model_e{K}.mjb")); rd = mujoco.MjData(rm)
for t0 in T0:
    fr = []
    for t in range(t0, t0 + N):
        rd.qpos[:] = Q[t + 1]; rd.qvel[:] = V[t + 1]; rd.ctrl[:] = C[min(t + 1, len(C) - 1)]
        for k, v in dict(iterations=300, tolerance=1e-12).items(): setattr(rm.opt, k, v)
        mujoco.mj_forward(rm, rd); fr.append(hand_fn(rm, rd))
    print(f"\nfrom step {t0} ({t0 * .02:.2f} s), {N} steps. recording (engine): spin sawtooth {saw(np.diff(V[t0:t0 + N + 1, -3:], axis=0)):.2f}, "
          f"hand force sawtooth {saw(np.diff(np.array(fr))[:, None]):.2f}, force p50 {np.median(fr):.1f} N")
    for name, opt in [("as the model", {}), ("converged (300 it, 1e-12)", dict(iterations=300, tolerance=1e-12)),
                      ("10 iterations, Newton", dict(iterations=10, solver=2)), ("10 iterations, PGS", dict(iterations=10, solver=0)),
                      ("elliptic cone, converged", dict(cone=1, iterations=300, tolerance=1e-12)),
                      ("1 ms substeps, converged", dict(timestep=0.001, iterations=300, tolerance=1e-12))]:
        w, f, ws, drift = roll(t0, **opt)
        print(f"  MuJoCo C {name:27s}: spin sawtooth per step {saw(np.diff(w, axis=0)):.2f}, per substep {saw(np.diff(ws, axis=0)):.2f}; "
              f"hand force sawtooth {saw(np.diff(f)[:, None]):.2f}, p50 {np.median(f):.1f} N, p95 {np.percentile(f, 95):.1f} N; tool {drift:.1f} cm off the recording at the end", flush=True)
