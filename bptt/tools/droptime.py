"""When policies lose the tool, from recordings (tools/record.py), first 20 s. A drop starts where the tool goes into free
fall (vertical acceleration below -7 m/s^2 for 5 steps while falling ends below the table).
  python tools/droptime.py REC_DIR [REC_DIR ...]"""
import json
import sys

import numpy as np

for p in sys.argv[1:]:
    z = np.load(p + "/record.npz")
    meta = json.load(open(p + "/record.json"))
    G, km, q, v = z["goals"][:1001], z["kpmax"][:1001], z["qpos"][:1001], z["qvel"][:1001]
    rot, r, names, terms = np.degrees(z["rot"][:1001]), z["rew"][:1000], meta["term_names"], z["terms"][:1000]
    import mujoco
    m = mujoco.MjModel.from_binary_path(p + "/model.mjb")
    j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "obj")
    a, b = m.jnt_qposadr[j], m.jnt_dofadr[j]
    h, vz = q[:, :, a + 2], v[:, :, b + 2]
    lin, rotv = np.linalg.norm(v[:, :, b:b + 3], axis=-1), np.linalg.norm(v[:, :, b + 3:b + 6], axis=-1)
    hv = np.sqrt((np.delete(v, np.s_[b:b + 6], 2)[:, :, 7:] ** 2).mean(-1))      # finger joint speed
    ffall = np.diff(vz, axis=0) / 0.02 < -7.0
    D, alive, goals = [], 0, 0
    for e in range(G.shape[1]):
        low = np.flatnonzero(h[:, e] < -0.05)
        end = low[0] if len(low) else 1000
        alive += end
        goals += G[end, e]
        if not len(low):
            continue
        run = np.convolve(ffall[:end, e].astype(int), np.ones(5, int), "valid") if end > 8 else np.zeros(1)
        on = np.flatnonzero(run >= 5)
        if not len(on):
            D.append([np.nan] * 8)
            continue
        t = int(on[on >= on[-1] - 25][0])
        ch = np.flatnonzero(np.diff(G[:t + 1, e]) > 0) + 1
        s = slice(max(t - 10, 0), t + 1)
        D.append([(t - ch[-1]) * .02 if len(ch) else np.nan, 100 * km[t, e], rot[t, e], lin[s, e].max(), rotv[s, e].max(), hv[s, e].mean(), h[t, e], t * .02])
    D = np.array(D, float)
    ok = ~np.isnan(D[:, 5])
    held = (h[:1000] > 0.1) & (np.cumsum(h[:1000] < -0.05, 0) == 0)
    pc = lambda x: [round(float(y), 2) for y in np.nanpercentile(x, [25, 50, 75])]
    print(json.dumps(default=float, obj=dict(run=p.split("/")[-1], drops=len(D), free_fall_found=int(ok.sum()), drops_per_100_goals=round(100 * len(D) / goals, 2),
        drops_per_min_alive=round(len(D) / (alive * .02 / 60), 2), s_since_goal=pc(D[:, 0]), share_within_02s_of_goal=round(float((D[ok, 0] <= .2).mean()), 2),
        share_never_a_goal=round(float(np.isnan(D[ok, 0]).mean()), 2), dist_cm=pc(D[:, 1]), rot=pc(D[:, 2]), max_speed=pc(D[:, 3]), max_turn=pc(D[:, 4]), finger_speed=pc(D[:, 5]),
        usual_speed=pc(lin[:1000][held]), usual_turn=pc(rotv[:1000][held]), usual_finger_speed=pc(hv[:1000][held]),
        speed_p95=round(float(np.percentile(lin[:1000][held], 95)), 2), turn_p95=round(float(np.percentile(rotv[:1000][held], 95)), 1),
        reward_per_step={n: round(float(terms[:, :, i][held].mean()), 2) for i, n in enumerate(names)})), flush=True)
