"""Where the time of a goal goes, from recordings (tools/record.py) of chained goals, first 20 s of each episode.
Between two goals: the time until the tool first counts (farthest keypoint within 1.5 x 2 cm and, with a limit, its angle), the
time from then until the goal is paid, how often it leaves the zone, and the tool's errors on the paying step.
  python tools/goaltime.py ROT_LIMIT REC_DIR [REC_DIR ...]"""
import json
import sys

import numpy as np

lim = float(sys.argv[1])
for p in sys.argv[2:]:
    z = np.load(p + "/record.npz")
    G, km, kp = z["goals"][:1001], z["kpmax"][:1001], z["kp"][:1001]
    rot = np.degrees(z["rot"][:1001])
    zone = (km <= 0.03) & (rot <= lim)
    A, left = [], []
    for e in range(G.shape[1]):
        ch = np.flatnonzero(np.diff(G[:, e]) > 0) + 1
        for a, c in zip(np.r_[0, ch[:-1]], ch):
            w = np.flatnonzero(zone[a:c, e])
            if len(w) and a > 0:
                f = a + w[0]
                A.append((f - a, c - f, (np.diff(zone[a:c, e].astype(int)) < 0).sum(), 100 * kp[c - 1, e], 100 * km[c - 1, e], rot[c - 1, e],
                          100 * kp[a, e], rot[a, e]))
        last = ch[-1] if len(ch) else 0
        if last < 800:                                  # the goal that was not reached: best distance and steps in the zone
            s = slice(last, 1001)
            left.append((100 * np.nanmin(km[s, e]), np.nanmin(rot[s, e]), zone[s, e].sum()))
    A, left = np.array(A, float), np.array(left, float).reshape(-1, 3)
    q = lambda i, k=1.0: round(float(np.median(A[:, i]) * k), 2)
    print(json.dumps(dict(run=p.split("/")[-1], intervals=len(A), s_to_zone=q(0, .02), s_zone_to_goal=q(1, .02), mean_s_to_zone=round(A[:, 0].mean() * .02, 2),
                          mean_s_zone_to_goal=round(A[:, 1].mean() * .02, 2), left_zone_share=round(float((A[:, 2] > 0).mean()), 3), kp_cm=q(3), kpmax_cm=q(4), rot_deg=q(5),
                          new_goal_cm=q(6), new_goal_deg=q(7), unreached=len(left), unreached_best_cm=round(float(np.median(left[:, 0])), 2) if len(left) else None,
                          unreached_best_deg=round(float(np.median(left[:, 1])), 1) if len(left) else None, unreached_touched=round(float((left[:, 2] > 0).mean()), 2) if len(left) else None)), flush=True)
