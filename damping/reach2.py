"""A wider check of reach.py: goals no turned or slid version of the current grasp reaches, tried with 300 grasps that
the policies used when they reached goals (any tool), 8 arm starts each; the same for goals drawn at random from the
task's volume (first goals). Contacts are not checked.   python reach2.py REACH.json OUT.json REC [REC ...]"""
import json, os, sys
from multiprocessing import Pool
from pathlib import Path
import mujoco, numpy as np
import reach as r
LO, HI = np.array([-.2, -.35, .07]), np.array([.2, .35, .42])

def setup(rec):
    r.load(rec); global B; G = r.Z["goals"].astype(int); rs = np.random.default_rng(0)
    H = np.array([(t, e) for e in range(G.shape[1]) for t in np.flatnonzero(np.diff(G[:, e]) > 0)]); B = []
    for t, e in H[rs.choice(len(H), 300, replace=False)]:
        r.d.qpos[:] = r.Z["qpos"][t, e]; mujoco.mj_kinematics(r.m, r.d); mujoco.mj_comPos(r.m, r.d)
        R, p = r.d.xmat[r.ob].reshape(3, 3).copy(), r.d.xpos[r.ob].copy()
        B.append((R.T @ r.d.site_xmat[r.site].reshape(3, 3), R.T @ (r.d.site_xpos[r.site] - p)))

def one(x):
    tag, pn, Rn = x; pn, Rn = np.array(pn), np.array(Rn).reshape(3, 3); rs = np.random.default_rng(1); K = pn + r.Z["kpts_e"][0] @ Rn.T; n = 0
    r.d.qpos[:] = r.Z["qpos"][0, 0]
    for R0, p0 in B:
        n += any(r.ik(Rn @ R0, pn + Rn @ p0, r.rng[:, 0] + rs.random(7) * (r.rng[:, 1] - r.rng[:, 0]), K) for _ in range(8))
    return dict(tag=tag, grasps=n, goal=np.round(pn, 3).tolist())

if __name__ == "__main__":
    old, out = json.loads(Path(sys.argv[1]).read_text()), {}
    for rec in sys.argv[3:]:
        setup(rec); nm = Path(rec).name; env = [e["env"] for e in json.loads((Path(rec) / "record.json").read_text())["episodes"]]
        X = [(f"stuck env {env[c['e']]}", r.Z["goal_pos"][c["t"], c["e"]].tolist(), r.Z["goal_R"][c["t"], c["e"]].tolist()) for c in old[nm] if not c["met"] and not c["held"] and not c["grasps"]]
        if rec == sys.argv[3]:
            rs = np.random.default_rng(5)
            for _ in range(200):
                q = rs.normal(size=4); M = np.zeros(9); mujoco.mju_quat2Mat(M, q / np.linalg.norm(q)); X.append(("random", (LO + rs.random(3) * (HI - LO)).tolist(), M.tolist()))
        with Pool(int(os.environ.get("REACH_CPUS", 6)), setup, (rec,)) as P: R = P.map(one, X, chunksize=2)
        out[nm] = R
        for tag in ("stuck", "random"):
            g = np.array([x["grasps"] for x in R if x["tag"].startswith(tag)])
            if len(g): print("REACH2", nm, tag, len(g), "unreachable with all 300:", int((g == 0).sum()), "fewer than 3:", int((g < 3).sum()), "median", float(np.median(g)), flush=True)
        print([x for x in R if x["tag"] == "stuck env 187"], flush=True)
    Path(sys.argv[2]).write_text(json.dumps(out))
