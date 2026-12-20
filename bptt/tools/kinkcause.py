"""What drives the grasp rattle: MuJoCo C steps closed loop from recorded held states with the recorded servo targets
(a clip folder from subtype.py: record.npz, model_e<K>.mjb) for N control steps under variants that each remove one
candidate cause, sampling every physics substep.

  python tools/kinkcause.py CLIPREC K N T0 [T0 ...]

Per variant (pooled over the windows) prints the flipping (-sum(d_t . d_t-1) / sum |d_t|^2 of the step's change d; 0.5
flips every step, about 0 a random walk, < 0 smooth) per substep of: the tool's angular velocity, the hand-tool normal
force (sum over contacts), the hand-tool friction force (sum of tangential sizes), the finger joint velocities, the arm
joint velocities; contacts switching on or off per substep; per control step the normal force's flipping and change p50,
p95; and how far the tool ends from where the unchanged model puts it.
"""
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import mujoco
import numpy as np

rec, K, N, T0 = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), [int(x) for x in sys.argv[4:]]
z = np.load(rec / "record.npz")
Q, V, C = z["qpos"][:, K].astype(np.float64), z["qvel"][:, K].astype(np.float64), z["ctrl"][:, K].astype(np.float64)
MJB = str(rec / f"model_e{K}.mjb")


def saw(D):
    D = np.asarray(D, float)
    if D.ndim == 1:
        D = D[:, None]
    return -np.sum((D[1:] * D[:-1]).sum(-1)), np.sum((D[1:] ** 2).sum(-1))


def variant(name):
    m = mujoco.MjModel.from_binary_path(MJB)
    ob = m.body("obj").id
    names = [m.body(i).name for i in range(m.nbody)]
    hand = {names.index("left_hand_C_MC")}
    for b in range(m.nbody):
        if int(m.body_parentid[b]) in hand:
            hand.add(b)
    og = {g for g in range(m.ngeom) if m.geom_bodyid[g] == ob}
    hg = {g for g in range(m.ngeom) if m.geom_bodyid[g] in hand}
    fing_act = [a for a in range(m.nu) if m.jnt_bodyid[m.actuator_trnid[a, 0]] in hand]
    fing_dof = [m.jnt_dofadr[m.actuator_trnid[a, 0]] for a in fing_act]
    arm_dof = [m.jnt_dofadr[m.actuator_trnid[a, 0]] for a in range(m.nu) if a not in fing_act]
    dt = m.opt.timestep
    for part in name.split("+"):
        if part == "base":
            pass
        elif part == "imp1":
            m.opt.impratio = 1.0
        elif part == "imp3":
            m.opt.impratio = 3.0
        elif part.startswith("dt"):
            dt = float(part[2:]) * 1e-3
        elif part == "noclamp":
            for a in fing_act:
                m.actuator_forcelimited[a] = 0
        elif part == "kv4":
            for a in fing_act:
                m.actuator_biasprm[a, 2] *= 4.0
        elif part == "arm4":
            for a in fing_act:
                m.dof_armature[m.jnt_dofadr[m.actuator_trnid[a, 0]]] *= 4.0
        elif part == "objdamp2":
            for g in og:
                m.geom_solref[g, 1] = 2.0
        elif part == "objtc40":
            for g in og:
                m.geom_solref[g, 0] = 0.04
        elif part == "objtc10":
            for g in og:
                m.geom_solref[g, 0] = 0.01
        elif part == "noslip":
            m.opt.noslip_iterations = 20
        elif part == "elliptic":
            m.opt.cone = 1
        elif part == "mu2":
            for g in og | hg:
                m.geom_friction[g, 0] *= 2.0
        elif part == "mu05":
            for g in og | hg:
                m.geom_friction[g, 0] *= 0.5
        elif part == "pri":                 # the tool's own solref/solimp in its contacts (priority 1), as task.obj_solimp sets
            for g in og:
                m.geom_priority[g] = 1
        elif part == "mix":                 # priority 1 with the hand-tool pairs' own mixed solref/solimp (the default's)
            for g in og:
                m.geom_priority[g] = 1
                m.geom_solref[g] = [0.0125, 1.0]
                m.geom_solimp[g] = [0.7, 0.97, 0.00055, 0.5, 2.0]
        elif part == "sm":                  # solmix 1e4 on the tool with the default pairs' own values: hand-tool pairs as
            for g in og:                    # in base (friction by the larger), only the tool-table pairs change (control)
                m.geom_solmix[g] = 1e4
                m.geom_solref[g] = [0.0125, 1.0]
                m.geom_solimp[g] = [0.7, 0.97, 0.00055, 0.5, 2.0]
        elif part.startswith("smsi"):       # smsiD0_W: as sm with solimp (D0, 0.97, W mm): only the onset changes
            a_, w_ = part[4:].split("_")
            for g in og:
                m.geom_solmix[g] = 1e4
                m.geom_solref[g] = [0.0125, 1.0]
                m.geom_solimp[g] = [float(a_.replace("p", ".")), 0.97, float(w_) * 1e-3, 0.5, 2.0]
        elif part.startswith("si") or part.startswith("msi"):
            # siD0_W: priority 1 and solimp (D0, 0.95, W mm, 0.5, 2), the force ramping in over the first W mm of
            # penetration (D0 written 0p1 for 0.1); msiD0_W: the same keeping the default pairs' solref 0.0125 and dmax 0.97
            mixed = part.startswith("msi")
            a_, w_ = part[3 if mixed else 2:].split("_")
            for g in og:
                m.geom_priority[g] = 1
                m.geom_solimp[g] = [float(a_.replace("p", ".")), 0.97 if mixed else 0.95, float(w_) * 1e-3, 0.5, 2.0]
                if mixed:
                    m.geom_solref[g] = [0.0125, 1.0]
        elif part == "conv":
            m.opt.iterations, m.opt.tolerance = 300, 1e-12
        else:
            raise ValueError(part)
    m.opt.timestep = dt
    n = int(round(0.02 / dt))
    d = mujoco.MjData(m)
    f6 = np.zeros(6)
    acc = {k: np.zeros(2) for k in ("spin", "fn", "ft", "fing", "arm", "fn_step")}
    jumps, toggles, offs, fnall = [], [], [], []
    params = {}
    for t0 in T0:
        d.qpos[:], d.qvel[:] = Q[t0], V[t0]
        mujoco.mj_forward(m, d)
        sp, fn, ft, fv, av, fs, prev = [], [], [], [], [], [], None
        for t in range(t0, t0 + N):
            d.ctrl[:] = C[t]
            for _ in range(n):
                mujoco.mj_step(m, d)
                a, b, on = 0.0, 0.0, set()
                for c in range(d.ncon):
                    con = d.contact[c]
                    if con.efc_address < 0:
                        continue
                    if (con.geom1 in og and con.geom2 in hg) or (con.geom2 in og and con.geom1 in hg):
                        if not params:
                            params.update(solref=np.round(con.solref, 5).tolist(), solimp=np.round(con.solimp, 5).tolist(),
                                          mu=round(float(con.friction[0]), 3))
                        mujoco.mj_contactForce(m, d, c, f6)
                        a += abs(f6[0]); b += np.hypot(f6[1], f6[2]); on.add((con.geom1, con.geom2))
                if prev is not None:
                    toggles.append(len(on ^ prev))
                prev = on
                fn.append(a); ft.append(b)
                sp.append(d.qvel[-3:].copy()); fv.append(d.qvel[fing_dof].copy()); av.append(d.qvel[arm_dof].copy())
            fs.append(a)
        offs.append(d.qpos[-7:-4].copy())
        for k, x in (("spin", sp), ("fn", fn), ("ft", ft), ("fing", fv), ("arm", av), ("fn_step", fs)):
            s = saw(np.diff(np.asarray(x, float), axis=0))
            acc[k] += s
        jumps += np.abs(np.diff(fs)).tolist(); fnall += fs
    r = {k: float(v[0] / max(v[1], 1e-30)) for k, v in acc.items()}
    r.update(jump50=float(np.median(jumps)), jump95=float(np.percentile(jumps, 95)), f50=float(np.median(fnall)),
             toggles=float(np.mean(toggles)), off=np.array(offs).tolist(), n=n, params=params)
    return name, r


if __name__ == "__main__":
    V_ = ["base", "conv", "imp1", "imp3", "dt3.333333", "dt1", "imp1+dt3.333333", "noclamp", "kv4", "arm4", "objdamp2",
          "objtc40", "objtc10", "noslip", "elliptic", "mu2", "mu05", "imp1+kv4", "dt1+imp1"]
    if os.environ.get("KC_VARIANTS"):       # a chosen set, e.g. "base pri si0_2 si0_2+dt3.333333"
        V_ = os.environ["KC_VARIANTS"].split()
    with Pool(min(len(V_), 16)) as p:
        res = dict(p.map(variant, V_))
    b = np.array(res["base"]["off"])
    print("flip per substep: spin, normal force, friction force, finger joint vel, arm joint vel | per control step: "
          "normal force flip, change p50 p95, p50 | contact pairs switching per substep | tool cm from base at the end")
    for k in V_:
        r = res[k]
        off = np.linalg.norm(np.array(r["off"]) - b, axis=1).mean() * 100
        print(f"{k:18s} x{r['n']:<2d} sub: spin {r['spin']:5.2f} Fn {r['fn']:5.2f} Ft {r['ft']:5.2f} fing {r['fing']:5.2f} arm {r['arm']:5.2f} | "
              f"step: Fn {r['fn_step']:5.2f} change {r['jump50']:5.2f} {r['jump95']:5.1f} N, p50 {r['f50']:5.1f} N | switch {r['toggles']:.2f} | {off:4.1f} cm",
              flush=True)
    for k in V_:
        print(f"{k:18s} first hand-tool contact solref {res[k]['params'].get('solref')} solimp {res[k]['params'].get('solimp')} mu {res[k]['params'].get('mu')}")
