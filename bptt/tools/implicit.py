"""Implicit penalty contact, CPU prototype (stage 1 of the NablaEngine implicit-contact plan): MuJoCo C for kinematics,
collision, mass matrix, passive and actuator forces; numpy for a backward-Euler Newton step with smooth penalty contact.

  python tools/implicit.py CLIPREC K N T0 [T0 ...] [--settings "S1;S2;..."] [--creep SETTINGS] [--out OUT]

From each recorded held state (a clip folder from subtype.py: record.npz, model_e<K>.mjb) it steps N control steps with
the recorded servo targets, once with MuJoCo (mj_step, the model's own contact) and once per setting with

    M(q1) (v1 - v0) = h [ f_passive + f_actuator - f_bias + f_contact + f_limit ](q1, v1),   q1 = q0 (+) h v1,

solved by Newton: every iteration reruns kinematics and collision at the trial q1, assembles
H = M + h C + h^2 K (C, K the actuators', joint damping's, springs', contacts' and limits' velocity and position
derivatives, the contact parts Gauss-Newton J^T k J), solves, and backtracks on the residual.

Contact, per MuJoCo contact point (every pair the model collides, margins raised by delta to see contacts delta out):
  normal  f_n = k s(phi) + c s'(phi) (-v_n), at least 0, phi the penetration, s the C1 ramp over [-delta, delta]
          (0 below, (phi + delta)^2 / 4 delta inside, phi above), c = 2 zeta sqrt(k m_eff), m_eff = 1 / (J_n M^-1 J_n^T);
  friction "anchor": a tangential spring to the point where the contact started sticking (carried from step to step by
          matching contacts of the same geom pair within 2 mm), f = -(k_t (s + h v_t) + c_t v_t), softly capped at
          mu f_n: f / sqrt(1 + |f|^2 / (mu f_n)^2); "reg": Coulomb regularized below the slip speed eps,
          -mu f_n v_t / sqrt(|v_t|^2 + eps^2). No torsional or rolling friction.
  joint limits: the same ramp on the limit violation, k_lim, delta 5 mrad, critically damped on the dof's inertia.

Setting grammar, comma or + separated (+ inside sbatch --export): h<ms> (step, default 20), k<N/m> (3e4), d<mm> (0.5), z<zeta> (1), anchor | reg,
eps<m/s> (0.01), kt<ratio of k> (1), cap<n> (50), tol<max |dv|> (1e-5), fixed (exactly cap iterations, no tolerance),
nocouple (leave the friction cap's dependence on the normal force out of H), frozen (collide once per step at
q0 (+) h v0 and linearize the penetration in v: one collision pass per step), dm<mm> (contacts seen this much further
out; for frozen; default 0), frozenall (frozen, and M, gravity / Coriolis and passive forces kept from the step's first
evaluation too, actuators exact: every Newton iteration after the first is linear algebra only).
"mj" and "mj<ms>" are MuJoCo's own step (the model's, or the given step).

Prints per setting, pooled over the windows, the same numbers as tools/kinkcause.py: per control step the hand-tool
normal force's flipping, change p50 and p95, p50; the tool's spin flipping; the tool's distance at the end from
MuJoCo's; Newton iterations and residual evaluations per step; with --creep, how far the tool slides in the palm's frame
over 20 s with the window's first targets held.
"""
import argparse
import json
import time
from multiprocessing import Pool
from pathlib import Path

import mujoco
import numpy as np

A = None          # parsed arguments, set in main (forked into the workers)
CTX = {}


def load():
    if CTX:
        return CTX
    rec, K = Path(A.rec), A.K
    z = np.load(rec / "record.npz")
    CTX.update(Q=z["qpos"][:, K].astype(np.float64), V=z["qvel"][:, K].astype(np.float64),
               C=z["ctrl"][:, K].astype(np.float64), mjb=str(rec / f"model_e{K}.mjb"))
    return CTX


def parts(m):
    ob = m.body("obj").id
    names = [m.body(i).name for i in range(m.nbody)]
    palm = names.index("left_hand_C_MC")
    hand = {palm}
    for b in range(m.nbody):
        if int(m.body_parentid[b]) in hand:
            hand.add(b)
    og = {g for g in range(m.ngeom) if m.geom_bodyid[g] == ob}
    hg = {g for g in range(m.ngeom) if m.geom_bodyid[g] in hand}
    return ob, palm, og, hg


def parse(s):
    o = dict(h=0.02, k=3e4, d=0.5e-3, z=1.0, fr="anchor", eps=0.01, kt=1.0, cap=50, tol=1e-5, fixed=False, mj=None, nocouple=False,
             arm=1e-4, frozen=False, dm=0.0, frozenall=False)
    for t in s.replace("+", ",").split(","):
        t = t.strip()
        if t == "mj":
            o["mj"] = 0.0
        elif t.startswith("mj"):
            o["mj"] = float(t[2:]) * 1e-3
        elif t in ("anchor", "reg"):
            o["fr"] = t
        elif t == "fixed":
            o["fixed"] = True
        elif t == "nocouple":
            o["nocouple"] = True
        elif t == "frozen":
            o["frozen"] = True
        elif t == "frozenall":
            o["frozen"] = o["frozenall"] = True
        elif t.startswith("dm"):
            o["dm"] = float(t[2:]) * 1e-3
        elif t.startswith("eps"):
            o["eps"] = float(t[3:])
        elif t.startswith("kt"):
            o["kt"] = float(t[2:])
        elif t.startswith("arm"):
            o["arm"] = float(t[3:])
        elif t.startswith("cap"):
            o["cap"] = int(t[3:])
        elif t.startswith("tol"):
            o["tol"] = float(t[3:])
        elif t[0] == "h":
            o["h"] = float(t[1:]) * 1e-3
        elif t[0] == "k":
            o["k"] = float(t[1:])
        elif t[0] == "d":
            o["d"] = float(t[1:]) * 1e-3
        elif t[0] == "z":
            o["z"] = float(t[1:])
        else:
            raise ValueError(t)
    return o


def ramp(phi, dl):
    s = np.where(phi <= -dl, 0.0, np.where(phi < dl, (phi + dl) ** 2 / (4 * dl), phi))
    ds = np.where(phi <= -dl, 0.0, np.where(phi < dl, (phi + dl) / (2 * dl), 1.0))
    return s, ds


class Implicit:
    def __init__(self, m, o):
        self.m, self.o = m, o
        self.d = mujoco.MjData(m)
        m.geom_margin[:] = m.geom_margin + o["d"] + o["dm"]
        if m.npair:
            m.pair_margin[:] = m.pair_margin + o["d"] + o["dm"]
        self.geo = self.base = None
        self.ob, self.palm, self.og, self.hg = parts(m)
        nv = m.nv
        self.nv = nv
        # actuators: joint or fixed-tendon transmission (constant moment arm), affine bias (position servos), no
        # activation dynamics; the moment row is d length / d q
        self.act = []
        for a in range(m.nu):
            assert m.actuator_dyntype[a] == 0, "actuators without activation dynamics only"
            row, g = np.zeros(nv), float(m.actuator_gear[a, 0])
            if m.actuator_trntype[a] == 0:
                row[m.jnt_dofadr[m.actuator_trnid[a, 0]]] = g
            elif m.actuator_trntype[a] == 3:
                t = int(m.actuator_trnid[a, 0])
                for w in range(m.tendon_adr[t], m.tendon_adr[t] + m.tendon_num[t]):
                    assert m.wrap_type[w] == 1, "fixed tendons only"
                    row[m.jnt_dofadr[m.wrap_objid[w]]] += g * m.wrap_prm[w]
            else:
                raise AssertionError("joint or tendon transmission only")
            self.act.append((a, row))
        # limited hinge / slide joints
        self.lim = [(j, int(m.jnt_qposadr[j]), int(m.jnt_dofadr[j])) for j in range(m.njnt)
                    if m.jnt_limited[j] and m.jnt_type[j] in (2, 3)]
        self.spring = [(int(m.jnt_qposadr[j]), int(m.jnt_dofadr[j]), float(m.jnt_stiffness[j]), float(m.qpos_spring[m.jnt_qposadr[j]]))
                       for j in range(m.njnt) if m.jnt_stiffness[j] > 0 and m.jnt_type[j] in (2, 3)]
        self.anchors = {}
        self.jp1, self.jp2 = np.zeros((3, nv)), np.zeros((3, nv))
        self.M = np.zeros((nv, nv))

    def evaluate(self, q0, v0, v, h):
        """residual r(v), its Jacobian H, and the per-contact record at q1 = q0 (+) h v"""
        m, d, o, nv = self.m, self.d, self.o, self.nv
        q = q0.copy()
        mujoco.mj_integratePos(m, q, v, h)
        Cv, Kq = np.diag(m.dof_damping.copy()), np.zeros((nv, nv))
        if o["frozenall"] and self.base is not None:
            # M, gravity / Coriolis and the passive forces kept from the step's first evaluation (as implicitfast keeps
            # M), joint damping and springs moved linearly; actuators exact: their lengths are linear in q
            b = self.base
            M, dv = b["M"], v - b["vref"]
            f = b["fp"] - b["fb"] - m.dof_damping * dv
            for qa, dof, ks, q_ref in self.spring:
                f[dof] -= ks * h * dv[dof]
            aforce = np.zeros(m.nu)
            for i_, (a, row) in enumerate(self.act):
                L = b["L"][i_] + h * (row @ dv)
                ct = d.ctrl[a] if not m.actuator_ctrllimited[a] else np.clip(d.ctrl[a], *m.actuator_ctrlrange[a])
                fa = m.actuator_gainprm[a, 0] * ct + m.actuator_biasprm[a, 0] + m.actuator_biasprm[a, 1] * L + m.actuator_biasprm[a, 2] * (row @ v)
                if m.actuator_forcelimited[a]:
                    fa = np.clip(fa, *m.actuator_forcerange[a])
                aforce[a] = fa; f = f + row * fa
        else:
            d.qpos[:], d.qvel[:] = q, v
            mujoco.mj_fwdPosition(m, d)
            mujoco.mj_fwdVelocity(m, d)
            mujoco.mj_fwdActuation(m, d)
            mujoco.mj_fullM(m, d, self.M)
            M = self.M.copy()
            f = d.qfrc_passive + d.qfrc_actuator - d.qfrc_bias
            aforce = d.actuator_force.copy()
            if o["frozenall"]:
                self.base = dict(M=M, fp=d.qfrc_passive.copy(), fb=d.qfrc_bias.copy(), vref=v.copy(),
                                 L=[d.actuator_length[a] for a, _ in self.act])
        for a, row in self.act:
            fl = m.actuator_forcelimited[a] and not (m.actuator_forcerange[a, 0] < aforce[a] < m.actuator_forcerange[a, 1])
            if not fl and m.actuator_biastype[a] == 1:
                Kq -= m.actuator_biasprm[a, 1] * np.outer(row, row)
                Cv -= m.actuator_biasprm[a, 2] * np.outer(row, row)
        for qa, dof, ks, q_ref in self.spring:
            Kq[dof, dof] += ks
        # joint limits
        for j, qa, dof in self.lim:
            lo, hi = m.jnt_range[j]
            for sgn, phi in ((1.0, lo - q[qa]), (-1.0, q[qa] - hi)):
                s, ds = ramp(np.array(phi), 5e-3)
                if ds <= 0:
                    continue
                kl = A.klim; cl = 2 * np.sqrt(kl * M[dof, dof])
                fn = kl * s + cl * ds * (-sgn * v[dof])
                if fn <= 0:
                    continue
                f[dof] += sgn * fn
                Kq[dof, dof] += kl * ds; Cv[dof, dof] += cl * ds
        # contacts: collided at this trial q, or (frozen) once per step at its first evaluation, the penetration then
        # linearized in v (phi = phi_0 - h J_n (v - v_0)) and the contact set, frames, Jacobians and m_eff kept
        if o["frozen"] and self.geo is not None:
            g_ = self.geo
            nc = g_["nc"]
            if nc:
                Jn, Jt, mu, keys, pos, frames, ht, meff = (g_[x] for x in ("Jn", "Jt", "mu", "keys", "pos", "frames", "ht", "meff"))
                phi = g_["phi"] - h * (Jn @ (v - g_["vref"]))
        else:
            nc = d.ncon
            if nc:
                Jn, Jt, phi, mu, keys, pos, frames, ht = np.zeros((nc, nv)), np.zeros((nc, 2, nv)), np.zeros(nc), np.zeros(nc), [], [], [], []
                for i in range(nc):
                    c = d.contact[i]
                    g1, g2 = int(c.geom1), int(c.geom2)
                    b1, b2 = int(m.geom_bodyid[g1]), int(m.geom_bodyid[g2])
                    mujoco.mj_jac(m, d, self.jp1, None, c.pos, b1)
                    mujoco.mj_jac(m, d, self.jp2, None, c.pos, b2)
                    J = self.jp2 - self.jp1
                    F = c.frame.reshape(3, 3)
                    Jn[i] = F[0] @ J; Jt[i] = F[1:] @ J
                    phi[i] = -c.dist; mu[i] = c.friction[0]
                    keys.append((g1, g2)); pos.append(c.pos.copy()); frames.append(F.copy())
                    ht.append((g1 in self.og and g2 in self.hg) or (g2 in self.og and g1 in self.hg))
                L = np.linalg.cholesky(M)
                X = np.linalg.solve(L, Jn.T)
                meff = 1.0 / np.maximum((X * X).sum(0), 1e-12)
            if o["frozen"]:
                self.geo = dict(nc=nc, vref=v.copy()) if not nc else dict(nc=nc, Jn=Jn, Jt=Jt, mu=mu, keys=keys, pos=pos, frames=frames,
                                                                        ht=ht, meff=meff, phi=phi.copy(), vref=v.copy())
        rec = []
        if nc:
            k = o["k"]; c_ = 2 * o["z"] * np.sqrt(k * meff)
            s, ds = ramp(phi, o["d"])
            vn = Jn @ v
            fn = k * s + c_ * ds * (-vn)
            on = fn > 0
            fn = np.where(on, fn, 0.0)
            wk = np.where(on, k * ds, 0.0); wc = np.where(on, c_ * ds, 0.0)
            f += Jn.T @ fn
            Kq += (Jn * wk[:, None]).T @ Jn
            Cv += (Jn * wc[:, None]).T @ Jn
            vt = np.einsum("civ,v->ci", Jt, v)
            Lc = mu * fn
            ft = np.zeros((nc, 2)); G = np.zeros((nc, 2, 2)); unew = np.zeros((nc, 2)); dL = np.zeros((nc, 2))
            if o["fr"] == "anchor":
                kt = o["kt"] * k; ct = 2 * o["z"] * np.sqrt(kt * meff)
                for i in range(nc):
                    if Lc[i] <= 1e-9:
                        continue
                    S = self.anchor_of(keys[i], pos[i])
                    u = frames[i][1:] @ S + h * vt[i]
                    ftr = -(kt * u + ct[i] * vt[i])
                    gi = 1.0 / np.sqrt(1.0 + ftr @ ftr / Lc[i] ** 2)
                    ft[i] = gi * ftr; unew[i] = gi * u
                    G[i] = (gi * np.eye(2) - gi ** 3 * np.outer(ftr, ftr) / Lc[i] ** 2) * (kt * h + ct[i])
                    dL[i] = ftr * gi ** 3 * (ftr @ ftr) / Lc[i] ** 3
            else:
                eps = o["eps"]
                w = np.sqrt((vt ** 2).sum(1) + eps ** 2)
                ft = -Lc[:, None] * vt / w[:, None]
                G = Lc[:, None, None] * (np.eye(2)[None] / w[:, None, None] - np.einsum("ci,cj->cij", vt, vt) / w[:, None, None] ** 3)
                dL = -vt / w[:, None]
            f += np.einsum("civ,ci->v", Jt, ft)
            JG = np.einsum("cij,cjv->civ", G, Jt)
            Cv += np.einsum("civ,ciw->vw", Jt, JG)
            if not o["nocouple"]:       # the friction cap mu f_n moves with the normal force (H no longer symmetric)
                Cv += np.einsum("civ,ci,cw->vw", Jt, dL * (mu * (wc + h * wk))[:, None], Jn)
            rec = dict(keys=keys, pos=pos, frames=frames, unew=unew, fn=fn, ht=np.array(ht), phi=phi)
        r = M @ (v - v0) - h * f
        H = M + h * Cv + h * h * Kq
        return r, H, q, rec

    def anchor_of(self, key, p):
        lst = self.anchors.get(key)
        if not lst:
            return np.zeros(3)
        P, S = lst
        dd = np.linalg.norm(P - p, axis=1)
        i = int(np.argmin(dd))
        return S[i] if dd[i] < 2e-3 else np.zeros(3)

    def step(self, q0, v0, h):
        o = self.o
        v = v0.copy()
        self.geo = self.base = None
        r, H, q, rec = self.evaluate(q0, v0, v, h)
        it, ev, conv, loose = 0, 1, False, 0
        for it in range(1, o["cap"] + 1):
            Dn = 1.0 / np.sqrt(np.maximum(np.diag(H), 1e-12))
            n0 = np.linalg.norm(r * Dn)
            try:
                dv = -np.linalg.solve(H, r)
            except np.linalg.LinAlgError:
                dv = -np.linalg.lstsq(H, r, rcond=None)[0]
            a = 1.0
            for _ in range(8):
                r1, H1, q1, rec1 = self.evaluate(q0, v0, v + a * dv, h); ev += 1
                if np.linalg.norm(r1 * Dn) <= (1 - o["arm"] * a) * n0 or a < 1e-2:
                    break
                a *= 0.5
            v = v + a * dv
            r, H, q, rec = r1, H1, q1, rec1
            if not loose and np.max(np.abs(a * dv)) < 1e-3:
                loose = it
            if not o["fixed"] and np.max(np.abs(a * dv)) < o["tol"]:
                conv = True
                break
        # carry the friction anchors of this step's contacts to the next step
        self.anchors = {}
        if rec and o["fr"] == "anchor":
            for i, key in enumerate(rec["keys"]):
                if rec["fn"][i] <= 0:
                    continue
                S = rec["frames"][i][1:].T @ rec["unew"][i]
                P0, S0 = self.anchors.get(key, (np.zeros((0, 3)), np.zeros((0, 3))))
                self.anchors[key] = (np.vstack([P0, rec["pos"][i]]), np.vstack([S0, S]))
        fht = float(rec["fn"][rec["ht"]].sum()) if rec else 0.0
        pen = float(rec["phi"][rec["ht"] & (rec["fn"] > 0)].max() * 1e3) if rec and (rec["ht"] & (rec["fn"] > 0)).any() else 0.0
        return q, v, dict(it=it, ev=ev, conv=conv or o["fixed"], fht=fht, pen=pen, loose=loose or it)


def mj_force(m, d, og, hg, f6):
    a = 0.0
    for c in range(d.ncon):
        con = d.contact[c]
        if con.efc_address < 0:
            continue
        if (con.geom1 in og and con.geom2 in hg) or (con.geom2 in og and con.geom1 in hg):
            mujoco.mj_contactForce(m, d, c, f6)
            a += abs(f6[0])
    return a


def palm_rel(m, d, ob, palm):
    R = d.xmat[palm].reshape(3, 3)
    return R.T @ (d.xpos[ob] - d.xpos[palm])


def run(task):
    """one setting on one window: N control steps (creep: 1000 with the first targets held)"""
    name, t0, creep = task
    cx = load()
    Q, V, C = cx["Q"], cx["V"], cx["C"]
    o = parse(name)
    m = mujoco.MjModel.from_binary_path(cx["mjb"])
    N = 1000 if creep else A.N
    out = dict(fs=[], spin=[], spin_step=[], it=[], ev=[], conv=[], pen=[], rel=[], loose=[])
    tw = time.time()
    if o["mj"] is not None:
        if o["mj"] > 0:
            m.opt.timestep = o["mj"]
        n = int(round(0.02 / m.opt.timestep))
        d = mujoco.MjData(m); ob, palm, og, hg = parts(m); f6 = np.zeros(6)
        d.qpos[:], d.qvel[:] = Q[t0], V[t0]
        mujoco.mj_forward(m, d)
        for t in range(t0, t0 + N):
            d.ctrl[:] = C[t0] if creep else C[t]
            for _ in range(n):
                mujoco.mj_step(m, d)
                out["spin"].append(d.qvel[-3:].copy())
            out["fs"].append(mj_force(m, d, og, hg, f6)); out["spin_step"].append(d.qvel[-3:].copy())
            out["rel"].append(palm_rel(m, d, ob, palm))
        end = d.qpos[-7:-4].copy()
    else:
        sim = Implicit(m, o)
        h = o["h"]; n = int(round(0.02 / h))
        q, v = Q[t0].copy(), V[t0].copy()
        d = sim.d
        for t in range(t0, t0 + N):
            d.ctrl[:] = C[t0] if creep else C[t]
            for _ in range(n):
                q, v, info = sim.step(q, v, h)
                out["spin"].append(v[-3:].copy())
                out["it"].append(info["it"]); out["ev"].append(info["ev"]); out["conv"].append(info["conv"]); out["pen"].append(info["pen"]); out["loose"].append(info["loose"])
            out["fs"].append(info["fht"]); out["spin_step"].append(v[-3:].copy())
            out["rel"].append(palm_rel(m, d, sim.ob, sim.palm))
            if not np.all(np.isfinite(q)):
                break
        end = q[-7:-4].copy()
    out["end"] = end.tolist(); out["wall_s"] = time.time() - tw; out["n"] = n
    for k in ("fs", "spin", "spin_step", "it", "ev", "conv", "pen", "rel", "loose"):
        out[k] = np.asarray(out[k], float).tolist()
    return name, t0, creep, out


def saw(D):
    D = np.asarray(D, float)
    D = D[:, None] if D.ndim == 1 else D
    return -np.sum((D[1:] * D[:-1]).sum(-1)), np.sum((D[1:] ** 2).sum(-1))


def main():
    global A
    ap = argparse.ArgumentParser()
    ap.add_argument("rec"); ap.add_argument("K", type=int); ap.add_argument("N", type=int); ap.add_argument("T0", type=int, nargs="+")
    ap.add_argument("--settings", default="mj;mj1;h20;h6.666667;h20,k1e4;h20,k1e5;h20,d1;h20,d0.25;h20,z0.5;h20,z2;"
                    "h20,kt0.3;h20,reg,eps0.01;h20,reg,eps0.001;"
                    "h20,cap2,fixed;h20,cap3,fixed;h20,cap4,fixed;h20,cap6,fixed;h20,cap8,fixed;"
                    "h6.666667,cap2,fixed;h6.666667,cap3,fixed;h6.666667,cap4,fixed")
    ap.add_argument("--creep", default="mj;h20;h20,reg,eps0.01;h6.666667")
    ap.add_argument("--klim", type=float, default=1e3)
    ap.add_argument("--procs", type=int, default=64)
    ap.add_argument("--out", default="")
    A = ap.parse_args()
    S = [s for s in A.settings.split(";") if s]
    Cr = [s for s in A.creep.split(";") if s]
    m = mujoco.MjModel.from_binary_path(load()["mjb"])
    ob, palm, og, hg = parts(m)
    print(f"mujoco {mujoco.__version__}; nq {m.nq} nv {m.nv} nu {m.nu} neq {m.neq} ntendon {m.ntendon}; timestep "
          f"{m.opt.timestep * 1e3:.3f} ms, cone {m.opt.cone}, impratio {m.opt.impratio}; condim>3 geoms "
          f"{int((m.geom_condim > 3).sum())}/{m.ngeom}; limited joints {int(m.jnt_limited.sum())}; tool mass "
          f"{m.body_mass[ob]:.3f} kg", flush=True)
    tasks = [(s, t0, False) for s in S for t0 in A.T0] + [(s, t0, True) for s in Cr for t0 in A.T0]
    with Pool(min(len(tasks), A.procs)) as p:
        res = p.map(run, tasks)
    R = {}
    for name, t0, creep, out in res:
        R.setdefault((name, creep), {})[t0] = out
    base = R[("mj", False)]
    print("\nper control step: hand-tool normal force flip, change p50 p95, p50 | tool spin flip per step and per control step "
          "| tool cm from MuJoCo at the end | Newton iterations mean p95 max, residual evaluations per step, unconverged share, "
          "hand-tool penetration p95 mm | wall s")
    summ = {}
    for s in S:
        acc = {k: np.zeros(2) for k in ("fn", "spin", "spin_step")}
        J, F, IT, EV, CV, PEN, OFF, W, LO = [], [], [], [], [], [], [], 0.0, []
        for t0 in A.T0:
            o = R[(s, False)][t0]
            fs = np.array(o["fs"])
            acc["fn"] += saw(np.diff(fs)); acc["spin"] += saw(np.diff(np.array(o["spin"]), axis=0))
            acc["spin_step"] += saw(np.diff(np.array(o["spin_step"]), axis=0))
            J += np.abs(np.diff(fs)).tolist(); F += fs.tolist(); IT += o["it"]; EV += o["ev"]; CV += o["conv"]; PEN += o["pen"]; LO += o["loose"]
            OFF.append(np.linalg.norm(np.array(o["end"]) - np.array(base[t0]["end"])) * 100); W += o["wall_s"]
        r = {k: float(v[0] / max(v[1], 1e-30)) for k, v in acc.items()}
        r.update(jump50=float(np.median(J)), jump95=float(np.percentile(J, 95)), f50=float(np.median(F)), off_cm=float(np.mean(OFF)),
                 it_mean=float(np.mean(IT)) if IT else 0, it95=float(np.percentile(IT, 95)) if IT else 0, it_max=int(max(IT)) if IT else 0,
                 ev_mean=float(np.mean(EV)) if EV else 0, unconv=float(1 - np.mean(CV)) if CV else 0,
                 pen95=float(np.percentile(PEN, 95)) if PEN else 0, wall_s=W, loose=float(np.mean(LO)) if LO else 0,
                 loose95=float(np.percentile(LO, 95)) if LO else 0, steps=len(F))
        summ[s] = r
        print(f"{s:24s} | Fn flip {r['fn']:5.2f} change {r['jump50']:5.2f} {r['jump95']:5.1f} N, p50 {r['f50']:5.1f} N | spin {r['spin']:5.2f} "
              f"{r['spin_step']:5.2f} | {r['off_cm']:4.1f} cm | it {r['it_mean']:4.1f} {r['it95']:4.0f} {r['it_max']:3d} (to 1e-3: {r['loose']:4.1f} {r['loose95']:3.0f}), ev {r['ev_mean']:4.1f}, "
              f"unconv {r['unconv']:.2f}, pen {r['pen95']:4.2f} mm | {r['wall_s']:5.0f} s, {r['steps']} steps", flush=True)
    # fixed-cap runs against the converged run of their step
    for s in S:
        o = parse(s)
        if o["fixed"]:
            ref = "+".join(t for t in s.replace(",", "+").split("+") if t != "fixed" and not t.startswith("cap"))
            if ref in S:
                e = []
                for t0 in A.T0:
                    a_, b_ = np.array(R[(s, False)][t0]["fs"]), np.array(R[(ref, False)][t0]["fs"])
                    n_ = min(len(a_), len(b_))
                    e.append(np.sqrt(np.mean((a_[:n_] - b_[:n_]) ** 2)) / max(np.mean(b_), 1e-9) * 100 if n_ == len(b_) else np.inf)
                print(f"{s:24s} force off {ref}'s by {np.mean(e):5.1f}% rms")
    if Cr:
        print("\ncreep: each window's first targets held 20 s; the tool in the palm frame, mm moved from 0.5 to 5 s and from 5 to 20 s "
              "(the slow creep once settled), hand-tool force at 20 s; - where the tool was dropped (force under 1 N)")
        for s in Cr:
            cols = []
            for t0 in A.T0:
                o = R[(s, True)][t0]
                rel = np.array(o["rel"])
                if len(rel) < 1000 or o["fs"][-1] < 1.0:
                    cols.append("   dropped            "); continue
                d5 = np.linalg.norm(rel[249] - rel[24]) * 1e3; d20 = np.linalg.norm(rel[-1] - rel[249]) * 1e3
                summ[f"creep {s} {t0}"] = dict(mm_settle=float(d5), mm_creep=float(d20), f_end=float(o["fs"][-1]))
                cols.append(f"{d5:5.2f} {d20:5.2f} mm {o['fs'][-1]:4.1f} N")
            print(f"{s:24s} " + " | ".join(cols))
    if A.out:
        Path(A.out).mkdir(parents=True, exist_ok=True)
        (Path(A.out) / "implicit.json").write_text(json.dumps(summ))


if __name__ == "__main__":
    main()
