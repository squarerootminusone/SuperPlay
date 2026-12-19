"""Friction anchors on MuJoCo's pyramidal cone: a MuJoCo C prototype (step split with mj_step1 / mj_step2, as
tools/anchormj.py does for the elliptic cone), on a pinch toy: a box held between two fingers that press with a set
force, under gravity, then pulled down by a slowly growing force until it slips.

A pyramidal contact of condim 3 has four rows, one pair per tangent direction j: J = J_n +- mu_j J_tj. Their reference
acceleration is aref = -b J v - K I d (d the contact distance). Integrating J v of an edge gives d +- mu_j s_tj, with s_t
the contact's tangential offset, so the anchor is the position term of that "edge distance":

    aref(j, +) -= k K I mu_j s_tj        aref(j, -) += k K I mu_j s_tj

(k the scale, K I the normal row's stiffness and impedance). The offset advances with the contact point's slip from
the new velocity, v_tj = (J_+ v - J_- v) / (2 mu_j), and is capped where its spring alone reaches the cone:
the pair's force difference from the term is about 2 k K I mu_j s_tj / R (R the edge rows' regularisation), the
tangential force mu_j (f_+ - f_-), so |s| <= f_n R / (2 k K I mu) with f_n the sum of the four edge forces.

    python tools/anchorpyr.py OUT.json [--k 0 0.1 1 10] [--press 2] [--mu 1] [--seconds 3]

Prints per variant: creep (box speed in the last half of the hold, mm/s), the pull at which the box slips (speed above
1 mm/s) over the friction limit 2 mu F_n - m g, and the anchor offsets. Variants: pyramidal with anchor k, pyramidal
plain (k 0), pyramidal with noslip (10 sweeps), elliptic plain.
"""
import argparse
import json

import numpy as np

MATCH = 0.003


def toy_xml(cone, mu, noslip=0, timestep=1 / 450):
    ns = f' noslip_iterations="{noslip}"' if noslip else ""
    return f"""<mujoco><compiler angle="radian"/>
<option timestep="{timestep}" integrator="implicitfast" cone="{cone}"{ns}/>
<worldbody>
<body name="box" pos="0 0 0.3"><freejoint/><geom name="box" type="box" size="0.025 0.025 0.025" mass="0.1"
  friction="{mu} 0.005 0.0001" condim="3"/></body>
<body name="fl" pos="-0.035 0 0.3"><joint name="fl" type="slide" axis="1 0 0" damping="2"/>
  <geom name="fl" type="sphere" size="0.01" mass="0.02" friction="{mu} 0.005 0.0001" condim="3"/></body>
<body name="fr" pos="0.035 0 0.3"><joint name="fr" type="slide" axis="-1 0 0" damping="2"/>
  <geom name="fr" type="sphere" size="0.01" mass="0.02" friction="{mu} 0.005 0.0001" condim="3"/></body>
</worldbody>
<actuator><motor joint="fl" ctrlrange="0 50"/><motor joint="fr" ctrlrange="0 50"/></actuator>
</mujoco>"""


class PyrAnchors:
    """Per-contact tangential offsets for the pyramidal cone (or the elliptic, as anchormj), matched across steps by
    geom pair and the nearest contact point in body 1's frame."""

    def __init__(self, k, cap=True, rule="formula", spin_kappa=0.0, spin_f0=0.0):
        """spin_kappa > 0 (m/rad): the torsional spring is spin_kappa x the contact's normal force from the last step,
        a soft fingertip's twist stiffness (Lubkin: 16/3 G a^3, = R f_n for an incompressible Hertz contact)."""
        self.k, self.cap, self.rule, self.prev, self.cur = k, cap, rule, [], []
        self.spin_kappa = spin_kappa
        self.spin_f0 = spin_f0   # > 0 (N): torsional friction x cbrt(f_n / spin_f0), f_n the last step's (engine DK_ANCHOR_SPIN)

    def before(self, m, d):
        import mujoco
        pyr = int(m.opt.cone) == int(mujoco.mjtCone.mjCONE_PYRAMIDAL)
        self.cur = []
        for i in range(d.ncon):
            c = d.contact[i]
            a = c.efc_address
            if a < 0 or c.dim not in (3, 4) or (pyr and c.dim != 3):
                continue
            b1 = m.geom_bodyid[c.geom1]
            q1 = d.xmat[b1].reshape(3, 3).T @ (c.pos - d.xpos[b1])
            best, bd = None, MATCH
            for j, p in enumerate(self.prev):
                if p[0] == c.geom1 and p[1] == c.geom2 and np.linalg.norm(p[3] - q1) < bd:
                    best, bd = j, np.linalg.norm(p[3] - q1)
            s = np.zeros(3) if best is None else self.prev[best][2]
            th = 0.0 if best is None else self.prev[best][4]   # the spin offset about the normal (condim 4), rad
            fnp = 0.0 if best is None else self.prev[best][5]  # the normal force at the last step
            if best is not None:
                self.prev[best] = (-1, -1, s, q1, th, fnp)
            fr = c.frame.reshape(3, 3)
            n, t = fr[0], fr[1:]
            s = s - n * (s @ n)
            K, I = d.efc_KBIP[a][0], d.efc_KBIP[a][2]
            kk = self.k * K * I
            mu = c.friction[:2]
            st = t @ s
            if pyr:
                for j in range(2):
                    d.efc_aref[a + 2 * j] -= kk * mu[j] * st[j]
                    d.efc_aref[a + 2 * j + 1] += kk * mu[j] * st[j]
            else:
                d.efc_aref[a + 1] -= kk * st[0]
                d.efc_aref[a + 2] -= kk * st[1]
                if c.dim == 4:                         # the torsional row: its own position term on the spin offset
                    if self.spin_f0 > 0 and fnp > 0:   # the contact's torsional friction from its last normal force
                        g = min(max((fnp / self.spin_f0) ** (1 / 3), 0.25), 4.0)
                        d.contact.friction[i, 2] *= g  # (the elliptic cone reads it; R_r scales as 1 / f3^2)
                        c = d.contact[i]
                        d.efc_R[a + 3] /= g * g
                        d.efc_D[a + 3] *= g * g
                    ks = self.spin_kappa * fnp * d.efc_R[a + 3] if self.spin_kappa > 0 else kk
                    d.efc_aref[a + 3] -= ks * th
            ks = (self.spin_kappa * fnp * d.efc_R[a + 3] if self.spin_kappa > 0 else kk) if (not pyr and c.dim == 4) else kk
            self.cur.append((c.geom1, c.geom2, s, q1, a, kk, t, mu, pyr, c.dim, th, float(d.contact.friction[i, 2]), ks))

    def after(self, m, d):
        import mujoco
        h = m.opt.timestep
        jv = np.zeros(d.nefc)
        if self.cur:
            mujoco.mj_mulJacVec(m, d, jv, d.qvel)
        nxt, offs = [], []
        for g1, g2, s, q1, a, kk, t, mu, pyr, dim, th, mus, ks in self.cur:
            if pyr:
                vt = np.array([(jv[a + 2 * j] - jv[a + 2 * j + 1]) / (2 * mu[j]) for j in range(2)])
                f4 = d.efc_force[a:a + 4]
                fn = float(f4.sum())
                smax = fn * d.efc_R[a] / (2 * kk * mu[0]) if kk > 0 else 0.0
                if self.rule == "cone":                # on the cone (an edge of the pair carries no force): the contact
                    st = t @ s                         # slides; the offset stops growing in that direction
                    for j in range(2):
                        if min(f4[2 * j], f4[2 * j + 1]) <= 1e-6 * max(fn, 1e-9) and vt[j] * st[j] > 0:
                            vt[j] = 0.0
                    smax = np.inf
            else:
                vt = jv[a + 1:a + 3]
                fn = float(d.efc_force[a])
                smax = mu[0] * max(fn, 0.0) * d.efc_R[a + 1] / kk if kk > 0 else 0.0
            s = s + h * (vt @ t)
            if dim == 4 and not pyr and self.rule == "force":   # the solved friction on the cone: the contact slides,
                f = d.efc_force[a:a + 4]                            # its offsets stop growing (no formula cap)
                on = np.sqrt((f[1] / mu[0]) ** 2 + (f[2] / mu[1]) ** 2 + (f[3] / mus) ** 2) >= (1 - 1e-3) * max(f[0], 1e-12)
                if not on:
                    th = th + h * jv[a + 3]
                    s = s + h * (vt @ t)
                s = s - h * (vt @ t)                               # (undo the unconditional update below)
            elif dim == 4 and not pyr:                 # elliptic condim 4: one cap on the friction vector
                th = th + h * jv[a + 3]               # (f_t / mu, f_spin / mu_spin) against f_n, the springs' forces
                if self.cap and kk > 0:
                    ft = kk * (t @ s) / d.efc_R[a + 1:a + 3]
                    fs = ks * th / d.efc_R[a + 3]
                    nrm = float(np.sqrt(np.sum((ft / mu) ** 2) + (fs / mus) ** 2))
                    if nrm > max(fn, 0.0):
                        sc = max(fn, 0.0) / nrm
                        s, th = s * sc, th * sc
            else:
                ns = np.linalg.norm(s)
                if self.cap and ns > smax:
                    s = s * (smax / ns) if ns > 0 else s
            offs.append(float(np.linalg.norm(s)))
            nxt.append((g1, g2, s, q1, th, float(d.efc_force[a]) if not pyr else float(d.efc_force[a:a + 4].sum())))
        self.prev = nxt
        return offs


def run(cone, k, press, mu, seconds, noslip=0, ramp=0.5, rule="formula"):
    import mujoco
    m = mujoco.MjModel.from_xml_string(toy_xml(cone, mu, noslip))
    d = mujoco.MjData(m)
    anc = PyrAnchors(k, rule=rule) if k > 0 else None
    box = m.body("box").id
    zq = m.jnt_qposadr[m.body_jntadr[box]] + 2
    zv = m.jnt_dofadr[m.body_jntadr[box]] + 2
    h = m.opt.timestep
    mg = float(m.body_subtreemass[box]) * 9.81
    limit = 2 * mu * press - mg
    zs, offs, slip_pull = [], [], None
    n_hold = int(seconds / h)
    n_pull = int((limit * 2.0 / ramp) / h) if limit > 0 else int(2 / h)
    for i in range(n_hold + n_pull):
        d.ctrl[:] = press
        pull = 0.0 if i < n_hold else ramp * (i - n_hold) * h
        d.xfrc_applied[box, 2] = -pull
        mujoco.mj_step1(m, d)
        if anc is not None:
            anc.before(m, d)
        mujoco.mj_step2(m, d)
        o = anc.after(m, d) if anc is not None else []
        if i < n_hold:
            zs.append(float(d.qpos[zq]))
            offs.append(max(o) if o else 0.0)
        elif slip_pull is None and -float(d.qvel[zv]) > 1e-3:
            slip_pull = pull
    zs = np.array(zs)
    half = len(zs) // 2
    creep = (zs[half] - zs[-1]) / ((len(zs) - half) * h)
    return dict(cone=cone, k=k, rule=rule, noslip=noslip, press_N=press, mu=mu, creep_mm_s=round(1e3 * creep, 5),
                drop_mm=round(1e3 * (zs[0] - zs[-1]), 4), slip_pull_N=slip_pull,
                slip_over_limit=round((slip_pull + 0.0) / limit, 3) if slip_pull is not None and limit > 0 else None,
                limit_N=round(limit, 4), offset_mm_end=round(1e3 * offs[-1], 4) if offs else 0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--k", type=float, nargs="+", default=[0.1, 1.0, 10.0])
    ap.add_argument("--press", type=float, nargs="+", default=[1.0, 4.0])
    ap.add_argument("--mu", type=float, default=1.0)
    ap.add_argument("--seconds", type=float, default=3.0)
    a = ap.parse_args()
    res = []
    for press in a.press:
        variants = [("pyramidal", 0.0, 0, "formula"), ("pyramidal", 0.0, 10, "formula")]
        variants += [("pyramidal", k, 0, rl) for k in a.k for rl in ("formula", "cone")]
        variants += [("elliptic", k, 0, "formula") for k in a.k]
        for cone, k, ns, rl in variants:
            r = run(cone, k, press, a.mu, a.seconds, ns, rule=rl)
            print("ANCHOR", json.dumps(r))
            res.append(r)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
