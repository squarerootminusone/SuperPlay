"""Twist onset: a box pinched between two fingers (condim-4 contacts, gravity off) is twisted about the pinch axis by
a torque growing at --rate N m/s after a hold, through a twister on a hinge joined to the box by two connect
equalities. Reports the torque at slip over the torsional friction limit 2 mu_spin F and the twist creep during the
hold under a small torque, for the engine (nablaengine.jax_ffi) and MuJoCo C (with --mj_anchor, the prototype anchors
of tools/anchorpyr.py, which put a position term on the torsional row too).

    DK_FP64=0 python tools/anchortwist.py OUT.json [--press 1 4] [--mu_spin 0.005] [--rate 0.01] [--mj_anchor 10]

The box slips when it turns faster than --slip_w rad/s (default 0.01: 0.25 mm/s at the box's 25 mm half width).
"""
import argparse
import json

import numpy as np

H = 1 / 450


def toy_xml(mu, mu_spin):
    fr = f'friction="{mu} {mu_spin} 0.0001" condim="4"'
    return f"""<mujoco><compiler angle="radian"/>
<option timestep="{H}" integrator="implicitfast" cone="elliptic" gravity="0 0 0"/>
<worldbody>
<body name="fl" pos="-0.035 0 0.3"><joint name="fl" type="slide" axis="1 0 0" damping="2"/>
  <geom name="fl" type="sphere" size="0.01" mass="0.02" {fr} contype="1" conaffinity="2"/></body>
<body name="fr" pos="0.035 0 0.3"><joint name="fr" type="slide" axis="-1 0 0" damping="2"/>
  <geom name="fr" type="sphere" size="0.01" mass="0.02" {fr} contype="1" conaffinity="2"/></body>
<body name="box" pos="0 0 0.3"><freejoint name="box"/><geom name="box" type="box" size="0.025 0.025 0.025" mass="0.1"
  {fr} contype="2" conaffinity="1"/></body>
<body name="tw" pos="0 0 0.3"><joint name="tw" type="hinge" axis="1 0 0"/>
  <geom name="tw" type="sphere" size="0.002" mass="0.001" contype="0" conaffinity="0"/>
  <geom name="tw2" type="box" size="0.001 0.02 0.001" mass="0.001" contype="0" conaffinity="0"/></body>
</worldbody>
<equality><connect body1="box" body2="tw" anchor="0 0.02 0"/><connect body1="box" body2="tw" anchor="0 -0.02 0"/></equality>
<actuator><motor name="fl" joint="fl" ctrlrange="0 50"/><motor name="fr" joint="fr" ctrlrange="0 50"/>
<motor name="tw" joint="tw" ctrlrange="-10 10"/></actuator>
</mujoco>"""


def torque(t, hold, rate, t0):
    """t0 N m during the hold (the creep test), then t0 + rate (t - hold)."""
    return t0 + rate * max(t - hold, 0.0)


def analyse(ts, ang, tq, press, mu_spin, hold, slip_w):
    ts, ang = np.asarray(ts), np.asarray(ang)
    w = np.gradient(ang, H)
    hm = (ts > hold / 2) & (ts <= hold)
    creep = float(np.mean(w[hm]))
    limit = 2 * mu_spin * press
    tq = np.asarray(tq)
    early = (ts > hold) & (tq >= tq[0] + 0.05 * limit) & (tq <= tq[0] + 0.15 * limit)
    w_el = float(np.median(w[early])) if early.any() else 0.0   # the turn rate while the spin spring winds up elastically
    thr = max(slip_w, 5 * w_el)
    after = np.nonzero((ts > hold) & (tq > tq[0] + 0.15 * limit) & (w > thr))[0]
    out = dict(twist_creep_rad_s=round(creep, 6), elastic_rad_s=round(w_el, 5),
               twist_stiffness=round(float(np.gradient(tq, H)[early].mean() / w_el), 5) if w_el > 0 else None)
    if len(after):
        out.update(slip_over_limit=round(tq[after[0]] / limit, 4), slip_torque=round(float(tq[after[0]]), 5))
    else:
        out.update(slip_over_limit=None)
    return out


def run_mujoco(a, anchor, rule="formula"):
    import mujoco
    out = []
    for press in a.press:
        m = mujoco.MjModel.from_xml_string(toy_xml(a.mu, a.mu_spin))
        d = mujoco.MjData(m)
        anc = None
        if anchor > 0:
            from anchorpyr import PyrAnchors
            anc = PyrAnchors(anchor, rule=rule)
        jt = m.jnt_qposadr[m.joint("tw").id]
        ts, ang, tq = [], [], []
        for i in range(int(a.seconds / H)):
            t = i * H
            u = torque(t, a.hold, a.rate, a.t0 * 2 * a.mu_spin * press)
            d.ctrl[:] = [press, press, u]
            if anc is None:
                mujoco.mj_step(m, d)
            else:
                mujoco.mj_step1(m, d)
                anc.before(m, d)
                mujoco.mj_step2(m, d)
                anc.after(m, d)
            ts.append(t + H); ang.append(float(d.qpos[jt])); tq.append(u)
        out.append(dict(sim="mujoco", anchor=anchor, rule=rule, press=press, **analyse(ts, ang, tq, press, a.mu_spin, a.hold, a.slip_w)))
    return out


def run_engine(a):
    import os
    import jax
    import jax.numpy as jnp
    import mujoco
    from nablaengine import engines, jax_ffi
    from nablaengine.envs import convert
    m = convert.to_engine(toy_xml(a.mu, a.mu_spin), {}, cone="source").model
    engines.prefer_forest(m)
    jax_ffi.init(model=m, foot_pairs=[])
    RD = jax_ffi.real_dtype()
    B = len(a.press)
    q = jnp.asarray(np.tile(m.qpos0, (B, 1)), RD)
    v = jnp.zeros((B, m.nv), RD)
    w = jnp.zeros((B, jax_ffi.warm_words()), RD)
    fr = jnp.ones((B,), RD)
    com = jnp.zeros((B, jax_ffi._com_words()), RD)
    step = jax.jit(lambda q, v, w, c: jax_ffi.step(q, v, w, c, fr, com, iterations=50, substeps=1))
    jt = int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "tw")])
    P = np.asarray(a.press, np.float64)
    ts, ang, tq = [], [], []
    for i in range(int(a.seconds / H)):
        t = i * H
        u = np.array([torque(t, a.hold, a.rate, a.t0 * 2 * a.mu_spin * p) for p in P])
        q, v, w = step(q, v, w, jnp.asarray(np.c_[P, P, u], RD))
        ts.append(t + H); ang.append(np.asarray(q, np.float64)[:, jt]); tq.append(u)
    ang, tq = np.array(ang), np.array(tq)
    return [dict(sim="engine", anchor=os.environ.get("DK_ANCHOR", ""), press=float(p),
                 **analyse(ts, ang[:, k], tq[:, k], float(p), a.mu_spin, a.hold, a.slip_w)) for k, p in enumerate(P)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--press", type=float, nargs="+", default=[1.0, 4.0])
    ap.add_argument("--mu", type=float, default=1.0)
    ap.add_argument("--mu_spin", type=float, default=0.005, help="MuJoCo's torsional friction coefficient, m")
    ap.add_argument("--rate", type=float, default=0.01, help="N m/s")
    ap.add_argument("--t0", type=float, default=0.5, help="the hold's torque, as a share of the limit")
    ap.add_argument("--hold", type=float, default=2.0)
    ap.add_argument("--slip_w", type=float, default=0.01)
    ap.add_argument("--mj_anchor", type=float, default=0.0)
    ap.add_argument("--no_engine", action="store_true")
    ap.add_argument("--no_mujoco", action="store_true")
    a = ap.parse_args()
    a.seconds = a.hold + 1.5 * 2 * a.mu_spin * max(a.press) / a.rate
    res = [] if a.no_engine else run_engine(a)
    if not a.no_mujoco:
        res += run_mujoco(a, 0.0)
        if a.mj_anchor > 0:
            res += run_mujoco(a, a.mj_anchor) + run_mujoco(a, a.mj_anchor, "force")
    for r in res:
        print("TWIST", json.dumps(r))
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
