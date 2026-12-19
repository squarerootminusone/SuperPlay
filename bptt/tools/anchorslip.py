"""Slip onset in the engine: a box pinched between two fingers that press with a set force F; a light puller joined to
the box by a connect equality pulls it down with a force growing at --rate N/s after a hold, so the tangential load
m g + pull grows until the pinch lets go. Reports the load at slip over the friction limit 2 mu F and the creep during
the hold, for the engine (nablaengine.jax_ffi, $DK_ANCHOR as set) and MuJoCo C on the same model (with --mj_anchor,
tools/anchorpyr.py's prototype anchors).

    DK_FP64=0 [DK_ANCHOR=1 DK_FFI_CMDBUF=0] python tools/anchorslip.py OUT.json [--cone elliptic] [--press 1 4]

The box slips when it moves down faster than 1 mm/s.
"""
import argparse
import json

import numpy as np

H = 1 / 450

TIP_SOL = ""   # extra finger-geom attributes, e.g. the Sharpa fingertip's solref / solimp (tools/benchmatch.py sets them)


def toy_xml(cone, mu):
    """Two fingers on horizontal slides (world-fixed otherwise) press a box; a light puller on a vertical slide, joined to
    the box's centre by a connect equality, pulls it down with a motor (ctrl 0: no pull)."""
    return f"""<mujoco><compiler angle="radian"/>
<option timestep="{H}" integrator="implicitfast" cone="{cone}"/>
<worldbody>
<body name="fl" pos="-0.035 0 0.3"><joint name="fl" type="slide" axis="1 0 0" damping="2"/>
  <geom name="fl" type="sphere" size="0.01" mass="0.02" friction="{mu} 0.005 0.0001" condim="3" contype="1" conaffinity="2"{TIP_SOL}/></body>
<body name="fr" pos="0.035 0 0.3"><joint name="fr" type="slide" axis="-1 0 0" damping="2"/>
  <geom name="fr" type="sphere" size="0.01" mass="0.02" friction="{mu} 0.005 0.0001" condim="3" contype="1" conaffinity="2"{TIP_SOL}/></body>
<body name="box" pos="0 0 0.3"><freejoint name="box"/><geom name="box" type="box" size="0.025 0.025 0.025" mass="0.1"
  friction="{mu} 0.005 0.0001" condim="3" contype="2" conaffinity="1"/></body>
<body name="pull" pos="0 0 0.3"><joint name="pull" type="slide" axis="0 0 1"/>
  <geom name="pull" type="sphere" size="0.002" mass="0.001" contype="0" conaffinity="0"/></body>
</worldbody>
<equality><connect body1="box" body2="pull" anchor="0 0 0"/></equality>
<actuator><motor name="fl" joint="fl" ctrlrange="0 50"/><motor name="fr" joint="fr" ctrlrange="0 50"/>
<motor name="pull" joint="pull" ctrlrange="-100 0"/></actuator>
</mujoco>"""


def schedule(t, hold, rate):
    """The puller's force at time t (negative: down): none for hold seconds, then rate (t - hold) newtons."""
    return -rate * max(t - hold, 0.0)


def analyse(ts, zb, zx, acc, press, mu, m_box, hold, trace=None):
    rel = np.asarray(zx) - np.asarray(zb)
    v = np.gradient(rel, H)
    if trace is not None:                              # the relative speed and offset, every 10th step after the hold
        k = np.nonzero(np.asarray(ts) > hold)[0][::10][:80]
        trace.update(acc=[round(float(acc[i]), 2) for i in k], v_mm_s=[round(1e3 * float(v[i]), 4) for i in k],
                     rel_mm=[round(1e3 * float(rel[i] - rel[k[0]]), 5) for i in k])
    ts = np.asarray(ts)
    hm = (ts > hold / 2) & (ts <= hold)
    creep = float(-np.mean(v[hm])) if hm.any() else 0.0
    after = np.nonzero((ts > hold) & (v < -1e-3))[0]
    limit = 2 * mu * press
    if not len(after):
        return dict(creep_mm_s=round(1e3 * creep, 5), slip_over_limit=None)
    pull = -acc[after[0]]
    return dict(creep_mm_s=round(1e3 * creep, 5), slip_over_limit=round((m_box * 9.81 + pull) / limit, 4),
                slip_pull_N=round(float(pull), 4), **({"trace": trace} if trace is not None else {}))


def run_mujoco(cone, presses, mu, hold, jerk, seconds, anchor=0.0):
    """MuJoCo C; anchor > 0: tools/anchorpyr.py's prototype anchors (mj_step1 / mj_step2) at that stiffness."""
    import mujoco
    out = []
    for press in presses:
        m = mujoco.MjModel.from_xml_string(toy_xml(cone, mu))
        d = mujoco.MjData(m)
        anc = None
        if anchor > 0:
            from anchorpyr import PyrAnchors   # (tools/ is the script's directory)
            anc = PyrAnchors(anchor)
        jx = m.jnt_qposadr[m.joint("box").id] + 2
        ts, zb, zx, acc = [], [], [], []
        for i in range(int(seconds / H)):
            t = i * H
            a = schedule(t, hold, jerk)
            d.ctrl[:] = [press, press, a]
            if anc is None:
                mujoco.mj_step(m, d)
            else:
                mujoco.mj_step1(m, d)
                anc.before(m, d)
                mujoco.mj_step2(m, d)
                anc.after(m, d)
            ts.append(t + H); zb.append(0.0); zx.append(float(d.qpos[jx])); acc.append(a)
        out.append(dict(sim="mujoco", anchor=anchor, cone=cone, press=press,
                        **analyse(ts, zb, zx, acc, press, mu, 0.1, hold, trace={})))
    return out


def run_engine(cone, presses, mu, hold, jerk, seconds):
    import os
    import jax
    import jax.numpy as jnp
    import mujoco
    from nablaengine import engines, jax_ffi
    from nablaengine.envs import convert
    conv = convert.to_engine(toy_xml(cone, mu), {}, cone="source")
    m = conv.model
    engines.prefer_forest(m)
    jax_ffi.init(model=m, foot_pairs=[])
    RD = jax_ffi.real_dtype()
    B = len(presses)
    q = jnp.asarray(np.tile(m.qpos0, (B, 1)), RD)
    v = jnp.zeros((B, m.nv), RD)
    w = jnp.zeros((B, jax_ffi.warm_words()), RD)
    fr = jnp.ones((B,), RD)
    com = jnp.zeros((B, jax_ffi._com_words()), RD)
    step = jax.jit(lambda q, v, w, c: jax_ffi.step(q, v, w, c, fr, com, iterations=50, substeps=1))
    jx = int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "box")]) + 2
    ts, zb, zx, acc = [], [], [], []
    P = np.asarray(presses, np.float64)
    for i in range(int(seconds / H)):
        t = i * H
        a = schedule(t, hold, jerk)
        c = jnp.asarray(np.c_[P, P, np.full(B, a)], RD)
        q, v, w = step(q, v, w, c)
        qq = np.asarray(q, np.float64)
        ts.append(t + H); zb.append(np.zeros(B)); zx.append(qq[:, jx]); acc.append(a)
    zb, zx = np.array(zb), np.array(zx)
    anc = os.environ.get("DK_ANCHOR", "")
    return [dict(sim="engine", anchor=anc, cone=cone, press=float(p),
                 **analyse(ts, zb[:, k], zx[:, k], acc, float(p), mu, 0.1, hold, trace={}))
            for k, p in enumerate(presses)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--cone", default="elliptic", choices=("elliptic", "pyramidal"))
    ap.add_argument("--press", type=float, nargs="+", default=[1.0, 4.0])
    ap.add_argument("--mu", type=float, default=1.0)
    ap.add_argument("--hold", type=float, default=2.0)
    ap.add_argument("--rate", dest="jerk", type=float, default=2.0, help="N/s: the pull's growth (2: 0.0044 N per step)")
    ap.add_argument("--seconds", type=float, default=0.0, help="0: long enough to pass 1.5x the largest limit")
    ap.add_argument("--no_mujoco", action="store_true")
    ap.add_argument("--no_engine", action="store_true")
    ap.add_argument("--mj_anchor", type=float, default=0.0, help="MuJoCo C with the prototype anchors at this k")
    a = ap.parse_args()
    if not a.seconds:
        a.seconds = a.hold + 1.5 * 2 * a.mu * max(a.press) / a.jerk
    res = [] if a.no_engine else run_engine(a.cone, a.press, a.mu, a.hold, a.jerk, a.seconds)
    if not a.no_mujoco:
        res += run_mujoco(a.cone, a.press, a.mu, a.hold, a.jerk, a.seconds, a.mj_anchor)
    for r in res:
        print("SLIP", json.dumps({k: v for k, v in r.items() if k != "trace"}))
        print("TRACE", json.dumps(r.get("trace")))
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
