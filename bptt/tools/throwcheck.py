"""What throwing and catching asks of the Sharpa hand on the iiwa 14, in MuJoCo C, without training and without a GPU.

  python tools/throwcheck.py --part quick --out DIR     speeds, finger closing time, bounce, ball through a finger
  python tools/throwcheck.py --part toss  --out DIR     scripted tosses found by a sampling search (CEM, all cores)

toss: the palm faces up with a ball resting in the cupped hand. The search picks joint speeds of the arm (8 knots, inside
the speed limit, with a penalty where a joint itself exceeds its rated speed) and finger commands (through the task's filter finger_ema). Servos, torque limits and table are the
task's defaults (Play2Perfect's gains, damping ratio 0.8 on joints 1-4, the real torque limits). goal "max": the highest
toss. goal h: a toss that rises h above the point where the ball leaves the hand and ends at rest in the hand.
An open-loop script that works shows that the task is possible; one that is not found does not show that it is impossible.
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import mujoco  # noqa: E402

from handplay import scene  # noqa: E402

REAL_V = np.radians([85, 85, 100, 75, 130, 135, 135])     # KUKA LBR iiwa 14 R820, rated joint speeds
R, MASS = 0.0335, 0.058                                   # a tennis ball
DT = 0.02
KNOTS, T = 8, 1.6
G = 9.81


def ball_scene(ts, obj_contact="", wall=0.0):
    kw = dict(timestep=ts, arm="iiwa14", hand="sharpa", arm_x=-0.8, arm_z=-0.53, arm_table=True, cone="pyramidal",
              shape="sphere", half=R, mass=MASS, obj_solimp=obj_contact, iterations=10)
    xml = scene.compose(**kw)
    I = scene.arm_inertia(xml, 0.13, scene.P2P_ARM_POSE)[0]
    kd = [2 * 0.8 * np.sqrt(k * i) for k, i in zip(scene.P2P_ARM_KP, np.diag(I))]
    kd[4:] = scene.P2P_ARM_KD[4:]
    xml = scene.p2p_table(scene.p2p_arm_servo(xml, kd, scene.REAL_ARM_EFFORT))
    if wall:                                              # a wall this far in front of the palm, and a table, that a ball
        si, sr = (x.replace(",", " ") for x in lively(0.75).split(";"))   # bounces off (the hand's contacts stay as they are)
        att = f'priority="2" solimp="{si}" solref="{sr}"'
        xml = xml.replace('<geom name="table"', f'<geom name="table" {att}')
        xml = xml.replace("</worldbody>", f'<geom name="wall" type="box" size="0.05 0.6 0.6" pos="{wall} 0 0.6" contype="0" '
                          f'conaffinity="3" friction="0.6 0.005 0.0001" {att}/></worldbody>')
    return mujoco.MjModel.from_xml_string(xml)


def palm_up():
    return np.diag([1.0, -1.0, -1.0]) @ scene.palm_down()  # turned about the fingers' axis


def fingers(m, L, cmd):
    """Servo targets of the hand for (finger MCP, finger PIP and DIP, thumb CMC, thumb MCP and IP), rad."""
    u = np.zeros(m.nu)
    for i, n in enumerate(L["names"]):
        if "thumb" in n:
            u[i] = cmd[2] if n.endswith("CMC_FE") else cmd[3] if n.endswith(("MCP_FE", "IP")) else 0.0
        elif n.endswith("MCP_FE"):
            u[i] = cmd[0]
        elif n.endswith(("PIP", "DIP")):
            u[i] = cmd[1] * (1.0 if n.endswith("PIP") else 0.7)
    return np.clip(u, m.actuator_ctrlrange[:, 0], m.actuator_ctrlrange[:, 1])


def up_pose(m, L, z=0.30):
    q = scene.pose0(m, L).astype(np.float64)
    a, ep, er = scene.arm_home(m, L, q, np.array([-0.05, 0.0, z]), palm_up())
    q[L["base_q"]] = a
    return q, ep, er


def arm_dofs(m):
    return np.array([m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in scene.ARM_JOINTS])


# ---------------------------------------------------------------- quick parts
def speeds():
    m = ball_scene(0.002)
    L = scene.layout(m)
    out = []
    for name in ("palm down, start", "palm up, 0.30 m"):
        if name.startswith("palm up"):
            q, ep, er = up_pose(m, L)
        else:
            q = scene.pose0(m, L).astype(np.float64)
            a, ep, er = scene.arm_home(m, L, q, np.array([0, 0, 0.13]), scene.palm_down(), scene.P2P_ARM_POSE)
            q[L["base_q"]] = a
        d = mujoco.MjData(m)
        d.qpos[:] = q
        mujoco.mj_forward(m, d)
        J = np.zeros((3, m.nv))
        mujoco.mj_jacSite(m, d, J, None, L["palm_site"])
        J = J[:, arm_dofs(m)]
        for lim, v in (("default 0.15 rad/s", np.full(7, 0.15)), ("iiwa 14 rated", REAL_V)):
            vz, vx = float(np.abs(J[2]) @ v), float(np.abs(J[0]) @ v)
            out.append(dict(pose=name, limit=lim, v_up=vz, v_forward=vx, toss_height=vz ** 2 / 2 / G, ik_err=[ep, er]))
    return out


def closing():
    m = ball_scene(0.002)
    L = scene.layout(m)
    q, _, _ = up_pose(m, L)
    adr = [m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in ("left_2_index_MCP_FE", "left_index_PIP")]
    out = []
    for ema in (0.12, 0.25, 0.5, 1.0):
        d = mujoco.MjData(m)
        d.qpos[:] = q
        d.qpos[L["obj_q"]:L["obj_q"] + 3] = [0.15, 0.2, 0.05]     # the ball out of the way
        a0, a1 = np.array([0.3, 0.0, 0.6, 0.0]), np.array([1.2, 1.2, 0.6, 0.0])
        f = fingers(m, L, a0)
        hold = L["read"] @ d.qpos
        arm = L["base_act"]
        tr = []
        for k in range(100):
            f = ema * fingers(m, L, a1 if k >= 25 else a0) + (1 - ema) * f
            d.ctrl[:] = f
            d.ctrl[arm] = hold[arm]
            mujoco.mj_step(m, d, 10)
            tr.append([d.qpos[a] for a in adr])
        tr = np.array(tr)
        frac = (tr[25:] - tr[24]) / (np.array([1.2, 1.2]) - tr[24])
        t = lambda x: [float((np.argmax(frac[:, j] >= x) + 1) * DT) if (frac[:, j] >= x).any() else None for j in (0, 1)]
        out.append(dict(finger_ema=ema, t50=t(0.5), t90=t(0.9)))
    return out


def bounce():
    out = []
    for ts in (0.002, 0.02 / 6, 0.02 / 3):
        for tc in (0.01, 0.02, 0.03):
            for e in (0.0, 0.5, 0.75, 0.85):
                if e == 0:
                    if tc != 0.01:
                        continue
                    sr = "0.02 1"
                else:
                    z = -np.log(e) / np.hypot(np.pi, np.log(e))
                    w = np.pi / tc / np.sqrt(1 - z * z)
                    sr = f"{-w * w:.6g} {-2 * z * w:.6g}"
                m = mujoco.MjModel.from_xml_string(
                    f'<mujoco><option timestep="{ts}" integrator="implicitfast" cone="pyramidal" iterations="10"/><worldbody>'
                    f'<geom type="plane" size="1 1 .1" priority="1" solref="{sr}" solimp="{"0.9 0.95 0.001" if e == 0 else "0.99 0.99 0.001"}"/>'
                    f'<body pos="0 0 1"><freejoint/><geom type="sphere" size="{R}" mass="{MASS}"/></body></worldbody></mujoco>')
                es, pen = [], 0.0
                for k in range(12):
                    d = mujoco.MjData(m)
                    d.qpos[2] = R + 0.5 + 0.0031 * k
                    v0 = np.sqrt(2 * G * (d.qpos[2] - R))
                    hit, top = False, 0.0
                    for _ in range(int(1.2 / ts)):
                        mujoco.mj_step(m, d)
                        pen = max(pen, R - d.qpos[2])
                        hit |= d.ncon > 0
                        if hit and d.qvel[2] > 0 and d.ncon == 0:
                            top = np.sqrt(d.qvel[2] ** 2 + 2 * G * max(d.qpos[2] - R, 0))
                            break
                    es.append(top / v0)
                out.append(dict(timestep_ms=ts * 1e3, contact_ms=None if e == 0 else tc * 1e3, wanted=e, solref=sr,
                                got=float(np.mean(es)), spread=float(np.ptp(es)), depth_mm=pen * 1e3))
    return out


def through():
    """A ball thrown at a fixed finger (capsule, 8 mm radius) and at a fixed 30 mm thick palm: share that ends behind it."""
    out = []
    for ts in (0.002, 0.02 / 3):
        for name, sr in (("default 0.02 1", "0.02 1"), ("stiff 0.004 1" if ts < 0.003 else "stiff 0.0134 1",
                                                      "0.004 1" if ts < 0.003 else "0.0134 1")):
            for wall in ("finger", "palm"):
                g = ('type="capsule" size="0.008 0.05" euler="90 0 0"' if wall == "finger" else 'type="box" size="0.05 0.05 0.015"')
                m = mujoco.MjModel.from_xml_string(
                    f'<mujoco><option timestep="{ts}" integrator="implicitfast" cone="pyramidal" iterations="10" gravity="0 0 0"/>'
                    f'<worldbody><geom {g}/><body pos="0 0 .1"><freejoint/><geom type="sphere" size="{R}" mass="{MASS}" '
                    f'priority="1" solref="{sr}"/></body></worldbody></mujoco>')
                for v in (1, 2, 3, 4, 5, 6):
                    n = 0
                    for k in range(40):
                        d = mujoco.MjData(m)
                        d.qpos[:3] = [0.0005 * (k % 8), 0, 0.1 + v * ts * k / 40]
                        d.qvel[2] = -v
                        for _ in range(int(0.25 / ts)):
                            mujoco.mj_step(m, d)
                        n += d.qpos[2] < 0
                    out.append(dict(timestep_ms=ts * 1e3, contact=name, wall=wall, speed=v, passed=n / 40))
    return out


# ---------------------------------------------------------------- scripted tosses
W = {}


def winit(cfg):
    m = ball_scene(0.002, cfg["contact"], cfg.get("wall", 0.0))
    W.update(m=m, L=scene.layout(m), d=mujoco.MjData(m), cfg=cfg, arm_v=arm_dofs(m))
    W["obj_g"] = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "obj")
    W["tab_g"] = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "table")
    W["wall_g"] = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "wall")


def on(d, g):
    o = W["obj_g"]
    return g >= 0 and any({c.geom1, c.geom2} == {o, g} for c in d.contact[:d.ncon])


def in_hand(m, d):
    g, t = W["obj_g"], (W["tab_g"], W["wall_g"])
    return any((c.geom1 == g or c.geom2 == g) and c.geom1 not in t and c.geom2 not in t for c in d.contact[:d.ncon])


def settle(cup):
    """The ball dropped 1 cm into the cupped, upturned hand, 1.5 s: the state, or None if it does not stay."""
    m, d, L = W["m"], W["d"], W["L"]
    mujoco.mj_resetData(m, d)
    d.qpos[:] = W["cfg"]["q_up"]
    u = fingers(m, L, cup)
    for i, n in enumerate(L["names"]):                    # the fingers start in the cup
        j = int(m.actuator_trnid[i, 0])
        if i not in set(L["base_act"].tolist()) and not n.startswith("pad"):
            d.qpos[m.jnt_qposadr[j]] = u[i]
    u[L["base_act"]] = (L["read"] @ d.qpos)[L["base_act"]]
    d.ctrl[:] = u
    mujoco.mj_kinematics(m, d)
    s = d.site_xpos[L["palm_site"]]
    d.qpos[L["obj_q"]:L["obj_q"] + 7] = [s[0], s[1], s[2] + R + 0.025, 1, 0, 0, 0]
    mujoco.mj_step(m, d, 750)
    o = d.qpos[L["obj_q"]:L["obj_q"] + 3].copy()
    ok = np.linalg.norm(o - d.site_xpos[L["palm_site"]]) < 0.09 and np.linalg.norm(d.qvel[L["obj_v"]:L["obj_v"] + 3]) < 0.02
    return dict(q=d.qpos.copy(), v=d.qvel.copy(), cup=list(cup), dist=float(np.linalg.norm(o - d.site_xpos[L["palm_site"]]))) if ok else None


def roll(x, trace=False):
    m, d, L, c = W["m"], W["d"], W["L"], W["cfg"]
    x = x.reshape(KNOTS, 11)
    mujoco.mj_resetData(m, d)
    d.qpos[:], d.qvel[:] = c["start"]["q"], c["start"]["v"]
    arm, av, oq, ov, site = L["base_act"], W["arm_v"], L["obj_q"], L["obj_v"], L["palm_site"]
    vmax = np.asarray(c["vmax"])
    tgt = (L["read"] @ d.qpos)[arm]
    f = fingers(m, L, c["start"]["cup"])
    lo, hi = m.actuator_ctrlrange[arm].T
    n = int(T / DT)
    kt = np.linspace(0, n - 1, KNOTS)
    X = np.stack([np.interp(np.arange(n), kt, x[:, j]) for j in range(11)], 1)
    z, touch, dist, rel, vj, pv, tr = [], [], [], [], 0.0, [], []
    t_wall, t_table, gap, away, px, near, tab = None, None, 1.0, 1.0, [], [], []
    for k in range(n):
        tgt = np.clip(tgt + np.clip(X[k, :7], -1, 1) * vmax * DT, lo, hi)
        f = c["ema"] * fingers(m, L, np.asarray(c["start"]["cup"]) + X[k, 7:]) + (1 - c["ema"]) * f
        d.ctrl[:] = f
        d.ctrl[arm] = tgt
        for _ in range(5):
            mujoco.mj_step(m, d, 2)
            z.append(d.qpos[oq + 2])
            tab.append(on(d, W["tab_g"]))
            near.append(np.linalg.norm(d.qpos[oq:oq + 3] - d.site_xpos[site]))   # (the site lags mj_step by one substep)
            touch.append(in_hand(m, d))
            if c.get("wall"):
                t = len(z) * 0.004
                gap = min(gap, c["wall"] - 0.05 - R - d.qpos[oq]) if t_wall is None else gap
                t_wall = t if t_wall is None and on(d, W["wall_g"]) else t_wall
                if t_wall is not None and t_table is None:
                    away = min(away, d.qpos[oq + 2] - R)      # how close to the table after the wall
                    t_table = t if on(d, W["tab_g"]) else None
                if t_wall is None and on(d, W["tab_g"]):
                    gap = 1.0
        o = d.qpos[oq:oq + 3]
        dist.append(np.linalg.norm(o - d.site_xpos[site]))
        rel.append(np.linalg.norm(d.qvel[ov:ov + 3]))
        vj = max(vj, float(np.max(np.abs(d.qvel[av]) / REAL_V)))
        pv.append(d.site_xpos[site][2])
        px.append(d.site_xpos[site][0])
        if trace:
            tr.append([float(o[2]), float(o[0]), float(d.site_xpos[site][0]), float(d.site_xpos[site][2]), int(touch[-1]), float(dist[-1])])
    z, touch = np.array(z), np.array(touch)
    # the longest time without a contact with the hand
    best, i = (0, 0, 0), 0
    while i < len(z):
        if touch[i]:
            i += 1
            continue
        j = i
        while j < len(z) and not touch[j]:
            j += 1
        if j - i > best[0]:
            best = (j - i, i, j)
        i = j
    air, a, b = best
    h = float(z[a:b].max() - z[a]) if air else 0.0
    end = slice(-15, None)
    # how close the ball comes to the palm on its way down (0: as close as when it rests there)
    top = a + int(np.argmax(z[a:b])) if air else 0
    miss = lambda i: max(0.0, float(np.min(near[min(i, len(near) - 1):])) - 0.06)
    r = dict(height=h, air_s=air * 0.004, t_release=a * 0.004, dist_end=float(np.mean(dist[end])), speed_end=float(np.mean(rel[end])),
             caught=bool(np.max(dist[end]) < 0.09 and touch[-75:].mean() > 0.95 and b < len(z)), joint_speed=vj,
             palm_up_speed=float(np.max(np.diff(pv)) / DT), palm_rise=float(max(pv) - pv[0]))
    if c.get("wall"):
        # a throw, not a hand that carries the ball to the wall: the ball meets the wall in the middle of its longest flight
        # (at least 0.06 s after the release and before the catch), and the palm stays within 10 cm of its start towards it
        reach = float(max(px) - px[0])
        flew = t_wall is not None and a * 0.004 + 0.06 <= t_wall <= b * 0.004 - 0.06
        r.update(t_wall=t_wall, t_table=t_table, palm_forward=reach, t_catch=b * 0.004,
                 worked=bool(r["caught"] and flew and reach <= 0.10 and (t_table is not None) == c["bounce"]))
        stages = -2 * max(gap, 0.0) if t_wall is None else 1.0
        if c["bounce"]:
            stages += 0.0 if t_wall is None else 1.0 if t_table is not None else -2 * away
        elif t_table is not None:
            stages -= 0.5
        stages += (1.0 if flew else 0.0) - 10 * max(0.0, reach - 0.10)
        r["score"] = stages + (2.0 if r["worked"] else 0.0) - (4 * min(miss(int((t_table if c["bounce"] and t_table else t_wall) / 0.004)), 0.6)
                                                                 + min(r["dist_end"], 1.0) if t_wall is not None else 3.5)
    elif c["goal"] == "max":
        r["score"] = h - 0.2 * max(0.0, float(np.mean(dist)) - 1.0)
    else:
        # a catch: the ball does not touch the table after its release, and the toss has about the asked height (jobs
        # 42869987/8 scored without this: their "caught" tosses were balls dropped and picked up from the table)
        r["table"] = bool(np.any(tab[a:]))
        r["caught"] = bool(r["caught"] and not r["table"] and abs(h - c["goal"]) < 0.3 * c["goal"])
        r["score"] = -3 * abs(h - c["goal"]) / c["goal"] - (1.0 if r["table"] else 0.0) - 6 * miss(top) - 2 * min(r["dist_end"], 1.0) - 0.3 * min(r["speed_end"], 3) + (1.0 if r["caught"] else 0.0)
    r["score"] -= 5 * max(0.0, vj - 1.0)                     # the joints themselves stay inside the rated speeds, not only
    # their targets (the servos overshoot while they catch up)
    return (r, tr) if trace else r


def cem(cfg, procs, pop=576, iters=60, seeds=2):
    winit(cfg)
    m, L = W["m"], W["L"]
    d = mujoco.MjData(m)
    d.qpos[:] = cfg["q_up"]
    mujoco.mj_forward(m, d)
    Jp, Jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
    mujoco.mj_jacSite(m, d, Jp, Jr, L["palm_site"])
    J = np.concatenate([Jp, 0.3 * Jr])[:, W["arm_v"]]
    up = np.linalg.pinv(J) @ np.array([0, 0, 1.0, 0, 0, 0])
    up = up / np.max(np.abs(up) / np.asarray(cfg["vmax"])) / np.asarray(cfg["vmax"])
    fwd = np.linalg.pinv(J) @ np.array([0.7, 0, 1.0, 0, 0, 0])
    fwd = fwd / np.max(np.abs(fwd) / np.asarray(cfg["vmax"])) / np.asarray(cfg["vmax"])
    best = None
    with mp.Pool(procs, winit, (cfg,)) as pool:
        for s in range(seeds):
            rng = np.random.default_rng(s)
            mean, std = np.zeros((KNOTS, 11)), np.tile(np.r_[np.full(7, 0.5), np.full(4, 0.35)], (KNOTS, 1))
            mean[:, :7] = np.outer([-0.5, 1, 0.5, -0.5, -0.5, 0, 0, 0], up if not cfg.get("wall") else fwd)
            mean, std = mean.ravel(), std.ravel()
            for it in range(iters):
                X = mean + std * rng.standard_normal((pop, mean.size))
                X[0] = mean
                if best is not None and best[2] == s:
                    X[1] = best[1]
                rs = pool.map(roll, X, chunksize=4)
                sc = np.array([r["score"] for r in rs])
                o = np.argsort(-sc)[:48]
                if best is None or sc[o[0]] > best[0]:
                    best = (float(sc[o[0]]), X[o[0]].copy(), s, rs[o[0]])
                mean = 0.2 * mean + 0.8 * X[o].mean(0)
                std = 0.2 * std + 0.8 * X[o].std(0) + 0.02
    r, tr = roll(best[1], trace=True)
    # the same script with its speeds and finger commands a little off: how exact must it be
    rng = np.random.default_rng(9)
    with mp.Pool(procs, winit, (cfg,)) as pool:
        off = pool.map(roll, best[1] + 0.03 * rng.standard_normal((256, best[1].size)))
    return {**r, "caught_if_3pct_off": float(np.mean([x.get("worked", x["caught"]) for x in off])),
            "height_sd_if_3pct_off": float(np.std([x["height"] for x in off])), "x": best[1].round(4).tolist(), "trace": tr}


def lively(e, tc=0.012):
    z = -np.log(e) / np.hypot(np.pi, np.log(e))
    w = np.pi / tc / np.sqrt(1 - z * z)
    return f"0.99,0.99,0.001;{-w * w:.6g},{-2 * z * w:.6g}"


def toss(out, procs, only, quick={}):
    winit(dict(contact="", q_up=None))
    q, ep, er = up_pose(W["m"], W["L"])
    print("palm-up pose: error", ep, "m", er, "rad", flush=True)
    W["cfg"]["q_up"] = q
    cands = [(a, b, c, e) for a in (0.2, 0.4, 0.6, 0.8) for b in (0.2, 0.5, 0.8) for c in (0.3, 0.8, 1.3) for e in (0.0, 0.4)]
    ok = [s for s in map(settle, cands) if s is not None]
    print(f"cups that hold the ball: {len(ok)} of {len(cands)}", flush=True)
    start = min(ok, key=lambda s: sum(s["cup"]))             # the most open one
    print("cup", start["cup"], "ball to palm site", start["dist"], flush=True)
    base = dict(q_up=q, start=start, ema=0.12, contact="", vmax=REAL_V.tolist())
    soft, live = "", lively(0.7)
    jobs = [("max, default arm limit", dict(goal="max", vmax=[0.15] * 7)), ("max, half rated speed", dict(goal="max", vmax=(REAL_V / 2).tolist())),
            ("max, rated speed", dict(goal="max")), ("max, rated speed, fast fingers", dict(goal="max", ema=0.5))]
    for c, cn in ((soft, "default contact"), (live, "lively ball")):
        for e in (0.12, 0.5) if c == soft else (0.5,):
            for h in (0.1, 0.2, 0.4):
                jobs.append((f"catch {h} m, {cn}, ema {e}", dict(goal=h, contact=c, ema=e)))
    for dist in (0.25, 0.4):                         # from the palm to the wall's face
        for b in (False, True):
            jobs.append((f"wall {dist} m, {'one bounce on the table' if b else 'direct'}", dict(goal="wall", wall=dist, bounce=b, ema=0.5)))
    for name, kw in jobs:
        if only and only not in name:
            continue
        t0 = time.time()
        r = cem({**base, **kw}, procs, **{**(dict(seeds=3, iters=70) if kw["goal"] != "max" else {}), **quick})
        print(f"{name:42s} height {r['height']:.3f} air {r['air_s']:.2f} caught {r['caught']} off {r['caught_if_3pct_off']:.2f} "
              f"wall {r.get('t_wall')} table {r.get('t_table')} worked {r.get('worked')} palm {r['palm_up_speed']:.2f} m/s joint {r['joint_speed']:.2f} [{time.time() - t0:.0f} s]", flush=True)
        with open(out / "toss.jsonl", "a") as f:
            f.write(json.dumps(dict(name=name, goal=kw["goal"], wall=kw.get("wall"), bounce=kw.get("bounce"), ema=kw.get("ema", 0.12), contact=kw.get("contact", ""), **r)) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=("quick", "toss"), required=True)
    ap.add_argument("--out", default=".")
    ap.add_argument("--only", default="")
    ap.add_argument("--quick", action="store_true", help="a small search, to test the score")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.part == "quick":
        res = {f.__name__: f() for f in (speeds, closing, bounce, through)}
        (out / "quick.json").write_text(json.dumps(res, indent=1))
        for k, rows in res.items():
            print("==", k)
            for r in rows:
                print(json.dumps(r))
    else:
        toss(out, int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count())), a.only, dict(pop=160, iters=25, seeds=1) if a.quick else {})
