"""Bench against simulation: reads the measurements of bench/PROTOCOL.md (a bench JSON, format in
bench/bench_template.json), fits the simulation's parameters to them and runs the memo's gates.

Fitted per object:
  mu        from the slip pulls: median of (pull + m g) / (2 F)
  mu_spin   from the twist tests: median of slip torque / (2 F)            -> task.obj_torsion
  anchor k  from the twist stiffness (tools/anchortwist.py's pinch, bisection on k)  -> task.anchor
  springs   k, c, floss (spatula: k_bend, c_bend) from the squeeze curves, Nelder-Mead in log space on
            tools/soft_squeeze.py's rig at the bench's speed and depth                 -> task.soft_params
Gates (each test, after the fit):
  creep     the simulated frozen pinch slides < 0.1 mm/s
  slip      the simulated slip load within 15% of the bench's, at every press
  twist     slip torque and twist stiffness within 15%
  squeeze   force within 15% at every bench point above 10% of the peak; loop area and set within 25%

Simulation side: MuJoCo C, with the prototype anchors of tools/anchorpyr.py for slip and twist (they match the engine's
DK_ANCHOR to four digits: memo, 19 Dec), so this runs on a CPU.

  python tools/benchmatch.py BENCH.json OUT.json [--no_fit] [--objects tproll stressball spatula]
  python tools/benchmatch.py --example BENCH.json      # a synthetic bench from perturbed parameters (a self-test)
"""
import argparse
import json
import os
import sys
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

G = 9.81
FIT = {"tproll": ("k", "c", "floss"), "stressball": ("k", "c", "floss"), "spatula": ("k_bend", "c_bend")}
FIT_ETA = {"tproll": ("k", "eta", "c", "travel", "limit_tc", "limit_w"), "stressball": ("k", "eta", "c", "travel", "limit_tc", "limit_w")}    # --eta: the proportional friction loss
ZERO_START = {"eta": 0.3, "limit_w": 0.003, "k3": 1e6, "spoke_tc": 0.02}           # a fitted parameter whose default is 0 starts here (the fit is in log space)
MU_KEY = {"tproll": "mu", "stressball": "mu", "spatula": "mu_blade"}
# the fingers of the slip and twist rigs get the Sharpa fingertip's contact softness (assets/sharpa_left_hand.xml, class
# sharpa_collision); the object keeps MuJoCo's default, as the P2P objects do, and MuJoCo mixes the two
TIP_SOL = ' solref="0.005 1" solimp="0.5 0.99 0.0001"'
ENGINE = False   # --engine: the twist rig in the engine (else MuJoCo C with the prototype anchors)
SPIN_F0 = 0.0   # --spin_fn: the torsional friction's reference load (N): mu_spin x cbrt(f_n / SPIN_F0)
SPIN_KAPPA = 0.0   # --spin_kappa: the spin spring per newton of normal force (m/rad), fitted from the twist stiffness
TOL = dict(slip=0.05, twist=0.15, force=0.15, loop=0.25, set=0.25, creep_mm_s=0.1)


# ---------------------------------------------------------------- the simulated tests

def sim_slip(mu, presses, anchor):
    """Slip load (N) and hold creep (mm/s) per press: tools/anchorslip.py's pinch with the prototype anchors."""
    import anchorslip
    anchorslip.TIP_SOL = TIP_SOL
    rate = 2.0
    seconds = 2.0 + 1.5 * 2 * mu * max(presses) / rate
    out = anchorslip.run_mujoco("elliptic", list(presses), mu, 2.0, rate, seconds, anchor)
    return [dict(press_N=r["press"], load_N=r["slip_over_limit"] * 2 * mu * r["press"], creep_mm_s=r["creep_mm_s"])
            for r in out]


def sim_twist(mu, mu_spin, presses, anchor):
    """Slip torque (N m), twist stiffness (N m/rad) and twist creep per press: tools/anchortwist.py's pinch."""
    import anchortwist
    anchortwist.TIP_SOL = TIP_SOL
    anchortwist.SPIN_KAPPA = SPIN_KAPPA
    anchortwist.SPIN_F0 = SPIN_F0
    a = SimpleNamespace(press=list(presses), mu=mu, mu_spin=mu_spin, rate=0.01, t0=0.5, hold=2.0, slip_w=0.01)
    a.rate = max(2 * mu_spin * min(presses) / 8.0, 1e-4)      # the smallest pinch's limit in about 8 s (quasi-static)
    a.seconds = a.hold + 1.5 * 2 * mu_spin * max(presses) / a.rate
    if ENGINE:   # the engine's own anchors (DK_ANCHOR, DK_ANCHOR_SPIN set before its first build)
        import os
        os.environ.setdefault("DK_ANCHOR", repr(float(anchor)))
        os.environ.setdefault("DK_FFI_CMDBUF", "0")
        if SPIN_KAPPA > 0 or SPIN_F0 > 0:
            os.environ.setdefault("DK_ANCHOR_SPIN", f"{SPIN_KAPPA!r},{SPIN_F0!r}")
        a.grad = 0
        out = anchortwist.run_engine(a)
    else:
        if SPIN_F0 > 0:
            raise ValueError("benchmatch: load-dependent torsional friction is engine-only: pass --engine")
        out = anchortwist.run_mujoco(a, anchor)
    return [dict(press_N=r["press"], slip_torque_Nm=r.get("slip_torque"), stiffness_Nm_rad=r.get("twist_stiffness"),
                 creep_rad_s=r["twist_creep_rad_s"]) for r in out]


def sim_squeeze(kind, p, depth_mm, speed_mm_s):
    import soft_squeeze
    r = soft_squeeze.run(kind, p, depth_mm / 1e3, speed_mm_s / 1e3)
    if "error" in r:
        return None
    return dict(down=np.asarray(r["raw"]["down"]), up=np.asarray(r["raw"]["up"]))


# ---------------------------------------------------------------- curve measures

def _branch(xy):
    xy = np.asarray(xy, float)
    xy = xy[np.argsort(xy[:, 0])]
    return xy[:, 0], xy[:, 1]


def loop_area(down, up):
    """The hysteresis loop, mJ (N mm): work in on the way down less work back on the way up, over the common range."""
    xd, fd = _branch(down)
    xu, fu = _branch(up)
    hi = min(xd.max(), xu.max())
    x = np.linspace(0.0, hi, 200)
    return float(np.trapezoid(np.interp(x, xd, fd) - np.interp(x, xu, fu), x)) if hasattr(np, "trapezoid") else \
        float(np.sum(np.diff(x) * 0.5 * ((np.interp(x, xd, fd) - np.interp(x, xu, fu))[1:]
                                          + (np.interp(x, xd, fd) - np.interp(x, xu, fu))[:-1])))


def compare_squeeze(bench, sim):
    """Per bench point above 10% of the peak: the relative force error on its branch; the loop and set errors.
    A test with gate_mm takes only the loading branch up to gate_mm (the floor from the peak there), and its loop
    (which starts deeper) is reported, not gated (loop_gate False)."""
    errs = []
    gate = bench.get("gate_mm")
    down = [(x, f) for x, f in bench["down"] if gate is None or x <= gate + 1e-9]
    peak = max(max(f for _, f in down), 1e-9)
    for br in ("down", "up"):
        xs, fs = _branch(sim[br])
        if br == "up" and (bench.get("up_gate") is False or gate is not None):   # no unloading gate: its loop only
            continue
        for x, f in (down if br == "down" else bench.get(br, [])):
            if f >= 0.1 * peak and x <= xs.max() + 1e-9:
                errs.append((float(np.interp(x, xs, fs)) - f) / f)
    lb = loop_area(bench["down"], bench["up"]) if bench.get("up") else None
    ls = loop_area(sim["down"], sim["up"])
    out = dict(force_err=errs, force_err_max=float(np.max(np.abs(errs))) if errs else None,
               loop_bench_mJ=lb, loop_sim_mJ=ls,
               loop_err=(ls - lb) / lb if lb else None, loop_gate=gate is None)
    return out


# ---------------------------------------------------------------- fitting

def nelder_mead(f, x0, step=0.3, iters=40):
    n = len(x0)
    pts = [np.asarray(x0, float)] + [np.asarray(x0, float) + step * np.eye(n)[i] for i in range(n)]
    val = [f(p) for p in pts]
    for _ in range(iters):
        o = np.argsort(val)
        pts, val = [pts[i] for i in o], [val[i] for i in o]
        c = np.mean(pts[:-1], axis=0)
        xr = c + (c - pts[-1]); fr = f(xr)
        if fr < val[0]:
            xe = c + 2 * (c - pts[-1]); fe = f(xe)
            pts[-1], val[-1] = (xe, fe) if fe < fr else (xr, fr)
        elif fr < val[-2]:
            pts[-1], val[-1] = xr, fr
        else:
            xc = c + 0.5 * (pts[-1] - c); fc = f(xc)
            if fc < val[-1]:
                pts[-1], val[-1] = xc, fc
            else:
                pts = [pts[0]] + [pts[0] + 0.5 * (q - pts[0]) for q in pts[1:]]
                val = [val[0]] + [f(q) for q in pts[1:]]
    i = int(np.argmin(val))
    return pts[i], val[i]


SOFT_START = {}
USE_ETA = False
FIT_NAMES = {}
CAP = {}
MINIMAX = False


def fit_springs(kind, base, tests, iters):
    names = FIT_NAMES.get(kind) or (FIT_ETA if USE_ETA else FIT).get(kind, FIT[kind])
    x0 = np.log([base[k] or ZERO_START.get(k, 1e-3) for k in names])

    def params(x):
        p = dict(base)
        for k, v in zip(names, np.exp(x)):
            p[k] = min(float(v), CAP.get(k, np.inf))
        return p

    def cost(x):
        p = params(x)
        tot = 0.0
        for t in tests:
            sim = sim_squeeze(kind, p, max(d for d, _ in t["down"]), t["speed_mm_s"])
            if sim is None:
                return 1e9
            c = compare_squeeze(t, sim)
            fe = np.asarray(c["force_err"]) if c["force_err"] else np.ones(1)
            tot += float(np.mean(fe ** 2))
            if MINIMAX:     # the gates take the worst point: weigh it, and the loop against its own tolerance
                tot += float(np.max(fe ** 2) / TOL["force"] ** 2)
                if c["loop_err"] is not None and not c["loop_gate"]:     # reported only: a light pull
                    tot += 0.25 * c["loop_err"] ** 2
                elif c["loop_err"] is not None:
                    tot += c["loop_err"] ** 2 / TOL["loop"] ** 2
            elif c["loop_err"] is not None:
                tot += 0.25 * c["loop_err"] ** 2
        return tot

    x, v = nelder_mead(cost, x0, iters=iters)
    return params(x), v


def fit_anchor(mu, mu_spin, twist):
    """The anchor k whose simulated twist stiffness matches the bench's median (bisection in log k on [0.5, 80])."""
    want = [t for t in twist if t.get("stiffness_Nm_rad")]
    if not want:
        return None
    target = float(np.median([t["stiffness_Nm_rad"] for t in want]))
    presses = sorted({t["press_N"] for t in want})
    lo, hi = np.log(0.5), np.log(80.0)

    def stiff(lk):
        s = [r["stiffness_Nm_rad"] for r in sim_twist(mu, mu_spin, presses, float(np.exp(lk))) if r["stiffness_Nm_rad"]]
        return float(np.median(s)) if s else 0.0
    for _ in range(12):
        mid = 0.5 * (lo + hi)
        if stiff(mid) < target:
            lo = mid
        else:
            hi = mid
    return float(np.exp(0.5 * (lo + hi)))


# ---------------------------------------------------------------- the run

def run(bench, objects, do_fit, iters, anchor_default, spin_mode=False):
    from handplay import soft_objects
    report = dict(gates=[], fitted={})
    for kind in objects:
        ob = bench["objects"].get(kind)
        if not ob:
            report["gates"].append(dict(object=kind, gate="all", status="no bench data"))
            continue
        m = ob.get("mass_kg") or soft_objects.DEFAULTS[kind]["mass"]
        fit = dict(object=kind)
        slip = [s for s in ob.get("slip", []) if s.get("press_N") and s.get("pull_N")]
        mu = float(np.median([(s["pull_N"] + m * G) / (2 * s["press_N"]) for s in slip])) if slip else \
            soft_objects.DEFAULTS[kind][MU_KEY[kind]]
        fit["mu"] = mu
        twist = [t for t in ob.get("twist", []) if t.get("press_N") and t.get("slip_torque_Nm")]
        ms_ = [t["slip_torque_Nm"] / (2 * t["press_N"]) for t in twist]
        # one torsional coefficient for every load: the value with the same relative error at the smallest and the
        # largest (a soft fingertip's patch grows with load, so the bench's ratio does too)
        mu_spin = float(2 * min(ms_) * max(ms_) / (min(ms_) + max(ms_))) if twist else None
        fit["mu_spin"] = mu_spin
        global SPIN_KAPPA, SPIN_F0
        if spin_mode and twist:   # load-dependent torsion: mu_spin at the median pinch, scaled by cbrt(f_n / f0)
            SPIN_F0 = float(np.median([t["press_N"] for t in twist]))
            mu_spin = float(np.median([t["slip_torque_Nm"] / (2 * t["press_N"]) / np.cbrt(t["press_N"] / SPIN_F0)
                                       for t in twist]))
            fit["mu_spin"], fit["spin_f0_N"] = mu_spin, SPIN_F0
        if spin_mode and twist and any(t.get("stiffness_Nm_rad") for t in twist):
            # the twist stiffness per newton of pinch: two fingers in parallel, each kappa x its normal force
            SPIN_KAPPA = float(np.median([t["stiffness_Nm_rad"] / (2 * t["press_N"]) for t in twist
                                          if t.get("stiffness_Nm_rad")]))
            fit["spin_kappa_m"] = SPIN_KAPPA
        k = fit_anchor(mu, mu_spin, twist) if (do_fit and mu_spin and not spin_mode) else None
        fit["anchor_k_from_twist"] = k
        k_use = k if k else anchor_default
        fit["anchor_k_used"] = k_use
        # slip and creep
        if slip:
            sims = sim_slip(mu, sorted({s["press_N"] for s in slip}), k_use)
            by = {round(r["press_N"], 6): r for r in sims}
            for s in slip:
                r = by[round(s["press_N"], 6)]
                lb = s["pull_N"] + m * G
                e = (r["load_N"] - lb) / lb
                report["gates"].append(dict(object=kind, gate="slip", press_N=s["press_N"], bench_N=round(lb, 4),
                                            sim_N=round(r["load_N"], 4), err=round(e, 4),
                                            status="pass" if abs(e) <= TOL["slip"] else "FAIL"))
            for r in sims:
                report["gates"].append(dict(object=kind, gate="creep", press_N=r["press_N"], sim_mm_s=r["creep_mm_s"],
                                            status="pass" if abs(r["creep_mm_s"]) < TOL["creep_mm_s"] else "FAIL"))
        for c in ob.get("creep", []):
            report["gates"].append(dict(object=kind, gate="creep (bench)", press_N=c["press_N"],
                                        bench_mm_s=c["slide_mm"] / c["seconds"], status="info"))
        # twist
        if twist and mu_spin:
            sims = {round(r["press_N"], 6): r for r in sim_twist(mu, mu_spin, sorted({t["press_N"] for t in twist}), k_use)}
            for t in twist:
                r = sims[round(t["press_N"], 6)]
                for key in ("slip_torque_Nm", "stiffness_Nm_rad"):
                    if t.get(key) and r.get(key):
                        e = (r[key] - t[key]) / t[key]
                        report["gates"].append(dict(object=kind, gate=f"twist {key}", press_N=t["press_N"],
                                                    bench=t[key], sim=round(r[key], 6), err=round(e, 4),
                                                    status="pass" if abs(e) <= TOL["twist"] else "FAIL"))
        # squeeze
        tests = [t for t in ob.get("squeeze", []) if len(t.get("down", [])) >= 2]
        p = soft_objects.params(kind, SOFT_START.get(kind, ""))
        p[MU_KEY[kind]] = mu
        if tests and do_fit:
            p, cost = fit_springs(kind, p, tests, iters)
            fit["squeeze_cost"] = cost
        fit["soft_params"] = {x: round(p[x], 6) for x in dict.fromkeys(
            FIT[kind] + (FIT_ETA if USE_ETA else FIT).get(kind, ()) + tuple(FIT_NAMES.get(kind, ())) + (MU_KEY[kind],))}
        for t in tests:
            sim = sim_squeeze(kind, p, max(d for d, _ in t["down"]), t["speed_mm_s"])
            if sim is None:
                report["gates"].append(dict(object=kind, gate="squeeze", status="FAIL", why="no contact in the rig"))
                continue
            c = compare_squeeze(t, sim)
            fm = c["force_err_max"]
            report.setdefault("curves", []).append(dict(object=kind, speed_mm_s=t["speed_mm_s"], **{
                br: [[x, f, round(float(np.interp(x, *_branch(sim[br]))), 4)] for x, f in t.get(br, [])]
                for br in ("down", "up")}))
            report["gates"].append(dict(object=kind, gate="squeeze force", speed_mm_s=t["speed_mm_s"],
                                        to_mm=t.get("gate_mm"), err_max=round(fm, 4) if fm is not None else None,
                                        status="pass" if fm is not None and fm <= TOL["force"] else "FAIL"))
            if c["loop_err"] is not None:
                report["gates"].append(dict(object=kind, gate="squeeze loop", speed_mm_s=t["speed_mm_s"],
                                            bench_mJ=round(c["loop_bench_mJ"], 4), sim_mJ=round(c["loop_sim_mJ"], 4),
                                            err=round(c["loop_err"], 4),
                                            status=("pass" if abs(c["loop_err"]) <= TOL["loop"] else "FAIL")
                                            if c["loop_gate"] else "info"))
            if t.get("set_mm") is not None:
                import soft_squeeze
                rr = soft_squeeze.run(kind, p, max(d for d, _ in t["down"]) / 1e3, t["speed_mm_s"] / 1e3)
                sb, ss = t["set_mm"], rr["set_mm"]
                e = (ss - sb) / max(abs(sb), 0.2)               # relative, with a 0.2 mm floor on a near-zero set
                report["gates"].append(dict(object=kind, gate="squeeze set", speed_mm_s=t["speed_mm_s"],
                                            bench_mm=sb, sim_mm=ss, err=round(e, 4),
                                            status="pass" if abs(e) <= TOL["set"] else "FAIL"))
        report["fitted"][kind] = fit
    return report


def example(path):
    """A synthetic bench: the simulation at perturbed parameters, sampled like the protocol's tests."""
    from handplay import soft_objects
    true = dict(anchor=4.0, objects={})
    bench = dict(synthetic=True, note="made by benchmatch.py --example from known parameters (see 'truth')",
                 objects={})
    for kind, mu, mus, scale in (("tproll", 0.7, 0.004, (1.4, 0.7, 1.3)), ("stressball", 0.9, 0.003, (0.7, 1.5, 1.2)),
                                 ("spatula", 1.1, 0.002, (1.5, 0.8))):
        p = soft_objects.params(kind)
        for k, s in zip(FIT[kind], scale):
            p[k] *= s
        p[MU_KEY[kind]] = mu
        m = p["mass"]
        presses = [1.0, 2.0, 4.0]
        slip = [dict(press_N=r["press_N"], pull_N=round(r["load_N"] - m * G, 4))
                for r in sim_slip(mu, presses, true["anchor"])]
        slip = [s for s in slip if s["pull_N"] > 0]
        tw = [dict(press_N=r["press_N"], slip_torque_Nm=r["slip_torque_Nm"], stiffness_Nm_rad=r["stiffness_Nm_rad"])
              for r in sim_twist(mu, mus, presses, true["anchor"])]
        sq = []
        depth = 12.0 if kind != "spatula" else 15.0
        if kind == "stressball":
            depth = 10.0
        for sp in (10.0, 2.0):
            import soft_squeeze
            r = soft_squeeze.run(kind, p, depth / 1e3, sp / 1e3)
            xs = np.linspace(1.0, depth, 8)
            xd, fd = _branch(r["raw"]["down"])
            xu, fu = _branch(r["raw"]["up"])
            sq.append(dict(speed_mm_s=sp, down=[[round(x, 3), round(float(np.interp(x, xd, fd)), 4)] for x in xs],
                           up=[[round(x, 3), round(float(np.interp(x, xu, fu)), 4)] for x in xs[::-1]],
                           set_mm=r["set_mm"]))
        bench["objects"][kind] = dict(mass_kg=m, slip=slip, twist=tw, squeeze=sq,
                                      creep=[dict(press_N=2.0, pull_N=0.5 * slip[0]["pull_N"] if slip else 0.1,
                                                  slide_mm=0.0, seconds=10.0)])
        true["objects"][kind] = dict(mu=mu, mu_spin=mus, **{k: p[k] for k in FIT[kind]})
    bench["truth"] = true
    json.dump(bench, open(path, "w"), indent=1)
    print("EXAMPLE", path, json.dumps(true))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bench")
    ap.add_argument("out", nargs="?")
    ap.add_argument("--objects", nargs="+", default=["tproll", "stressball"])
    ap.add_argument("--no_fit", action="store_true", help="check the current parameters, fit nothing")
    ap.add_argument("--iters", type=int, default=40, help="Nelder-Mead iterations per object")
    ap.add_argument("--anchor", type=float, default=3.0, help="task.anchor when the bench has no twist stiffness")
    ap.add_argument("--engine", action="store_true", help="the twist rig in the engine (needed for --spin_fn's "
                    "load-dependent torsional friction); one object per process (the anchors are built in)")
    ap.add_argument("--spin_fn", action="store_true", help="the spin spring proportional to the normal force "
                    "(anchorpyr spin_kappa), kappa fitted from the twist stiffness; the tangential anchor stays --anchor")
    ap.add_argument("--example", action="store_true", help="write a synthetic bench to BENCH and stop")
    ap.add_argument("--eta", action="store_true", help="fit the proportional friction loss eta (roll, ball) with k "
                    "and c in place of floss")
    ap.add_argument("--obj_contact", default="", help="SOLIMP[;SOLREF] of the object's contacts in the squeeze rig "
                    "(P2P: task.obj_solimp, task.obj_solref), e.g. 0.95,0.99,0.001;0.004,1")
    ap.add_argument("--minimax", action="store_true", help="the fit cost weighs each test's worst force point and "
                    "its loop by their gate tolerances")
    ap.add_argument("--cap", nargs="*", default=[], help="name=max: an upper bound on a fitted parameter")
    ap.add_argument("--fit", nargs="*", default=[], help="KIND:name,name,... the parameters to fit (over --eta's "
                    "and the default lists)")
    ap.add_argument("--start", nargs="*", default=[], help="KIND:name=value,... the springs to start the fit from "
                    "(or to check, with --no_fit) in place of soft_objects.DEFAULTS")
    ap.add_argument("--timestep", type=float, default=0.002, help="the squeeze rig's step (P2P: 1/150 s; soft springs "
                    "with k3 or eta are implicit there, as the engine's DK_SOFT_JOINT)")
    ap.add_argument("--ball_face_up", action="store_true", help="the squeeze rig rests the stress ball on an "
                    "icosahedron face (its stable rest) instead of an edge")
    ap.add_argument("--ball_hold", action="store_true", help="the squeeze rig holds the ball to a vertical slide")
    a = ap.parse_args()
    for s in a.start:
        k, v = s.split(":", 1)
        SOFT_START[k] = v
    global USE_ETA, MINIMAX
    USE_ETA, MINIMAX = a.eta, a.minimax
    import soft_squeeze
    if a.obj_contact:
        soft_squeeze.OBJ_CONTACT = a.obj_contact
    soft_squeeze.TIMESTEP = a.timestep
    soft_squeeze.BALL_FACE_UP, soft_squeeze.BALL_HOLD = a.ball_face_up, a.ball_hold
    for s in a.cap:
        k, v = s.split("=")
        CAP[k] = float(v)
    for s in a.fit:
        k, v = s.split(":", 1)
        FIT_NAMES[k] = tuple(v.split(","))
    if a.example:
        example(a.bench)
        return
    bench = json.load(open(a.bench))
    global ENGINE
    ENGINE = a.engine
    rep = run(bench, a.objects, not a.no_fit, a.iters, a.anchor, a.spin_fn)
    for g in rep["gates"]:
        print("GATE", json.dumps(g))
    for kind, f in rep["fitted"].items():
        sp = ",".join(f"{k}={v:g}" for k, v in f["soft_params"].items())
        print("FIT", kind, json.dumps(f))
        print(f"SET {kind}: --set task.soft={kind} task.soft_params={sp}"
              + (f" task.obj_condim=4 task.obj_torsion={f['mu_spin']:.5g}" if f.get("mu_spin") else "")
              + f" task.cone=elliptic task.anchor={f['anchor_k_used']:.3g}")
    n = [g for g in rep["gates"] if g["status"] in ("pass", "FAIL")]
    print(f"GATES {sum(g['status'] == 'pass' for g in n)}/{len(n)} pass")
    if "truth" in bench:
        print("TRUTH", json.dumps(bench["truth"]))
    if a.out:
        json.dump(rep, open(a.out, "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
