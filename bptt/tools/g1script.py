"""The G1 two-hand tasks shown before any training, as a Physical Analysis clip folder (MuJoCo C, a login node):

  python tools/g1script.py --reach out/reach_main.npz --out out/clips [--per_kind 3]

Recording "attempts": per object kind, scripted grasps of pool objects with both hands and with one (the other arm
parked out of the way): damped least squares on each arm's palm site, finger targets from open to closed
(handplay.bimanual.ik, finger_targets), the servo targets rate-limited, 50 Hz control. Two hands:
- ball and bigbox: the palms on its left and right (for a box, the faces most along y), squeezing 1.2-1.5 cm in, then a
  12 cm lift;
- bar: each hand wraps one end from above (the object under the finger bases), then a 10 cm lift;
- tool: a handover. The hand that reaches the tool picks it from above, lifts it and brings it to the middle of the
  table, the other hand grasps its other end, the first lets go, and the second carries it to a goal in its own zone.
One hand: the palm on top of the ball or box, or wrapping the bar at its middle, fingers closed, then the lift; for a tool, the pick and
the carry to the same goal, which that arm cannot reach.
An attempt counts (ok) when the object ends at least 3 cm above where it lay, still held (tool: within 5 cm of the
goal).

Recording "chains": per kind, goal chains of handplay.g1goals (as tools/g1goals.py draws them) replayed with the object
moved from goal to goal (no physics), the robot at home, the table coloured by reach zone at 15 cm (blue: left hand
only, orange: right only, green: both, grey: neither)."""
import argparse
import json
import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import g1check  # noqa: E402
import g1goals as g1goals_tool  # noqa: E402
from handplay import bimanual, g1, g1goals as gg, scene, two_hand_objects as tho  # noqa: E402

DT = 0.02
EY, EZ = np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0])
PARK = {"left": [-0.08, 0.42, 0.30], "right": [-0.08, -0.42, 0.30]}
_PD = {}


def palm_down(side):
    if side not in _PD:
        _PD[side] = g1.palm_down(side)
    return _PD[side]


def palm_R(side, n, f):
    """The palm site's orientation with the palm facing n and the fingers pointing along f (made orthogonal to n)."""
    n = np.asarray(n, float) / np.linalg.norm(n)
    f = np.asarray(f, float) - np.dot(f, n) * n
    f /= np.linalg.norm(f)
    Q = np.column_stack([f, np.cross(-n, f), -n])        # palm down (n = -z, fingers +x) -> (n, f)
    return Q @ palm_down(side)


def obj_pose(m, d):
    b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "obj")
    return d.xpos[b].copy(), d.xmat[b].reshape(3, 3).copy()


class Hand:
    """One arm's script: phases (duration s, target(c, R, palm) -> (pos, n, f) or None to hold, finger fraction). A
    phase's target is taken from the object pose at its start and approached linearly over the phase."""

    def __init__(self, m, side, phases):
        self.m, self.side, self.phases = m, side, phases
        jid = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in g1.arm_joints(side)]
        self.dofs = [int(m.jnt_dofadr[j]) for j in jid]
        self.acts = np.array([next(i for i in range(m.nu) if m.actuator_trntype[i] == mujoco.mjtTrn.mjTRN_JOINT
                                   and m.actuator_trnid[i, 0] == j) for j in jid])
        self.site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, g1.palm_site(side))
        self.k, self.t0, self.start, self.goal, self.fsign = -1, 0.0, None, None, None
        self.d2 = mujoco.MjData(m)

    def pick_sign(self, d, ctrl, g_plus, g_minus):
        """+1 or -1: the first targeted phase's two versions (fingers one way or the other, the palm moved to match),
        whichever the arm reaches better (the G1's wrist yaw has a short range, so one of the two is often out of
        reach). Kept for the rest of the script."""
        err = []
        for pos, n, f in (g_plus, g_minus):
            pos = np.asarray(pos, float)
            R = palm_R(self.side, n, f)
            q = bimanual.ik(self.m, d, self.dofs, self.site, np.asarray(pos), R, iters=40, q0=ctrl[self.acts])
            self.d2.qpos[:] = d.qpos
            self.d2.qpos[[self.m.jnt_qposadr[self.m.dof_jntid[v]] for v in self.dofs]] = q
            mujoco.mj_kinematics(self.m, self.d2)
            Rs = self.d2.site_xmat[self.site].reshape(3, 3)
            ang = np.arccos(np.clip((np.trace(R @ Rs.T) - 1) / 2, -1, 1))
            err.append(np.linalg.norm(self.d2.site_xpos[self.site] - pos) + 0.05 * ang)
        return 1.0 if err[0] <= err[1] else -1.0

    def step(self, t, d, ctrl, rate=0.06):
        ends = np.cumsum([p[0] for p in self.phases])
        k = int(np.searchsorted(ends, t, side="right"))
        if k >= len(self.phases):
            k = len(self.phases) - 1
        dur, fn, frac = self.phases[k]
        if k != self.k:
            self.k, self.t0 = k, (ends[k - 1] if k > 0 else 0.0)
            self.start = d.site_xpos[self.site].copy()
            c, R = obj_pose(self.m, d)
            sg = self.fsign or 1.0
            if fn is not None and self.fsign is None:
                gp, gm = fn(c, R, self.start, 1.0), fn(c, R, self.start, -1.0)
                if not (np.allclose(gp[0], gm[0]) and np.allclose(gp[2], gm[2])):   # the first phase it matters
                    self.fsign = sg = self.pick_sign(d, ctrl, gp, gm)
            self.goal = fn(c, R, self.start, sg) if fn is not None else None
        if self.goal is not None:
            pos, n, f = self.goal
            s = np.clip((t - self.t0) / max(dur, 1e-6), 0, 1)
            s = s * s * (3 - 2 * s)
            tgt = self.start + s * (np.asarray(pos) - self.start)
            q = bimanual.ik(self.m, d, self.dofs, self.site, tgt, palm_R(self.side, n, f), q0=ctrl[self.acts])
            ctrl[self.acts] = ctrl[self.acts] + np.clip(q - ctrl[self.acts], -rate, rate)
        prefix = g1.hand_prefix(self.side)
        for i, v in bimanual.finger_targets(self.m, prefix, frac).items():
            ctrl[i] = v


def park(side, dur=0.8):
    return (dur, lambda c, R, p, sg=1.0: (PARK[side], [0, 0, -1], [1, 0, 0]), 0.0)


def hold(dur, frac):
    return (dur, None, frac)


def squeeze_two(c_fn, n_fn, f_fn, top_fn, pre=0.08, inn=0.03, lift=0.12, frac=0.0):
    """Phases of both hands for a squeeze: the palms at c_fn(c, R) +- (h + pre) n facing in, then (h - inn), then the
    lift. n_fn(c, R) -> (unit n towards the left palm, h): the half size along n."""
    out = {}
    for side, s in (("left", 1.0), ("right", -1.0)):
        def at(gap, up=0.0, s=s, over=False):
            def fn(c, R, p, sg=1.0):
                n, h = n_fn(c, R)
                q = c_fn(c, R) + s * (h + gap) * n + up * EZ
                if over:                                # high above: 12 cm over the object's top
                    q[2] = c[2] + top_fn(c, R) + 0.12
                return q, -s * n, sg * f_fn(c, R, n)
            return fn
        # the lift keeps the squeeze: its target is the squeeze target raised (the palm stops short of it on contact)
        out[side] = [(1.0, at(pre, over=True), 0.1), (0.8, at(pre), 0.1), (0.9, at(-inn), frac),
                     (0.4, at(-inn - 0.004), frac), (1.4, at(-inn - 0.004, up=lift), frac), hold(1.2, frac)]
    return out


def top_one(h_fn, lift=0.12):
    """One hand on top: above, down onto the top, fingers closing, the lift."""
    def at(gap):
        return lambda c, R, p, sg=1.0: (c + (h_fn(c, R) + gap) * EZ, [0, 0, -1], [1, 0, 0])
    def up(c, R, p, sg=1.0):
        return c + (h_fn(c, R) - 0.006 + lift) * EZ, [0, 0, -1], [1, 0, 0]
    return [(1.0, at(0.15), 0.0), (0.8, at(0.06), 0.0), (0.9, at(-0.006), 0.0), (0.6, None, 1.0), (1.4, up, 1.0),
            hold(1.2, 1.0)]


def across(R):
    """Fingers across the object's x axis, horizontal, pointing away from the robot."""
    f = np.cross(EZ, R[:, 0])
    if np.linalg.norm(f) < 1e-6:
        f = np.array([1.0, 0, 0])
    return f if f[0] >= 0 else -f


FLAT = -0.5            # finger fraction of the approach: knuckles straight, thumb out of the way (clipped to range)
UNDER = 0.04           # the object under the finger bases: the palm site this far back along the fingers


def top_grip(off_fn, up, lift=0.12, frac=1.0):
    """One hand's phases for a grip from above at the point off_fn(c, R) along the object's x axis: high above, 6 cm
    above, the palm `up` over the axis with the object under the finger bases (UNDER), the fingers closing, the lift
    (from the grip target, so the palm keeps its hold)."""
    def at(h, extra=0.0):
        def fn(c, R, p, sg=1.0):
            f = sg * across(R)
            return c + off_fn(c, R) * R[:, 0] - UNDER * f + (h + extra) * EZ, [0, 0, -1], f
        return fn
    return [(1.0, at(up, 0.15), FLAT), (0.8, at(up, 0.06), FLAT), (0.8, at(up), FLAT), (0.8, at(up - 0.004), frac),
            (1.4, at(up - 0.004, lift), frac), hold(1.2, frac)]


def box_axis(c, R):
    """The box axis most along world y, signed towards +y, and the half size along it (needs the box's half extents:
    set by the caller through box_axis.size)."""
    k = int(np.argmax(np.abs(R[1])))
    n = R[:, k] * np.sign(R[1, k])
    return n, float(box_axis.size[k])


def fwd(c, R, n):
    return np.array([1.0, 0, 0]) if abs(n[0]) < 0.9 else np.array([0, 0, 1.0])


def plans(kind, P, k, mode, goal=None, first=None):
    """{side: phases} for object k of the pool."""
    K = tho.KINDS
    if kind == K.index("ball"):
        r = float(P["cyl_size"][k][0])
        if mode == "two":
            return squeeze_two(lambda c, R: c + 0.01 * EZ, lambda c, R: (EY, r), fwd, lambda c, R: r)
        return {"left": top_one(lambda c, R: r), "right": [park("right")]}
    if kind == K.index("bigbox"):
        box_axis.size = P["box"][k]
        top = lambda c, R: float(np.abs(R[2]) @ P["box"][k])
        if mode == "two":
            return squeeze_two(lambda c, R: c, box_axis, fwd, top)
        return {"left": top_one(top), "right": [park("right")]}
    if kind == K.index("bar"):
        hl, hz = float(P["box"][k][0]), float(P["box"][k][2])
        if mode == "two":                             # each hand wraps one end from above (the left the end at +y)
            return {side: top_grip(lambda c, R, s=s: s * np.sign(R[1, 0] or 1.0) * gg.BAR_GRIP * hl, hz + 0.006,
                                   lift=0.10)
                    for side, s in (("left", 1.0), ("right", -1.0))}
        return {"left": top_grip(lambda c, R: 0.0, hz + 0.006, lift=0.10), "right": [park("right")]}
    # tool: pick by hand A (first), handover to B, carry to goal (in B's zone). The handover goes through the middle of
    # the table, which both hands reach: A sets the tool down there and lets go, B picks it up with the same grip.
    hl = float(P["cyl_size"][k][1] if P["cyl"][k] else P["box"][k][0])
    A = first
    B = "right" if A == "left" else "left"
    st = {"left": {}, "right": {}}

    def grasp(hand, up):
        def fn(c, R, p, sg=1.0):
            f = sg * across(R)
            st[hand]["f_tool"] = R.T @ f
            st[hand].setdefault("z0", float(c[2]))
            return c - 0.35 * hl * R[:, 0] - UNDER * f + up * EZ, [0, 0, -1], f
        return fn

    def f_now(hand, R):
        f = R @ st[hand]["f_tool"]
        f[2] = 0.0
        return f / max(np.linalg.norm(f), 1e-9)

    def lift(hand, dz):
        return lambda c, R, p, sg=1.0: (p + dz * EZ, [0, 0, -1], f_now(hand, R))

    def carry_to(hand, target, z_of=None):
        def fn(c, R, p, sg=1.0):
            t = np.array(target, float)
            if z_of is not None:
                t[2] = st[hand]["z0"] + z_of
            return p + (t - c), [0, 0, -1], f_now(hand, R)
        return fn

    M = (0.0, 0.0, 0.0)                    # the middle of the table: both hands reach it
    tA = [(1.0, grasp(A, 0.15), FLAT), (0.8, grasp(A, 0.06), FLAT), (0.8, grasp(A, 0.022), FLAT), (0.8, None, 1.0),
          (1.0, lift(A, 0.12), 1.0)]
    if mode == "one":                      # the other arm parked: the same pick, then the carry to B's goal
        tA += [(3.5, carry_to(A, goal), 1.0), hold(1.5, 1.0)]
        return {A: tA, B: [park(B), hold(8.0, 0.0)]}
    tA += [(3.0, carry_to(A, M, 0.10), 1.0), (1.0, carry_to(A, M, 0.004), 1.0), hold(0.5, 0.0),
           (0.8, lift(A, 0.12), 0.0), park(A, 1.0), hold(6.0, 0.0)]
    t_wait = sum(x[0] for x in tA[:-2])
    tB = [park(B, t_wait), (1.0, grasp(B, 0.15), FLAT), (0.8, grasp(B, 0.06), FLAT), (0.8, grasp(B, 0.022), FLAT),
          (0.8, None, 1.0), (1.0, lift(B, 0.12), 1.0), (3.0, carry_to(B, goal), 1.0), hold(1.5, 1.0)]
    return {A: tA, B: tB}


def tool_start(reach, P, k, rng, tries=400):
    """(pos, R, side) for a scripted tool pick: lying roughly crosswise (axis within 25 degrees of y) where at 15 cm only one hand reaches (its own
    zone, its grip (0.35 of the handle's half length from the centre) reached by that hand palm down 2 and 6 cm above,
    and its handle pointing back toward that hand (handplay.g1goals.handle_ok).
    The sampler's starts (tools/g1goals.py) also take tools at the edge of the reach, where the scripted grip, whose
    yaw is fixed by the tool's, often stops short."""
    hl = float(P["cyl_size"][k][1] if P["cyl"][k] else P["box"][k][0])
    down = np.array([[0, 0, -1.0]])
    for _ in range(tries):
        side = "left" if rng.rand() < 0.5 else "right"
        sy = 1.0 if side == "left" else -1.0
        R = g1goals_tool.yaw_R(np.pi / 2 + rng.uniform(-0.45, 0.45) + (np.pi if rng.rand() < 0.5 else 0.0))
        c = np.array([rng.uniform(-0.08, 0.08), sy * rng.uniform(0.20, 0.40), float(P["rest_z"][k])])
        grip = c - 0.35 * hl * R[:, 0]
        if abs(grip[1]) > g1.TABLE["half_y"] - 0.05 or reach.zone(np.array([[c[0], c[1], 0.15]]))[0] != (1 if side == "left" else 2):
            continue
        if not gg.handle_ok(side, grip[None], R[None], np.array([float(P["head_on"][k])]))[0]:
            continue                      # the handle points back toward the hand (as every goal's)
        if all(reach.ok(side, (grip + [0, 0, dz])[None], down)[0] for dz in (0.02, 0.06)):
            return c, R, side
    raise RuntimeError(f"no tool start for object {k}")


def own_zone_goal(reach, side, z=0.15):
    """A goal for the tool's centre that only `side`'s hand reaches (palm facing down, DEX directions), the one
    nearest (0, +-0.36, z)."""
    sy = 1.0 if side == "left" else -1.0
    xs, ys = np.meshgrid(np.arange(-0.12, 0.121, 0.01), sy * np.arange(0.20, 0.481, 0.01), indexing="ij")
    pts = np.stack([xs.ravel(), ys.ravel(), np.full(xs.size, z)], 1)
    zone = reach.zone(pts)
    own = pts[zone == (1 if side == "left" else 2)]
    return own[np.argmin(np.linalg.norm(own - [0.0, sy * 0.36, z], axis=1))]


def obj_glb(mk, ghost=False):
    import physical_analysis as pa
    """The episode's own geoms: the object (and its ghost at the goal) from model mk."""
    ob = pa.Builder()
    ob.add_body("obj")
    b = mujoco.mj_name2id(mk, mujoco.mjtObj.mjOBJ_BODY, "obj")
    for g in range(mk.ngeom):
        if mk.geom_bodyid[g] != b or mk.geom_contype[g] == 0 or not np.any(mk.geom_size[g] > 0):
            continue
        args = (int(mk.geom_type[g]), mk.geom_size[g], mk.geom_pos[g], mk.geom_quat[g])
        ob.add_geom(0, *args, rgba=mk.geom_rgba[g], name=mk.geom(g).name)
        if ghost:
            ob.add_geom(-1, *args, rgba=(0.2, 0.75, 0.35, 0.35), name=mk.geom(g).name + "_goal")
    return ob


def zone_tiles(reach, z=0.15):
    """Flat boxes on the table top, one per run of equal zone along y in each 2 cm row of x."""
    xs = reach.lo[0] + reach.vox * (np.arange(reach.shape[0]) + 0.5)
    ys = reach.lo[1] + reach.vox * (np.arange(reach.shape[1]) + 0.5)
    hx, hy = g1.TABLE["half_x"], g1.TABLE["half_y"]
    col = {0: (0.6, 0.6, 0.6, 0.55), 1: (0.25, 0.45, 0.95, 0.55), 2: (0.95, 0.55, 0.15, 0.55), 3: (0.3, 0.75, 0.35, 0.55)}
    tiles = []
    for ix, x in enumerate(xs):
        if abs(x) > hx:
            continue
        iy = np.flatnonzero(np.abs(ys) <= hy)
        zz = reach.zone(np.stack([np.full(len(iy), x), ys[iy], np.full(len(iy), z)], 1))
        s = 0
        for j in range(1, len(iy) + 1):
            if j == len(iy) or zz[j] != zz[s]:
                y0, y1 = ys[iy[s]] - reach.vox / 2, ys[iy[j - 1]] + reach.vox / 2
                tiles.append(((x, (y0 + y1) / 2), (reach.vox / 2, (y1 - y0) / 2), col[int(zz[s])]))
                s = j
    return tiles


def main():
    import physical_analysis as pa                    # (here: tools/g1envcheck.py imports the plans without it)
    from physical_analysis import sources
    ap = argparse.ArgumentParser()
    ap.add_argument("--reach", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--per_kind", type=int, default=3)
    ap.add_argument("--chains", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--kinds", default="ball,bigbox,tool")
    ap.add_argument("--trace", default="", help="an attempt's name (tool_7_two): print its state every 0.3 s")
    a = ap.parse_args()
    reach = gg.Reach(a.reach)
    P = tho.pool()
    S = gg.sizes(P)
    xml, m = g1check.make(P)
    rng = np.random.RandomState(a.seed)
    idx = pa.Index(a.out)
    ob_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "obj")
    keep = lambda g: m.geom_bodyid[g] != ob_id
    b, ex = pa.scene_from_mujoco(m, keep=keep, object_body="obj")
    rec = idx.recording("attempts", "Two hands vs one", scene=idx.add_scene(b.glb(ex)), group="Scripted, MuJoCo C",
                        desc="Scripted grasps of each object kind with both hands and with one (the other arm parked).")
    d0 = mujoco.MjData(m)
    g1check.put_obj(m, d0, [0.0, 3.0, -2.0])
    g1.home(m, d0, g1.HOME)
    q_home = d0.qpos.copy()
    sub = int(round(DT / m.opt.timestep))
    kinds = [tho.KINDS.index(x) for x in a.kinds.split(",")]
    summary = []
    oa = m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "obj")]
    hand_bodies = {s: set() for s in g1.SIDES}
    for bb in range(m.nbody):
        for s in g1.SIDES:
            r = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, g1.hand_root(s))
            x = bb
            while x > 0 and x != r:
                x = int(m.body_parentid[x])
            if x == r:
                hand_bodies[s].add(bb)
    for kind in kinds:
        name = tho.KINDS[kind]
        ks = np.flatnonzero(P["kind"] == kind)[:a.per_kind]
        for k in ks:
            k = int(k)
            p0, R0, ok0 = g1goals_tool.start(reach, P, k, kind, np.random.RandomState(1000 * a.seed + k))
            first = None
            goal = None
            if name == "tool":
                p0, R0, first = tool_start(reach, P, k, np.random.RandomState(1000 * a.seed + k))
                goal = own_zone_goal(reach, "right" if first == "left" else "left")
            for mode in ("two", "one"):
                mk = scene.p2p_model(m, P, k)
                d = mujoco.MjData(mk)
                d.qpos[:] = q_home
                g1check.put_obj(mk, d, p0 + np.array([0, 0, 0.002]), g1goals_tool.quat(R0))
                d.ctrl[:] = g1check.hold_ctrl(mk, d)
                for _ in range(int(round(0.3 / mk.opt.timestep))):     # settle on the table
                    mujoco.mj_step(mk, d)
                z_rest = obj_pose(mk, d)[0][2]
                hands = [Hand(mk, s, ph) for s, ph in plans(kind, P, k, mode, goal, first).items()]
                T = int(round(sum(p[0] for p in hands[0].phases) / DT))
                T = max(T, max(int(round(sum(p[0] for p in h.phases) / DT)) for h in hands))
                ctrl = d.ctrl.copy()
                meta = dict(kind=name, hands=mode, k=k, mass_kg=round(float(P["mass"][k]), 3),
                            size_cm=round(float(200 * S[k].max()), 1))
                w = rec.writer(f"{name}_{k}_{mode}", dt=DT, kinematics=ex["kinematics"], contact_source="mujoco",
                               meta=meta, episode_glb=obj_glb(mk, ghost=goal is not None).glb(body_ids=[ob_id]),
                               object_body=ob_id, series=["obj_lift_cm", "left_contacts", "right_contacts"])
                if goal is not None:
                    w.goal(goal, [1, 0, 0, 0], frame=0)
                lift_max = 0.0
                for t in range(T):
                    for h in hands:
                        h.step(t * DT, d, ctrl)
                    d.ctrl[:] = ctrl
                    for _ in range(sub):
                        mujoco.mj_step(mk, d)
                    nc = {s: 0 for s in g1.SIDES}
                    for i in range(d.ncon):
                        c = d.contact[i]
                        b1, b2 = mk.geom_bodyid[c.geom1], mk.geom_bodyid[c.geom2]
                        if ob_id in (b1, b2):
                            o = b2 if b1 == ob_id else b1
                            for s in g1.SIDES:
                                nc[s] += o in hand_bodies[s]
                    lift = 100 * (obj_pose(mk, d)[0][2] - z_rest)
                    if a.trace and a.trace == f"{name}_{k}_{mode}" and t % 15 == 0:
                        print(f"t={t * DT:5.2f} obj {np.round(obj_pose(mk, d)[0], 3)} " + " ".join(
                            f"{h.side}:ph{h.k} palm {np.round(d.site_xpos[h.site], 3)} con {nc[h.side]}" for h in hands),
                              flush=True)
                    lift_max = max(lift_max, lift)
                    w.frame(qpos=d.qpos.copy(), contacts=sources.from_mujoco(mk, d),
                            scalars={"obj_lift_cm": lift, "left_contacts": nc["left"], "right_contacts": nc["right"]})
                c_end = obj_pose(mk, d)[0]
                if c_end[2] < 0:                        # below the table top: on the floor
                    ok, tag = False, "fell off the table"
                elif name == "tool":
                    miss = float(np.linalg.norm(c_end - goal))
                    ok = miss < 0.05
                    tag = f"{100 * miss:.0f} cm from goal"
                else:
                    ok = c_end[2] - z_rest > 0.03
                    tag = f"lift {100 * (c_end[2] - z_rest):.0f} cm"
                st = w.close()
                rec.entry["episodes"][-1].update(ok=bool(ok), tag=tag,
                                                 label=f"{name} {k}, {'both hands' if mode == 'two' else 'one hand'}: {tag}")
                rec.entry["episodes"][-1]["meta"]["ok"] = bool(ok)
                summary.append(dict(kind=name, k=k, mode=mode, ok=bool(ok), tag=tag, lift_max_cm=round(lift_max, 1),
                                    start_ok=bool(ok0), bytes=st["bytes"]))
                print(summary[-1], flush=True)
    # goal chains, kinematic
    tiles = zone_tiles(reach)
    bz = pa.Builder()
    for i in range(m.nbody):
        bz.add_body(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, i) or f"body{i}")
    for g in range(m.ngeom):
        if keep(g) and m.geom_group[g] in (0, 1, 2) and m.geom_rgba[g][3] > 0:
            bz.add_geom(int(m.geom_bodyid[g]), int(m.geom_type[g]), m.geom_size[g], m.geom_pos[g], m.geom_quat[g],
                        m.geom_rgba[g], mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or "")
    for (x, y), (hx, hy), col in tiles:
        bz.add_geom(0, int(mujoco.mjtGeom.mjGEOM_BOX), (hx * 0.96, hy, 0.0015), (x, y, 0.0016), (1, 0, 0, 0), col, "zone")
    exz = dict(ex)
    recz = idx.recording("chains", "Goal chains", scene=idx.add_scene(bz.glb(exz)), group="Goals",
                         desc="Goal chains per object kind, the object moved from goal to goal (no physics). The table "
                              "is coloured by reach zone at 15 cm: blue left hand only, orange right only, green both.")
    for kind in kinds:
        name = tho.KINDS[kind]
        ks = np.flatnonzero(P["kind"] == kind)
        for c in range(a.chains):
            k = int(ks[(c + 5) % len(ks)])
            p0, R0, _ = g1goals_tool.start(reach, P, k, kind, rng)
            gp, gR, z, cr, held = gg.chain(reach, kind, S[k], p0, R0, 12, rng,
                                            p_cross=0.5 if name == "tool" else 0.0)
            mk = scene.p2p_model(m, P, k)
            w = recz.writer(f"{name}_chain{c}", dt=DT, kinematics=ex["kinematics"], contact_source="mujoco",
                            meta=dict(kind=name, k=k, cross_goals=int(cr.sum()), held=int(held.sum())),
                            episode_glb=obj_glb(mk, ghost=True).glb(body_ids=[ob_id]), object_body=ob_id,
                            series=["goal", "zone", "cross"])
            q = q_home.copy()
            prev_p, prev_q = p0, g1goals_tool.quat(R0)
            f = 0
            for gi in range(len(gp)):
                gq = g1goals_tool.quat(gR[gi])
                w.goal(gp[gi], gq, frame=f)
                for s_ in range(30):
                    u = min(1.0, s_ / 20)
                    q[oa:oa + 3] = (1 - u) * prev_p + u * gp[gi]
                    qq = (1 - u) * np.asarray(prev_q) + u * (gq if np.dot(gq, prev_q) >= 0 else -gq)
                    q[oa + 3:oa + 7] = qq / np.linalg.norm(qq)
                    w.frame(qpos=q.copy(), scalars={"goal": gi + 1, "zone": int(z[gi]), "cross": int(cr[gi])})
                    f += 1
                prev_p, prev_q = gp[gi], gq
            w.close()
            recz.entry["episodes"][-1].update(label=f"{name} {k}: {int(cr.sum())} cross-zone goals of {len(gp)}",
                                              tag=f"{int(cr.sum())} cross")
    idx.write()
    Path(a.out, "summary.json").write_text(json.dumps(summary, indent=1))
    print("G1SCRIPT_DONE", flush=True)


if __name__ == "__main__":
    main()
