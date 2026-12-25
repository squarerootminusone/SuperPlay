"""Goals for two-hand play on the G1: which object poses the hands can hold, from the reach maps of tools/build_g1_reach_map.py, and
Play2Perfect's goal chains drawn with that test (task.robot=g1).

The reach map: per hand, per 2 cm voxel over the table, a 26-bit mask of the directions the palm can face there (bit k:
DIRS[k]). A hand holds an object at a goal pose when its palm can be where a grasp of that object kind puts it, facing
the object:
- tool: one hand on the handle (GRIP of the handle's half length back from the centre, away from the head; the centre
  for a tool without a head), facing any of at least DEX directions, with the handle pointing back toward that hand's
  shoulder (handle_ok): no goal where the handle points away from the robot and the hand would have to hold the head;
- ball: the palms on the ball's left and right (world y), CLEAR off its surface, the left one facing -y and the right
  one +y (within FACE_DEG);
- bigbox: the palms on the two faces whose normals point most along +y and -y, facing into the box;
- bar: one hand at each end (BAR_GRIP of its half length out along its axis, the left hand at the end with the larger
  y), facing any DEX directions there, or from above (the palm PICK_UP over the end, facing down: a bar on the table).
The functions take numpy or jax.numpy arrays (xp), so that the training env (jax) and the tools (numpy) share them.

Chains (chain()): Play2Perfect's steps (handplay.env P2P_DELTA_M, P2P_DELTA_DEG) from the previous goal inside VOL,
GOAL_DRAWS candidates per goal, one of those the hands can hold drawn with weight ZONE_W[zone at its centre] (more goals
where only one hand reaches the centre than plain draws give: about 20% on each side for balls and boxes); with
probability p_cross the candidates are drawn instead in the zone of the hand that cannot reach the current goal (or,
from a goal both reach, in either hand's own zone), so that the object has to pass from one hand to the other. A tool's
cross-zone candidate is also turned about z so that its handle points toward the receiving hand's shoulder (within
CROSS_YAW_DEG), and tilted by up to CROSS_TILT_DEG: these goals already break the 10 cm step, and a handover may turn
the tool."""
import numpy as np

from handplay import g1, geom, two_hand_objects as tho
from handplay.geom import rodrigues

DEX = 4
FACE_DEG = 35.0
CLEAR = 0.01
BAR_GRIP = 0.7
PICK_UP = 0.03
# the goal volume: the table's area (handplay.g1.TABLE, 1.5 cm in from its edges) from 7 cm to 40 cm above it
VOL_LO, VOL_HI = (-0.135, -0.485, 0.07), (0.135, 0.485, 0.40)
GOAL_DRAWS = 24
# tools: the grip on the handle, and how the handle must point at a goal (handle_ok)
GRIP = 0.35
HANDLE_DEG, TILT_DEG = 70.0, 40.0
CROSS_YAW_DEG, CROSS_TILT_DEG = 50.0, 15.0
# the G1's shoulder roll links with the default placement (handplay.g1: robot_x -0.30, robot_z 0.033, lean 0.35)
SHOULDER = {"left": (-0.225, 0.139, 0.316), "right": (-0.225, -0.139, 0.316)}
# goal draw weight per zone at the candidate's centre (0 neither, 1 left only, 2 right only, 3 both), for about 20% of
# the goals on each side, with goals clear of the robot's body (tools/build_g1_goal_bank.py --body_gap 0.02: the shares the bank
# gave with the weights before, 24-26% a side, solved back to 20%; with equal weights the left side gets a few % more
# ball goals than the right). Bank v1 (no body test) used ball (1.0, 1.9, 2.6, 1.0), bigbox (1.0, 2.5, 2.9, 1.0).
ZONE_W = {"ball": (1.0, 1.35, 1.81, 1.0), "bigbox": (1.0, 1.52, 1.83, 1.0)}


class Reach:
    """The reach map of tools/build_g1_reach_map.py (<out>.npz)."""

    def __init__(self, path, dex=DEX):
        z = np.load(path)
        self.bits = {"left": z["bits_left"].astype(np.int32), "right": z["bits_right"].astype(np.int32)}
        self.dirs = z["dirs"].astype(np.float32)
        self.lo = z["lo"].astype(np.float32)
        self.vox = float(z["vox"])
        self.shape = np.array(self.bits["left"].shape, np.int32)
        self.dex = dex
        self.meta = {k: float(z[k]) for k in ("robot_x", "robot_z", "lean", "mount_roll", "half_x", "half_y") if k in z}

    def _bits(self, side, p, xp):
        v = xp.floor((p - xp.asarray(self.lo)) / self.vox).astype(xp.int32)
        inside = xp.all((v >= 0) & (v < xp.asarray(self.shape)), -1)
        v = xp.clip(v, 0, xp.asarray(self.shape) - 1)
        b = xp.asarray(self.bits[side])[v[..., 0], v[..., 1], v[..., 2]]
        return xp.where(inside, b, 0)

    def facing_mask(self, f, xp=np, deg=FACE_DEG):
        """The direction bits within deg of the unit vectors f (..., 3)."""
        near = (f @ xp.asarray(self.dirs).T) >= np.cos(np.radians(deg))           # (..., 26)
        return xp.sum(near.astype(xp.int32) << xp.arange(len(self.dirs), dtype=xp.int32), -1)

    def ok(self, side, p, facing=None, xp=np):
        """(...,) whether the hand's palm can be at p (..., 3): facing a direction within FACE_DEG of facing (..., 3), or
        (facing None) facing at least `dex` directions."""
        b = self._bits(side, p, xp)
        if facing is None:
            return popcount(b, xp) >= self.dex
        return (b & self.facing_mask(facing, xp)) != 0

    def zone(self, p, xp=np):
        """(...,) 0 neither hand, 1 left only, 2 right only, 3 both (dex directions)."""
        lf, rt = self.ok("left", p, xp=xp), self.ok("right", p, xp=xp)
        return lf.astype(xp.int32) + 2 * rt.astype(xp.int32)


def popcount(b, xp):
    if xp is np:
        return np.bitwise_count(b.astype(np.uint32)).astype(np.int32)
    import jax
    return jax.lax.population_count(b.astype(xp.uint32)).astype(xp.int32)


def holdable(reach, kind, pos, R, size, xp=np):
    """(...,) whether the hands can hold an object of kind (..., int: two_hand_objects.KINDS index) at pos (..., 3) turned
    by R (..., 3, 3); size (..., 3) from sizes(): half extents (a ball: its radius in every entry; a tool: the handle's
    half length, 1 if it has a head, 0)."""
    ey = xp.asarray([0.0, 1.0, 0.0], xp.float32)
    # tool: one hand on the handle, the handle pointing back toward that hand
    head = size[..., 1:2]
    grip = pos - GRIP * size[..., :1] * head * R[..., :, 0]
    tool = ((reach.ok("left", grip, xp=xp) & handle_ok("left", grip, R, head[..., 0], xp))
            | (reach.ok("right", grip, xp=xp) & handle_ok("right", grip, R, head[..., 0], xp)))
    # ball: palms on its left and right, facing it
    r = size[..., :1]
    lp, rp = pos + (r + CLEAR) * ey, pos - (r + CLEAR) * ey
    ball = reach.ok("left", lp, -ey + 0 * pos, xp) & reach.ok("right", rp, ey + 0 * pos, xp)
    # bigbox: the faces most along +y and -y
    ycomp = R[..., 1, :]                                # the world y in the box's axes (each axis's y component)
    k = xp.argmax(xp.abs(ycomp), -1)
    axis = xp.take_along_axis(xp.swapaxes(R, -1, -2), k[..., None, None].repeat(3, -1), -2)[..., 0, :]   # world dir
    sgn = xp.sign(xp.take_along_axis(ycomp, k[..., None], -1))
    n = axis * sgn                                      # the face normal pointing most along +y
    h = xp.take_along_axis(size, k[..., None], -1)
    box = reach.ok("left", pos + (h + CLEAR) * n, -n, xp) & reach.ok("right", pos - (h + CLEAR) * n, n, xp)
    # bar: a hand at each end
    ax = R[..., :, 0]
    e = BAR_GRIP * size[..., :1] * ax
    ends_l = xp.where((ax[..., 1:2] >= 0), pos + e, pos - e)
    ends_r = xp.where((ax[..., 1:2] >= 0), pos - e, pos + e)
    up = xp.asarray([0.0, 0.0, PICK_UP], xp.float32)
    down = xp.asarray([0.0, 0.0, -1.0], xp.float32) + 0 * pos
    bar = ((reach.ok("left", ends_l, xp=xp) | reach.ok("left", ends_l + up, down, xp))
           & (reach.ok("right", ends_r, xp=xp) | reach.ok("right", ends_r + up, down, xp)))
    K = tho.KINDS
    return xp.where(kind == K.index("tool"), tool, xp.where(kind == K.index("ball"), ball,
                                                             xp.where(kind == K.index("bigbox"), box, bar)))


def handle_ok(side, grip, R, head, xp=np):
    """(...,) whether a tool turned by R (..., 3, 3) and held at grip (..., 3) by the side's hand points its handle back
    toward that hand: the handle (the tool's -x axis, away from the head; either way along the axis for a tool without
    a head, head (...,) 0) within HANDLE_DEG of the level direction from the grip to the side's shoulder, and at most
    TILT_DEG from level."""
    h = -R[..., :, 0]
    u = xp.asarray(SHOULDER[side][:2], xp.float32) - grip[..., :2]
    c = xp.sum(h[..., :2] * u, -1) / (xp.linalg.norm(h[..., :2], axis=-1) * xp.linalg.norm(u, axis=-1) + 1e-9)
    c = xp.where(head > 0.5, c, xp.abs(c))
    return (c >= np.cos(np.radians(HANDLE_DEG))) & (xp.abs(h[..., 2]) <= np.sin(np.radians(TILT_DEG)))


def sizes(P):
    """(N, 3) what holdable() takes as size: a ball's radius three times, a box's or bar's half extents, a tool's
    (handle half length, 1 if it has a head else 0, 0)."""
    tool = np.stack([np.where(P["cyl"], P["cyl_size"][:, 1], P["box"][:, 0]), P["head_on"].astype(float),
                     np.zeros(len(P["kind"]))], 1)
    out = np.where((P["kind"] == tho.KINDS.index("ball"))[:, None], P["cyl_size"][:, :1].repeat(3, 1), P["box"])
    return np.where((P["kind"] == tho.KINDS.index("tool"))[:, None], tool, out)


def shape(P, k, capsule=True):
    """Object k's collision shape for drop(): handle (a capsule or cylinder along x, or a box), head box and centre."""
    return dict(cyl=bool(P["cyl"][k]), r=float(P["cyl_size"][k][0]), hl=float(P["cyl_size"][k][1]),
                box=np.asarray(P["box"][k], float), head=np.asarray(P["head"][k], float), head_x=float(P["head_x"][k]),
                head_on=bool(P["head_on"][k]), capsule=capsule)


def drop(g, R):
    """(...,) how far below its centre an object of shape g (shape()) reaches, turned by R (..., 3, 3) (delegates to
    geom.obj_drop)."""
    P1 = dict(cyl=np.array([g["cyl"]]), cyl_size=np.array([[g["r"], g["hl"]]]), box=np.array([g["box"]]),
              head=np.array([g["head"]]), head_x=np.array([g["head_x"]]), head_on=np.array([g["head_on"]]))
    return geom.obj_drop(P1, np.zeros(R.shape[:-2], np.int32), np.asarray(R)[..., 2, :], g["capsule"], xp=np)


def start(reach, P, k, kind, rng, tries=400, table_half_y=None):
    """A start pose on the table for object k: (pos (3,), R (3, 3), ok bool)."""
    sz = sizes(P)[k]
    down = np.array([0.0, 0.0, -1.0])
    best = None
    half = np.array([P["box"][k][0] if not P["cyl"][k] else P["cyl_size"][k][1] + P["cyl_size"][k][0],
                     P["box"][k][1] if not P["cyl"][k] else P["cyl_size"][k][0]])
    if P["head_on"][k]:
        half[0] = max(half[0], float(abs(P["head_x"][k]) + P["head"][k][0]))
        half[1] = max(half[1], float(P["head"][k][1]))
    hy = g1.TABLE["half_y"] if table_half_y is None else float(table_half_y)
    room = np.array([g1.TABLE["half_x"], hy]) - 0.015
    for _ in range(tries):
        yaw = rng.uniform(-np.pi, np.pi)
        R = geom.rotz(yaw)
        ext = np.abs(R[:2, :2]) @ half
        if (ext >= room).any():
            continue
        xy = rng.uniform(-(room - ext), room - ext)
        p = np.array([xy[0], xy[1], float(P["rest_z"][k])])
        if kind == tho.KINDS.index("tool"):
            grip = p - GRIP * sz[0] * sz[1] * R[:, 0]
            q = grip + np.array([0, 0, 0.03])
            lf = bool(reach.ok("left", q[None], down[None])[0])
            rt = bool(reach.ok("right", q[None], down[None])[0])
            side = "left" if lf else "right"
            good = lf != rt and bool(handle_ok(side, grip[None], R[None], sz[1:2])[0])
        else:
            good = bool(holdable(reach, np.array([kind]), p[None], R[None], sz[None])[0])
        if good:
            return p, R, True
        best = best or (p, R)
    if best is None:
        return np.array([0.0, 0.0, float(P["rest_z"][k])]), geom.rotz(0.0), False
    return best[0], best[1], False


def start_zone(reach, P, k, kind, p, R):
    """Consistent start zone (0 neither, 1 left only, 2 right only, 3 both): for tools uses the same palm-down
    grip + 3 cm reachability check as start(); for other kinds uses reach.zone(p)."""
    if kind == tho.KINDS.index("tool"):
        sz = sizes(P)[k]
        down = np.array([[0.0, 0.0, -1.0]])
        grip = np.asarray(p, float) - GRIP * sz[0] * sz[1] * np.asarray(R, float)[:, 0]
        q = (grip + np.array([0.0, 0.0, 0.03]))[None]
        lf = bool(reach.ok("left", q, down)[0])
        rt = bool(reach.ok("right", q, down)[0])
        return int(lf) + 2 * int(rt)
    return int(reach.zone(np.asarray(p, float)[None])[0])


def chain(reach, kind, size, start_pos, start_R, n, rng, p_cross=0.0, delta_m=0.1, delta_deg=90.0, draws=GOAL_DRAWS,
          zone_w=None, table=None, clear=0.005, free=None, redraws=8, cross_from=0, via_overlap=False,
          g0_z=None, z_min=None, vol_y=None, excl_y=0.0, force_cross_at=-1, start_side=0):
    """One chain of n goals (numpy, one object): positions (n, 3), rotations (n, 3, 3), each goal's zone (n,), whether
    it was a cross-zone draw (n,), whether the hands can hold it (n,; False where no candidate could be held and the
    first candidate was kept). table: the object's shape() for goals that clear the table top by `clear` (m) (None: no
    such test). free: f(positions (K, 3), rotations (K, 3, 3)) -> (K,) bool, a further test every goal must pass (the
    robot's body clear); with no candidate the hands can hold, up to `redraws` new draws, then one that passes free
    and the table test (held False), then the first candidate."""
    pos, R = np.asarray(start_pos, float), np.asarray(start_R, float)
    lo, hi = np.array(VOL_LO), np.array(VOL_HI)
    if vol_y is not None and vol_y > 0:
        lo[1], hi[1] = -float(vol_y), float(vol_y)
    if z_min is not None:
        lo[2] = max(lo[2], float(z_min))
    name = tho.KINDS[kind]
    zw = np.asarray(ZONE_W.get(name, (1.0, 1.0, 1.0, 1.0)) if zone_w is None else zone_w, float)
    out_p, out_R, zones, cross, held = [], [], [], [], []
    pending_want = 0                                    # via_overlap: target exclusive zone (1 or 2) after a zone-3 midpoint
    if start_side in (1, 2):
        last_excl = int(start_side)
    elif name == "tool":
        grip0 = pos - GRIP * size[0] * size[1] * R[:, 0]
        last_excl = 1 if grip0[1] > 0 else 2
    else:
        last_excl = 1 if pos[1] > 0 else 2
    for i in range(n):
        want_mid = False
        want_excl = 0
        if pending_want:
            want_excl = pending_want
            pending_want = 0
        elif (p_cross > 0) and ((i == force_cross_at) or ((i >= cross_from) and bool(rng.uniform() < p_cross))):
            z = int(reach.zone(pos[None])[0])
            cur = z if z in (1, 2) else last_excl
            nxt = 2 if cur == 1 else 1
            if via_overlap and z != 3 and (i + 1 < n):
                want_mid = True
                pending_want = nxt
            else:
                want_excl = nxt
        cz = bool(want_excl)
        got_target = False
        for _ in range(redraws):
            if want_mid:                                # central overlap (zone 3) midpoint reachable by both hands
                cand = rng.uniform(lo, hi, size=(draws * 12, 3))
                cand = cand[reach.zone(cand) == 3][:draws]
                got_target = len(cand) > 0
                if not got_target:
                    cand = rng.uniform(lo, hi, size=(draws, 3))
                dp = cand - pos
            elif cz:                                    # candidate in the receiving hand's exclusive zone
                want = want_excl
                lo_c, hi_c = lo.copy(), hi.copy()
                if excl_y > 0:
                    if want == 1:
                        lo_c[1] = max(lo_c[1], float(excl_y))
                    else:
                        hi_c[1] = min(hi_c[1], -float(excl_y))
                if lo_c[1] < hi_c[1]:
                    cand = rng.uniform(lo_c, hi_c, size=(draws * 16, 3))
                    cand = cand[reach.zone(cand) == want][:draws]
                else:
                    cand = np.empty((0, 3))
                got_target = len(cand) > 0
                if not got_target:
                    cand = rng.uniform(lo, hi, size=(draws, 3))
                dp = cand - pos
            else:
                dp = rng.uniform(-delta_m, delta_m, size=(draws, 3))
            cp = np.clip(pos + dp, lo, hi)
            if i == 0 and g0_z is not None and not cz and not want_mid:
                cp[:, 2] = np.clip(rng.uniform(float(g0_z[0]), float(g0_z[1]), size=len(cp)), lo[2], hi[2])
            if (cz or want_mid) and name == "tool":     # level handle pointing toward receiving hand (avoids tilt lock-in)
                side_id = want if cz else last_excl
                side = "left" if side_id == 1 else "right"
                u = np.asarray(SHOULDER[side][:2]) - cp[:, :2]
                # Base handle points along -x (yaw = pi makes -x point along +x), so yaw_base aligns -x with u
                yaw = (np.arctan2(u[:, 1], u[:, 0]) + np.pi
                       + rng.uniform(-1, 1, len(cp)) * np.radians(CROSS_YAW_DEG))
                roll = rng.uniform(-np.pi, np.pi, len(cp))
                tilt_ax = np.stack([rng.normal(size=len(cp)), rng.normal(size=len(cp)), np.zeros(len(cp))], 1)
                tilt = rng.uniform(-1, 1, len(cp)) * np.radians(CROSS_TILT_DEG)
                R_base = rodrigues(np.tile([0.0, 0.0, 1.0], (len(cp), 1)), yaw) @ rodrigues(
                    np.tile([1.0, 0.0, 0.0], (len(cp), 1)), roll)
                cR = rodrigues(tilt_ax, tilt) @ R_base
            else:
                ax = rng.normal(size=(len(dp), 3))
                ang = rng.uniform(-np.radians(delta_deg), np.radians(delta_deg), size=len(dp))
                cR = rodrigues(ax, ang) @ R
            ok = holdable(reach, np.full(len(cp), kind), cp, cR, np.broadcast_to(size, (len(cp), 3)))
            if cz and got_target and name == "tool":    # enforce receiving hand specifically can hold the tool
                rside = "left" if want_excl == 1 else "right"
                grip_c = cp - GRIP * size[0] * size[1] * cR[:, :, 0]
                ok = ok & reach.ok(rside, grip_c) & handle_ok(rside, grip_c, cR, np.full(len(cp), size[1]))
            ok_t = np.ones(len(cp), bool) if table is None else cp[:, 2] - drop(table, cR) >= clear
            if free is not None:
                ok_t = ok_t & free(cp, cR)
            ok = ok & ok_t
            w = ok * zw[reach.zone(cp)]
            if w.sum() > 0:
                break
        if w.sum() > 0:
            j = int(rng.choice(len(cp), p=w / w.sum()))
        elif ok.any():                                  # keep holdability even if preferred zone weight was 0
            j = int(rng.choice(np.flatnonzero(ok)))
        else:                                           # none the hands can hold: one clear of table and robot
            j = int(rng.choice(np.flatnonzero(ok_t))) if ok_t.any() else 0
        pos, R = cp[j], cR[j]
        z_new = int(reach.zone(pos[None])[0])
        if z_new in (1, 2):
            last_excl = z_new
        out_p.append(pos); out_R.append(R); zones.append(z_new); cross.append(bool(cz and got_target))
        held.append(bool(ok[j]))
    return np.array(out_p), np.array(out_R), np.array(zones), np.array(cross), np.array(held)
