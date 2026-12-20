"""Goals for two-hand play on the G1: which object poses the hands can hold, from the reach maps of tools/g1reach.py, and
Play2Perfect's goal chains drawn with that test (task.robot=g1).

The reach map: per hand, per 2 cm voxel over the table, a 26-bit mask of the directions the palm can face there (bit k:
DIRS[k]). A hand holds an object at a goal pose when its palm can be where a grasp of that object kind puts it, facing
the object:
- tool: one hand, its palm at the tool's centre facing any of at least DEX directions (as the one-hand task, which
  only asks the arm to reach);
- ball: the palms on the ball's left and right (world y), CLEAR off its surface, the left one facing -y and the right
  one +y (within FACE_DEG);
- bigbox: the palms on the two faces whose normals point most along +y and -y, facing into the box;
- plank: one hand at each end (0.8 of its half length out along its axis, the left hand at the end with the larger y),
  facing any DEX directions there, or from above (the palm PICK_UP over the end, facing down: a plank lying flat).
The functions take numpy or jax.numpy arrays (xp), so that the training env (jax) and the tools (numpy) share them.

Chains (chain()): Play2Perfect's steps (handplay.env P2P_DELTA_M, P2P_DELTA_DEG) from the previous goal inside VOL,
GOAL_DRAWS candidates per goal, the first the hands can hold; with probability p_cross the candidates are drawn instead
in the zone of the hand that cannot reach the current goal (or, from a goal both reach, in either hand's own zone), so
that the object has to pass from one hand to the other."""
import numpy as np

from handplay import two_hand_objects as tho

DEX = 4
FACE_DEG = 35.0
CLEAR = 0.01
PLANK_END = 0.8
PICK_UP = 0.03
# the goal volume: the table's area (handplay.g1.TABLE, 1.5 cm in from its edges) from 7 cm to 40 cm above it
VOL_LO, VOL_HI = (-0.135, -0.485, 0.07), (0.135, 0.485, 0.40)
GOAL_DRAWS = 24


class Reach:
    """The reach map of tools/g1reach.py (<out>.npz)."""

    def __init__(self, path, dex=DEX):
        z = np.load(path)
        self.bits = {"left": z["bits_left"].astype(np.int32), "right": z["bits_right"].astype(np.int32)}
        self.dirs = z["dirs"].astype(np.float32)
        self.lo = z["lo"].astype(np.float32)
        self.vox = float(z["vox"])
        self.shape = np.array(self.bits["left"].shape, np.int32)
        self.dex = dex
        self.meta = {k: float(z[k]) for k in ("robot_x", "robot_z", "lean", "half_x", "half_y") if k in z}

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
    by R (..., 3, 3); size (..., 3) its half extents (a ball: radius in every entry; a tool: unused)."""
    ey = xp.asarray([0.0, 1.0, 0.0], xp.float32)
    # tool: one hand at the centre
    tool = reach.ok("left", pos, xp=xp) | reach.ok("right", pos, xp=xp)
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
    # plank: a hand at each end
    ax = R[..., :, 0]
    e = PLANK_END * size[..., :1] * ax
    ends_l = xp.where((ax[..., 1:2] >= 0), pos + e, pos - e)
    ends_r = xp.where((ax[..., 1:2] >= 0), pos - e, pos + e)
    up = xp.asarray([0.0, 0.0, PICK_UP], xp.float32)
    down = xp.asarray([0.0, 0.0, -1.0], xp.float32) + 0 * pos
    plank = ((reach.ok("left", ends_l, xp=xp) | reach.ok("left", ends_l + up, down, xp))
             & (reach.ok("right", ends_r, xp=xp) | reach.ok("right", ends_r + up, down, xp)))
    K = tho.KINDS
    return xp.where(kind == K.index("tool"), tool, xp.where(kind == K.index("ball"), ball,
                                                             xp.where(kind == K.index("bigbox"), box, plank)))


def sizes(P):
    """(N, 3) the half extents holdable() takes: a ball's radius three times, a box's or plank's half extents, a tool's
    handle box (unused)."""
    return np.where((P["kind"] == tho.KINDS.index("ball"))[:, None], P["cyl_size"][:, :1].repeat(3, 1), P["box"])


def rodrigues(axis, ang):
    axis = axis / np.linalg.norm(axis, axis=-1, keepdims=True)
    K = np.zeros(axis.shape[:-1] + (3, 3))
    K[..., 0, 1], K[..., 0, 2], K[..., 1, 2] = -axis[..., 2], axis[..., 1], -axis[..., 0]
    K = K - np.swapaxes(K, -1, -2)
    s, c = np.sin(ang)[..., None, None], np.cos(ang)[..., None, None]
    return np.eye(3) + s * K + (1 - c) * (K @ K)


def chain(reach, kind, size, start_pos, start_R, n, rng, p_cross=0.0, delta_m=0.1, delta_deg=90.0, draws=GOAL_DRAWS):
    """One chain of n goals (numpy, one object): positions (n, 3), rotations (n, 3, 3), each goal's zone (n,), whether
    it was a cross-zone draw (n,), whether the hands can hold it (n,; False where no candidate could be held and the
    first candidate was kept)."""
    pos, R = np.asarray(start_pos, float), np.asarray(start_R, float)
    lo, hi = np.array(VOL_LO), np.array(VOL_HI)
    out_p, out_R, zones, cross, held = [], [], [], [], []
    for _ in range(n):
        cz = bool(rng.uniform() < p_cross)
        if cz:                                          # a candidate in the other hand's own zone
            z = int(reach.zone(pos[None])[0])
            want = 2 if z == 1 else 1 if z == 2 else int(rng.choice([1, 2]))
            cand = rng.uniform(lo, hi, size=(draws * 8, 3))
            cand = cand[reach.zone(cand) == want][:draws]
            if len(cand) == 0:
                cand = rng.uniform(lo, hi, size=(draws, 3))
            dp = cand - pos
        else:
            dp = rng.uniform(-delta_m, delta_m, size=(draws, 3))
        ax = rng.normal(size=(len(dp), 3))
        ang = rng.uniform(-np.radians(delta_deg), np.radians(delta_deg), size=len(dp))
        cR = rodrigues(ax, ang) @ R
        cp = np.clip(pos + dp, lo, hi)
        ok = holdable(reach, np.full(len(cp), kind), cp, cR, np.broadcast_to(size, (len(cp), 3)))
        j = int(np.argmax(ok)) if ok.any() else 0
        pos, R = cp[j], cR[j]
        out_p.append(pos); out_R.append(R); zones.append(int(reach.zone(pos[None])[0])); cross.append(cz)
        held.append(bool(ok[j]))
    return np.array(out_p), np.array(out_R), np.array(zones), np.array(cross), np.array(held)
