"""Objects for two-hand play on the G1 (task.objects=two): the same one-body layout as Play2Perfect's pool
(handplay.p2p_objects: a handle along x, cuboid or round, and a cuboid head), so that the engine's per-world object
geoms (box handle, capsule handle, box head) hold every kind:

- ball: a football-sized sphere, a round handle of BALL_HL half length (a capsule as good as a sphere: 0.1 mm), radius
  9-12 cm (a size 4 football is 10.3 cm, size 5 11 cm, a basketball 12 cm), 0.35-0.62 kg, a thin shell's inertia. One
  Sharpa hand cannot close around it: lifting or turning it takes both palms.
- bigbox: a box of 18-26 cm sides (the table is 30 cm deep), 0.5-1.8 kg, solid inertia. Wider than a hand opens,
  so it is held between the
  palms. Not heavier: a palm squeezes through the G1's wrist (5 N m in pitch and yaw, about half of it taken by holding
  the 1.3 kg Sharpa hand), about 25 N at the palm, which caps a two-palm lift near 2.5 kg at the palm's friction 0.5
  (tools/g1_ik_demos.py: 1-3 kg boxes rose 2-5 cm and slipped).
- bar: a beam 50-80 cm long and 5-7 cm square, 1.2-2.5 kg. Each hand can wrap one end; held by one hand at its middle
  its weight alone puts the wrist near its 5 N m limit, and any tilt away from level beyond it. (A flat plank was
  tried first: lying on the table nothing gets under it, and squeezing its ends asks the palms to reach the table top
  at the ends of the reach.)
- tool: Play2Perfect's own objects (p2p_objects.pool, upstream's seed and order), for handovers between the hands.

Sizes are drawn per kind from one numpy seed; arrays as p2p_objects.arrays plus kind (N,) and r_reward (N,): the
radius of the object's reward keypoint spheres (task.reward_kp=sphere*), its largest half extent (for a ball its
radius, for a tool its handle's half length as in the one-hand task)."""
import numpy as np

from handplay import p2p_objects as po

KINDS = ("ball", "bigbox", "bar", "tool")
TYPES = po.TYPES + ("ball", "bigbox", "bar")       # type ids continue Play2Perfect's
BALL_HL = 1e-4
SEED = 7
RANGES = dict(
    ball=dict(r=(0.09, 0.12), mass=(0.35, 0.62)),
    bigbox=dict(half=((0.09, 0.13),) * 3, mass=(0.5, 1.8)),
    bar=dict(half=((0.25, 0.40), (0.025, 0.035), (0.025, 0.035)), mass=(1.2, 2.5)),
)


def _rec(kind, cyl, handle, mass, inertia, full):
    return dict(cyl=cyl, handle=handle, head=None, head_x=0.0, mass=float(mass), inertia=tuple(float(x) for x in inertia),
                com_x=0.0, dist=len(po.DISTRIBUTIONS) + KINDS.index(kind), type=TYPES.index(kind),
                scale=tuple(x / po.OBJECT_BASE_SIZE for x in full))


def ball(rs, n):
    R = RANGES["ball"]
    r, m = rs.uniform(*R["r"], size=n), rs.uniform(*R["mass"], size=n)
    return [_rec("ball", True, (r[i], BALL_HL, 0.0), m[i], (2 / 3 * m[i] * r[i] ** 2,) * 3, (2 * r[i],) * 3)
            for i in range(n)]


def _box(kind, rs, n, half_lim=None, mass_lim=None):
    R = RANGES[kind]
    hl = ((half_lim,) * 3 if (half_lim is not None and len(half_lim) == 2 and not isinstance(half_lim[0], (list, tuple))) else half_lim) or R["half"]
    ml = mass_lim or R["mass"]
    h = np.stack([rs.uniform(*lim, size=n) for lim in hl], 1)
    m = rs.uniform(*ml, size=n)
    out = []
    for i in range(n):
        lx, ly, lz = 2 * h[i]
        I = (m[i] * (ly ** 2 + lz ** 2) / 12, m[i] * (lx ** 2 + lz ** 2) / 12, m[i] * (lx ** 2 + ly ** 2) / 12)
        out.append(_rec(kind, False, tuple(h[i]), m[i], I, (lx, ly, lz)))
    return out


def tools(n, per_type=100):
    """n of Play2Perfect's objects: the first n of its shuffled pool (a random mix of its 12 distributions)."""
    P = po.pool(per_type=per_type)
    assert n <= len(P["mass"]), n
    recs = []
    for k in range(n):
        cyl = bool(P["cyl"][k])
        handle = (tuple(P["cyl_size"][k]) + (0.0,)) if cyl else tuple(P["box"][k])
        head = tuple(P["head"][k]) if P["head_on"][k] else None
        recs.append(dict(cyl=cyl, handle=handle, head=head, head_x=float(P["head_x"][k]), mass=float(P["mass"][k]),
                         inertia=tuple(P["inertia"][k]), com_x=float(P["com_x"][k]), dist=int(P["dist"][k]),
                         type=int(P["type"][k]), scale=tuple(P["scale"][k])))
    return recs


# no bars by default: no scripted grip lifted one (tools/g1_ik_demos.py; lying on the table a 5-7 cm beam leaves the
# fingers no room to wrap it, and the palms do not reach low enough at its ends to squeeze it lengthwise)
DEFAULT_COUNTS = dict(ball=150, bigbox=150, bar=0, tool=150)


def pool(counts=None, seed=SEED, box_half=None, box_mass=None):
    """The pool: counts {kind: n} (default DEFAULT_COUNTS), kinds in KINDS order, then shuffled with the seed so that
    the worlds of a batch (world i gets object (i + offset) % N) mix the kinds."""
    counts = dict(DEFAULT_COUNTS, **(counts or {}))
    rs = np.random.RandomState(seed)
    recs, kind = [], []
    for k in KINDS:
        n = int(counts.get(k, 0))
        if n <= 0:
            continue
        r = (ball(rs, n) if k == "ball" else tools(n) if k == "tool"
             else _box(k, rs, n, box_half if k == "bigbox" else None, box_mass if k == "bigbox" else None))
        recs += r
        kind += [KINDS.index(k)] * n
    idx = rs.permutation(len(recs))
    P = po.arrays([recs[i] for i in idx])
    P["kind"] = np.asarray(kind, np.int32)[idx]
    half_len = np.where(P["cyl"], P["cyl_size"][:, 1], P["box"][:, 0])
    P["r_reward"] = np.where(P["kind"] == KINDS.index("ball"), P["cyl_size"][:, 0],
                             np.where(P["kind"] == KINDS.index("tool"), half_len, P["box"].max(1)))
    return P


def parse_counts(text):
    """'ball:150,bigbox:150,bar:150,tool:150' -> {kind: n}."""
    out = {}
    for part in text.replace(" ", "").split(","):
        if part:
            k, _, n = part.partition(":")
            assert k in KINDS, f"objects mix: unknown kind {k!r} (kinds: {', '.join(KINDS)})"
            out[k] = int(n)
    return out


def describe(P):
    d = po.describe(P)
    d["per_kind"] = {k: int((P["kind"] == i).sum()) for i, k in enumerate(KINDS)}
    for i, k in enumerate(KINDS):
        s = P["kind"] == i
        if s.any():
            d[f"{k}_mass_kg"] = [round(float(P["mass"][s].min()), 3), round(float(P["mass"][s].max()), 3)]
    return d
