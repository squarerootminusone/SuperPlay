"""A planar two-joint arm on position servos, for the damping study: one plant, four learners (learners.py).

Plant: M(q) q'' + C(q, q') = clip(Kp (u - q) - Kd q', +-tau), no gravity; M11 = A + 2 B cos q2 moves by a factor of
about three over the workspace. The gains come from a natural frequency wn (rad/s) and a damping ratio zeta at the pose
q2 = 90 deg: Kp = wn^2 diag(M), Kd = 2 zeta wn diag(M). Physics 2 ms (damping implicit), control 20 ms.

Command: the servo target u moves towards the commanded one by at most `scale` rad per control step (the speed cap).
RL: an action in [-1, 1] is the move in units of scale. `delay`: the target reaches the servo that many steps late.

Task: the fingertip reaches a chain of goals (within 2 cm for 5 steps, then the next one, up to 20 cm per axis away);
score = goals in a 4 s episode. The policy sees noisy joint angles and speeds, the servo target and the goal.
`alim` (m/s^2): the fingertip carries a load that slips for good when the tip accelerates harder than this; after that
the episode earns nothing. `ff`: velocity feed-forward (the damper acts on the joint speed minus ff x the target's speed). `load`: the plant's inertia is this many times the one the gains were computed for.
All functions take one environment; callers vmap. p = dict(zeta, wn, scale, delay, noise, alim, load) of scalars.
"""
import jax
import jax.numpy as jnp

L1 = L2 = 0.4
A, B, D = 1.0, 0.35, 0.3                               # kg m^2
TAU = jnp.array([400.0, 120.0])
DT, NSUB, T = 0.002, 10, 200
TOL, NEED, DMAX = 0.02, 5, 12                           # goal tolerance (m), steps inside it, longest delay + 1
R_LO, R_HI, TH = 0.30, 0.72, 1.2                       # goal ring
NU = 2


def mass(q):
    c = jnp.cos(q[1])
    return jnp.array([[A + 2 * B * c, D + B * c], [D + B * c, D]])


def coriolis(q, v):
    s = B * jnp.sin(q[1])
    return jnp.array([-s * v[1] * (2 * v[0] + v[1]), s * v[0] ** 2])


MREF = jnp.array([A, D])


def gains(p):
    return p["wn"] ** 2 * MREF, 2 * p["zeta"] * p["wn"] * MREF


def solve2(M, b):
    d = M[0, 0] * M[1, 1] - M[0, 1] * M[1, 0]
    return jnp.array([M[1, 1] * b[0] - M[0, 1] * b[1], M[0, 0] * b[1] - M[1, 0] * b[0]]) / d


def physics(p, q, v, u):
    kp, kd = gains(p)

    def sub(c, _):
        q, v = c
        M = p["load"] * mass(q)
        f = jnp.clip(kp * (u - q) - kd * v, -TAU, TAU)   # value of the servo force; the solve treats -kd v implicitly
        v2 = v + solve2(M + DT * jnp.diag(kd), DT * (f - p["load"] * coriolis(q, v)))
        return (q + DT * v2, v2), None
    (q, v), _ = jax.lax.scan(sub, (q, v), None, length=NSUB)
    return q, v


def fk(q):
    a, b = q[0], q[0] + q[1]
    return jnp.array([L1 * jnp.cos(a) + L2 * jnp.cos(b), L1 * jnp.sin(a) + L2 * jnp.sin(b)])


def tip_velocity(q, v):
    return jax.jvp(fk, (q,), (v,))[1]


def ik(x):
    r2 = jnp.sum(x * x)
    c = jnp.clip((r2 - L1 ** 2 - L2 ** 2) / (2 * L1 * L2), -0.999, 0.999)
    q2 = jnp.arccos(c)
    q1 = jnp.arctan2(x[1], x[0]) - jnp.arctan2(L2 * jnp.sin(q2), L1 + L2 * c)
    return jnp.array([q1, q2])


def ring(x):
    r, th = jnp.sqrt(jnp.sum(x * x) + 1e-9), jnp.arctan2(x[1], x[0])
    r, th = jnp.clip(r, R_LO, R_HI), jnp.clip(th, -TH, TH)
    return jnp.array([r * jnp.cos(th), r * jnp.sin(th)])


def reset(p, key):
    k1, k2, k3 = jax.random.split(key, 3)
    q = ik(ring(jax.random.uniform(k1, (2,), minval=jnp.array([0.2, -0.5]), maxval=jnp.array([0.7, 0.5]))))
    goal = ring(fk(q) + jax.random.uniform(k2, (2,), minval=-0.2, maxval=0.2))
    return dict(q=q, v=jnp.zeros(2), u=q, buf=jnp.tile(q, (DMAX, 1)), goal=goal, near=jnp.float32(0), goals=jnp.float32(0),
                held=jnp.float32(1), t=jnp.int32(0), key=k3)


def observe(p, s):
    """Noisy joint angles and speeds, the target, the goal and the fingertip error it implies."""
    n = jax.random.normal(jax.random.fold_in(s["key"], 10_000 + s["t"]), (4,)) * p["noise"]
    q, v = s["q"] + 0.002 * n[:2], s["v"] + 0.05 * n[2:]
    e = s["goal"] - fk(q)
    return jnp.concatenate([jnp.array([jnp.cos(q[0]), jnp.sin(q[0]), jnp.cos(q[1]), jnp.sin(q[1])]), 0.5 * v,
                            5 * (s["u"] - q), 5 * e, 2 * s["goal"], s["near"][None] / NEED, s["held"][None]])


NOBS = 14


def step_target(p, s, u_des):
    """One control step with the commanded target u_des (rate-limited to p.scale per step)."""
    u = s["u"] + jnp.clip(u_des - s["u"], -p["scale"], p["scale"])
    return _advance(p, s, u)


def retune(p, g):
    """The servo with its damping ratio, frequency and speed cap changed by up to 4x, 2x and 4x: g (3,) in [-1, 1]."""
    g = jnp.tanh(g)
    return {**p, "zeta": p["zeta"] * 4.0 ** g[0], "wn": p["wn"] * 2.0 ** g[1], "scale": p["scale"] * 4.0 ** g[2]}


def step(p, s, a):
    if a.shape[-1] > NU:                               # the policy also chooses the servo, each step
        p = retune(p, a[NU:])
    return _advance(p, s, s["u"] + p["scale"] * jnp.clip(a[:NU], -1, 1))


def _advance(p, s, u):
    buf = jnp.concatenate([u[None], s["buf"][:-1]])
    old = buf[p["delay"] + 1]
    cmd = buf[p["delay"]] + p["ff"] * 2 * p["zeta"] / p["wn"] * (buf[p["delay"]] - old) / (DT * NSUB)
    q, v = physics(p, s["q"], s["v"], cmd)
    d = jnp.sqrt(jnp.sum((fk(q) - s["goal"]) ** 2) + 1e-8)
    near = s["near"] + (jax.lax.stop_gradient(d) < TOL)
    acc = jnp.sqrt(jnp.sum((tip_velocity(q, v) - tip_velocity(s["q"], s["v"])) ** 2) + 1e-8) / (DT * NSUB) / p["alim"]
    held = s["held"] * (jax.lax.stop_gradient(acc) < 1.0)
    hit = (near >= NEED) & (held > 0)
    k = jax.random.fold_in(s["key"], s["t"])
    g2 = ring(s["goal"] + jax.random.uniform(k, (2,), minval=-0.2, maxval=0.2))
    r = 0.2 * (1 - jnp.tanh(d / 0.1)) + 0.5 * jnp.exp(-(d / 0.02) ** 2) + 3.0 * hit
    r = held * (r - 1.0 * jax.nn.relu(acc - 0.6))         # the cost rises before the load slips, so gradients see it
    s2 = dict(q=q, v=v, u=u, buf=buf, goal=jnp.where(hit, g2, s["goal"]), near=jnp.where(hit, 0.0, near),
              goals=s["goals"] + hit, held=held, t=s["t"] + 1, key=s["key"])
    return s2, r


# ---------------------------------------------------------------- a demonstrator that moves alike on every servo
# p.wr: the reference model's natural frequency (critically damped); 14 by default, lower for a gentle demonstrator


def expert(p, s, ref):
    """The target that makes the arm follow a smooth reference motion to the goal, by inverse dynamics (the same
    motion on every servo, as far as the speed cap allows). ref = (qr, vr); returns (u_des, ref)."""
    qr, vr = ref
    qg = ik(s["goal"])
    h = DT * NSUB

    def f(c, _):
        qr, vr = c
        ar = p["wr"] ** 2 * (qg - qr) - 2 * p["wr"] * vr
        vr = vr + h / 4 * ar
        return (qr + h / 4 * vr, vr), ar
    (qr2, vr2), ar = jax.lax.scan(f, (qr, vr), None, length=4)
    a = ar.mean(0) + 60.0 * (vr - s["v"]) + 900.0 * (qr - s["q"])
    kp, kd = gains(p)
    tau = mass(s["q"]) @ a + coriolis(s["q"], s["v"])
    # half a control step ahead: the target is held for the whole step
    u = s["q"] + 0.5 * h * s["v"] + (tau + kd * (s["v"] + 0.5 * h * a)) / kp
    return u, (qr2, vr2)
