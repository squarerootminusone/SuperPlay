"""Four learners on the two-joint arm (arm.py): imitation (bc), PPO (ppo), learned model + planning (mbrl),
backpropagation through the simulator (bptt). Each `run_*(p, key, **h)` trains one policy for one servo setting p and
returns a dict of numbers; it is pure JAX, so settings and seeds are vmapped (sweep.py)."""
import jax
import jax.numpy as jnp
import arm
from arm import NOBS, NU, T

LOG = jnp.log


def mlp_init(key, sizes, out=0.01):
    ps = []
    for i, (a, b) in enumerate(zip(sizes[:-1], sizes[1:])):
        key, k = jax.random.split(key)
        g = out if i == len(sizes) - 2 else 1.0
        ps.append((g * jax.random.normal(k, (a, b)) / jnp.sqrt(a), jnp.zeros(b)))
    return ps


def mlp(ps, x):
    for W, b in ps[:-1]:
        x = jnp.tanh(x @ W + b) if len(ps) < 3 else jax.nn.silu(x @ W + b)
    W, b = ps[-1]
    return x @ W + b


tmap = jax.tree.map


def adam_init(p):
    z = tmap(jnp.zeros_like, p)
    return (z, z, jnp.float32(0))


def adam(p, g, st, lr, clip=1.0, b1=0.9, b2=0.99):
    n = jnp.sqrt(sum(jnp.sum(x * x) for x in jax.tree.leaves(g)) + 1e-12)
    ok = jnp.isfinite(n)
    g = tmap(lambda x: jnp.where(ok, x * jnp.minimum(1.0, clip / n), 0.0), g)
    m, v, t = st
    t = t + 1
    m = tmap(lambda a, b: b1 * a + (1 - b1) * b, m, g)
    v = tmap(lambda a, b: b2 * a + (1 - b2) * b * b, v, g)
    p = tmap(lambda q, a, b: q - lr * (a / (1 - b1 ** t)) / (jnp.sqrt(b / (1 - b2 ** t)) + 1e-8), p, m, v)
    return p, (m, v, t), n


vreset = jax.vmap(arm.reset, (None, 0))
vobs = jax.vmap(arm.observe, (None, 0))
vstep = jax.vmap(arm.step, (None, 0, 0))
vtarget = jax.vmap(arm.step_target, (None, 0, 0))
EVAL_KEY = jax.random.PRNGKey(777)


def evaluate(p, policy, n=256, absolute=False):
    """Mean goals per episode, and the roughness of the motion, of a deterministic policy obs -> action."""
    s = vreset(p, jax.random.split(EVAL_KEY, n))

    def f(s, _):
        a = policy(vobs(p, s))
        s2, r = (vtarget if absolute else vstep)(p, s, a)
        return s2, (r, jnp.mean(jnp.abs(s2["v"] - s["v"])), jnp.mean(jnp.abs(s2["u"] - s["u"]) >= 0.98 * p["scale"]))
    s, (r, dv, sat) = jax.lax.scan(f, s, None, length=T)
    return dict(goals=s["goals"].mean(), held=s["held"].mean(), any=(s["goals"] > 0).mean(), ret=r.sum(0).mean(), dv=dv.mean(), sat=sat.mean())


def transfer(p, policy, **kw):
    """The trained policy on a changed arm: heavier, lighter, and 1 or 2 control steps more delay."""
    g = lambda **c: evaluate({**p, **c}, policy, **kw)["goals"]
    return dict(heavy=g(load=1.5 * p["load"]), light=g(load=0.7 * p["load"]), late1=g(delay=p["delay"] + 1), late2=g(delay=p["delay"] + 2))


# ------------------------------------------------------------------ the demonstrator and imitation
def expert_rollout(p, key, n):
    s = vreset(p, jax.random.split(key, n))

    def act(s, ref):                                   # through the delay: predict the state the new target will meet
        def f(c, i):
            q, v = c
            q2, v2 = arm.physics(p, q, v, s["buf"][i])
            on = i < p["delay"]
            return (jnp.where(on, q2, q), jnp.where(on, v2, v)), None
        (q, v), _ = jax.lax.scan(f, (s["q"], s["v"]), jnp.arange(arm.DMAX - 2, -1, -1))
        return arm.expert(p, {**s, "q": q, "v": v}, ref)

    def f(c, _):
        s, ref = c
        o = vobs(p, s)
        u, ref = jax.vmap(act)(s, ref)
        s2, _ = vtarget(p, s, u)
        return (s2, ref), (o, s2["u"], s["q"], s["v"])
    (s, _), out = jax.lax.scan(f, (s, (s["q"], s["v"])), None, length=T)
    return s["goals"].mean(), out


def run_bc(p, key, demos=10, steps=4000, width=256):
    k1, k2, k3, k4 = jax.random.split(key, 4)
    _, (o, u, q, v) = expert_rollout(p, k1, demos)
    ge, _ = expert_rollout(p, EVAL_KEY, 256)
    _, (ov, uv, _, _) = expert_rollout(p, k4, 40)
    flat = lambda x: x.reshape(-1, x.shape[-1])
    X, Y, XV, YV = flat(o), flat(u), flat(ov), flat(uv)
    mx, sx, my, sy = X.mean(0), X.std(0) + 1e-3, Y.mean(0), Y.std(0) + 1e-6
    net = mlp_init(k2, (NOBS, width, width, NU))
    loss = lambda n, x, y: jnp.mean((mlp(n, (x - mx) / sx) - (y - my) / sy) ** 2)

    def f(c, k):
        n, st, i = c
        idx = jax.random.randint(k, (256,), 0, X.shape[0])
        lr = 1e-3 * 0.5 * (1 + jnp.cos(jnp.pi * i / steps))
        n, st, _ = adam(n, jax.grad(loss)(n, X[idx], Y[idx]), st, lr)
        return (n, st, i + 1), None
    (net, _, _), _ = jax.lax.scan(f, (net, adam_init(net), 0.0), jax.random.split(k3, steps))
    pol = lambda o: mlp(net, (o - mx) / sx) * sy + my
    e = evaluate(p, pol, absolute=True)
    err = jnp.sqrt(jnp.mean((pol(XV) - YV) ** 2))
    return dict(goals=e["goals"], held=e["held"], **transfer(p, pol, absolute=True), expert=ge, val_loss=loss(net, XV, YV), err_rad=err, any=e["any"], dv=e["dv"], sat=e["sat"],
                label_speed=jnp.abs(jnp.diff(u, axis=0)).mean() * 50)


# ------------------------------------------------------------------ PPO
def run_ppo(p, key, envs=256, horizon=64, updates=300, epochs=4, mbs=4, gamma=0.99, lam=0.95, lr=1e-3, choose=0):
    NU = arm.NU + 3 * choose
    ka, kc, ks, kr = jax.random.split(key, 4)
    W = (NOBS, 128, 128)
    net = dict(pi=mlp_init(ka, W + (NU,)), v=mlp_init(kc, W + (1,), 1.0), ls=jnp.full((NU,), -0.7))
    s = vreset(p, jax.random.split(ks, envs))
    s = {**s, "t": jax.random.randint(ks, (envs,), 0, T)}
    logp = lambda n, o, a: jnp.sum(-0.5 * ((a - mlp(n["pi"], o)) / jnp.exp(n["ls"])) ** 2 - n["ls"], -1)
    val = lambda n, o: mlp(n["v"], o)[..., 0]

    def update(c, xs):
        net, st, s, i = c
        k = xs

        def roll(s, k):
            k1, k2 = jax.random.split(k)
            o = vobs(p, s)
            a = mlp(net["pi"], o) + jnp.exp(net["ls"]) * jax.random.normal(k1, (envs, NU))
            s2, r = vstep(p, s, a)
            done = s2["t"] >= T
            r = r + gamma * done * val(net, vobs(p, s2))      # a time limit, not a failure
            new = vreset(p, jax.random.split(k2, envs))
            s2 = tmap(lambda x, y: jnp.where(done.reshape((-1,) + (1,) * (x.ndim - 1)), x, y), new, s2)
            return s2, (o, a, r, done, logp(net, o, a), val(net, o))
        k, k1 = jax.random.split(k)
        s, (o, a, r, d, lp, v) = jax.lax.scan(roll, s, jax.random.split(k1, horizon))
        vl = val(net, vobs(p, s))

        def gae(c, x):
            adv, vn = c
            r, d, v = x
            de = r + gamma * vn * (1 - d) - v
            adv = de + gamma * lam * (1 - d) * adv
            return (adv, v), adv
        _, adv = jax.lax.scan(gae, (jnp.zeros(envs), vl), (r, d.astype(jnp.float32), v), reverse=True)
        tgt = adv + v
        f = lambda x: x.reshape((-1,) + x.shape[2:])
        D = tuple(map(f, (o, a, lp, adv, tgt)))

        def loss(n, b):
            o, a, lp, adv, tgt = b
            adv = (adv - adv.mean()) / (adv.std() + 1e-6)
            ra = jnp.exp(jnp.clip(logp(n, o, a) - lp, -5, 5))
            return (-jnp.minimum(ra * adv, jnp.clip(ra, 0.8, 1.2) * adv).mean() + 0.5 * jnp.mean((val(n, o) - tgt) ** 2)
                    - 0.002 * n["ls"].sum())
        N = envs * horizon
        lr_i = lr * jnp.maximum(0.05, 1 - i / updates)

        def ep(c, k):
            net, st = c
            idx = jax.random.permutation(k, N).reshape(mbs, -1)

            def mb(c, j):
                n, st = c
                n, st, _ = adam(n, jax.grad(loss)(n, tuple(x[j] for x in D)), st, lr_i, 0.5)
                return (n, st), None
            return jax.lax.scan(mb, (net, st), idx)[0], None
        (net, st), _ = jax.lax.scan(ep, (net, st), jax.random.split(k, epochs))
        return (net, st, s, i + 1), r.mean()
    nc = 6
    c = (net, adam_init(net), s, 0.0)
    curve = []
    for kk in jax.random.split(kr, nc):
        c, _ = jax.lax.scan(update, c, jax.random.split(kk, updates // nc))
        e = evaluate(p, lambda o: mlp(c[0]["pi"], o))
        curve.append(e["goals"])
    return dict(goals=e["goals"], held=e["held"], **transfer(p, lambda o: mlp(c[0]["pi"], o)), any=e["any"], dv=e["dv"], sat=e["sat"], curve=jnp.stack(curve), std=jnp.exp(c[0]["ls"]).mean())


# ------------------------------------------------------------------ backpropagation through the simulator
def run_bptt(p, key, envs=256, window=32, updates=600, gamma=0.99, lam=0.95, lr=2e-3, noise=0.1, vgrad=1.0, choose=0, learn=0):
    """Short windows with a critic at the end (SHAC). updates x window is held by the caller (equal simulated steps).
    choose: the policy also sets the servo each step. learn: one servo (damping ratio, frequency, cap: arm.retune) is
    learned along with the policy, by the same gradient."""
    NU = arm.NU + 3 * choose
    p0 = p
    ka, kc, ks, kr = jax.random.split(key, 4)
    W = (NOBS, 128, 128)
    pi, cr = dict(net=mlp_init(ka, W + (NU,)), g=jnp.zeros(3)), mlp_init(kc, W + (1,), 1.0)
    P = lambda pi: arm.retune(p0, pi["g"]) if learn else p0
    s = vreset(p, jax.random.split(ks, envs))
    s = {**s, "t": jax.random.randint(ks, (envs,), 0, T)}
    val = lambda n, o: mlp(n, o)[..., 0]

    def window_loss(pi, cr, s, k):
        p = P(pi)

        def f(c, k):
            s, disc = c
            k1, k2 = jax.random.split(k)
            o = vobs(p, s)
            a = mlp(pi["net"], o) + noise * jax.random.normal(k1, (envs, NU))
            s2, r = vstep(p, s, a)
            done = s2["t"] >= T
            vb = val(cr, vobs(p, s2))
            J = disc * (r + gamma * done * vb)
            new = vreset(p, jax.random.split(k2, envs))
            s3 = tmap(lambda x, y: jnp.where(done.reshape((-1,) + (1,) * (x.ndim - 1)), x, y), new, s2)
            return (s3, jnp.where(done, 1.0, disc * gamma)), (J, o, r, done, vb)
        (s2, disc), (J, o, r, d, vb) = jax.lax.scan(f, (s, jnp.ones(envs)), jax.random.split(k, window))
        ve = val(cr, vobs(p, s2))
        ve = vgrad * ve + (1 - vgrad) * jax.lax.stop_gradient(ve)
        return -(J.sum(0) + disc * ve).mean() / 10, (s2, o, r, d, vb, ve)

    def update(c, xs):
        pi, cr, sp, sc, s, i = c
        k1, k2 = jax.random.split(xs)
        g, (s2, o, r, d, vb, ve) = jax.grad(window_loss, has_aux=True)(pi, cr, s, k1)
        lr_i = lr * jnp.maximum(0.05, 1 - i / updates)
        pi, sp, gn = adam(pi, g, sp, lr_i, 1.0)

        def ret(c, x):                                 # TD(lambda) targets along the window
            r, d, vb = x
            c = r + gamma * jnp.where(d, vb, (1 - lam) * vb + lam * c)
            return c, c
        _, tgt = jax.lax.scan(ret, ve, (r, d, vb), reverse=True)
        O, Y = o.reshape(-1, NOBS), jax.lax.stop_gradient(tgt.reshape(-1))

        def cs(c, k):
            cr, sc = c
            j = jax.random.randint(k, (2048,), 0, O.shape[0])
            g = jax.grad(lambda n: jnp.mean((val(n, O[j]) - Y[j]) ** 2))(cr)
            cr, sc, _ = adam(cr, g, sc, 1e-3)
            return (cr, sc), None
        (cr, sc), _ = jax.lax.scan(cs, (cr, sc), jax.random.split(k2, 8))
        return (pi, cr, sp, sc, jax.lax.stop_gradient(s2), i + 1), gn
    nc = 6
    c = (pi, cr, adam_init(pi), adam_init(cr), s, 0.0)
    curve = []
    for kk in jax.random.split(kr, nc):
        c, gn = jax.lax.scan(update, c, jax.random.split(kk, updates // nc))
        e = evaluate(P(c[0]), lambda o: mlp(c[0]["net"], o))
        curve.append(e["goals"])
    return dict(goals=e["goals"], held=e["held"], **transfer(P(c[0]), lambda o: mlp(c[0]["net"], o)), any=e["any"], dv=e["dv"], sat=e["sat"], curve=jnp.stack(curve), gnorm=jnp.median(gn),
                **({"l_" + k: P(c[0])[k] for k in ("zeta", "wn", "scale")}))


# ------------------------------------------------------------------ a learned model and planning (MPPI)
def feats(q, v, u):
    return jnp.concatenate([jnp.cos(q), jnp.sin(q), 0.5 * v, 5 * (u - q)], -1)


def slip_cost(p, q, v, q2, v2):
    a = jnp.sqrt(jnp.sum((arm.tip_velocity(q2, v2) - arm.tip_velocity(q, v)) ** 2) + 1e-8) / 0.02 / p["alim"]
    return 1.0 * jax.nn.relu(a - 0.6) + 1.0 * (a > 0.9)


def plan_reward(q, goal):
    d = jnp.sqrt(jnp.sum((arm.fk(q) - goal) ** 2) + 1e-8)
    return 0.2 * (1 - jnp.tanh(d / 0.1)) + 0.5 * jnp.exp(-(d / 0.02) ** 2)


def mppi(p, dyn, q, v, u, goal, mean, key, H=20, S=128, iters=2, lam=0.15):
    """The first action of an MPPI plan of H steps (and the plan) through dyn(q, v, u_new) -> (q, v)."""
    def score(A):
        def f(c, a):
            q, v, u = c
            u = u + p["scale"] * jnp.clip(a, -1, 1)
            q2, v2 = dyn(q, v, u)
            return (q2, v2, u), plan_reward(q2, goal) - slip_cost(p, q, v, q2, v2)
        return jax.lax.scan(f, (q, v, u), A)[1].sum()
    for k in jax.random.split(key, iters):
        e = jax.random.normal(k, (S, H // 4 + 1, NU))  # smooth noise: knots every 4 steps
        e = jnp.repeat(e, 4, 1)[:, :H] * 0.6
        A = jnp.clip(mean + e, -1, 1)
        R = jax.vmap(score)(A)
        w = jax.nn.softmax((R - R.max()) / (lam * (R.std() + 1e-3)))
        mean = jnp.einsum("s,shu->hu", w, A)
    return mean[0], jnp.concatenate([mean[1:], mean[-1:]])


def mpc_rollout(p, dyn, key, n, noise=0.0, random=False, aware=0):
    s = vreset(p, jax.random.split(key, n))

    def f(c, k):
        s, m, pr = c
        k1, k2 = jax.random.split(k)
        ns = jax.random.normal(k2, (n, 4)) * p["noise"]
        q, v = s["q"] + 0.002 * ns[:, :2], s["v"] + 0.05 * ns[:, 2:]
        q0, v0 = q, v
        if aware and not random:                       # roll the model through the targets still on their way
            def ahead(q, v, buf):
                def g(c, i):
                    q2, v2 = dyn(*c, buf[i])
                    on = i < p["delay"]
                    return (jnp.where(on, q2, c[0]), jnp.where(on, v2, c[1])), None
                return jax.lax.scan(g, (q, v), jnp.arange(arm.DMAX - 2, -1, -1))[0]
            q, v = jax.vmap(ahead)(q, v, s["buf"])
        if random:
            pr = 0.8 * pr + 0.6 * jax.random.normal(k1, (n, NU))
            a = pr
        else:
            a, m = jax.vmap(lambda q, v, u, g, m, k: mppi(p, dyn, q, v, u, g, m, k))(q, v, s["u"], s["goal"], m, jax.random.split(k1, n))
            a = a + noise * jax.random.normal(k2, (n, NU))
        s2, _ = vstep(p, s, a)
        # the model learns from the target the servo used (aware) or from the one just sent (not aware)
        return (s2, m, pr), (q0, v0, s2["buf"][:, p["delay"]] if aware else s2["u"])
    (s, _, _), out = jax.lax.scan(f, (s, jnp.zeros((n, 20, NU)), jnp.zeros((n, NU))), jax.random.split(key, T))
    return s["goals"].mean(), out


def run_mbrl(p, key, iters=5, eps=12, steps=2000, width=200, aware=0):
    k0, k1, key = jax.random.split(key, 3)
    net = mlp_init(k0, (8, width, width, 4), 0.1)
    st = adam_init(net)
    _, (q, v, u) = mpc_rollout(p, None, k1, eps, random=True, aware=aware)
    cap = (iters + 1) * eps
    Q, V, U = (jnp.zeros((T, cap, 2)).at[:, :eps].set(x) for x in (q, v, u))
    curve = []

    def stats(Q, V, n):
        m = (jnp.arange(cap) < n)[None, :, None]
        y = jnp.concatenate([jnp.diff(Q, axis=0), jnp.diff(V, axis=0)], -1)
        return jnp.sqrt((y ** 2 * m).sum((0, 1)) / (m.sum() * (T - 1))) + 1e-6
    for it in range(iters + 1):
        n = (it + 1) * eps
        sd = stats(Q, V, n)

        def loss(net, t, e):
            y = jnp.concatenate([Q[t + 1, e] - Q[t, e], V[t + 1, e] - V[t, e]], -1) / sd
            return jnp.mean((mlp(net, feats(Q[t, e], V[t, e], U[t, e])) - y) ** 2)

        def f(c, k):
            net, st, i = c
            a, b = jax.random.split(k)
            t, e = jax.random.randint(a, (256,), 0, T - 1), jax.random.randint(b, (256,), 0, n)
            net, st, _ = adam(net, jax.grad(loss)(net, t, e), st, 1e-3 * 0.5 * (1 + jnp.cos(jnp.pi * i / steps)) + 1e-5)
            return (net, st, i + 1), None
        key, ka, kb, kc = jax.random.split(key, 4)
        (net, st, _), _ = jax.lax.scan(f, (net, st, 0.0), jax.random.split(ka, steps))

        def dyn(q, v, u, net=net, sd=sd):
            y = mlp(net, feats(q, v, u)) * sd
            return q + y[..., :2], v + y[..., 2:]
        if it < iters:
            g, (q, v, u) = mpc_rollout(p, dyn, kb, eps, noise=0.2, aware=aware)
            Q, V, U = (X.at[:, n:n + eps].set(x) for X, x in ((Q, q), (V, v), (U, u)))
            curve.append(g)
    ge, _ = mpc_rollout(p, dyn, EVAL_KEY, 64, aware=aware)
    # model error on fresh motions of the planner with the TRUE model (the same kind of motion for every setting)
    true = lambda q, v, u: arm.physics(p, q, v, u)
    go, (qo, vo, uo) = mpc_rollout(p, true, kc, 64, aware=aware)
    e1 = jnp.sqrt(jnp.mean((dyn(qo[:-1], vo[:-1], uo[:-1])[0] - qo[1:]) ** 2))
    H = 25
    t0 = jnp.arange(0, T - H - 1, 25)
    q, v = qo[t0], vo[t0]
    for h in range(H):
        q, v = dyn(q, v, uo[t0 + h])
    eH = jnp.sqrt(jnp.mean((q - qo[t0 + H]) ** 2))
    drift = jnp.sqrt(jnp.mean((qo[t0 + H] - qo[t0]) ** 2))
    return dict(goals=ge, oracle=go, err1_mrad=1e3 * e1, err25_mrad=1e3 * eH, err25_rel=eH / drift, curve=jnp.stack(curve))


# ------------------------------------------------------------------ gradient reach, no training
def run_grad(p, key, n=256):
    """Sensitivity of the next K steps' motion to one action: ||d q_(t+k) / d a_t|| for k = 1..100 around a PD-like
    reaching motion, and the share of the total absolute effect that lies inside windows of 8, 16, 32, 64 steps."""
    s = vreset({**p, "noise": 0.0}, jax.random.split(key, n))

    def imp(s):
        def traj(d):
            def f(s, i):
                a = jnp.where(i == 0, d, 0.0)
                s2, _ = arm._advance(p, s, s["u"] + a)
                return s2, s2["q"]
            return jax.lax.scan(f, s, jnp.arange(100))[1]
        # effect of a one-step pulse of the target (moved there and back) = difference of two shifted steps
        J = jax.jacfwd(traj)(jnp.zeros(2))             # (100, 2, 2): response to a lasting move
        return jnp.diff(jnp.concatenate([jnp.zeros((1, 2, 2)), J]), axis=0)
    h = jnp.sqrt((jax.vmap(imp)(s) ** 2).sum((-1, -2))).mean(0)
    c = jnp.cumsum(h) / h.sum()
    return dict(goals=jnp.float32(0), impulse=h, in8=c[7], in16=c[15], in32=c[31], in64=c[63], t99=jnp.argmax(c > 0.99) * 0.02)


RUN = dict(bc=run_bc, ppo=run_ppo, bptt=run_bptt, mbrl=run_mbrl, grad=run_grad)
