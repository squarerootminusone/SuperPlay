"""Fit K primitives to each link's touchable surface (signed distance, LM, many starts). fit.py HAND -> fit_<hand>.json"""
import os, sys, json, time
os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"; os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np, jax, jax.numpy as jnp
from functools import partial
from scipy.spatial import cKDTree
D = os.environ["HS_WORK"]
h = sys.argv[1]; T0 = time.time(); rng = np.random.default_rng(0)
CAP, BOX, RBOX = 0, 1, 2
NS, NX = (700, 700) if "palm" in sys.argv[2:] else (420, 420)                                   # surface points, points off the surface
S_ = 100.0                                          # work in cm

def rot(w):
    q = w / jnp.sqrt(jnp.sum(w * w) + 1e-12); a, b, c, d = q
    return jnp.array([[1-2*(c*c+d*d), 2*(b*c-a*d), 2*(b*d+a*c)], [2*(b*c+a*d), 1-2*(b*b+d*d), 2*(c*d-a*b)], [2*(b*d-a*c), 2*(c*d+a*b), 1-2*(b*b+c*c)]])
def sdf1(p, t, x):
    """p: pos 3, quat 4, log half sizes 3, log radius; capsule: axis z, radius exp(p[10]), half length exp(p[9])."""
    y = (x - p[:3]) @ rot(p[3:7]); hs = jnp.exp(p[7:10]); r = jnp.exp(p[10])
    z = y[:, 2] - jnp.clip(y[:, 2], -hs[2], hs[2])
    dc = jnp.sqrt(y[:, 0]**2 + y[:, 1]**2 + z*z + 1e-10) - r
    rr = jnp.where(t == RBOX, jnp.minimum(r, 0.95 * jnp.min(hs)), 0.0)
    q = jnp.abs(y) - (hs - rr)
    db = jnp.sqrt(jnp.sum(jnp.maximum(q, 0)**2, 1) + 1e-10) + jnp.minimum(jnp.max(q, 1), 0) - rr
    return jnp.where(t == CAP, dc, db)
def union(P, t, x): return jnp.min(jax.vmap(lambda p, k: sdf1(p, k, x))(P, t), 0)
def res(P, t, xs, ws, xo, do):
    s = union(P, t, xs)
    a = ws * jnp.where(s < 0, 1.5, 1.0) * jnp.clip(s, -2.0, 2.0)     # standing proud of the mesh costs more than sitting under it
    o = union(P, t, xo)
    b = 0.6 * jnp.clip(jnp.minimum(do, 1.5) - jnp.minimum(o, 1.5), 0.0, 6.0)   # filling space that is empty
    return jnp.concatenate([a / np.sqrt(NS), b / np.sqrt(NX)])
@partial(jax.jit, static_argnums=())
def lm(P0, t, xs, ws, xo, do):
    K = P0.shape[0]; f = lambda v: res(v.reshape(K, 11), t, xs, ws, xo, do)
    def step(c, _):
        v, lam, e = c; r = f(v); J = jax.jacfwd(f)(v); H = J.T @ J; g = J.T @ r
        dv = -jnp.linalg.solve(H + lam * jnp.diag(jnp.diag(H) + 1e-4), g); dv = jnp.clip(dv, -0.4, 0.4)
        e2 = jnp.sum(f(v + dv)**2); ok = e2 < e
        return (jnp.where(ok, v + dv, v), jnp.where(ok, lam * 0.4, lam * 4.0), jnp.where(ok, e2, e)), None
    v = P0.ravel(); (v, _, e), _ = jax.lax.scan(step, (v, 1e-2, jnp.sum(f(v)**2)), None, length=28)
    return v.reshape(K, 11), e
lmv = jax.jit(jax.vmap(lm, (0, 0, None, None, None, None)))

def quat(R):
    w = np.sqrt(max(1e-9, 1 + R[0,0] + R[1,1] + R[2,2])) / 2
    if w > 1e-2: return np.array([w, (R[2,1]-R[1,2])/(4*w), (R[0,2]-R[2,0])/(4*w), (R[1,0]-R[0,1])/(4*w)])
    from scipy.spatial.transform import Rotation; q = Rotation.from_matrix(R).as_quat(); return q[[3, 0, 1, 2]]
def init(x, t, aligned):
    c = x.mean(0)
    if aligned: U = np.eye(3)[:, np.argsort(np.ptp(x, 0))]
    else: _, _, W = np.linalg.svd(x - c, full_matrices=False); U = W.T[:, ::-1]
    if np.linalg.det(U) < 0: U[:, 0] *= -1
    y = (x - c) @ U; lo, hi = np.percentile(y, [3, 97], 0); hs = np.maximum(0.5 * (hi - lo), 0.15); c = c + U @ (0.5 * (lo + hi))
    r = 0.5 * (hs[0] + hs[1]) if t == CAP else 0.3 * hs.min()
    if t == CAP: hs = np.array([1.0, 1.0, max(hs[2] - r, 0.1)])
    return np.concatenate([c, quat(U), np.log(hs), [np.log(max(r, 0.1))]])
def kmeans(x, K, seed):
    r = np.random.default_rng(seed); c = x[r.choice(len(x), K, replace=False)]
    for _ in range(12):
        a = np.argmin(((x[:, None] - c)**2).sum(-1), 1); c = np.stack([x[a == k].mean(0) if (a == k).any() else x[r.integers(len(x))] for k in range(K)])
    return a
z = np.load(f"{D}/surf_{h}.npz"); names = [k[:-2] for k in z.files if k.endswith("|p")]
def data(n):
    p, nn, pal = z[n + "|p"] * S_, z[n + "|n"], z[n + "|palmar"]; tr = cKDTree(p)
    i = rng.choice(len(p), NS, replace=len(p) < NS); w = np.where((pal[i] > 0.4) & ("thumb" not in n), 1.6, 1.0)
    j = rng.choice(len(p), NX, replace=len(p) < NX); off = rng.choice([0.2, 0.5, 1.0], NX)
    a = p[j] + nn[j] * off[:, None]; pad = 0.8 + 0.25 * np.ptp(p, 0).max(); lo, hi = p.min(0) - pad, p.max(0) + pad; b = rng.uniform(lo, hi, (9000, 3))
    dn, k = tr.query(b); out = ((b - p[k]) * nn[k]).sum(1) > 0.6 * dn; b = b[out & (dn > 0.15)][:NX // 2]
    a[:len(b)] = b; do = tr.query(a)[0]
    return p, i, w / w.mean(), a, do
def fit(n, K, mode, starts, prev=None):
    p, i, w, a, do = DATA[n]; P0, Ts = [], []
    for s in range(starts):
        r = np.random.default_rng(100 * K + s)
        t = {"cap": np.zeros(K, int), "box": np.ones(K, int), "mix": r.integers(0, 2, K), "rbox": np.full(K, RBOX)}[mode]
        lab = kmeans(p[r.choice(len(p), min(len(p), 1500), replace=False)], K, s) if K > 1 else None
        xk = p[np.random.default_rng(100 * K + s).choice(len(p), min(len(p), 1500), replace=False)]
        if prev is not None and s % 3 != 2:
            Pq, tq = prev; kk = len(Pq); u = np.abs(np.asarray(union(jnp.asarray(Pq), jnp.asarray(tq), jnp.asarray(xk, jnp.float32)))); new = []
            pr = u ** 2 / (u ** 2).sum()
            for _ in range(K - kk):
                c = xk[r.choice(len(xk), p=pr)]; near = xk[np.argsort(((xk - c) ** 2).sum(1))[:max(60, len(xk) // (2 * K))]]; new.append(near)
            tn = list(tq) + [int(r.integers(0, 2)) for _ in new]
            P0.append(list(Pq) + [init(v, k, s % 2 == 0) for v, k in zip(new, tn[kk:])]); Ts.append(np.array(tn)); continue
        P0.append([init(xk[lab == k] if K > 1 and (lab == k).sum() > 8 else xk, t[k], s % 2 == 0) for k in range(K)]); Ts.append(t)
    P, e = lmv(jnp.asarray(np.array(P0), jnp.float32), jnp.asarray(np.array(Ts)), *(jnp.asarray(v, jnp.float32) for v in (p[i], w, a, do)))
    e = np.where(np.isfinite(np.asarray(e)), np.asarray(e), 1e9); b = int(e.argmin()); return np.asarray(P)[b], Ts[b], float(np.sqrt(e[b])) * 10
def pack(P, t):
    out = []
    for p, k in zip(P, t):
        hs, r = np.exp(p[7:10]) / S_, float(np.exp(p[10])) / S_; q = p[3:7] / np.linalg.norm(p[3:7])
        g = dict(pos=(p[:3] / S_).tolist(), quat=q.tolist())
        out.append(g | (dict(type="capsule", size=[r, float(hs[2])]) if k == CAP else dict(type="box", size=hs.tolist()) if k == BOX else dict(type="rbox", size=hs.tolist(), r=float(min(r, 0.95 * hs.min())))))
    return out
DATA = {n: data(n) for n in names}
def group(n):                                       # links that are the same part on every finger
    for f in ("middle", "ring", "pinky", "little"):
        if f"_{f}_" in n and not (("pinky" in n and n.endswith("_MC")) or "pitch" in n): return n.replace(f"_{f}_", "_index_")
    return "left_Link_2" + n[-1] if n.startswith("left_Link_") and n[-2] in "345" else n
uniq = sorted({group(n) for n in names}); root = names[0]; res_ = {}
part = sys.argv[2] if len(sys.argv) > 2 else "all"
for n in uniq:
    if (part == "palm") != (n == root) and part != "all": continue
    kmax = 8 if n == root else 2 if len(DATA[n][0]) < 1450 and ("VL" in n or "roll1" in n or "pitch" in n or "thumb_roll" in n or n[-1] == "1") else 4
    prev = None
    for K in ([1, 2, 3, 4, 6, 9] if n == root else range(1, kmax + 1)):
        c = {md: fit(n, K, md, st, prev if md == "mix" else None) for md, st in ((("cap", 6), ("box", 6), ("rbox", 6)) if K <= (1 if n == root else 2) else ()) + ((("mix", 15),) if K > 1 else ())}
        bb = min((v for m, v in c.items() if m != "rbox"), key=lambda v: v[2]); prev = (bb[0], np.asarray(bb[1]))
        res_.setdefault(n, {})[K] = {md: dict(err=v[2], prims=pack(v[0], v[1])) for md, v in c.items()}
json.dump(dict(fits=res_, group={n: group(n) for n in names}), open(f"{D}/fit_{h}_{part}.json", "w"))
print(h, part, round(time.time() - T0), "s", {n: {K: {m: round(v["err"], 2) for m, v in c.items()} for K, c in r.items()} for n, r in res_.items()}, flush=True)
