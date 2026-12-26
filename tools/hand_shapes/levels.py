"""Budget -> levels per hand, whole-hand errors. levels.py HAND -> levels_<hand>.json"""
import os; os.environ["OMP_NUM_THREADS"] = "1"
import sys, json, time; sys.path.insert(0, str(__import__('pathlib').Path(__file__).parent))
from hand import *
from scipy.spatial import cKDTree
D = os.environ["HS_WORK"]; h = sys.argv[1]; T0 = time.time()
F, grp = {}, None
for part in ("links", "palm"):
    j = json.load(open(f"{D}/fit_{h}_{part}.json")); F.update(j["fits"]); grp = j["group"]
z = np.load(f"{D}/surf_{h}.npz"); root = next(iter(grp))
cur = {}                                             # today's shapes, by suffix
for b in ET.parse(A / f"{h}_left_hand.xml").getroot().iter("body"):
    for g in b.findall("geom"):
        for s in ("_c", "_e"):
            if (g.get("name") or "") == b.get("name") + s and g.get("class") != "sharpa_visual":
                cur.setdefault(s, {})[b.get("name")] = [{"type": g.get("type"), **{k: [float(x) for x in g.get(k).split()] for k in ("size", "pos", "quat", "fromto") if g.get(k)}}]
covered = set(cur["_c"])
mult = {g: [n for n in grp if grp[n] == g] for g in F}
area = {g: float(np.mean([len(z[n + "|p"]) for n in mult[g]])) for g in F}
def opt(g, K, rb=False):
    c = F[g][str(K)]
    if rb == "cap" and g != root: return c["cap"] if "cap" in c else dict(err=1e3, prims=[])   # capsules only outside the palm
    if rb == "cap": rb = False
    if rb: 
        k = min(c, key=lambda m: c[m]["err"]); return c[k]
    c = {m: v for m, v in c.items() if m != "rbox"}
    if K == 1 and g != root and "cap" in c and c["cap"]["err"] < 1.18 * c["box"]["err"]: return c["cap"]   # a box only where it clearly helps
    return c[min(c, key=lambda m: c[m]["err"])]
def cost(g, K, rb): return area[g] * (opt(g, K, rb)["err"] ** 2 if K else 5.0 ** 2 * (0.15 if g not in map(lambda n: grp[n], covered) else 1))
def alloc(budget, rb=False):
    K = {g: 1 if any(n in covered for n in mult[g]) else 0 for g in F}
    while True:
        best = None
        for g in F:
            opts = sorted(int(x) for x in F[g]); nxts = [x for x in opts if x > K[g] and not (rb and x > 2 and g != root)]
            for nxt in nxts:
                dn = (nxt - K[g]) * len(mult[g])
                if sum(K[x] * len(mult[x]) for x in F) + dn > budget: continue
                gain = len(mult[g]) * (cost(g, K[g], rb) - cost(g, nxt, rb)) / dn
                if gain > 0 and (best is None or gain > best[0]): best = (gain, g, nxt)
        if best is None: return K
        K[best[1]] = best[2]
def prims(K, rb=False): return {n: opt(grp[n], K[grp[n]], rb)["prims"] for n in grp if K[grp[n]]}
def sdf(P, x):                                       # union of a body's primitives at body-frame points
    out = np.full(len(x), 1e9)
    for p in P:
        if "fromto" in p:
            a, b = np.array(p["fromto"][:3]), np.array(p["fromto"][3:]); t = np.clip(((x - a) @ (b - a)) / ((b - a) @ (b - a)), 0, 1)
            s = np.linalg.norm(x - a - t[:, None] * (b - a), axis=1) - p["size"][0]
        else:
            R = np.zeros(9); mujoco.mju_quat2Mat(R, np.array(p["quat"], float)); y = (x - np.array(p["pos"])) @ R.reshape(3, 3)
            if p["type"] == "capsule":
                c = y.copy(); c[:, 2] -= np.clip(c[:, 2], -p["size"][1], p["size"][1]); s = np.linalg.norm(c, axis=1) - p["size"][0]
            else:
                r = p.get("r", 0.0); q = np.abs(y) - (np.array(p["size"]) - r); s = np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(q.max(1), 0) - r
        out = np.minimum(out, s)
    return out
def surf_pts(p):                                     # points on a primitive's surface, body frame
    u = fib(700)
    if "fromto" in p:
        a, b = np.array(p["fromto"][:3]), np.array(p["fromto"][3:]); w = (b - a) / np.linalg.norm(b - a); c, hl, r = 0.5 * (a + b), 0.5 * np.linalg.norm(b - a), p["size"][0]
        k = np.linspace(-hl, hl, 12); t = u @ w
        caps = c + r * u + np.sign(t)[:, None] * hl * w; o = u - t[:, None] * w; o /= np.maximum(np.linalg.norm(o, axis=1, keepdims=True), 1e-9)
        return np.concatenate([caps, c + r * o + np.linspace(-hl, hl, len(u))[:, None] * w])
    R = np.zeros(9); mujoco.mju_quat2Mat(R, np.array(p["quat"], float)); R = R.reshape(3, 3); c = np.array(p["pos"])
    if p["type"] == "capsule":
        r, hl = p["size"][:2]; y = r * u; y[:, 2] += np.sign(u[:, 2]) * hl; o = u.copy(); o[:, 2] = 0; o /= np.maximum(np.linalg.norm(o, axis=1, keepdims=True), 1e-9); o *= r; o[:, 2] = np.linspace(-hl, hl, len(u))
        return c + np.concatenate([y, o]) @ R.T
    s, r = np.array(p["size"]), p.get("r", 0.0); g = []
    for ax in range(3):
        o = [k for k in range(3) if k != ax]; n = [max(3, int(2 * s[k] / 0.002)) for k in o]; X, Y = np.meshgrid(*(np.linspace(-s[k], s[k], m) for k, m in zip(o, n)))
        for sg in (-1, 1): q = np.zeros((X.size, 3)); q[:, o[0]], q[:, o[1]], q[:, ax] = X.ravel(), Y.ravel(), sg * s[ax]; g.append(q)
    q = np.concatenate(g)
    if r: i = np.clip(q, -(s - r), s - r); v = q - i; q = i + r * v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)
    return c + q @ R.T
m0 = load(h); d = mujoco.MjData(m0); ps = poses(m0, None)
Q = {}
for nm in ("open", "half"):
    d.qpos[:] = ps[nm]; mujoco.mj_forward(m0, d); P, N, B, _ = raycast(m0, d, 60, 130); i = thin(P, 0.0012)
    Q[nm] = (P[i], N[i], B[i], cKDTree(P[i]), d.xpos.copy(), d.xmat.reshape(-1, 3, 3).copy())
tips = set(json.loads((A / f"{h}_left_hand.json").read_text())["tips"])
def measure(PR):
    acc = dict(miss=[], ph=[], tmiss=[], tph=[], pmiss=[], pph=[])
    for nm, (P, N, B, tr, X, R) in Q.items():
        bid = {n: m0.body(n).id for n in PR}
        s = np.min([sdf(p, (P - X[bid[n]]) @ R[bid[n]]) for n, p in PR.items()], 0)
        hit = np.maximum(s, 0); acc["miss"].append(hit); names = np.array([m0.body(int(b)).name for b in range(m0.nbody)])[B]
        acc["tmiss"].append(hit[np.isin(names, list(tips))]); acc["pmiss"].append(hit[names == root])
        for n, p in PR.items():
            for k, g in enumerate(p):
                x = surf_pts(g) @ R[bid[n]].T + X[bid[n]]
                o = np.min([sdf(p2 if n2 != n else p2[:k] + p2[k + 1:], (x - X[bid[n2]]) @ R[bid[n2]]) if (n2 != n or len(p2) > 1) else np.full(len(x), 1.0) for n2, p2 in PR.items()], 0)
                x = x[o > 0]                          # on the outside of the union
                if not len(x): continue
                dd, j = tr.query(x); out = ((x - P[j]) * N[j]).sum(1) > 0
                v = np.where(out, dd, 0.0); acc["ph"].append(v)
                if n in tips: acc["tph"].append(v)
                if n == root: acc["pph"].append(v)
    st = lambda v: [round(float(1e3 * f(np.concatenate(v))), 2) for f in (np.mean, lambda x: np.percentile(x, 95), np.max)]
    return {k: st(v) for k, v in acc.items()}
out = dict(levels={}, group=grp, covered=sorted(covered), root=root, tips=sorted(tips))
n0 = sum(len(v) for v in cur["_e"].values())
L = [("now", {k: v for k, v in cur["_e"].items() if k in covered}, None), ("c", cur["_c"], None)]
for name, bud, rb in (("L1", len(covered), 0), ("L2", 32, 0), ("L3", 56, 0), ("L2c", 32, "cap"), ("R2", 32, True)): K = alloc(bud, rb); L.append((name, prims(K, rb), K))
for name, PR, K in L:
    ty = [p["type"] for v in PR.values() for p in v]
    out["levels"][name] = dict(prims=PR, K=K, n=len(ty), boxes=sum(t != "capsule" for t in ty), err=measure(PR))
    e = out["levels"][name]["err"]; print(f"{h:11s} {name:4s} n={len(ty):3d} box={out['levels'][name]['boxes']:3d} | phantom mean/p95/max {e['ph']} | uncovered {e['miss']} | tip {e['tph']} {e['tmiss']} | palm {e['pph']} {e['pmiss']}", flush=True)
json.dump(out, open(f"{D}/levels_{h}.json", "w")); print(h, round(time.time() - T0), "s", {n: K for n, K in L[4][2].items()})
