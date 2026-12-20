import json, sys, time, numpy as np
from pathlib import Path
from scipy.optimize import minimize
from deform.roll import RollRef, RollRig, paper
from deform.reduce_roll import Layer, ReducedRoll
name = sys.argv[1]; aniso = len(sys.argv) > 2 and sys.argv[2] == "aniso"   # python -m deform.fit_roll_layer roll_Et12
d = json.loads(Path(f"deform/out/{name}.json").read_text()); p = d["params"]
G = np.load(f"deform/out/{name}.G.npy")
ref = RollRef(paper(p["Et_MPa"]*1e6, p["Ez_MPa"]*1e6, p["Er_kPa"]*1e3, G_r=p["G_r_kPa"]*1e3), n_max=p["n_max"], n_z=50, G=G)
lay = Layer(ref); sw = np.sqrt(lay.W)
H = 1.5e-3
def tests(r, full=True):
    rig = RollRig(r, h=H)
    pin = rig.press([(0.0, 0.0), (np.pi, 0.0)], [np.full(2, d) for d in (2e-3, 5e-3)], field=2000 if full else 0)
    cf = [(45, None), (90, None), (None, 30)] if full else [(90, None)]
    Ks = []
    for a, s in cf:
        f = [(np.pi, 0.0), (np.radians(a/2), 0.0), (-np.radians(a/2), 0.0)] if a else [(np.pi, 0.0), (0.0, s/2e3), (0.0, -s/2e3)]
        Ks.append(rig.stiffness(f, 2e-3))
    return np.array([o["F"][0] for o in pin]), np.array([o["rad"][0] for o in pin]), np.array([o["bulge"] for o in pin]), Ks
t0 = time.time()
Ft, Rt, Bt, Kt = tests(ref)
_, _, _, Kt1 = tests(ref, False)
print(f"{name}: ref F {Ft.round(3)} rad {np.round(Rt*1e3,1)} bulge {np.round(Bt*1e3,3)}", flush=True)
def build(x, nm=-1, K=0):
    k, Tm, kap = np.exp(x[:3]); Tt = np.exp(x[3]) if aniso else Tm
    Gr = np.zeros_like(ref.G); cnt = 0
    for n in range(ref.n_max+1):
        Cl = lay.compliance(n, k, Tm, Tt, 0.0, kap); Gr[n] = Cl
        if n <= nm and K:
            R = sw[:,None]*(ref.G[n]-Cl)*sw[None,:]; ev, V = np.linalg.eigh(0.5*(R+R.T))
            top = np.argsort(ev)[::-1][:K]; top = top[ev[top] > 0]
            for j in top:
                phi = V[:,j]/sw; Gr[n] += ev[j]*np.outer(phi,phi); cnt += 1 if n == 0 else 2
    return ReducedRoll(ref, Gr), cnt
def obj(x, nm, K):
    r, _ = build(x, nm, K)
    F, R, _, Ks = tests(r, False)
    e = np.sum(np.log(F/Ft)**2) + 0.5*np.sum(np.log(np.maximum(R,1e-4)/Rt)**2)
    e += sum((np.linalg.norm(a-b)/np.linalg.norm(b))**2 for a, b in zip(Ks, Kt1))
    return e
x0 = np.log([1e6, 50.0, 3e7] + ([50.0] if aniso else []))
for nm, K in ((-1, 0), (2, 1), (4, 2)):
    r = minimize(obj, x0, args=(nm, K), method="Nelder-Mead", options=dict(maxiter=90 if not aniso else 120, xatol=0.02, fatol=1e-4))
    x0 = r.x
    rr, cnt = build(r.x, nm, K)
    F, R, B, Ks = tests(rr)
    eK = [np.abs(a-b).max()/np.abs(b).max() for a, b in zip(Ks, Kt)]
    v = np.exp(r.x)
    print(f"layer + modes n<={nm} K={K} ({cnt} modes): k {v[0]:.2e} Tm {v[1]:.2e} {'Tt %.2e ' % v[3] if aniso else ''}kappa {v[2]:.2e} reach {np.sqrt(v[1]/v[0])*1e3:.1f} mm obj {r.fun:.4f}"
          f"\n   F err {np.round((F/Ft-1)*100,1)}% rad {np.round(R*1e3,1)} (ref {np.round(Rt*1e3,1)}) bulge {np.round(B*1e3,3)} (ref {np.round(Bt*1e3,3)}) K err {np.round(np.array(eK)*100,1)}% (45, 90 deg, axial 30 mm)  ({time.time()-t0:.0f}s)", flush=True)
