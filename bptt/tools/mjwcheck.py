"""Contacts of the engine against MuJoCo Warp and MuJoCo C at the same states, pair by pair (count and depths).

Input: a p2pcheck --dump directory (start states, the engine's contact tables, each world's MuJoCo model). Runs in an
environment with mujoco and mujoco_warp (the engine is not needed). Per geom-type combination it reports the fraction
of compared pairs whose contacts differ for each comparison: engine vs C, engine vs Warp, Warp vs C. A pair differs
when the counts differ or a sorted depth differs by more than --tol (Warp runs in float32).

    python tools/mjwcheck.py DUMP_DIR OUT.json [--tol 2e-5]
"""
import argparse
import json
from pathlib import Path

import mujoco
import numpy as np


def kind(m, names):
    t = sorted(str(mujoco.mjtGeom(int(m.geom_type[m.geom(n).id]))).split(".")[-1].replace("mjGEOM_", "") for n in names)
    return "/".join(t)


def by_pair(items, m, names_of):
    out = {}
    for g1, g2, dist, pos in items:
        key = tuple(sorted((names_of(g1), names_of(g2))))
        out.setdefault(key, []).append((float(dist), list(map(float, pos))))
    return out


def differs(a, b, tol):
    if len(a) != len(b):
        return True
    da, db = sorted(x[0] for x in a), sorted(x[0] for x in b)
    return bool(len(da)) and max(abs(x - y) for x, y in zip(da, db)) > tol


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dump")
    ap.add_argument("out")
    ap.add_argument("--tol", type=float, default=2e-5)
    ap.add_argument("--keep", type=int, default=20, help="detailed differing cylinder pairs kept")
    a = ap.parse_args()
    import warp as wp
    import mujoco_warp as mjw
    wp.config.quiet = True
    dd = Path(a.dump)
    S = np.load(dd / "states.npz")
    pn = json.loads((dd / "pairs.json").read_text())["pnames"]
    Q, CP, CD, CX = S["q"], S["cpair"], S["cdist"], S["cpos"]          # (T, B, ...)
    T, B = Q.shape[:2]
    stats, detail = {}, []

    def tally(k, which, bad):
        s = stats.setdefault(k, {"pairs": 0, "eng_vs_c": 0, "eng_vs_warp": 0, "warp_vs_c": 0, "eng_vs_cnative": 0})
        if which == "pairs":
            s["pairs"] += 1
        elif bad:
            s[which] += 1

    for i in range(B):
        mjm = mujoco.MjModel.from_binary_path(str(dd / f"w{i}.mjb"))
        mjm.opt.disableflags &= ~int(mujoco.mjtDisableBit.mjDSBL_MIDPHASE)   # (Warp has its own broad phase)
        name = lambda g: mjm.geom(int(g)).name
        mjd = mujoco.MjData(mjm)
        mjd.qpos[:] = Q[0, i]
        mujoco.mj_forward(mjm, mjd)
        m = mjw.put_model(mjm)
        try:
            d = mjw.put_data(mjm, mjd, nworld=T, nconmax=T * 256, njmax=T * 1024)
        except TypeError:
            d = mjw.put_data(mjm, mjd, nworld=T, naconmax=T * 256, njmax=1024)
        d.qpos.assign(wp.array(Q[:, i].astype(np.float32), dtype=float))
        d.qvel.zero_()
        mjw.forward(m, d)
        wp.synchronize()
        n = int(d.nacon.numpy()[0])
        wid = d.contact.worldid.numpy()[:n]
        geom = d.contact.geom.numpy()[:n]
        dist = d.contact.dist.numpy()[:n]
        pos = d.contact.pos.numpy()[:n]
        mc = mujoco.MjModel.from_binary_path(str(dd / f"w{i}.mjb"))   # MuJoCo C as p2pcheck stepped it
        dc = mujoco.MjData(mc)
        mn = mujoco.MjModel.from_binary_path(str(dd / f"w{i}.mjb"))   # MuJoCo C with its native CCD (nativeccd on)
        mn.opt.disableflags &= ~int(mujoco.mjtDisableBit.mjDSBL_NATIVECCD)
        dn = mujoco.MjData(mn)
        for t in range(T):
            dc.qpos[:] = Q[t, i]
            dc.qvel[:] = 0.0
            mujoco.mj_forward(mc, dc)
            C = by_pair([(dc.contact[j].geom[0], dc.contact[j].geom[1], dc.contact[j].dist, dc.contact[j].pos)
                         for j in range(dc.ncon)], mc, name)
            dn.qpos[:] = Q[t, i]
            dn.qvel[:] = 0.0
            mujoco.mj_forward(mn, dn)
            N = by_pair([(dn.contact[j].geom[0], dn.contact[j].geom[1], dn.contact[j].dist, dn.contact[j].pos)
                         for j in range(dn.ncon)], mn, name)
            sel = wid == t
            W = by_pair(list(zip(geom[sel, 0], geom[sel, 1], dist[sel], pos[sel])), mjm, name)
            E = {}
            for k in range(CP.shape[2]):
                p = int(CP[t, i, k])
                if p >= 0:
                    E.setdefault(tuple(sorted(pn[p])), []).append((float(CD[t, i, k]), CX[t, i, k].tolist()))
            for key in set(E) | set(C) | set(W) | set(N):
                kk = kind(mjm, key)
                e, c, w = E.get(key, []), C.get(key, []), W.get(key, [])
                tally(kk, "pairs", False)
                bec, bew, bwc = differs(e, c, a.tol), differs(e, w, a.tol), differs(w, c, a.tol)
                tally(kk, "eng_vs_c", bec)
                tally(kk, "eng_vs_warp", bew)
                tally(kk, "warp_vs_c", bwc)
                tally(kk, "eng_vs_cnative", differs(e, N.get(key, []), a.tol))
                if "CYLINDER" in kk and (bec or bew) and len(detail) < a.keep:
                    detail.append({"world": i, "step": t, "pair": key, "engine": e, "warp": w, "c": c,
                                   "c_native": N.get(key, [])})
        print(f"world {i}: {n} Warp contacts over {T} states", flush=True)
    frac = {k: {x: (v[x] / v["pairs"] if v["pairs"] else None) for x in ("eng_vs_c", "eng_vs_warp", "warp_vs_c", "eng_vs_cnative")}
            | {"pairs": v["pairs"]} for k, v in stats.items()}
    out = {"tol": a.tol, "states": int(T * B), "by_kind": frac, "detail": detail}
    Path(a.out).write_text(json.dumps(out, indent=1))
    for k, v in sorted(frac.items()):
        print(f"{k:20s} pairs {v['pairs']:6d}  eng-C {v['eng_vs_c']:.4f}  eng-Warp {v['eng_vs_warp']:.4f}  "
              f"Warp-C {v['warp_vs_c']:.4f}  eng-Cnative {v['eng_vs_cnative']:.4f}")


if __name__ == "__main__":
    main()
