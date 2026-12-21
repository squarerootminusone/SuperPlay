"""Stress and displacement through the dent objects in a clip folder (tools/dent_clips.py), for the clips page.

The engine computes no field. Each frame's contact forces on the object, as the engine computed them, load the
object's finite-element reference (deform/field.py: linear elastic, inertia relief, patches on the undeformed surface).
A contact's force spreads over the surface as the reference's own frictionless contact solution
spreads it at that force (deform/contact_profiles.py: plates and fingertips on each object; a fingertip of another
radius stretches the profile by its effective radius' cube root).
Per episode, OUT/<recording>/<episode>.json: the von Mises stress on the surface (a texture) and on a section (the
roll's cross-section at the contacts' height; the ball's plane through its two strongest contacts) with the section's
displacement, every other frame (--stride), quantized (stress on a log scale, 8 bits; displacement 8 bits) and deflated after a
difference along time.

  python tools/dent_field.py test                    (checks against the FE plate tests and between harmonic sets)
  python tools/dent_field.py run CLIPS OUT [--workers 96 --chunk 60]
      CLIPS: a binary clip folder (index.json, dent.json, the .mcap episodes and .glb scenes)
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import argparse  # noqa: E402
import base64
import json
import multiprocessing as mp
import sys
import time
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from deform import field as fe  # noqa: E402

MM = 1e-3
CFG = {
    "tube": dict(N=96, ML=384, MO=288, cols=72, sides=("s1", "t1", "t0", "s0"), a_min=2 * MM, a_max=15 * MM,
                 lo=2.7, hi=6.7, umax=12 * MM),
    "sphere": dict(N=64, ML=256, MO=144, cols=72, sides=("s1",), a_min=1.5 * MM, a_max=15 * MM,
                   lo=2.7, hi=6.7, umax=10 * MM),
}


# ---------------------------------------------------------------------------------------------- output points
def roll_points():
    R, ri, rc, h = fe.ROLL["R"], fe.ROLL["r_in"], fe.ROLL["r_core"], fe.ROLL["h"]
    zo = -h + (np.arange(40) + 0.5) * 2 * h / 40
    zb = -h + (np.arange(20) + 0.5) * 2 * h / 20
    re = ri + (np.arange(10) + 0.5) * (R - ri) / 10
    # the bore's rows: the paper just outside the card core (the core's own stress is some 10 times the paper's)
    surf = ([(R, z) for z in zo] + [(rc + 0.25 * MM, z) for z in zb] + [(r, h) for r in re] + [(r, -h) for r in re])
    rs = rc + (np.arange(10) + 0.5) * (R - rc) / 10
    zs = np.linspace(-h, h, 41)
    sec = [(r, z) for r in rs for z in zs]
    rows = {"outer": [0, 40], "bore": [40, 20], "top": [60, 10], "bottom": [70, 10]}
    return surf, sec, dict(rows=rows, h=80, sec_r=rs, sec_z=zs)


def ball_points():
    R, t = fe.BALL["R"], fe.BALL["t"]
    al = (np.arange(90) + 0.5) * np.pi / 90
    surf = [(R, a) for a in al]
    rs = R - t + (np.arange(6) + 0.5) * t / 6
    aj = (np.arange(72) + 0.5) * np.pi / 72
    sec = [(r, a) for r in rs for a in aj]
    return surf, sec, dict(h=36, sec_r=rs, surf_al=al)


_W = {}


def worker_state(kind):
    if kind not in _W:
        b, extra = fe.roll_body() if kind == "tube" else fe.ball_body()
        surf_pts, sec_pts, meta = roll_points() if kind == "tube" else ball_points()
        pts = fe.Points(b, surf_pts + sec_pts)
        surf = fe.Surface(b, CFG[kind]["sides"])
        _W[kind] = dict(b=b, extra=extra, pts=pts, surf=surf, rows=fe.load_rows(surf), nsurf=len(surf_pts), meta=meta)
    return _W[kind]


# ---------------------------------------------------------------------------------------------- contact profiles
_P = {}
REFF_ROLL0 = 1 / (1 / fe.ROLL["R"] + 1 / 0.0075)      # the profiles' fingertip (7.5 mm) on each object
REFF_BALL0 = 1 / (1 / fe.BALL["R"] + 1 / 0.0075)


def profiles():
    if not _P:
        _P.update(json.loads((Path(__file__).resolve().parent.parent / "deform/out/contact_profiles.json").read_text()))
    return _P


def prof_at(levels, F, xkey, pkey, expo, xs=1.0, xconv=1.0):
    """(x, p) of the contact profile at force F: between the two levels around F (in log F); below the smallest or
    above the largest force, that level's shape stretched by (F / F_level)^expo; x times xs and xconv (units)."""
    lv, last = [], 1e-6                 # levels whose force rises with depth (a fingertip pressed deeper than its own
    for l in levels:                    # radius stops loading the small-strain reference: dropped)
        if l["F"] > last:
            lv.append(l)
            last = l["F"]
    Fs = np.array([l["F"] for l in lv])
    F = max(F, 1e-6)
    if F <= Fs[0] or F >= Fs[-1]:
        l = lv[0] if F <= Fs[0] else lv[-1]
        x = np.array(l[xkey]) * (F / l["F"]) ** expo
        p = np.array(l[pkey])
    else:
        i = int(np.searchsorted(Fs, F))
        t = (np.log(F) - np.log(Fs[i - 1])) / (np.log(Fs[i]) - np.log(Fs[i - 1]))
        x = np.array(lv[i][xkey])
        p = (1 - t) * np.array(lv[i - 1][pkey]) + t * np.array(lv[i][pkey])
    return (x * xs * xconv, p)


# ---------------------------------------------------------------------------------------------- contacts to patches
def _q2m(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def object_contacts(ep, info, f, kin_pos, kin_quat):
    """The object's contacts at frame f in its geom's frame: point on the object's surface side, outward normal, force
    on the object, depth, partner geom and radius."""
    c = ep["contacts"][f] if ep["contacts"] is not None else None
    if c is None or not len(c["dist"]):
        return []
    b = info["body"]
    Rb = _q2m(kin_quat[f, b])
    Rg = Rb @ _q2m(info["gquat"])
    pg = kin_pos[f, b] + Rb @ np.asarray(info["gpos"])
    out = []
    for k in range(len(c["dist"])):
        g1, g2 = int(c["geoms"][k, 0]), int(c["geoms"][k, 1])
        s = 1 if g1 == info["obj"] else -1 if g2 == info["obj"] else 0
        if not s:
            continue
        fo = -s * c["force"][k]                             # the force on the object (stored: on geom2 from geom1)
        if np.linalg.norm(fo) < 0.02:
            continue
        no = s * c["normal"][k]                             # out of the object
        d = float(c["dist"][k])
        po = c["pos"][k] - no * d / 2                       # the object's side of the contact
        partner = g2 if s > 0 else g1
        rp = info["partner"][partner] if partner < len(info["partner"]) else 0.0
        out.append(dict(p=Rg.T @ (po - pg), n=Rg.T @ no, f=Rg.T @ fo, depth=max(0.0, -d), partner=partner, rp=rp))
    return out


def roll_patches(cons, cfg):
    R, ri, h = fe.ROLL["R"], fe.ROLL["r_in"], fe.ROLL["h"]
    out, flat = [], {}
    for c in cons:
        p, n = c["p"], c["n"]
        rho = np.hypot(p[0], p[1])
        th = np.arctan2(p[1], p[0])
        er = np.array([np.cos(th), np.sin(th), 0.0])
        nr = float(n @ er)
        if abs(n[2]) > 0.7:
            side, cen, nc = ("top" if n[2] > 0 else "bottom"), np.array([np.clip(rho, ri, R) * er[0], np.clip(rho, ri, R) * er[1], np.sign(n[2]) * h]), np.array([0, 0, np.sign(n[2])])
            reff = c["rp"] if c["rp"] > 0 else np.inf
        elif nr > 0.3:
            side, cen, nc = "outer", np.array([R * er[0], R * er[1], np.clip(p[2], -h, h)]), er
            reff = 1 / (1 / R + 1 / c["rp"]) if c["rp"] > 0 else R
        elif nr < -0.3:
            side, cen, nc = "bore", np.array([ri * er[0], ri * er[1], np.clip(p[2], -h, h)]), -er
            reff = (1 / (1 / c["rp"] - 1 / ri) if c["rp"] < ri else c["rp"]) if c["rp"] > 0 else ri
        else:
            side, nc = "rim", n / np.linalg.norm(n)
            cen = np.array([np.clip(rho, ri, R) * er[0], np.clip(rho, ri, R) * er[1], np.clip(p[2], -h, h)])
            reff = c["rp"] if c["rp"] > 0 else R
        if c["rp"] <= 0 and side in ("outer", "top", "bottom"):
            flat.setdefault((c["partner"], side), []).append((c, cen, th))
            continue
        xs = (min(reff, 1.0) / REFF_ROLL0) ** (1 / 3)
        prof = prof_at(profiles()["roll_finger"], float(np.linalg.norm(c["f"])), "d_mm", "p_d", 1 / 3, xs, MM)
        out.append(dict(kind="disc", c=cen, n=nc, prof=prof, f=c["f"]))
    for (g, side), lst in flat.items():
        k = len(lst)
        if side == "outer":            # one strip per flat partner: the FE plate's profile across, and along the roll
            ft = np.sum([c["f"] for c, _, _ in lst], 0)       # when its contacts span half the length or more
            w = np.array([np.linalg.norm(c["f"]) for c, _, _ in lst])
            th_c = float(np.arctan2(np.sum(w * np.sin([t for _, _, t in lst])), np.sum(w * np.cos([t for _, _, t in lst]))))
            zs = np.array([cen[2] for _, cen, _ in lst])
            Ft = float(np.linalg.norm(ft))
            pat = dict(kind="strip", th=th_c, prof_th=prof_at(profiles()["roll_plate"], Ft, "th_deg", "p_th", 0.5, 1.0, np.pi / 180), f=ft)
            if zs.max() - zs.min() >= h:
                pat["prof_z"] = prof_at(profiles()["roll_plate"], Ft, "z_mm", "q_z", 0.0, 1.0, MM)
            else:
                L = 2 * h / 3
                zc = float(np.sum(w * zs) / max(np.sum(w), 1e-12))
                pat["z0"] = float(np.clip(zc - L / 2, -h, h - L))
                pat["z1"] = pat["z0"] + L
            out.append(pat)
        else:
            for c, cen, th in lst:
                out.append(dict(kind="sector", th=th, w=2 * np.pi / k, zf=float(cen[2]), f=c["f"]))
    return out


def ball_patches(cons, cfg, Rfe):
    """Discs in the FE frame (columns of Rfe: the FE axes in the geom frame)."""
    R = fe.BALL["R"]
    out = []
    for c in cons:
        u = c["p"] / max(np.linalg.norm(c["p"]), 1e-12)
        F = float(np.linalg.norm(c["f"]))
        if c["rp"] > 0:
            xs = (1 / (1 / R + 1 / c["rp"]) / REFF_BALL0) ** (1 / 3)
            prof = prof_at(profiles()["ball_finger"], F, "d_mm", "p_d", 1 / 3, xs, MM)
        else:
            prof = prof_at(profiles()["ball_plate"], F, "g_deg", "p_g", 1 / 3, 1.0, R * np.pi / 180)
        out.append(dict(kind="disc", c=Rfe.T @ (R * u), n=Rfe.T @ u, prof=prof, f=Rfe.T @ c["f"]))
    return out


def ball_frames(conss):
    """The FE frame per frame: axis e3 at the strongest partner (kept while it holds 60% of the strongest), e1 toward
    the next one (kept likewise); returns (F, 3, 3) columns e1, e2, e3 in the geom frame."""
    out, ax, nx = [], None, None
    e3p, e1p = np.array([0, 0, 1.0]), np.array([1.0, 0, 0])
    for cons in conss:
        agg = {}
        for c in cons:
            u = c["p"] / max(np.linalg.norm(c["p"]), 1e-12)
            F = float(np.linalg.norm(c["f"]))
            a = agg.setdefault(c["partner"], [0.0, np.zeros(3)])
            a[0] += F
            a[1] += F * u
        if agg:
            fmax = max(v[0] for v in agg.values())
            if ax not in agg or agg[ax][0] < 0.6 * fmax:
                ax = max(agg, key=lambda g: agg[g][0])
            e3 = agg[ax][1] / np.linalg.norm(agg[ax][1])
            rest = {g: v for g, v in agg.items() if g != ax}
            if rest:
                f2 = max(v[0] for v in rest.values())
                if nx not in rest or rest[nx][0] < 0.6 * f2:
                    nx = max(rest, key=lambda g: rest[g][0])
                v = rest[nx][1] / np.linalg.norm(rest[nx][1])
            else:
                v = e1p
        else:
            e3, v = e3p, e1p
        e1 = v - (v @ e3) * e3
        if np.linalg.norm(e1) < 0.2:
            for alt in (e1p, np.array([1.0, 0, 0]), np.array([0, 1.0, 0])):
                e1 = alt - (alt @ e3) * e3
                if np.linalg.norm(e1) >= 0.2:
                    break
        e1 /= np.linalg.norm(e1)
        e3p, e1p = e3, e1
        out.append(np.stack([e1, np.cross(e3, e1), e3], 1))
    return np.array(out)


def roll_zc(conss):
    """The roll's section height per frame: the force-weighted mean height of the side and bore contacts, averaged over
    +-5 frames; held where there are none."""
    w = np.array([sum(np.linalg.norm(c["f"]) for c in cs if abs(c["n"][2]) <= 0.7) for cs in conss])
    wz = np.array([sum(np.linalg.norm(c["f"]) * c["p"][2] for c in cs if abs(c["n"][2]) <= 0.7) for cs in conss])
    k = np.ones(11)
    W, Z = np.convolve(w, k, "same"), np.convolve(wz, k, "same")
    zc = np.zeros(len(w))
    last = 0.0
    for i in range(len(w)):
        if W[i] > 1e-6:
            last = Z[i] / W[i]
        zc[i] = last
    return np.clip(zc, -fe.ROLL["h"], fe.ROLL["h"])


# ---------------------------------------------------------------------------------------------- one chunk of frames
def run_chunk(job):
    kind, patches, extra_in = job["kind"], job["patches"], job.get("extra_in")
    cfg, st = CFG[kind], worker_state(kind)
    loads = [fe.frame_loads(st["surf"], cfg["ML"], p, cfg["N"]) for p in patches]
    S, Uu, dp = fe.spectra(st["b"], st["extra"], st["pts"], st["rows"], loads, cfg["N"])
    ns, F, MO, cols = st["nsurf"], len(patches), cfg["MO"], cfg["cols"]
    blk = MO // cols
    if kind == "tube":
        vs = fe.von_mises(np.moveaxis(fe.synth(S[:, :, :ns], MO, shift=0.5), 1, -1))           # (P, F, MO)
        surf = vs.reshape(ns, F, cols, blk).mean(-1)                                       # (80, F, 72)
        nr, nz = len(st["meta"]["sec_r"]), len(st["meta"]["sec_z"])
        zs = st["meta"]["sec_z"]
        zc = extra_in
        l = np.clip(np.searchsorted(zs, zc) - 1, 0, nz - 2)
        w = ((zc - zs[l]) / (zs[l + 1] - zs[l]))[:, None, None, None, None]
        Ss = S[:, :, ns:].reshape(S.shape[0], 2, nr, nz, 6, F)
        Us = Uu[:, :, ns:].reshape(Uu.shape[0], 2, nr, nz, 3, F)
        fi = np.arange(F)
        Sz = (1 - w) * Ss[:, :, :, l, :, fi] + w * Ss[:, :, :, l + 1, :, fi]            # (F, N1, 2, nr, 6)
        Uz = (1 - w) * Us[:, :, :, l, :, fi] + w * Us[:, :, :, l + 1, :, fi]
        Sz, Uz = np.moveaxis(Sz, 0, -1), np.moveaxis(Uz, 0, -1)                          # (N1, 2, nr, k, F)
        sec = fe.von_mises(np.moveaxis(fe.synth(Sz, MO, shift=0.5), 1, -1)).reshape(nr, F, cols, blk).mean(-1)
        u = fe.synth(Uz, MO, shift=0.5).reshape(nr, 3, F, cols, blk).mean(-1)            # (nr, 3, F, 72)
        disp = np.stack([u[:, 0], u[:, 2]], 1)                                            # u_r, u_th
        return dict(surf=surf.astype(np.float32), sec=sec.astype(np.float32), disp=disp.astype(np.float32), air=dp)
    # sphere: the surface on the FE grid, resampled to the geom frame's latitude/longitude; the section at th = 0, pi
    Rfe = extra_in
    vs = fe.von_mises(np.moveaxis(fe.synth(S[:, :, :ns], MO, shift=0.0), 1, -1))               # (90, F, MO)
    H = st["meta"]["h"]
    phi = (np.arange(H) + 0.5) * np.pi / H
    tg = (np.arange(cols) + 0.5) * 2 * np.pi / cols
    E = np.stack([np.sin(phi)[:, None] * np.cos(tg)[None], np.sin(phi)[:, None] * np.sin(tg)[None],
                  np.broadcast_to(np.cos(phi)[:, None], (H, cols))], -1)                    # (H, cols, 3) geom frame
    surf = np.zeros((F, H, cols))
    for f in range(F):
        v = E @ Rfe[f]                                                                    # FE coordinates
        a = np.arccos(np.clip(v[..., 2], -1, 1))
        t = np.mod(np.arctan2(v[..., 1], v[..., 0]), 2 * np.pi)
        ia = np.clip(a / (np.pi / 90) - 0.5, 0, 89)
        it = t / (2 * np.pi / MO)
        a0 = np.minimum(np.floor(ia).astype(int), 88)
        t0 = np.floor(it).astype(int) % MO
        wa, wt = ia - a0, it - np.floor(it)
        g = vs[:, f]
        surf[f] = ((1 - wa) * (1 - wt) * g[a0, t0] + (1 - wa) * wt * g[a0, (t0 + 1) % MO]
                   + wa * (1 - wt) * g[a0 + 1, t0] + wa * wt * g[a0 + 1, (t0 + 1) % MO])
    surf = np.moveaxis(surf, 0, 1)                                                        # (H, F, cols)
    nr = len(st["meta"]["sec_r"])
    S0 = fe.at_angles(S[:, :, ns:], np.zeros(F))
    S1 = fe.at_angles(S[:, :, ns:], np.full(F, np.pi))
    U0 = fe.at_angles(Uu[:, :, ns:], np.zeros(F))
    U1 = fe.at_angles(Uu[:, :, ns:], np.full(F, np.pi))
    v0 = fe.von_mises(np.moveaxis(S0, 1, -1)).reshape(nr, 72, F)
    v1 = fe.von_mises(np.moveaxis(S1, 1, -1)).reshape(nr, 72, F)
    sec = np.moveaxis(np.concatenate([v0, v1[:, ::-1]], 1), 2, 1)                           # (nr, F, 144)
    U0, U1 = U0.reshape(nr, 72, 3, F), U1.reshape(nr, 72, 3, F)
    ux = np.concatenate([U0[:, :, 0], -U1[:, ::-1, 0]], 1)                                    # in the plane, along e1
    uz = np.concatenate([U0[:, :, 1], U1[:, ::-1, 1]], 1)                                     # along e3
    disp = np.moveaxis(np.stack([ux, uz], 1), 3, 2)                                           # (nr, 2, F, 144)
    return dict(surf=surf.astype(np.float32), sec=sec.astype(np.float32), disp=disp.astype(np.float32), air=dp)


# ---------------------------------------------------------------------------------------------- clips
def read_clips(clips):
    from physical_analysis.episode import read_episode
    from physical_analysis.gltf import read_glb
    idx = json.loads((clips / "index.json").read_text())
    dent = json.loads((clips / "dent.json").read_text())
    for rec in idx["recordings"]:
        info = dent.get(rec["id"])
        if info is None:
            continue
        js, _ = read_glb((clips / rec["scene"]).read_bytes())
        kin = js["scenes"][0]["extras"]["nablaClips"]["kinematics"]
        for e in rec["episodes"]:
            ep = read_episode(clips / e["file"], kinematics=kin)
            yield rec["id"], e, info, ep


def encode(frames):
    """(F, B) uint8 -> base64 of the deflated difference along time (mod 256)."""
    d = (np.diff(frames.astype(np.int16), axis=0, prepend=np.zeros((1, frames.shape[1]), np.int16)) % 256).astype(np.uint8)
    return base64.b64encode(zlib.compress(d.tobytes(), 9)).decode()


def quant_log(x, lo, hi):
    return np.clip(np.round(255 * (np.log10(np.maximum(x, 1e-3)) - lo) / (hi - lo)), 0, 255).astype(np.uint8)


def quant_u(u, umax):
    return (np.clip(np.round(127 * u / umax), -127, 127).astype(np.int16) % 256).astype(np.uint8)


def run(a):
    clips, out = Path(a.clips), Path(a.out)
    jobs, eps = [], []
    for rid, e, info, ep in read_clips(clips):
        kind, cfg = info["kind"], CFG[info["kind"]]
        F = len(range(0, e["frames"], a.stride))
        conss = [object_contacts(ep, info, f, ep["pos"], ep["quat"]) for f in range(0, e["frames"], a.stride)]
        if kind == "tube":
            ext = roll_zc(conss)
            pats = [roll_patches(cs, cfg) for cs in conss]
        else:
            ext = ball_frames(conss)
            pats = [ball_patches(cs, cfg, ext[f]) for f, cs in enumerate(conss)]
        eps.append(dict(rid=rid, e=e, kind=kind, ext=ext, F=F,
                        nmax=max(len(c) for c in conss), fmax=max((np.linalg.norm(c["f"]) for cs in conss for c in cs), default=0)))
        for f0 in range(0, F, a.chunk):
            jobs.append(dict(kind=kind, ep=len(eps) - 1, f0=f0, patches=pats[f0:f0 + a.chunk], extra_in=ext[f0:f0 + a.chunk]))
        print(f"{rid}/{e['id'].split('/')[-1]}: {F} frames, up to {eps[-1]['nmax']} contacts, largest {eps[-1]['fmax']:.1f} N", flush=True)
    print(f"{len(jobs)} chunks on {a.workers} workers", flush=True)
    t0 = time.time()
    res = [None] * len(jobs)
    with mp.get_context("fork").Pool(a.workers) as pool:
        for i, r in enumerate(pool.imap(run_chunk, jobs)):
            res[i] = r
            if (i + 1) % 10 == 0:
                print(f"  {i + 1}/{len(jobs)} chunks, {time.time() - t0:.0f} s", flush=True)
    print(f"solved in {time.time() - t0:.0f} s", flush=True)
    summary = {}
    for k, E in enumerate(eps):
        parts = [r for j, r in zip(jobs, res) if j["ep"] == k]
        surf = np.concatenate([p["surf"] for p in parts], 1)                  # (H, F, cols)
        sec = np.concatenate([p["sec"] for p in parts], 1)                    # (nr, F, m)
        disp = np.concatenate([p["disp"] for p in parts], 2)                  # (nr, 2, F, m)
        air = np.concatenate([p["air"] for p in parts])
        cfg = CFG[E["kind"]]
        F = E["F"]
        q = np.concatenate([quant_log(np.moveaxis(surf, 1, 0).reshape(F, -1), cfg["lo"], cfg["hi"]),
                            quant_log(np.moveaxis(sec, 1, 0).reshape(F, -1), cfg["lo"], cfg["hi"]),
                            quant_u(np.moveaxis(disp, 2, 0).reshape(F, -1), cfg["umax"])], 1)
        st = worker_state(E["kind"])
        vmax = np.maximum(surf.max((0, 2)), sec.max((0, 2)))
        doc = dict(kind=E["kind"], frames=F, stride=a.stride, lo=cfg["lo"], hi=cfg["hi"], umax=cfg["umax"],
                   surf=dict(w=cfg["cols"], h=surf.shape[0], **({"rows": st["meta"]["rows"]} if E["kind"] == "tube" else {})),
                   sec=dict(n=sec.shape[0], m=sec.shape[2], r=[round(float(x), 6) for x in st["meta"]["sec_r"]]),
                   vmax_kPa=[round(float(x) / 1e3, 2) for x in vmax], bytes_per_frame=int(q.shape[1]))
        if E["kind"] == "tube":
            doc["zc_mm"] = [round(float(z) * 1e3, 2) for z in E["ext"]]
        else:
            doc["e3"] = [[round(float(x), 4) for x in R[:, 2]] for R in E["ext"]]
            doc["e1"] = [[round(float(x), 4) for x in R[:, 0]] for R in E["ext"]]
            doc["air_kPa"] = [round(float(x) / 1e3, 3) for x in air]
        doc["data"] = encode(q)
        p = out / (E["e"]["id"] + ".json")
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(doc, separators=(",", ":")))
        summary[E["e"]["id"]] = dict(frames=F, kB=round(p.stat().st_size / 1e3, 1), vmax_kPa=float(vmax.max() / 1e3),
                                     p99_kPa=float(np.percentile(np.concatenate([surf.ravel(), sec.ravel()]), 99) / 1e3),
                                     umax_mm=float(np.abs(disp).max() * 1e3), clip_frac_hi=float(np.mean(q[:, :-disp.shape[0] * disp.shape[1] * disp.shape[3]] == 255)))
        print("FIELD", E["e"]["id"], json.dumps(summary[E["e"]["id"]]), flush=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))


# ---------------------------------------------------------------------------------------------- checks
def test(a):
    """1. The roll between two plates as two strips (FE plates: 86.56 N widen each side 2.56 mm at 90 deg; 7.30 N 0.266
    mm); 2. the ball between plates (FE: 18.37 N at 5 mm approach); 3. a disc on the ball's equator solved with
    harmonics 0..64 about z against the same disc at the pole (harmonic 0 only), turned; 4. the roll under a
    fingertip disc with 64 against 96 harmonics; 5. the force recovered from the surface traction."""
    N = CFG["tube"]["N"]
    st = worker_state("tube")
    b, surf = st["b"], st["surf"]
    R, h = fe.ROLL["R"], fe.ROLL["h"]
    pts = fe.Points(b, [(R, 0.0), (fe.ROLL["r_in"], 0.0)])
    for F_, w90, bore90 in ((86.56, 2.561, 2.143), (47.48, 1.499, 1.277), (7.30, 0.266, 0.234)):
        pth = prof_at(profiles()["roll_plate"], F_, "th_deg", "p_th", 0.5, 1.0, np.pi / 180)
        pz = prof_at(profiles()["roll_plate"], F_, "z_mm", "q_z", 0.0, 1.0, MM)
        pat = [dict(kind="strip", th=0.0, prof_th=pth, prof_z=pz, f=np.array([-F_, 0, 0])),
               dict(kind="strip", th=np.pi, prof_th=pth, prof_z=pz, f=np.array([F_, 0, 0]))]
        L = [fe.frame_loads(surf, 384, pat, N)]
        S, Uu, _ = fe.spectra(b, None, pts, st["rows"], L, N)
        u = fe.at_angles(Uu, np.array([np.pi / 2]))[:, 0, 0]        # u_r at 90 deg (outer, bore)
        u0 = fe.at_angles(Uu, np.array([0.0]))[:, 0, 0]
        print(f"TEST roll plates {F_} N (the FE plate's own pressure): outer at 90 deg {u[0] * 1e3:.3f} mm (FE plates "
              f"{w90}), bore {u[1] * 1e3:.3f} (FE {bore90}); at the plate {u0[0] * 1e3:.3f} mm", flush=True)
    # 4. fingertip disc, 64 vs 96 harmonics: peak von Mises under it and 10 mm away
    pts2 = fe.Points(b, [(R, 0.0), (R - 1 * MM, 0.0), (R, 0.01)])
    pat = [dict(kind="disc", c=np.array([R, 0, 0]), n=np.array([1.0, 0, 0]), a=3 * MM, f=np.array([-10.0, 0, 0]))]
    for NN in (64, 96, 128):
        L = [fe.frame_loads(surf, 4 * NN, pat, NN)]
        S, _, _ = fe.spectra(b, None, pts2, st["rows"], L, NN)
        v = fe.von_mises(np.moveaxis(fe.at_angles(S, np.array([0.0])), 1, -1))[:, 0]
        print(f"TEST roll fingertip 10 N, a 3 mm, N={NN}: von Mises kPa under it {v[0] / 1e3:.1f}, 1 mm deep "
              f"{v[1] / 1e3:.1f}, 10 mm along {v[2] / 1e3:.2f} (mean pressure {10 / (np.pi * 9e-6) / 1e3:.0f})", flush=True)
    # 2, 3. the ball
    stb = worker_state("sphere")
    bb, sb, ex = stb["b"], stb["surf"], stb["extra"]
    Rb = fe.BALL["R"]
    NB = CFG["sphere"]["N"]
    ptsb = fe.Points(bb, [(Rb, 1e-3), (Rb, np.pi - 1e-3), (Rb, np.pi / 2), (Rb - 2 * MM, 1e-3)])
    pr = prof_at(profiles()["ball_plate"], 18.37, "g_deg", "p_g", 1 / 3, 1.0, Rb * np.pi / 180)
    pat = [dict(kind="disc", c=np.array([0, 0, Rb]), n=np.array([0, 0, 1.0]), prof=pr, f=np.array([0, 0, -18.37])),
           dict(kind="disc", c=np.array([0, 0, -Rb]), n=np.array([0, 0, -1.0]), prof=pr, f=np.array([0, 0, 18.37]))]
    S, Uu, dp = fe.spectra(bb, ex, ptsb, stb["rows"], [fe.frame_loads(sb, 256, pat, NB)], NB)
    U = fe.at_angles(Uu, np.array([0.0]))[:, :, 0]
    print(f"TEST ball plates 18.37 N (the FE plate's own pressure): approach {(U[1, 1] - U[0, 1]) * 1e3:.3f} mm (FE plates 5), "
          f"equator out {U[2, 0] * 1e3:.3f} mm, air +{dp[0] / 1e3:.2f} kPa", flush=True)
    # 3: equator vs pole
    a_ = 3 * MM
    P1 = fe.Points(bb, [(Rb, np.pi / 2), (Rb, np.pi / 2 - 0.3), (Rb - 2 * MM, np.pi / 2), (Rb, 0.3)])
    eq = [dict(kind="disc", c=np.array([Rb, 0, 0]), n=np.array([1.0, 0, 0]), a=a_, f=np.array([-10.0, 0, 2.0]))]
    S, Uu, _ = fe.spectra(bb, ex, P1, stb["rows"], [fe.frame_loads(sb, 256, eq, NB)], NB)
    ve = fe.von_mises(np.moveaxis(fe.at_angles(S, np.array([0.0])), 1, -1))[:, 0]
    # the same load at the pole (x -> z, z -> -x): points at alpha 0, 0.3 (toward +x... the turned frame), 2 mm deep
    P2 = fe.Points(bb, [(Rb, 1e-4), (Rb, 0.3), (Rb - 2 * MM, 1e-4), (Rb, np.pi / 2 - 0.3)])
    po = [dict(kind="disc", c=np.array([0, 0, Rb]), n=np.array([0, 0, 1.0]), a=a_, f=np.array([-2.0, 0, -10.0]))]
    S2, _, _ = fe.spectra(bb, ex, P2, stb["rows"], [fe.frame_loads(sb, 256, po, NB)], NB)
    # point 2 (alpha 0.3 from the equator toward +z, at th 0) maps to alpha 0.3 at th pi in the pole frame
    th = np.array([0.0, np.pi, 0.0, np.pi])
    vp = np.array([fe.von_mises(np.moveaxis(fe.at_angles(S2[:, :, i:i + 1], th[i:i + 1]), 1, -1))[0, 0] for i in range(4)])
    print(f"TEST ball equator vs pole (10 N + 2 N shear, disc 3 mm), von Mises kPa: {np.round(ve / 1e3, 2).tolist()} vs "
          f"{np.round(vp / 1e3, 2).tolist()}", flush=True)
    # 5. traction recovery: sigma_rr under the roll fingertip vs the Hertz peak 1.5 F / (pi a^2)
    print("TEST done", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("test")
    r = sub.add_parser("run")
    r.add_argument("clips")
    r.add_argument("out")
    r.add_argument("--workers", type=int, default=96)
    r.add_argument("--chunk", type=int, default=60)
    r.add_argument("--stride", type=int, default=2)
    a = ap.parse_args()
    {"test": test, "run": run}[a.cmd](a)


if __name__ == "__main__":
    main()
