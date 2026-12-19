"""Kinks in a clip's normal force on the object (Physical Analysis' plot): from record.py export's replay folder
(MuJoCo C forces at the engine's recorded states) and the subset recording (record.npz: ctrl, qvel), per episode:
the summed normal force split into hand and table, which hand body carries the spikes, how often hand contacts
switch on and off between frames, and how the spikes line up with the finger servo targets changing.
  python3 tools/forcekinks.py CLIPREC [EP]        (CLIPREC: subtype.py's folder, holding replay/ and record.npz)"""
import json
import sys
from pathlib import Path

import numpy as np

rec = Path(sys.argv[1]); rp = rec / "replay"
sc = json.loads((rp / "scene.json").read_text()); gn = sc["geom_names"]; og = set(sc["obj_geoms"])
z = np.load(rec / "record.npz"); CT, QV = z["ctrl"], z["qvel"]
part = lambda g: "table" if gn[g] == "table" else ("obj" if g in og else gn[g].split("_geom")[0].replace("left_", ""))


def load(e):
    d = json.loads((rp / f"ep{e}.json").read_text()); b = (rp / f"ep{e}.bin").read_bytes(); o = d["offsets"]
    C = np.frombuffer(b[o["contacts"]:o["cgeoms"]], np.float32).reshape(-1, 10)
    G = np.frombuffer(b[o["cgeoms"]:o["cstart"]], np.int32).reshape(-1, 2)
    S = np.frombuffer(b[o["cstart"]:], np.int32)
    return d, C, G, S


def series(e):
    d, C, G, S = load(e); F = d["frames"]
    hand, table, by = np.zeros(F), np.zeros(F), {}
    keys = []
    for t in range(F):
        ks = set()
        for i in range(S[t], S[t + 1]):
            g1, g2 = G[i]
            if g1 not in og and g2 not in og: continue
            other = g2 if g1 in og else g1
            fn = abs(float(C[i, 3:6] @ C[i, 6:9]))         # normal part of the world force
            p = part(other)
            if p == "table": table[t] += fn
            else:
                hand[t] += fn; by.setdefault(p, np.zeros(F))[t] += fn; ks.add((p, int(other)))
        keys.append(ks)
    return d, hand, table, by, keys


eps = [int(sys.argv[2])] if len(sys.argv) > 2 else range(len(list(rp.glob("ep*.json"))))
for e in eps:
    d, hand, table, by, keys = series(e); tot = hand + table; F = len(tot)
    zero = np.flatnonzero(tot < 1e-6); t = np.arange(F) * d["dt"]
    big = np.argsort(tot)[::-1][:3]
    print(f"ep{e} {d['kind']} frames {F}: peaks " + ", ".join(f"{tot[i]:.0f} N at {t[i]:.2f} s" for i in sorted(big))
          + f"; zero frames {len(zero)}" + (f" ({t[zero[0]]:.2f}-{t[zero[-1]]:.2f} s)" if len(zero) else ""), flush=True)
    if len(eps) > 1: continue
    df = np.diff(hand); alt = -np.mean(df[1:] * df[:-1]) / np.mean(df ** 2)   # 0.5: frame-to-frame sawtooth, <0 smooth
    print(f"  hand p50 {np.median(hand[hand > 0]):.1f} N, table p50 {np.median(table[table > 0]):.1f} N; frame-to-frame change of the hand force: "
          f"median |d| {np.median(np.abs(df)):.1f} N, sawtooth score {alt:.2f} (0.5 = flips every frame)")
    flips = np.array([len(keys[i] ^ keys[i - 1]) for i in range(1, F)])
    print(f"  hand contacts (body, geom) switching on or off per frame: mean {flips.mean():.2f}; frames with a switch {np.mean(flips > 0):.2f}")
    # spikes: the hand force over 1.5x its 9-frame median and over 10 N above it
    from numpy.lib.stride_tricks import sliding_window_view as sw
    med = np.median(sw(np.pad(hand, 4, mode="edge"), 9), -1)
    sp = np.flatnonzero((hand > 1.5 * med) & (hand - med > 10))
    print(f"  spikes {len(sp)}: share with a contact switching on that frame {np.mean([any(k not in keys[i - 1] for k in keys[i]) for i in sp if i > 0]):.2f}; "
          f"against all frames {np.mean([any(k not in keys[i - 1] for k in keys[i]) for i in range(1, F)]):.2f}")
    share = {p: by[p][sp].sum() / hand[sp].sum() for p in by}
    print("  spike force by hand body: " + ", ".join(f"{p} {v:.2f}" for p, v in sorted(share.items(), key=lambda x: -x[1])[:6]))
    fing = slice(7, CT.shape[2]); dc = np.abs(np.diff(CT[:, e, fing], axis=0)).sum(-1)       # change of the finger servo targets, rad
    n = min(len(dc), F - 1); dh = np.abs(np.diff(hand))[:n]
    print(f"  finger targets: median change per step {np.median(dc):.3f} rad summed over {CT.shape[2] - 7}; at spikes {np.median(dc[np.clip(sp - 1, 0, n - 1)]):.3f}; "
          f"corr(|d target|, |d hand force|) {np.corrcoef(dc[:n], dh)[0, 1]:.2f}; target sawtooth score "
          f"{-np.mean((np.diff(CT[:, e, fing], axis=0)[1:] * np.diff(CT[:, e, fing], axis=0)[:-1]).sum(-1)) / np.mean((np.diff(CT[:, e, fing], axis=0) ** 2).sum(-1)):.2f}")
    ov = QV[:, e, -6:-3]; ow = QV[:, e, -3:]
    print(f"  object speed at spikes p50 {np.median(np.linalg.norm(ov[sp], axis=-1)):.3f} m/s, all frames {np.median(np.linalg.norm(ov[:F], axis=-1)):.3f}; "
          f"spin at spikes {np.median(np.linalg.norm(ow[sp], axis=-1)):.2f} rad/s, all {np.median(np.linalg.norm(ow[:F], axis=-1)):.2f}")
    np.savez(rec / f"kinks_ep{e}.npz", hand=hand, table=table, **{f"by_{p}": v for p, v in by.items()})
