"""Scores of tools/selfgeom.py's shape sets: open-hand overlaps, and on recorded frames how well each set's overlaps
match the visual meshes', with P2P's self-collision filter (SimToolReal's adjacent links) left out.

    python selfgeom_stats.py SG.npz [--min 0.5]   (depths in mm)
"""
import argparse
import json

import numpy as np

# Play2Perfect robots._SHARPA_SELF_COLLISION_FILTER, hand part (jointed pairs are skipped by MuJoCo's parent filter
# except across the knuckle links, which these name): palm-thumb MC, palm-proximal phalanges, pinky MC-pinky PP,
# thumb MC-thumb PP
P2P_FILTER = {("left_hand_C_MC", "left_thumb_MC"), ("left_hand_C_MC", "left_index_PP"),
              ("left_hand_C_MC", "left_middle_PP"), ("left_hand_C_MC", "left_ring_PP"),
              ("left_pinky_MC", "left_pinky_PP"), ("left_thumb_MC", "left_thumb_PP")}


def short(n):
    return n.replace("left_", "").replace("hand_C_MC", "palm")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("npz")
    ap.add_argument("--min", type=float, default=0.5, help="mm: an overlap shallower than this does not count")
    ap.add_argument("--pairs", action="store_true")
    a = ap.parse_args()
    z = np.load(a.npz)
    R, sets, bodies = z["rows"], list(z["sets"]), list(z["bodies"])
    nf = json.loads(str(z["nframes"]))
    filt = lambda b1, b2: tuple(sorted((bodies[int(b1)], bodies[int(b2)]))) in {tuple(sorted(p)) for p in P2P_FILTER}
    keep = np.array([not filt(r[3], r[4]) for r in R], bool) if len(R) else np.zeros(0, bool)
    R = R[keep]
    R = R[R[:, 6] * 1e3 >= a.min]
    rest = R[R[:, 0] == 0]
    print(f"open hand, overlaps >= {a.min} mm (P2P filter applied):")
    for s in range(len(sets)):
        x = rest[rest[:, 5] == s]
        print(f"  {sets[s]:5s} {len(x)} " + ", ".join(f"{short(bodies[int(r[3])])}/{short(bodies[int(r[4])])} "
                                                       f"{r[6] * 1e3:.1f}" for r in x))
    for src, name in ((1, "nm"), (2, "isaac")):
        if name not in nf:
            continue
        X = R[R[:, 0] == src]
        n = nf[name]
        key = lambda r: (int(r[1]), int(r[2]), int(r[3]), int(r[4]))
        by = {s: {key(r): r[6] for r in X[X[:, 5] == s]} for s in range(len(sets))}
        mesh = by[sets.index("mesh")]
        frames_mesh = {k[:2] for k in mesh}
        print(f"\n{name}: {n} frames; mesh overlaps in {len(frames_mesh) / n:.1%} of frames, "
              f"{len(mesh)} pair-frames, mean {np.mean(list(mesh.values())) * 1e3 if mesh else 0:.1f} mm")
        print("  set    frames  pair-frames  caught(mesh pairs the set also overlaps)  false(set overlaps, mesh not)"
              "  false mean mm")
        for s in range(len(sets)):
            if sets[s] == "mesh":
                continue
            S = by[s]
            caught = sum(1 for k in mesh if k in S)
            false = [v for k, v in S.items() if k not in mesh]
            fr = {k[:2] for k in S}
            print(f"  {sets[s]:5s}  {len(fr) / n:6.1%}  {len(S):10d}  {caught / max(len(mesh), 1):8.1%} of {len(mesh)}"
                  f"          {len(false):8d} ({len(false) / n:.2f}/frame)        {np.mean(false) * 1e3 if false else 0:.1f}")
        if a.pairs:
            for s in range(len(sets)):
                cnt = {}
                for k, v in by[s].items():
                    p = f"{short(bodies[k[2]])}/{short(bodies[k[3]])}"
                    c = cnt.setdefault(p, [0, 0.0])
                    c[0] += 1
                    c[1] += v
                top = sorted(cnt.items(), key=lambda kv: -kv[1][0])[:10]
                print(f"  {sets[s]:5s} " + "; ".join(f"{p} {c[0] / n:.1%} {c[1] / c[0] * 1e3:.1f}mm" for p, c in top))


if __name__ == "__main__":
    main()
