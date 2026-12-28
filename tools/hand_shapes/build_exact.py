"""The exact level (task.hand_shapes=exact): build_exact.py MESHES [HAND ...] -> handplay/assets/<hand>_surfaces_exact.npz and the level in
<hand>_shapes.json. MESHES: a handplay/assets folder with the hands' original meshes. About a minute a hand.

Every link is one smooth surface, a grid of signed distances to its own mesh as coefficients of a quadratic B-spline (mm, int16; cells 0.5 mm,
0.75 mm on links over 36 mm that are no fingertip, 1 mm on the palm). The distance is measured from where the centre of a 2 mm ball can be, which bridges notches the
ball does not fit into and keeps hollow links closed. Links that are the same part share one grid, turned and moved."""
import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as nd
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from skimage.measure import marching_cubes

sys.path[:0] = [str(Path(__file__).resolve().parent)]
import hand
OUT = Path(__file__).resolve().parents[2] / "handplay/assets"
BALL, FIT, BEHIND = 2.0, 5.0, 5.0  # the ball; it stays within BEHIND of where a ball of radius FIT fits (not inside hollow links)
SEAL, DEEP = 12.0, 4.0  # hollow shells: no further in than DEEP behind a ball of radius SEAL
HANDS = dict(sharpa="left_hand_C_MC", sharpa_w02="left_hand_C_MC", dex5s="left_palm_link", dex5_1="left_base_link00")
rng = np.random.default_rng(0)


def cross(T):
    return np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])


def sample(T, per_mm2, cap):
    """Points spread evenly over triangles, and their normals."""
    c = cross(T); a = np.linalg.norm(c, axis=1); n = int(min(cap, a.sum() / 2 * per_mm2))
    j = rng.choice(len(T), n, p=a / a.sum()); w = rng.dirichlet((1, 1, 1), n)
    return (T[j] * w[..., None]).sum(1), c[j] / a[j][:, None]


def nodes(lo, h, n):
    return np.stack(np.meshgrid(*[lo[i] + h * np.arange(n[i]) for i in range(3)], indexing="ij"), -1)


def outside(free, vox):
    """Distance (mm) from every node to the part of `free` that is connected to the corner."""
    lab, _ = nd.label(free)
    return nd.distance_transform_edt(lab != lab[0, 0, 0]) * vox


def skin_distance(T, vox, fine):
    """dist(X): signed distance (+ outside) to the link's closed skin."""
    P, tr = sample(T, 12, 9e5)[0], cKDTree(sample(T, 60, 3e6)[0]); pad = FIT + 4 * vox; lo = P.min(0) - pad
    n = np.ceil((P.max(0) + pad - lo) / vox).astype(int) + 1; U = cKDTree(P).query(nodes(lo, vox, n).reshape(-1, 3), workers=-1)[0].reshape(n)
    big = outside(np.pad(U, 14, mode="linear_ramp", end_values=30.0) >= SEAL, vox)[14:-14, 14:-14, 14:-14]
    big = outside((U >= FIT) & (big < SEAL + DEEP), vox)
    k = int(round(vox / fine)); f = vox / k; zoom = lambda A: nd.zoom(A, ((np.array(n) - 1) * k + 1) / np.array(n), order=1, grid_mode=False)
    F, B = zoom(U), zoom(big); band = np.argwhere(np.abs(F - BALL) < vox + 0.3); F[tuple(band.T)] = tr.query(lo + f * band, workers=-1)[0]
    W = np.minimum(F - BALL, BEHIND - B); lab, _ = nd.label(W > 0); W[(W > 0) & (lab != lab[0, 0, 0])] = -0.2
    V, I, _, _ = marching_cubes(W, 0.0); te = cKDTree(sample((lo + f * V)[I], 60, 4e6)[0])  # where the ball's centre can be, its edge
    side = lambda X: np.where(nd.map_coordinates(W, ((X - lo) / f).T, order=1, mode="nearest") > 0, 1.0, -1.0)
    return lambda X: BALL + side(X) * te.query(X, workers=-1)[0]


def surface(T, palm, tip):
    """{grid, seeds, meta} of a link (nablaengine.contact.shapes.surface)."""
    a, z = T.reshape(-1, 3).min(0), T.reshape(-1, 3).max(0); h = 1.0 if palm else 0.5 if tip or (z - a).max() < 36 else 0.75
    dist = skin_distance(T, 1.25 if palm else 0.8, 0.42 if palm else 0.2); lo = a - 3 * h - 1; n = np.ceil((z + 3 * h + 1 - lo) / h).astype(int) + 1
    X = nodes(lo, h, n).reshape(-1, 3); m = (n + 3) // 4 + 1; c = dist(nodes(lo, 4 * h, m).reshape(-1, 3)).reshape(m)  # far from the skin: every fourth node
    v = nd.map_coordinates(c, ((X - lo) / (4 * h)).T, order=1, mode="nearest"); k = np.abs(v) < max(3.0, 5 * h); v[k] = dist(X[k])
    C = nd.spline_filter(v.reshape(n), 2, mode="mirror"); unit = 1e-3 if np.abs(C).max() < 32 else 2e-3
    area = np.linalg.norm(cross(T), axis=1).sum() / 2; want = 160 if palm else int(np.clip(8 * round(area / 500), 32, 96))
    Q = sample(T, 12, 9e5)[0]; Q = Q[np.abs(nd.map_coordinates(C, ((Q - lo) / h).T, order=2, mode="mirror", prefilter=False)) < 0.1]
    Q = Q[rng.choice(len(Q), min(40000, len(Q)), replace=False)]; sel, gap = [0], np.full(len(Q), 1e9)
    for _ in range(want):
        gap = np.minimum(gap, np.linalg.norm(Q - Q[sel[-1]], axis=1)); sel.append(int(gap.argmax()))
    return dict(grid=np.clip(np.round(C / unit), -32767, 32767).astype(np.int16), seeds=Q[sel[:want]].astype(np.float32),
                meta=np.array([*lo, h, unit, gap.max(), *(0.5 * (a + z)), *(0.5 * (z - a) + 0.3)]))


def same(A, B):
    """(R, t) that puts part A on part B, or None: 99% of either surface within 0.055 mm of the other."""
    if abs(np.linalg.norm(cross(A), axis=1).sum() / np.linalg.norm(cross(B), axis=1).sum() - 1) > 2e-3:
        return None
    (P, M), (Q, N) = sample(A, 60, 4e5), sample(B, 60, 4e5); tp, tq = cKDTree(P), cKDTree(Q); Y = P[rng.choice(len(P), 6000)]; Z = Q[rng.choice(len(Q), 6000)]
    ax = lambda X: np.linalg.eigh(np.cov((X - X.mean(0)).T))[1]; starts = [(np.eye(3), np.zeros(3))]
    for s in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
        R = ax(Q) @ np.diag([*s, 1.0]) @ ax(P).T; R = R if np.linalg.det(R) > 0 else ax(Q) @ np.diag([*s, -1.0]) @ ax(P).T; starts.append((R, Q.mean(0) - R @ P.mean(0)))

    def off(X, tree, S, D):
        d, j = tree.query(X, workers=-1); return np.percentile(np.where(d < 0.4, np.abs(((X - S[j]) * D[j]).sum(1)), d), 99)
    for R, t in starts:
        for _ in range(60):  # point to plane
            X = Y @ R.T + t; d, j = tq.query(X, workers=-1); k = d < max(3 * np.median(d), 0.3)
            x = np.linalg.lstsq(np.c_[np.cross(X, N[j]), N[j]][k], ((Q[j] - X) * N[j]).sum(1)[k], rcond=1e-9)[0]
            r = Rotation.from_rotvec(x[:3]).as_matrix(); R, t = r @ R, r @ t + x[3:]
            if np.abs(x).max() < 1e-7:
                break
        if max(off(Y @ R.T + t, tq, Q, N), off((Z - t) @ R, tp, P, M)) < 0.055:
            return R, t
    return None


if __name__ == "__main__":
    hand.A = Path(sys.argv[1])
    for h in sys.argv[2:] or HANDS:
        m = hand.load(h); f = OUT / f"{h}_shapes.json"; J = json.loads(f.read_text()); Z, parts, level = {}, {}, {}
        for l in J["levels"]["exact"]:  # (every link that can be touched)
            T = hand.body_tris(m, m.body(l).id) * 1e3
            for r in parts:
                if (Rt := same(parts[r], T)) is not None:
                    break
            else:
                r, Rt, parts[l] = l, (np.eye(3), np.zeros(3)), T; Z |= {f"{l}/{k}": v for k, v in surface(T, l == HANDS[h], m.body(l).id not in m.body_parentid).items()}
            e, q = Z[f"{r}/meta"], Rotation.from_matrix(Rt[0]).as_quat()
            level[l] = [dict(type="box", size=[round(x * 1e-3 + 1e-6, 7) for x in e[9:12]], pos=[round(float(x) * 1e-3, 7) for x in Rt[0] @ e[6:9] + Rt[1]],
                             quat=[round(float(x), 9) for x in (q[3], *q[:3])], surface=r, grid="_exact")]
            print(h, l, "" if r == l else f"= {r}", flush=True)
        np.savez_compressed(OUT / f"{h}_surfaces_exact.npz", links=np.array(list(parts)), **Z); J["levels"]["exact"] = level; f.write_text(json.dumps(J))
