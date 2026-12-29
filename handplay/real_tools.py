"""Twelve scanned real tools in place of Play2Perfect's boxes and cylinders (task.g1_tools=real): two of each of its six
kinds, from SimToolReal's DexToolBench (github.com/tylerlum/simtoolreal, MIT), each as one or two exact smooth surfaces,
handle and head (assets/real_tools.npz; nablaengine.contact.shapes.surface). A brush's bristles are one box.

A tool takes the place of the pool's object of its kind, whose mass, goals, reward radius and scale it keeps; its shape,
centre of mass and inertia (even density) are its own. The scans share the pool's frame: handle along x, head at +x.

task.tool_file: a file of any number of tools (tools/build_tool_bank.py), each with its own mass and shape: the KUKA's whole pool
(pool), or on the G1, in their original sizes, in place of the pool's tools of the most similar size (take, place)."""
import functools
from pathlib import Path

import numpy as np

FILE = Path(__file__).parent / "assets" / "real_tools.npz"
KINDS = dict(hammer=("claw_hammer", "mallet"), screwdriver=("long_screwdriver", "short_screwdriver"),
             marker=("sharpie", "staples_marker"), spatula=("flat_spatula", "spoon_spatula"),
             eraser=("flat_eraser", "eraser_with_handle"), brush=("blue_brush", "red_brush"))
TOOLS = tuple(t for ts in KINDS.values() for t in ts)
GEOMS = ("obj_handle", "obj_head")
CLEAR = 0.004   # goals keep the tool this far above the table, m
K_REST = 4      # statically stable resting facets stored per scanned tool (tiled if fewer)


def _quat_mul_np(p, q):
    """Hamilton product (..., 4) of quaternions (w, x, y, z) in NumPy."""
    p, q = np.asarray(p, np.float64), np.asarray(q, np.float64)
    w1, v1 = p[..., :1], p[..., 1:]
    w2, v2 = q[..., :1], q[..., 1:]
    return np.concatenate([w1 * w2 - np.sum(v1 * v2, axis=-1, keepdims=True),
                           w1 * v2 + w2 * v1 + np.cross(v1, v2)], axis=-1)


def _normal_to_down_quat(n):
    """Minimum-angle unit quaternion (w, x, y, z) rotating outward face normal n -> [0, 0, -1]."""
    n = np.asarray(n, np.float64)
    n = n / max(np.linalg.norm(n), 1e-12)
    tgt = np.array([0.0, 0.0, -1.0])
    c = float(np.dot(n, tgt))
    if c > 1.0 - 1e-10:
        return np.array([1.0, 0.0, 0.0, 0.0], np.float64)
    if c < -1.0 + 1e-10:
        return np.array([0.0, 1.0, 0.0, 0.0], np.float64)
    v = np.cross(n, tgt)
    q = np.array([1.0 + c, v[0], v[1], v[2]], np.float64)
    q /= np.linalg.norm(q)
    return q if q[0] >= 0 else -q


def stable_rest_poses(hull_m, com_m, max_k=K_REST):
    """Find up to max_k distinct statically stable resting orientations (wxyz quats, rest_z in m) for a convex hull
    and centre of mass (both in metres). Filters out tip-balancing facets and tiles round-robin to length max_k."""
    from scipy.spatial import ConvexHull
    from handplay.geom import quat_to_mat
    H = np.asarray(hull_m, np.float64)
    c = np.asarray(com_m, np.float64)
    hull = ConvexHull(H)
    eq, simplices = hull.equations, hull.simplices
    used = np.zeros(len(eq), bool)
    facets = []
    for i in range(len(eq)):
        if used[i]:
            continue
        n0, d0 = eq[i, :3], eq[i, 3]
        grp = np.flatnonzero((~used) & ((eq[:, :3] @ n0) > 0.992) & (np.abs(eq[:, 3] - d0) < 1.5e-3))
        used[grp] = True
        pts = H[np.unique(simplices[grp].ravel())]
        tri = H[simplices[grp]]
        cr = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        tot_area = float((0.5 * np.linalg.norm(cr, axis=1)).sum())
        n = (cr * 0.5).sum(0)
        ln = np.linalg.norm(n)
        if ln < 1e-12:
            continue
        n = n / ln
        if np.dot(n, c - pts.mean(0)) > 0:
            n = -n
        ref = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        u = np.cross(n, ref); u /= np.linalg.norm(u)
        v = np.cross(n, u)
        P2 = np.stack([(pts - c) @ u, (pts - c) @ v], 1)
        if len(P2) < 3:
            continue
        try:
            h2 = ConvexHull(P2)
        except Exception:
            continue
        margin = float(np.min(-h2.equations[:, 2]))
        if margin <= 3e-4:  # CoM projection must lie strictly inside support polygon (>= 0.3 mm)
            continue
        h_com = float(np.max((H - c) @ n))
        stab_deg = float(np.degrees(np.arctan2(margin, max(h_com, 1e-3))))
        if stab_deg < 5.0:
            continue
        facets.append((stab_deg, tot_area, h_com, n))
    if not facets:
        q = np.array([1.0, 0.0, 0.0, 0.0], np.float32)
        rz = float(-H[:, 2].min())
        return np.repeat(q[None], max_k, axis=0), np.full(max_k, rz, np.float32)
    # Prefer broad low-CoM resting sides (reject tall tip-balancing facets if low broad ones exist)
    min_h = min(f[2] for f in facets)
    broad = [f for f in facets if f[0] >= 12.0 and f[2] <= 2.2 * max(min_h, 5e-3)]
    cand = broad if broad else facets
    cand.sort(key=lambda x: -(x[0] * np.sqrt(max(x[1] * 1e6, 1.0))))
    kept = []
    for f in cand:
        if all(np.dot(f[3], k[3]) < np.cos(np.radians(25.0)) for k in kept):
            kept.append(f)
            if len(kept) >= max_k:
                break
    quats, rzs = [], []
    for f in kept:
        q = _normal_to_down_quat(f[3])
        R = quat_to_mat(q)
        rz = float(-(R[2, :] @ H.T).min())
        quats.append(q.astype(np.float32))
        rzs.append(rz)
    # Tile round-robin to fixed width max_k so uniform sampling selects equally among distinct stable faces
    out_q = np.stack([quats[j % len(quats)] for j in range(max_k)], axis=0)
    out_z = np.array([rzs[j % len(rzs)] for j in range(max_k)], np.float32)
    return out_q, out_z


@functools.cache
def _rest_table(file, original):
    """Cached per-tool statically stable resting orientations (rest_quat (N, K, 4), rest_z_k (N, K)).
    Prefers exact physics-settled poses stored in the bank or in a sibling <stem>_rest.npz sidecar,
    falling back to convex-hull facet analysis."""
    B, idx = _bank(file), tools_of(file, original)
    if "rest_quat" in B and "rest_z_k" in B:
        return B["rest_quat"][idx].astype(np.float32), B["rest_z_k"][idx].astype(np.float32)
    p = Path(file)
    sidecar = p.with_name(p.stem + "_rest.npz")
    if sidecar.exists():
        with np.load(sidecar) as z:
            return z["rest_quat"][idx].astype(np.float32), z["rest_z_k"][idx].astype(np.float32)
    H_all = B["hull"][idx].astype(np.float64) * 1e-3
    C_all = B["body"][idx, 1:4].astype(np.float64) * 1e-3
    qs, zs = zip(*(stable_rest_poses(H_all[k], C_all[k]) for k in range(len(idx))))
    return np.stack(qs, axis=0), np.stack(zs, axis=0)


@functools.cache
def _file():
    with np.load(FILE) as z:
        return {k: z[k] for k in z.files if not k.endswith("/grid")}


def parts(geom):
    """The tools that have the part of a geom, in the order of its surfaces."""
    ab = "ab"[GEOMS.index(geom)]
    return [t for t in TOOLS if f"{t}_{ab}/meta" in _file()], ab


def swap(P, bank):
    """The pool with real tools for its tools (all of them), and the goal bank with the starts on the table and the goals
    clear of it for the new shapes."""
    from handplay import p2p_objects as po
    from handplay.geom import quat_to_mat
    F, N = _file(), len(P["mass"])
    kind = [po.TYPES[int(k)] for k in P["type"]]
    assert all(k in KINDS for k in kind), "task.g1_tools=real: tools only (task.g1_kinds=tool)"
    seen, tool = {}, []
    for k in kind:      # its kind's two tools in turn
        seen[k] = seen.get(k, -1) + 1
        tool.append(KINDS[k][seen[k] % 2])
    P = {k: v.copy() for k, v in P.items()}
    rows, info = [], np.zeros((N, 7))
    for g in GEOMS:
        have, ab = parts(g)
        meta = {t: F[f"{t}_{ab}/meta"] * 1e-3 for t in have}
        most = np.max([m[9:12] for m in meta.values()], 0)
        rows.append(np.stack([np.concatenate([meta[t][9:12], meta[t][6:9], [have.index(t) + 1.0]]) if t in meta
                              else np.concatenate([most, np.zeros(4)]) for t in tool]))
    info[:, 0] = P["mass"]
    for i, t in enumerate(tool):
        s = F[f"{t}/solid"]      # volume mm3, centre of mass mm, principal moments, moments about the body axes (unit density, mm5), z range
        info[i, 1:4] = s[7:10] / s[0] * 1e-6 * P["mass"][i]
        info[i, 4:7] = s[1:4] * 1e-3 - np.array([1e-3, 0, 0])      # (scene_objects.P2P_IPOS0)
    P.update(tool_rows=np.concatenate(rows, 1), tool_inert=info, tool=np.array([TOOLS.index(t) for t in tool], np.int32))
    # the reward's and the observation's boxes: around the handle (at the origin) and the head
    a, b = rows
    P["cyl"], P["cyl_size"] = np.zeros(N, bool), np.zeros((N, 2))
    P["box"] = a[:, :3].copy()
    P["head_on"] = b[:, 6] > 0
    P["head"], P["head_x"] = np.where(P["head_on"][:, None], b[:, :3], 0.0), np.where(P["head_on"], b[:, 3], 0.0)
    P["com_x"], P["inertia"] = info[:, 4] + 1e-3, info[:, 1:4]
    bank = dict(bank)
    sp, gp = bank["start_pos"].astype(np.float64), bank["pos"].astype(np.float64)
    sq = bank["start_quat"].astype(np.float64).copy()
    for i, t in enumerate(tool):
        X = F[f"{t}/hull"] * 1e-3
        com = F[f"{t}/solid"][1:4] * 1e-3
        rq, rz = stable_rest_poses(X, com)
        c_idx = np.arange(sq.shape[1]) % len(rq)
        sq[i] = _quat_mul_np(sq[i], rq[c_idx])
        sq[i] *= np.where(sq[i, :, :1] < 0, -1.0, 1.0)
        low = lambda q: -(quat_to_mat(q)[..., 2, :] @ X.T).min(-1)
        sp[i, ..., 2] = low(sq[i]) + 5e-4
        gp[i, ..., 2] = np.maximum(gp[i, ..., 2], low(bank["quat"][i].astype(np.float64)) + CLEAR)
        P["rest_z"][i] = float(rz[0])
    bank["start_pos"], bank["start_quat"], bank["pos"] = sp.astype(np.float16), sq.astype(np.float16), gp.astype(np.float16)
    return P, bank


def bounds(P, b):
    """scene_objects.p2p_bounds for the real tools: the largest boxes around the parts."""
    if "hull" in P:
        r = P["tool_rows"].reshape(-1, 2, 7)
        far = (np.linalg.norm(r[:, :, 3:6], axis=2) * (r[:, :, 6] > 0)).max(0)
        box = [tuple(float(x) + 1e-6 for x in r[:, j, :3].max(0)) for j in (0, 1)]
        return dict(b, box=box[0], cyl=None, head=box[1], head_x=float(far[1]), pos_max=dict(zip(GEOMS, map(float, far))))
    m = [np.max([_file()[f"{t}_{ab}/meta"][9:12] for t in ts], 0) * 1e-3 + 1e-6 for ts, ab in map(parts, GEOMS)]
    far = [max(np.linalg.norm(_file()[f"{t}_{ab}/meta"][6:9]) for t in ts) * 1e-3 for ts, ab in map(parts, GEOMS)]
    return dict(b, box=tuple(map(float, m[0])), cyl=None, head=tuple(map(float, m[1])), head_x=float(far[1]),
                pos_max=dict(zip(GEOMS, map(float, far))))


@functools.cache
def _bank(file):
    with np.load(file) as z:
        keys = [k for k in ("tools", "kind", "size", "body", "hull", "low", "part_meta", "rest_quat", "rest_z_k") if k in z.files]
        return {k: z[k] for k in keys}


def tools_of(file, original=False):
    """The indices of the file's tools, all or only those in their original size."""
    B = _bank(file)
    return np.flatnonzero(B["size"] == 0) if original else np.arange(len(B["tools"]))


def pool(file, original=False):
    """An object pool (p2p_objects.arrays' fields) of the file's tools. box and head: the boxes around handle and head; tool_rows: per
    part its half sizes, centre and surface (1, 2, ..; 0: no such part); hull: points of the convex hull, m."""
    from handplay import p2p_objects as po
    B, i = _bank(file), tools_of(file, original)
    N, b, meta = len(i), B["body"][i], B["part_meta"][i] * 1e-3
    on = meta[:, :, 9] > 0
    half = np.where(on[..., None], meta[:, :, 9:12], meta[:, :, 9:12].max(0)[None])      # (a part that is off: inside the build's bounds)
    rows = np.concatenate([half, meta[:, :, 6:9] * on[..., None], (np.cumsum(on, 0) * on)[..., None].astype(float)], 2)
    names = po.TYPES + tuple(sorted(set(B["kind"].tolist()) - set(po.TYPES)))
    kind = np.array([names.index(k) for k in B["kind"][i]], np.int32)
    inertia, com = b[:, 4:7] * 1e-6, b[:, 1:4] * 1e-3
    rest_quat, rest_z_k = _rest_table(file, original)
    P = dict(cyl=np.zeros(N, bool), cyl_size=np.zeros((N, 2)), box=half[:, 0].copy(), head_on=on[:, 1],
                head=np.where(on[:, 1:], half[:, 1], 0.0), head_x=rows[:, 1, 3].copy(), mass=b[:, 0].copy(), inertia=inertia,
                com_x=com[:, 0], dist=kind.copy(), type=kind, type_names=np.array(names), scale=2 * half[:, 0] / po.OBJECT_BASE_SIZE,
                rest_z=rest_z_k[:, 0].copy(), rest_quat=rest_quat.copy(), rest_z_k=rest_z_k.copy(),
                tool_rows=rows.reshape(N, 14), hull=B["hull"][i].astype(np.float64) * 1e-3,
                tool_inert=np.concatenate([b[:, :1], inertia, com - np.array([1e-3, 0, 0])], 1),     # (scene_objects.P2P_IPOS0)
                tool=i.astype(np.int32))
    if original:
        return P                                       # (every world set is larger than these few, and they are matched to a goal bank)
    o = np.random.default_rng(0).permutation(N)        # the file lists kind after kind, worlds take neighbours: mixed, so that a few worlds see every kind
    return {k: v if k == "type_names" else v[o] for k, v in P.items()}


def take(R, P, keep):
    """For every tool of R another one of the pool's objects keep (indices into P), the most similar in length and width: whose starts and
    goals it gets."""
    from scipy.optimize import linear_sum_assignment

    def size(cyl, cyl_size, box, head_on, head, head_x):
        hl, hw = np.where(cyl, cyl_size[:, 1], box[:, 0]), np.where(cyl, cyl_size[:, 0], box[:, 1])
        return np.stack([np.log(hl + np.where(head_on, np.maximum(head_x + head[:, 0], hl), hl)), 0.3 * np.log(hw)], 1)
    F = ("cyl", "cyl_size", "box", "head_on", "head", "head_x")
    a, b = size(*(R[k] for k in F)), size(*(P[k][keep] for k in F))
    assert len(b) >= len(a), f"{len(a)} tools for {len(b)} objects of the goal bank"
    r, c = linear_sum_assignment(np.linalg.norm(a[:, None] - b[None], axis=2))
    return np.asarray(keep)[c[np.argsort(r)]]


def place(R, P, bank):
    """The pool P and its goal bank (one row per tool of R, take) with R's tools: each chain's start composed with one
    of the tool's statically stable resting facets (preserving full XY + yaw + multi-facet variety, zero wobble), and
    the goals clear of the table."""
    from handplay.geom import quat_to_mat
    P = {**P, **R, "r_reward": R["box"][:, 0].copy()}
    bank = dict(bank)
    low = lambda q, X: -(quat_to_mat(q.astype(np.float64))[..., 2, :] @ X.T).min(-1)
    sp, gp = bank["start_pos"].astype(np.float64), bank["pos"].astype(np.float64)
    sq = bank["start_quat"].astype(np.float64).copy()
    rq_all = R.get("rest_quat")
    rz_all = R.get("rest_z_k")
    for i, X in enumerate(R["hull"]):
        if rq_all is not None:
            c_idx = np.arange(sq.shape[1]) % rq_all.shape[1]
            sq[i] = _quat_mul_np(sq[i], rq_all[i, c_idx])
            sq[i] *= np.where(sq[i, :, :1] < 0, -1.0, 1.0)
            if rz_all is not None:
                sp[i, ..., 2] = rz_all[i, c_idx] + 1e-4
            else:
                sp[i, ..., 2] = low(sq[i], X) + 5e-4
        else:
            sp[i, ..., 2] = low(sq[i], X) + 5e-4
        gp[i, ..., 2] = np.maximum(gp[i, ..., 2], low(bank["quat"][i], X) + CLEAR)
    bank["start_pos"], bank["start_quat"], bank["pos"] = sp.astype(np.float16), sq.astype(np.float16), gp.astype(np.float16)
    return P, bank


def with_surfaces(xml, file="", original=False):
    """The scene's MJCF with the surfaces of both object geoms (one of each list per world); the floor a box and the robot's
    spheres capsules of (almost) no length, because a surface collides with neither planes nor spheres."""
    import xml.etree.ElementTree as ET
    root = ET.fromstring(xml)
    cu = root.find("custom")
    cu = ET.SubElement(root, "custom") if cu is None else cu
    for g in root.iter("geom"):
        if g.get("type") == "sphere" and g.get("size"):
            g.set("type", "capsule")
            g.set("size", g.get("size").split()[0] + " 1e-4")
    for fl in (g for g in root.iter("geom") if g.get("name") == "floor" or g.get("type") == "plane"):
        x, y, z = map(float, fl.get("pos", "0 0 0").split())
        fl.attrib.update(type="box", size="2 2 0.05", pos=f"{x} {y} {z - 0.05}")
    for j, g in enumerate(GEOMS):
        if file:
            B, i = _bank(file), tools_of(file, original)
            ts, ab, src = [t for t, m in zip(B["tools"][i], B["part_meta"][i, j]) if m[9] > 0], "ab"[j], Path(file).resolve()
        else:
            (ts, ab), src = parts(g), FILE
        ET.SubElement(cu, "text", name=f"nablaengine_surface_{g}", data="; ".join(f"{src} {t}_{ab} 1" for t in ts))
    return ET.tostring(root, encoding="unicode")
