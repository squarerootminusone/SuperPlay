"""Twelve scanned real tools in place of Play2Perfect's boxes and cylinders (task.g1_tools=real): two of each of its six
kinds, from SimToolReal's DexToolBench (github.com/tylerlum/simtoolreal, MIT), each as one or two exact smooth surfaces,
handle and head (assets/real_tools.npz; nablaengine.contact.shapes.surface). A brush's bristles are one box.

A tool takes the place of the pool's object of its kind, whose mass, goals, reward radius and scale it keeps; its shape,
centre of mass and inertia (even density) are its own. The scans share the pool's frame: handle along x, head at +x."""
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
    for i, t in enumerate(tool):
        X = F[f"{t}/hull"] * 1e-3
        low = lambda q: -(quat_to_mat(q)[..., 2, :] @ X.T).min(-1)
        sp[i, ..., 2] = low(bank["start_quat"][i].astype(np.float64)) + 5e-4
        gp[i, ..., 2] = np.maximum(gp[i, ..., 2], low(bank["quat"][i].astype(np.float64)) + CLEAR)
        P["rest_z"][i] = -X[:, 2].min()
    bank["start_pos"], bank["pos"] = sp.astype(np.float16), gp.astype(np.float16)
    return P, bank


def bounds(P, b):
    """scene_objects.p2p_bounds for the real tools: the largest boxes around the parts."""
    m = [np.max([_file()[f"{t}_{ab}/meta"][9:12] for t in ts], 0) * 1e-3 + 1e-6 for ts, ab in map(parts, GEOMS)]
    far = [max(np.linalg.norm(_file()[f"{t}_{ab}/meta"][6:9]) for t in ts) * 1e-3 for ts, ab in map(parts, GEOMS)]
    return dict(b, box=tuple(map(float, m[0])), cyl=None, head=tuple(map(float, m[1])), head_x=float(far[1]),
                pos_max=dict(zip(GEOMS, map(float, far))))


def with_surfaces(xml):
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
    fl = next(g for g in root.iter("geom") if g.get("name") == "floor")
    x, y, z = map(float, fl.get("pos").split())
    fl.attrib.update(type="box", size="2 2 0.05", pos=f"{x} {y} {z - 0.05}")
    for g in GEOMS:
        ts, ab = parts(g)
        ET.SubElement(cu, "text", name=f"nablaengine_surface_{g}", data="; ".join(f"{FILE} {t}_{ab} 1" for t in ts))
    return ET.tostring(root, encoding="unicode")
