"""Contact shapes for a left hand, fitted to the part of its meshes that can be touched. Needs mujoco, numpy, scipy, jax (CPU).

  export HS_WORK=/some/dir
  python tools/hand_shapes/surf.py                      rays from all sides at the open, half and closed hand -> surface points per link
  python tools/hand_shapes/fit.py HAND links|palm       1 to 9 capsules / boxes per link (signed distance, Levenberg-Marquardt, many starts)
  python tools/hand_shapes/levels.py HAND               a shape budget spent where it lowers the error most; error of the whole hand
  python tools/hand_shapes/shapes.py                    -> handplay/assets/<hand>_shapes.json (task.hand_shapes=tight1/2/2c/3)
  python tools/hand_shapes/bench.py RUN OUT --set ...   engine time and contacts on a trained policy's states (cluster)

This file: loads a hand with its visual meshes, poses it, samples the surface that can be touched."""
import os, sys, json, xml.etree.ElementTree as ET
from pathlib import Path
import mujoco, numpy as np
ROOT = Path(__file__).resolve().parents[2]
A = ROOT / "handplay/assets"
HANDS = ("sharpa", "sharpa_w02", "dex5s", "dex5_1")
G = mujoco.mjtGeom

def load(h, drop_prims=True):
    """MjModel of the left hand with its visual meshes only (group 2), body names kept; the mount left out."""
    r = ET.parse(A / f"{h}_left_hand.xml").getroot()
    r.find("compiler").set("meshdir", str(A / h))
    r.find("compiler").set("fusestatic", "false")
    for b in r.iter("body"):
        for g in list(b.findall("geom")):
            if g.get("class") != "sharpa_visual" or g.get("mesh") == "sharpa_mount":
                b.remove(g)
    return mujoco.MjModel.from_xml_string(ET.tostring(r, encoding="unicode"))

def poses(m, meta):
    """qpos for open, half curl, full curl: flexion = one-sided joints, towards their long end."""
    out = {}
    for name, f in (("open", 0.0), ("half", 0.45), ("closed", 0.85)):
        q = np.array(m.qpos0)
        for j in range(m.njnt):
            lo, hi = m.jnt_range[j]
            e = hi if abs(hi) >= abs(lo) else lo
            if abs(e) > 0.9 and min(abs(lo), abs(hi)) < 0.45 * abs(e):   # a flexion joint
                q[m.jnt_qposadr[j]] = f * e
        out[name] = q
    return out

def body_tris(m, b):
    """(T, 3, 3) triangles of body b's meshes in the body frame."""
    T = []
    for g in range(m.ngeom):
        if m.geom_bodyid[g] != b or m.geom_type[g] != G.mjGEOM_MESH: continue
        k = m.geom_dataid[g]
        v = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]].astype(float)
        f = m.mesh_face[m.mesh_faceadr[k]:m.mesh_faceadr[k] + m.mesh_facenum[k]]
        R = np.zeros(9); mujoco.mju_quat2Mat(R, m.geom_quat[g]); R = R.reshape(3, 3)
        T.append((v @ R.T + m.geom_pos[g])[f])
    return np.concatenate(T) if T else np.zeros((0, 3, 3))

def fib(n):
    i = np.arange(n) + 0.5
    z = 1 - 2 * i / n; p = np.pi * (1 + 5 ** 0.5) * i; s = np.sqrt(1 - z * z)
    return np.stack([s * np.cos(p), s * np.sin(p), z], 1)

def raycast(m, d, n_org=64, n_side=110, R=0.6):
    """First hits from n_org far origins: (points, normals, body, geom), world frame."""
    lo = np.min(d.geom_xpos - m.geom_rbound[:, None], 0); hi = np.max(d.geom_xpos + m.geom_rbound[:, None], 0)
    c, rad = 0.5 * (lo + hi), 0.5 * np.linalg.norm(hi - lo) * 0.8
    P, N, B, GG = [], [], [], []
    for u in fib(n_org):
        o = c + R * u
        a = np.cross(u, [0, 0, 1.0]) if abs(u[2]) < 0.9 else np.cross(u, [1.0, 0, 0]); a /= np.linalg.norm(a); b = np.cross(u, a)
        s = np.linspace(-rad, rad, n_side)
        X, Y = np.meshgrid(s, s); X, Y = X.ravel(), Y.ravel()
        k = X * X + Y * Y < rad * rad
        t = c + X[k, None] * a + Y[k, None] * b
        v = t - o; v /= np.linalg.norm(v, axis=1, keepdims=True)
        n = len(v); gid = np.zeros(n, np.int32); dist = np.zeros(n); nor = np.zeros(3 * n)
        mujoco.mj_multiRay(m, d, o, v.ravel(), None, 1, -1, gid, dist, nor, n, 10.0)
        h = dist >= 0
        P.append(o + v[h] * dist[h, None]); nn = nor.reshape(-1, 3)[h]
        nn = np.where((nn * v[h]).sum(1, keepdims=True) > 0, -nn, nn)
        N.append(nn); GG.append(gid[h]); B.append(m.geom_bodyid[gid[h]])
    return tuple(np.concatenate(x) for x in (P, N, B, GG))

def thin(P, h):
    """Indices of one point per h-sized voxel."""
    k = np.floor(P / h).astype(np.int64); k -= k.min(0)
    key = k[:, 0] * (k[:, 1].max() + 1) * (k[:, 2].max() + 1) + k[:, 1] * (k[:, 2].max() + 1) + k[:, 2]
    return np.unique(key, return_index=True)[1]
