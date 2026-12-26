"""levels_<hand>.json -> handplay/assets/<hand>_shapes.json (contact shapes per level, self-contact body pairs)."""
import sys, json; sys.path.insert(0, str(__import__('pathlib').Path(__file__).parent))
import os
from hand import *
D = os.environ["HS_WORK"]
NAMES = dict(L1="tight1", L2="tight2", L2c="tight2c", L3="tight3")
for h in HANDS:
    L = json.load(open(f"{D}/levels_{h}.json")); meta = json.loads((A / f"{h}_left_hand.json").read_text())
    r4 = lambda v: [float(f"{x:.5g}") for x in v]
    lev = {NAMES[k]: {b: [dict(type=p["type"], size=r4(p["size"]), pos=r4(p["pos"]), quat=r4(p["quat"])) for p in ps] for b, ps in L["levels"][k]["prims"].items() if ps} for k in NAMES}
    one = lev["tight1"]; assert all(len(v) == 1 for v in one.values())
    r = ET.parse(A / f"{h}_left_hand.xml").getroot(); r.find("compiler").set("meshdir", str(A / h))
    for b in r.iter("body"):
        for g in list(b.findall("geom")): b.remove(g)
        if b.get("name") in one:
            p = one[b.get("name")][0]; ET.SubElement(b, "geom", name=b.get("name"), type=p["type"], **{k: " ".join(map(str, p[k])) for k in ("size", "pos", "quat")})
    m = mujoco.MjModel.from_xml_string(ET.tostring(r, encoding="unicode")); d0, d1 = mujoco.MjData(m), mujoco.MjData(m)
    p0 = meta.get("pose0") or {"left_1_thumb_CMC_FE": 0.6, "left_2_index_MCP_FE": 0.3, "left_3_middle_MCP_FE": 0.3, "left_4_ring_MCP_FE": 0.3, "left_pinky_MCP_FE": 0.3}
    miss = []
    for k, v in p0.items():
        j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, k)
        if j < 0: miss.append(k); continue
        d1.qpos[m.jnt_qposadr[j]] = v
    mujoco.mj_forward(m, d0); mujoco.mj_forward(m, d1)
    root = m.body(meta["root"]).id
    def chain(t):
        b, c = m.body(t).id, []
        while b != root: c.append(m.body(b).name); b = int(m.body_parentid[b])
        return [x for x in reversed(c) if x in one]
    F = [chain(t) for t in meta["tips"]]; info = {meta["root"]: (-1, 0)} | {b: (i, k) for i, f in enumerate(F) for k, b in enumerate(f)}
    out, close = [], []
    B = list(info); buf = np.zeros(6)
    for i, a in enumerate(B):
        for b in B[i + 1:]:
            (fa, da), (fb, db) = info[a], info[b]
            if fa == fb: continue
            keep = 4 in (fa, fb) or (-1 in (fa, fb) and (db if fa == -1 else da) >= 1) or (-1 not in (fa, fb) and abs(fa - fb) == 1 and (da, db) != (0, 0))
            if not keep: continue
            g = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, x) for x in (a, b)]
            if min(mujoco.mj_geomDistance(m, d, *g, 1.0, buf) for d in (d0, d1)) > 0.001: out.append([a, b])
            else: close.append([a, b])
    (A / f"{h}_shapes.json").write_text(json.dumps(dict(levels=lev, self_pairs=out), separators=(",", ":")) + "\n")
    old = len(meta.get("self_pairs", [])) or 93
    print(h, "chains", [len(f) for f in F], "self pairs", len(out), f"(today {old})", "left out, touching at rest:", close, "pose0 names missing:", miss, {k: sum(map(len, v.values())) for k, v in lev.items()})
