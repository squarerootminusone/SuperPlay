"""Cut packed replay episodes (pack_replay.py output, replay/<rid>/ep<k>.json) at Play2Perfect's end rule, as the 10 h
tabs: an episode ends when the tool falls below -5 cm or 10 s (500 steps) pass without a goal; caption
"<tool>, first after X s[, drops it at T s | , times out at T s]" and tag "N goals".

    python3 cutclips.py REPLAY_DIR RID
"""
import base64
import json
import sys
from pathlib import Path

import numpy as np

rd, rid = Path(sys.argv[1]), sys.argv[2]
idx = json.loads((rd / "index.json").read_text())
rec = next(r for r in idx["recordings"] if r["id"] == rid)
sc = json.loads((rd.parent / rec["scene"]).read_text())
ob = sc["bodies"].index(sc.get("obj_body", "obj"))
nb = len(sc["bodies"])
TOOLS = ("screwdriver", "hammer", "marker", "spatula", "eraser", "brush")


def b64(s, dt):
    return np.frombuffer(base64.b64decode(s), dtype=dt)


for e in rec["episodes"]:
    p = rd / rid / f"ep{e['k']}.json"
    ep = json.loads(p.read_text())
    F, dt = int(ep["frames"]), float(ep["dt"])
    P = b64(ep["poses"], np.float32).reshape(F, nb, 7)
    g = np.asarray(ep["goals"], float)
    ch = [t for t in range(1, F) if g[t] > g[t - 1]]
    end, last, why = F - 1, 0, None
    for t in ch + [10 ** 6]:
        if t - last >= 500:
            if last + 500 <= F - 1:
                end, why = last + 500, "timeout"
            break
        last = t
    low = np.flatnonzero(P[:, ob, 2] < -0.05)
    if len(low) and low[0] <= end:
        end, why = int(low[0]), "fall"
    n = end + 1
    out = dict(ep)
    out["poses"] = base64.b64encode(P[:n].tobytes()).decode()
    if ep.get("contacts") and ep.get("ncontacts"):
        S = b64(ep["cstart"], np.int32)
        C = b64(ep["contacts"], np.float32).reshape(-1, 10)
        G = b64(ep["cgeoms"], np.int32).reshape(-1, 2)
        out["cstart"] = base64.b64encode(S[:n + 1].tobytes()).decode()
        out["contacts"] = base64.b64encode(C[:S[n]].tobytes()).decode()
        out["cgeoms"] = base64.b64encode(G[:S[n]].tobytes()).decode()
        out["ncontacts"] = int(S[n])
    for k, v in ep.items():
        if isinstance(v, list) and len(v) == F:
            out[k] = v[:n]
    if isinstance(ep.get("terms"), dict):
        out["terms"] = {k: (v[:n] if isinstance(v, list) and len(v) == F else v) for k, v in ep["terms"].items()}
    out["frames"] = n
    T = (n - 1) * dt
    ng = int(g[end])
    tool = next((t for t in TOOLS if t in str(ep.get("kind", "")) + " " + str(ep.get("tool", ""))), ep.get("kind", "tool"))
    parts = [tool]
    if ng:
        parts.append(f"first after {next(i for i, v in enumerate(g) if v > 0) * dt:.1f} s")
    if why == "fall":
        parts.append(f"drops it at {T:.1f} s")
    elif why == "timeout":
        parts.append(f"times out at {T:.1f} s")
    tag = f"{ng} goal{'s' if ng != 1 else ''}" if ng else "No goal"
    out["caption"], out["tag"], out["ok"] = ", ".join(parts), tag, ng > 0
    p.write_text(json.dumps(out))
    e["label"], e["ok"] = out["caption"], ng > 0
    e["tag"] = tag
    print(e["k"], tag, "|", out["caption"])
(rd / "index.json").write_text(json.dumps(idx, indent=1))
