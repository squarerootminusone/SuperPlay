"""The contact parameters the engine's model gives each kind of contact of the tool: fingertip-tool, other hand-tool,
table-tool (condim, friction, solref, solimp, margin), and the tool's and fingertips' geom priorities.

  python tools/contactparams.py RUN [--set k=v ...]
Prints CONTACTPARAMS lines (one per kind: the distinct parameter rows and how many pairs have each).
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np


def main(a):
    from nablapo.config import resolve
    from nablapo.tasks import registry
    from nablaengine.envs.dmc import _pair_bodies
    cfg = resolve(Path(a.run) / "config.resolved.toml", list(a.set)).config
    task = registry.get(cfg.task.family)(cfg.task)
    env = task.make_env()
    tk = env.task
    c = tk.spec.consts(tk)
    m, M = tk.original, tk.model                         # the scene as built, and the engine's (pairs) model
    names = [m.body(i).name for i in range(m.nbody)]
    ob = c["L"]["obj_body"]
    tips = {names.index(f"left_{f}_DP") for f in ("thumb", "index", "middle", "ring", "pinky")}
    hand = {names.index("left_hand_C_MC")}
    for b in range(m.nbody):
        if int(m.body_parentid[b]) in hand:
            hand.add(b)
    b1, b2 = (np.asarray(x) for x in _pair_bodies(tk))
    kinds = {"tip-tool": [], "hand-tool": [], "table-tool": []}
    for p, (x, y) in enumerate(zip(b1, b2)):
        o = y if x == ob else (x if y == ob else None)
        if o is None:
            continue
        k = "tip-tool" if o in tips else "hand-tool" if o in hand else "table-tool" if o == 0 else None
        if k:
            kinds[k].append(p)
    out = {}
    for k, ps in kinds.items():
        rows = Counter()
        for p in ps:
            if p < M.npair:
                rows[json.dumps(dict(dim=int(M.pair_dim[p]), friction=np.round(M.pair_friction[p], 4).tolist(),
                                     solref=np.round(M.pair_solref[p], 4).tolist(), solimp=np.round(M.pair_solimp[p], 4).tolist(),
                                     margin=round(float(M.pair_margin[p]), 4)))] += 1
        out[k] = {"pairs": len(ps), "rows": [dict(json.loads(r), n=n) for r, n in rows.items()]}
    og = [g for g in range(m.ngeom) if m.geom_bodyid[g] == ob]
    tg = [g for g in range(m.ngeom) if m.geom_bodyid[g] in tips and m.geom_contype[g] + m.geom_conaffinity[g] > 0]
    out["geoms"] = dict(tool_priority=sorted({int(m.geom_priority[g]) for g in og}),
                        tool_friction=sorted({float(m.geom_friction[g, 0]) for g in og}),
                        tool_solref=sorted({tuple(np.round(m.geom_solref[g], 4).tolist()) for g in og}),
                        tip_priority=sorted({int(m.geom_priority[g]) for g in tg}),
                        tip_friction=sorted({float(m.geom_friction[g, 0]) for g in tg}),
                        tip_solref=sorted({tuple(np.round(m.geom_solref[g], 4).tolist()) for g in tg}),
                        tip_solimp=sorted({tuple(np.round(m.geom_solimp[g], 4).tolist()) for g in tg}),
                        timestep=float(m.opt.timestep), cone=int(m.opt.cone), impratio=float(m.opt.impratio))
    print("CONTACTPARAMS", json.dumps({"sets": a.set, **out}), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("--set", nargs="*", default=[])
    main(p.parse_args())
