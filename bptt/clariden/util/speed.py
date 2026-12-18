"""Seconds per update of every arm under RUN/<phase>/<arm>/log.jsonl, from wall_s between update 20 and the last logged
one (evaluations are not in wall_s), with worlds per update, peak GPU memory and a loss fingerprint (actor loss at the
last update every arm of the phase reached) to check that variants with the same seed compute the same numbers.

  python3 speed.py RUN [> speed.txt]       also writes RUN/speed.json
"""
import json
import sys
from pathlib import Path

R = Path(sys.argv[1])
rows = []
for log in sorted(R.glob("*/*/log.jsonl")):
    recs = [json.loads(x) for x in log.read_text().splitlines() if x.startswith('{"update"')]
    recs = [r for r in recs if "wall_s" in r]
    a = next((r for r in recs if r["update"] >= 20), None)
    if a is None or recs[-1]["update"] <= a["update"]:
        continue
    b = recs[-1]
    worlds = (recs[1]["env_steps"] - recs[0]["env_steps"]) / (recs[1]["update"] - recs[0]["update"]) / 32 if len(recs) > 1 else None
    mem = max((r.get("gpu_mem_gb", {}).get("peak_bytes_in_use", 0) for r in recs), default=0)
    rows.append({"phase": log.parent.parent.name, "arm": log.parent.name, "updates": [a["update"], b["update"]],
                 "s_per_update": round((b["wall_s"] - a["wall_s"]) / (b["update"] - a["update"]), 4),
                 "worlds": worlds, "peak_gb": mem, "loss": {r["update"]: r["actor_loss"] for r in recs}})
for ph in sorted({r["phase"] for r in rows}):
    rs = [r for r in rows if r["phase"] == ph]
    common = min(max(r["loss"]) for r in rs)
    for r in rs:
        print(f"{ph:14s} {r['arm']:18s} {r['s_per_update']:.4f} s/update  updates {r['updates'][0]}-{r['updates'][1]}  "
              f"worlds {r['worlds']}  peak {r['peak_gb']} GB  loss@{common} {r['loss'].get(common)}")
json.dump([dict({k: v for k, v in r.items() if k != "loss"}, loss_100s={u: l for u, l in r["loss"].items() if u % 100 == 0})
           for r in rows], open(str(R / "speed.json"), "w"), indent=1)
