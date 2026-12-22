#!/bin/bash
# Fetch the evaluation curves and print the mean of the last evaluations at matched updates.
cd "$(dirname "$0")"; mkdir -p results
ssh -o BatchMode=yes -i $HOME/.ssh/id_ed25519_scitas misterka@lyra.hpc.epfl.ch python3 - < runs.py 2>/dev/null > results/runs.jsonl
python3 - <<'P'
import json
from collections import defaultdict
g=defaultdict(list)
for l in open("results/runs.jsonl"):
    r=json.loads(l); g[r["run"][:-3]].append(r)
m=lambda x: sum(x)/max(len(x),1)
for k,v in g.items():
    print(f"{k:9}", "upd", [r["updates"] for r in v], "s/upd", [round(r["update_s"] or 0,2) for r in v])
    for a,b in ((1000,2000),(2000,4000),(4000,6000),(6000,8000),(8000,9300)):
        row=[[x for u,x in zip(r["u"],r["goals"]) if a<u<=b] for r in v]
        if any(row): print("     ",f"{a}-{b}", [round(m(x),2) if x else None for x in row], "mean", round(m([m(x) for x in row if x]),2))
P
