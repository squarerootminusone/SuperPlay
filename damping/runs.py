"""Evaluation curves of the tool-task trainings (run on Lyra): one JSON line per run: goals per episode at every evaluation."""
import glob
import json
import os
import statistics

R = "/scratch/misterka/p2p-damp-20261216/runs/"
for d in sorted(glob.glob(R + "*_s[0-9]")):
    n = os.path.basename(d)
    e = f"{d}/{n}/eval_p2pchain_2cm.json"
    if not os.path.exists(e):
        continue
    r = json.load(open(e))["results"]
    us = sorted(r, key=int)
    L = [json.loads(l) for l in open(f"{d}/{n}/log.jsonl")]
    L = [l for l in L if "wall_s" in l and "update" in l]
    us_ = [l["update_s"] for l in L if "update_s" in l]
    print(json.dumps(dict(
        run=n, u=[int(x) for x in us], goals=[round(r[x]["goals_per_episode"], 3) for x in us],
        share1=[round(r[x]["share_1_goal"], 3) for x in us], first=[r[x]["first_goal_s"] for x in us],
        eps=[round(r[x]["episode_s"], 2) for x in us],
        update_s=statistics.median(us_) if us_ else None, updates=L[-1]["update"] if L else 0)))
