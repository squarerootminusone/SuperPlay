"""Training-eval summary of P2P runs: goals per episode and the share of episodes with at least one goal, mean of the
last N evals (default 10), the final eval, updates per second, from each run folder's eval_p2pchain_2cm.json and
log.jsonl. Python 3.6 (Clariden login node).

  python3 refsum.py RUN_DIR [RUN_DIR ...] [--last 10]
"""
import json
import sys
from pathlib import Path

args = sys.argv[1:]
last = 10
if "--last" in args:
    i = args.index("--last")
    last = int(args[i + 1])
    args = args[:i] + args[i + 2:]
print("%-16s %7s %6s %9s %8s %9s %8s %7s" % ("run", "updates", "hours", "goals/ep", "share>=1", "final g", "final s", "upd/s"))
for d in map(Path, args):
    ev = json.loads((d / "eval_p2pchain_2cm.json").read_text())["results"]
    keys = sorted(ev, key=int)
    tail = [ev[k] for k in keys[-last:]]
    g = sum(r["goals_per_episode"] for r in tail) / len(tail)
    s = sum(r["share_1_goal"] for r in tail) / len(tail)
    rows = [json.loads(l) for l in open(str(d / "log.jsonl")) if l.strip().startswith("{")]
    u = [r for r in rows if "update_s" in r]
    ups = (u[-1]["update"] - u[0]["update"]) / (u[-1]["wall_s"] - u[0]["wall_s"]) if len(u) > 1 else float("nan")
    fin = ev[keys[-1]]
    print("%-16s %7d %6.2f %9.2f %8.3f %9.2f %8.3f %7.2f" % (d.name, u[-1]["update"], u[-1]["wall_s"] / 3600, g, s,
                                                         fin["goals_per_episode"], fin["share_1_goal"], ups))
