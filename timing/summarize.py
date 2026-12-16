"""Median stage times of the timing runs (python stdlib only).

    python summarize.py RUN_DIR [--skip-epochs 8] [--skip-updates 20] [--json OUT.json]

Isaac runs: RUN_DIR/<name>.log with "P2PTIMING {json}" lines (one per epoch, exclusive stage seconds) and rl_games'
"fps total" lines. NablaPO runs: RUN_DIR/<name>/log.jsonl rows with update_s (and stage_s with the stage timers).
"""
import argparse
import glob
import json
import os
import re
import statistics as st


def med(xs):
    return st.median(xs) if xs else None


def isaac(path, skip):
    recs = []
    fps = []
    env_line = None
    for line in open(path, errors="replace"):
        if line.startswith("P2PTIMING {"):
            recs.append(json.loads(line[len("P2PTIMING "):]))
        elif line.startswith("P2PTIMING_ENV"):
            env_line = line.strip()
        m = re.search(r"fps total\s*:\s*([\d,]+)", line)
        if m:
            fps.append(int(m.group(1).replace(",", "")))
    recs = [r for r in recs if r["epoch"] >= skip]
    if not recs:
        return None
    keys = sorted({k for r in recs for k in r["excl_s"]})
    stages = {k: med([r["excl_s"].get(k, 0.0) for r in recs]) for k in keys}
    total = med([r["total_s"] for r in recs])
    batch = recs[-1]["batch"] // 16  # isaac_timed multiplied batch_size_envs (already envs x horizon) by the horizon 16
    walls = [r["wall"] for r in recs if "wall" in r]
    period = med([b - a for a, b in zip(walls, walls[1:])]) if len(walls) > 2 else None  # incl. rl_games' outer loop
    return {"kind": "isaac", "epochs": len(recs), "epoch_s": total, "period_s": period, "batch": batch,
            "samples_per_s": batch / total if total else None, "rl_games_fps_total": med(fps[skip:]),
            "stages_s": stages, "mem_gb": recs[-1].get("mem_gb"), "env": env_line}


def nabla(path, skip):
    rows = [json.loads(l) for l in open(path) if l.startswith('{"update"')]
    rows = [r for r in rows if r["update"] >= skip]
    if not rows:
        return None
    up = med([r["update_s"] for r in rows])
    stages = {}
    srows = [r for r in rows if "stage_s" in r]
    if srows:
        keys = sorted({k for r in srows for k in r["stage_s"]})
        stages = {k: med([r["stage_s"].get(k, 0.0) for r in srows]) for k in keys}
    steps = [r["env_steps"] for r in rows]
    walls = [r["wall_s"] for r in rows]
    rate = (steps[-1] - steps[0]) / (walls[-1] - walls[0]) if len(rows) > 1 and walls[-1] > walls[0] else None
    cfg = {}
    cp = os.path.join(os.path.dirname(path), "config.json")
    if os.path.exists(cp):
        c = json.load(open(cp))
        L = c.get("learner", {})
        cfg = {"num_envs": L.get("num_envs"), "horizon": L.get("window", {}).get("horizon"),
               "collector_envs": L.get("collector", {}).get("envs")}
    return {"kind": "nabla", "updates": len(rows), "last_update": rows[-1]["update"], "update_s": up,
            "env_steps_per_s": rate, "stages_s": stages, "config": cfg,
            "rew_mean_last": rows[-1].get("rew_mean")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--skip-epochs", type=int, default=8)
    ap.add_argument("--skip-updates", type=int, default=20)
    ap.add_argument("--json")
    a = ap.parse_args()
    out = {}
    for p in sorted(glob.glob(os.path.join(a.run, "*.log"))):
        nm = os.path.basename(p)[:-4]
        lj = os.path.join(a.run, nm, "log.jsonl")
        r = nabla(lj, a.skip_updates) if os.path.exists(lj) else isaac(p, a.skip_epochs)
        if r:
            out[nm] = r
    for nm, r in out.items():
        if r["kind"] == "isaac":
            per = f", period {r['period_s']:.3f} s" if r.get("period_s") else ""
            print(f"{nm}: epoch {r['epoch_s']:.3f} s{per} ({r['epochs']} epochs), {r['samples_per_s']:,.0f} samples/s, "
                  f"rl_games fps {r['rl_games_fps_total']}")
        else:
            print(f"{nm}: update {r['update_s']:.3f} s ({r['updates']} logged, last {r['last_update']}), "
                  f"{(r['env_steps_per_s'] or 0):,.0f} env steps/s, cfg {r['config']}")
        tot = sum(r["stages_s"].values()) or 1
        for k, v in sorted(r["stages_s"].items(), key=lambda kv: -kv[1]):
            print(f"    {k:32s} {1e3 * v:9.1f} ms  {100 * v / tot:5.1f}%")
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
