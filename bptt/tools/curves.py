"""Prints the evaluation curve of runs: wall clock, simulator steps and the scores per checkpoint.

  python tools/curves.py RUNS_DIR RUN [RUN ...] [--json OUT]
"""
import bisect
import json
import os
import sys

K = ("success", "lifted", "held_at_end", "dropped", "kp_err_cm", "pos_err_cm", "rot_err_deg", "regrasps",
     "tips_on_cube", "return")


def steps_fn(run):
    rows = [json.loads(l) for l in open(f"{run}/log.jsonl") if l.strip().startswith("{")]
    key = "update" if any("update" in r for r in rows) else "iter"
    es = {r[key]: r["env_steps"] for r in rows if key in r and "env_steps" in r}
    ks = sorted(es)
    return lambda u: es[ks[min(bisect.bisect_left(ks, u), len(ks) - 1)]] if ks else 0


def main():
    args = sys.argv[1:]
    out = None
    if "--json" in args:
        i = args.index("--json")
        out = args[i + 1]
        del args[i:i + 2]
    root, runs = args[0], args[1:]
    table = {}
    for run in runs:
        st = steps_fn(f"{root}/{run}")
        for f in sorted(os.listdir(f"{root}/{run}")):
            if not (f.startswith("eval_") and f.endswith(".json")):
                continue
            d = json.load(open(f"{root}/{run}/{f}"))
            ks = sorted(d["results"], key=int)
            print(f"== {run} {f}: {len(ks)} points")
            rows = []
            for k in ks:
                r = d["results"][k]
                row = {"update": int(k), "wall_s": round(r["wall_s"]), "env_steps": st(int(k)), **{x: r.get(x) for x in K}}
                rows.append(row)
            table[f"{run}/{f[5:-5]}"] = rows
            sel = rows if len(rows) <= 18 else rows[::max(1, len(rows) // 16)] + [rows[-1]]
            for r in sel:
                print(f"{r['update']:6d} {r['wall_s']:5d}s {r['env_steps'] / 1e6:7.1f}M  " + " ".join(
                    f"{x[:8]}={r[x]:.2f}" if r[x] is not None else f"{x[:8]}=-" for x in K))
    if out:
        json.dump(table, open(out, "w"))


if __name__ == "__main__":
    main()
