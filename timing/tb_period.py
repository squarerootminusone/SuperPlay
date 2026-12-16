"""True epoch period of rl_games runs from TensorBoard event wall times (stdlib only).

    python tb_period.py RUN_DIR [--skip 8]

For each RUN_DIR/hydra_<name>/**/events.out.tfevents.*: the median gap between consecutive wall times of
'performance/step_time' (written once per epoch). Unlike rl_games' fps counters this includes the outer training loop
(logging, observers). Prints one line per run; --json writes {name: period_s}.
"""
import argparse
import glob
import json
import os
import statistics
import struct
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
from tb_scalars import fields  # noqa: E402


def walls(path, tag="performance/step_time"):
    out = []
    with open(path, "rb") as fh:
        while True:
            h = fh.read(12)
            if len(h) < 12:
                break
            n = struct.unpack("<Q", h[:8])[0]
            rec = fh.read(n)
            fh.read(4)
            if len(rec) < n:
                break
            wall, summ = 0.0, None
            for f, w, v in fields(rec):
                if f == 1 and w == 1:
                    wall = struct.unpack("<d", v)[0]
                elif f == 5 and w == 2:
                    summ = v
            if summ is None:
                continue
            for f, w, v in fields(summ):
                if f == 1 and w == 2:
                    for g, w2, u in fields(v):
                        if g == 1 and w2 == 2 and u.decode("utf-8", "replace") == tag:
                            out.append(wall)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--skip", type=int, default=8)
    ap.add_argument("--json")
    a = ap.parse_args()
    res = {}
    for d in sorted(glob.glob(os.path.join(a.run, "hydra_*"))):
        ev = sorted(glob.glob(os.path.join(d, "**", "events.out.tfevents.*"), recursive=True))
        if not ev:
            continue
        w = sorted(x for e in ev for x in walls(e))[a.skip:]
        if len(w) < 3:
            continue
        p = statistics.median([b - a_ for a_, b in zip(w, w[1:])])
        nm = os.path.basename(d)[len("hydra_"):]
        res[nm] = p
        print(f"{nm}: period {p:.3f} s over {len(w)} epochs")
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
