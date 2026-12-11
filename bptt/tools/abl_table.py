"""One line per ablation arm: python tools/abl_table.py RUNS_DIR [--arms clariden/arms_r1.txt] [--json OUT]

Run directories are a<angle>_<arm>. Per arm: updates done, median update time, simulator steps per second, wall
time (s) and simulator steps (M) to the first evaluation with success >= 80 / 95 / 99 %, the best and the last
success, and the last keypoint and rotation errors."""
import json
import os
import sys


def load(p):
    rows = [json.loads(l) for l in open(p + "/log.jsonl") if l.strip().startswith("{")]
    rows = [r for r in rows if "update_s" in r and "update" in r]
    ev = {}
    f = p + "/eval_handplay_engine.json"
    if os.path.exists(f):
        ev = json.load(open(f))["results"]
    return rows, [ev[k] for k in sorted(ev, key=int)]


def main():
    a = sys.argv[1:]
    out = arms = None
    if "--json" in a:
        i = a.index("--json"); out = a[i + 1]; del a[i:i + 2]
    if "--arms" in a:
        i = a.index("--arms"); arms = a[i + 1]; del a[i:i + 2]
    root = a[0]
    order = {}
    if arms:
        for n, l in enumerate(x for x in open(arms) if x.strip() and x[0] not in "#="):
            order[l.split()[1]] = n
    dirs = sorted((d for d in os.listdir(root) if os.path.isdir(root + "/" + d) and d[0] == "a" and "_" in d),
                  key=lambda d: (int(d[1:d.index("_")]), order.get(d[d.index("_") + 1:], 999), d))
    recs = []
    print("%-22s %6s %7s %7s  %-13s %-13s %-13s %5s %5s %6s %6s  %s" % (
        "arm", "upd", "ms/upd", "ksps", "80% s / M", "95% s / M", "99% s / M", "best", "last", "kp_cm", "rot", "state"))
    for d in dirs:
        p = root + "/" + d
        ang, name = int(d[1:d.index("_")]), d[d.index("_") + 1:]
        state = "DONE" if os.path.exists(p + "/DONE") else ("DIVERGED" if os.path.exists(p + "/DIVERGED") else (
            "HALTED" if os.path.exists(p + "/HALTED") else "-"))
        if not os.path.exists(p + "/log.jsonl"):
            print("%-22s no log (%s)" % (d, state)); recs.append(dict(angle=ang, arm=name, state="nolog")); continue
        rows, ev = load(p)
        if not rows:
            print("%-22s empty log" % d); recs.append(dict(angle=ang, arm=name, state="empty")); continue
        us = sorted(r["update_s"] for r in rows[len(rows) // 4:])
        ms = 1e3 * us[len(us) // 2]
        last = rows[-1]
        per = last["env_steps"] / max(1, last["update"] + 1)
        ksps = per / (ms / 1e3) / 1e3
        rec = dict(angle=ang, arm=name, state=state, updates=last["update"], ms_per_update=round(ms, 1),
                   ksteps_per_s=round(ksps, 1))
        cells = []
        for thr in (0.8, 0.95, 0.99):
            hit = next((e for e in ev if e["success"] >= thr), None)
            if hit:
                m = (hit["update"] + 1) * per / 1e6
                rec["sec_to_%d" % round(100 * thr)] = round(hit["wall_s"])
                rec["msteps_to_%d" % round(100 * thr)] = round(m, 1)
                cells.append("%4d / %5.1f" % (hit["wall_s"], m))
            else:
                cells.append("   - /     -")
        objs = sorted((k for k in (ev[-1] if ev else {}) if k.startswith("success_obj")), key=lambda k: int(k[11:]))
        if objs:                                       # several sizes: per size, and the worst size over time
            rec["success_by_obj"] = [round(ev[-1][k], 3) for k in objs]
            for thr in (0.8, 0.95):
                hit = next((e for e in ev if min(e[k] for k in objs) >= thr), None)
                if hit:
                    rec["sec_to_%d_worst" % round(100 * thr)] = round(hit["wall_s"])
                    rec["msteps_to_%d_worst" % round(100 * thr)] = round((hit["update"] + 1) * per / 1e6, 1)
        if ev:
            rec.update(best=round(max(e["success"] for e in ev), 3), success=round(ev[-1]["success"], 3),
                       kp_err_cm=round(ev[-1]["kp_err_cm"], 2), rot_err_deg=round(ev[-1]["rot_err_deg"], 1),
                       lifted=round(ev[-1]["lifted"], 2), regrasps=round(ev[-1]["regrasps"], 1), evals=len(ev))
        mj = p + "/eval_handplay_mujoco.json"
        if os.path.exists(mj):
            r = json.load(open(mj))["results"]
            r = r[max(r, key=int)]
            rec.update(mujoco_success=round(r["success"], 3), mujoco_lifted=round(r["lifted"], 2))
            if objs:
                rec["mujoco_by_obj"] = [round(r[k], 3) for k in objs if k in r]
        recs.append(rec)
        print("%-22s %6d %7.1f %7.1f  %-13s %-13s %-13s %5.2f %5.2f %6.2f %6.1f  %s%s" % (
            d, last["update"], ms, ksps, cells[0], cells[1], cells[2], rec.get("best", float("nan")),
            rec.get("success", float("nan")), rec.get("kp_err_cm", float("nan")), rec.get("rot_err_deg", float("nan")), state,
            "  lifted %.2f" % rec["lifted"] if "lifted" in rec else "") + (
            "  mujoco %.2f" % rec["mujoco_success"] if "mujoco_success" in rec else "") + (
            "  sizes %s  worst 80%% %s s, 95%% %s s" % (" ".join("%.2f" % x for x in rec["success_by_obj"]),
                                                     rec.get("sec_to_80_worst", "-"), rec.get("sec_to_95_worst", "-"))
            if objs else ""))
    if out:
        json.dump(recs, open(out, "w"))


if __name__ == "__main__":
    main()
