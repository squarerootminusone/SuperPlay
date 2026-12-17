"""Results of the tool-task trainings and of the late-command test, added to the page by task.py."""
import json
from collections import defaultdict


def add(R, out, data, V, G):
    m, sd, T, pm, ARMS = G["m"], G["sd"], G["T"], G["pm"], G["ARMS"]
    names = dict((k, n) for k, n, _ in ARMS); desc = dict((k, d) for k, _, d in ARMS)
    g = defaultdict(list)
    for l in open(R / "runs.jsonl"):
        r = json.loads(l); g[r["run"][:-3]].append(r)
    win = lambda r, a, b, k="goals": [v for u, v in zip(r["u"], r[k]) if a < u <= b and v is not None]
    rows, curves = [], []
    for k, n, d in ARMS:
        v = [r for r in g.get(k, []) if r["updates"] >= 8800]
        if not v: continue
        f = [m(win(r, 8000, 9300)) for r in v]
        mid = [m(win(r, 4000, 5000)) for r in v]
        rows.append(dict(key=k, name=n, desc=d, vals=[round(x, 2) for x in f], mean=round(m(f), 2), mid=mid, s1=[m(win(r, 8000, 9300, "share1")) for r in v],
                         first=[m(win(r, 8000, 9300, "first")) for r in v], ups=m([1 / r["update_s"] for r in v]), n=len(v)))
        us = sorted(set(u for r in v for u in r["u"]))
        grid = list(range(200, 9201, 200)); c = []
        for u in grid:                                 # mean over the seeds of the three evaluations around u
            x = [m(w) for r in v if (w := win(r, u - 300, u + 300))]
            if len(x) == len(v): c.append([u, round(m(x), 2)])
        curves.append(dict(key=k, name=n, pts=c))
    rows.sort(key=lambda r: -r["mean"])
    data["runs"], data["curves"] = rows, curves
    tr = defaultdict(lambda: defaultdict(list))
    for f in (R / "transfer.jsonl", R / "transfer2.jsonl", R / "transfer3.jsonl", R / "transfer4.jsonl", R / "transfer5.jsonl"):
        for l in open(f) if f.exists() else ():
            r = json.loads(l)
            if r["update"] == 0: continue
            tr[r["run"][:-3]]["heavy" if r["tag"] else r["delay"]].append(r["goals"])
    data["late"] = {k: {str(a): [round(m(x), 2), round(sd(x), 2)] for a, x in v.items()} for k, v in tr.items()}
    by = {r["key"]: r for r in rows}
    for k, r in by.items(): V["r_" + k] = f"{r['mean'] + 1e-6:.1f}"
    for k, v in tr.items():
        for a, x in v.items(): V[f"t_{k}_{a}"] = f"{m(x):.1f}"
    tab = T(["Setup", "Change against the default", "Goals per episode", "Episodes with a goal", "Seeds", "Goals at 4,000 to 5,000 updates", "First goal (s)", "Updates per second"],
            [[r["name"], r["desc"], f"<b>{r['mean'] + 1e-6:.1f}</b>", f"{100 * m(r['s1']):.0f}%", ", ".join(f"{x:.1f}" for x in r["vals"]), f"{m(r['mid']):.1f}", f"{m(r['first']):.1f}", f"{r['ups']:.2f}"] for r in rows],
            "Tool task on Lyra (RTX PRO 6000, single precision with collision detection in double), three seeds for the first nine setups and two for the rest, about 9,200 updates. Goals per episode at 2 cm tolerance, mean of the evaluations after update 8,000 with 256 episodes each. The default, Play2Perfect's gains and the stiff servo ran on whole GPUs, most others on half GPUs, which changes the speed and not the number of updates.").replace("wide num", "wide")
    late = T(["Setup", "On time", "20 ms late", "40 ms late", "60 ms late", "Tools twice as heavy"],
             [[names[k]] + [pm((m(tr[k][a]), sd(tr[k][a]))) if a in tr[k] else "" for a in (0, 1, 2, 3, "heavy")] for k in by if k in tr],
             "Final policies under conditions they were not trained in, 512 episodes per seed, mean ± spread over the seeds (three or two). One evaluation of the last checkpoint, so the first column differs a little from the table above.")
    rs = defaultdict(list)
    for l in open(R / "rescore.jsonl"):
        r = json.loads(l); rs[r["tag"], r["run"][:-3]].append((r["goals"], 100 * r["share1"]))
    cell = lambda t, k, i: f"{m([x[i] for x in rs[t, k]]):.{1 - i}f}"
    RULES = [("old", "Play2Perfect's goals, no angle limit"), ("old_rot15", "Play2Perfect's goals, 15°"), ("reach", "Checked goals, no angle limit"), ("reach_rot30", "Checked goals, 30°"),
             ("reach_rot20", "Checked goals, 20°"), ("reach_rot15", "Checked goals, 15°"), ("reach_rot10", "Checked goals, 10°")]
    for t, _ in RULES:
        for k in ("default", "capfit", "cap1", "cap2x"): V[f"g_{t}_{k}"] = cell(t, k, 0)
    RK = ("default", "capfit", "cap2x", "cap1")
    rules = T(["Goal rule"] + [names[k] for k in RK],
              [[n] + [f"{cell(t, k, 0)} ({cell(t, k, 1)}%)" for k in RK] for t, n in RULES],
              "The same trained policies scored under other goal rules, without retraining: goals per episode, and in brackets the episodes with at least one goal. Two seeds each on Lyra, 512 episodes per seed.")
    G15 = {}
    for k in ("default", "capfit"):
        v = [r for r in g.get("g15" + k, []) if r["updates"] >= 8800]
        G15[k] = (m([m(win(r, 8000, 9300)) for r in v]), m([m(win(r, 8000, 9300, "share1")) for r in v]), len(v))
        V["g15_" + k] = f"{G15[k][0]:.1f}"
    g15 = T(["Setup", "Trained on the old goals", "Trained on the checked goals"],
            [[names[k], f"{cell('reach_rot15', k, 0)} ({cell('reach_rot15', k, 1)}%)", f"{G15[k][0]:.1f} ({100 * G15[k][1]:.0f}%)"] for k in ("default", "capfit")],
            f"Scored on the checked goals with the 15° limit: goals per episode, and in brackets the episodes with at least one goal. Lyra, two seeds each, half GPUs, about 9,200 updates.")
    # trained with Play2Perfect's delays and noise (late*), and everything tested under them (latecheck.jsonl, tag p2p)
    lc = defaultdict(list)
    for f in (R / "latecheck.jsonl", R / "latecheck2.jsonl", R / "latecheck3.jsonl"):
        for l in open(f) if f.exists() else ():
            r = json.loads(l); lc[r["run"][:-3], r["tag"], r["delay"]].append((r["goals"], r["share1"]))
    LN = {"late1": "One limit of 1.0 rad/s", "latefit": "Speed limits from the goals", "latedef": "Old default, 0.15 rad/s", "lateff": "Speed limits from the goals with feed-forward"}
    for (k, t, d), x in lc.items(): V[f"lc_{k}_{t}_{d}"] = f"{m([a for a, _ in x]) + 1e-6:.1f}"
    LW = ("default", "capfit", "capff", "cap2x", "cap1")
    SH = {"default": "Default, 0.15 rad/s", "capfit": "Fitted limits", "capff": "Fitted limits, feed-forward", "cap2x": "Fitted limits doubled", "cap1": "1.0 rad/s", "late1": "1.0 rad/s", "latefit": "Fitted limits", "latedef": "Default, 0.15 rad/s", "lateff": "Fitted limits, feed-forward"}
    LD = [k for k in ("latedef", "lateff", "latefit", "late1") if g.get(k)]
    p2p = []
    for k in LW:
        if (k, "p2p", 0) in lc: p2p.append(dict(name=SH[k] + ", trained without", full=names[k], vals=[a for a, _ in lc[k, "p2p", 0]], s1=m([b for _, b in lc[k, "p2p", 0]]), w=False))
    for k in LD:
        v = [r for r in g[k] if r["updates"] >= 8800]
        if v:
            V["r_" + k] = f"{m([m(win(r, 8000, 9300)) for r in v]) + 1e-6:.1f}"
            V["r6_" + k] = f"{m([m(win(r, 6000, 8000)) for r in v]) + 1e-6:.1f}"
            p2p.append(dict(name=SH[k] + ", trained with", full=LN[k], vals=[m(win(r, 8000, 9300)) for r in v], s1=m([m(win(r, 8000, 9300, "share1")) for r in v]), w=True))
    for r in p2p: r["mean"] = m(r["vals"])
    data["p2p"] = [dict(name=r["name"], vals=[round(x, 2) for x in r["vals"]], mean=round(r["mean"], 3), text=f"{r['mean'] + 1e-6:.1f}", w=r["w"]) for r in p2p]
    cl = lambda k, t, d: pm((m([a for a, _ in lc[k, t, d]]), sd([a for a, _ in lc[k, t, d]]))) if (k, t, d) in lc else ""
    lrows = [[r["full"], "no", f"<b>{r['mean'] + 1e-6:.1f}</b>", f"{100 * r['s1']:.0f}%"] for r in p2p if not r["w"]]
    lrows += [[LN[k], "yes", f"<b>{m([m(win(r, 8000, 9300)) for r in g[k] if r['updates'] >= 8800]) + 1e-6:.1f}</b>",
               f"{100 * m([m(win(r, 8000, 9300, 'share1')) for r in g[k] if r['updates'] >= 8800]):.0f}%"] for k in LD]
    lt1 = T(["Setup", "Trained with delays", "Goals per episode", "Episodes with a goal"], lrows,
            "Scored with Play2Perfect's random delays and pose noise: each action 0 to 2 control steps late, each observation 0 to 2 steps old, the tool's pose up to 9 more, and 1 cm and 5° of noise on that pose. Lyra, half GPUs. Setups trained without delays: one evaluation of the last checkpoint, 512 episodes per seed. Setups trained with them: mean of the evaluations after update 8,000, 256 episodes each. Two or three seeds.")
    lt2 = T(["Setup, trained with delays", "On time", "20 ms late", "40 ms late", "60 ms late", "Tools twice as heavy", "Play2Perfect's delays, then 20 ms more", "Then 40 ms more"],
            [[LN[k]] + [cl(k, "clean", d) for d in (0, 1, 2, 3)] + [cl(k, "clean_heavy2", 0), cl(k, "p2p", 1), cl(k, "p2p", 2)] for k in LD if (k, "clean", 0) in lc],
            "The policies trained with Play2Perfect's delays and noise, tested as the others were in the late-command table: without the random delays and noise, every command late by a fixed time. The last two columns keep the random delays and add a fixed lateness on top. 512 episodes per seed on Lyra, mean ± spread over three seeds.")
    out["TABLES"] = tab + late + lt1 + lt2 + rules + g15 + out["TABLES"]
    from pathlib import Path
    t = Path(__file__).parent / "results.html"
    if t.exists(): out["TASK"] += t.read_text()
    L = Path(__file__).parent / "lead.html"
    if L.exists(): out["LEAD"] = L.read_text()
    out["SCRIPT"] += (Path(__file__).parent / "results.js").read_text() if t.exists() else ""
