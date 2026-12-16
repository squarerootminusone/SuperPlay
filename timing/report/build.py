"""Builds the timing report (index.html) from timing/results/{lyra,clariden}/... (stdlib only).

    python build.py            # writes index.html and data.json next to this file
"""
import glob
import json
import os
import statistics as st

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
PLAY_EPOCHS = 218_836          # released play checkpoint (86.0 billion samples)
PLAY_BATCH = 24_576 * 16       # samples per play epoch
FT_BATCH = 12_288 * 16
PAPER_PLAY_DAYS = 7.0          # paper: play pretraining 7 days on one A6000; finetune 1 day each
N_FT = 4                       # the paper's four finetunes


def load(path):
    try:
        return json.load(open(path))
    except Exception:  # noqa: BLE001
        return None


def summ(cluster, phase):
    return load(os.path.join(RES, cluster, phase, "summary.json")) or {}


def med(x):
    return st.median(x) if x else None


# ---------------------------------------------------------------- Isaac (original)
ENV_PY = ("env._get_dones", "env._get_observations", "env._get_rewards", "env._pre_physics_step", "env._reset_idx",
          "env._apply_action", "env.write_sim", "env.scene_update", "env_step")
CATS_I = [("PhysX simulation", lambda s: s.get("env.physics", 0)),
          ("env code (resets, observations, rewards)", lambda s: sum(s.get(k, 0) for k in ENV_PY)),
          ("policy and critic inference", lambda s: sum(v for k, v in s.items() if k.startswith("infer."))),
          ("rollout bookkeeping", lambda s: s.get("rollout.play_steps", 0) + s.get("epoch_other", 0)
           + sum(v for k, v in s.items() if k.startswith("batch."))),
          ("actor update", lambda s: s.get("update.train_actor_critic", 0)),
          ("critic update", lambda s: s.get("update.train_central_value", 0))]


def isaac_row(cluster, phase, name, label, stage, outer):
    r = summ(cluster, phase).get(name)
    if not r:
        return None
    s = r["stages_s"]
    cats = [(c, f(s)) for c, f in CATS_I]
    timed = sum(v for _, v in cats)
    scale = r["epoch_s"] / timed if timed else 1.0     # stage sums vs the epoch (rounding of medians)
    cats = [(c, v * scale) for c, v in cats]
    period = r.get("period_s")
    if period is None:  # TensorBoard wall times (written once per epoch, when the writer flushed before the run ended)
        period = (load(os.path.join(RES, cluster, phase, "periods.json")) or {}).get(name)
    measured = period is not None
    if period is None:
        period = r["epoch_s"] + outer
    cats.append(("rl_games outer loop (logging, statistics)", period - r["epoch_s"]))
    batch = PLAY_BATCH if stage == "play" else FT_BATCH
    return {"cluster": cluster, "run": name, "label": label, "stage": stage, "epoch_s": r["epoch_s"],
            "period_s": period, "period_measured": measured, "samples_per_s": batch / period,
            "cats": [[c, round(v, 4)] for c, v in cats], "phase": phase}


def outer_loop(cluster, stage):
    """period - epoch for runs that carry wall stamps (phase 3/4)."""
    xs = []
    for ph in ("isaac_p3", "isaac_p5", "isaac_p6"):
        for nm, r in summ(cluster, ph).items():
            if r.get("period_s") and nm.startswith(stage):
                xs.append(r["period_s"] - r["epoch_s"])
    return med(xs)


ISAAC_RUNS = {
    "lyra": [("isaac_p1", "play_base", "authors' setup", "play"),
             ("isaac_p5", "play_onehot", "+ one-hot lookup", "play"),
             ("isaac_p5", "play_tf32", "+ TF32", "play"),
             ("isaac_p3", "play_tf32oh", "+ TF32 + one-hot lookup", "play"),
             ("isaac_p1", "play_opt", "+ TF32 + fused Adam + torch.compile", "play"),
             ("isaac_p3", "play_all", "+ TF32 + one-hot + fused Adam + torch.compile", "play"),
             ("isaac_p1", "ft_base", "authors' setup", "ft"),
             ("isaac_p3|isaac_p5", "ft_tf32oh", "+ TF32 + one-hot lookup", "ft"),
             ("isaac_p1", "ft_opt", "+ TF32 + fused Adam + torch.compile", "ft"),
             ("isaac_p3|isaac_p5", "ft_all", "+ TF32 + one-hot + fused Adam + torch.compile", "ft")],
    "clariden": [("isaac_p1", "play_base", "authors' setup", "play"),
                 ("isaac_p6", "play_tf32oh", "+ TF32 + one-hot lookup", "play"),
                 ("isaac_p6", "play_alldef", "+ TF32 + one-hot + fused Adam + torch.compile (default mode)", "play"),
                 ("isaac_p6", "ft_base", "authors' setup", "ft"),
                 ("isaac_p6", "ft_alldef", "+ TF32 + one-hot + fused Adam + torch.compile (default mode)", "ft")],
}

isaac = []
for cl, runs in ISAAC_RUNS.items():
    for ph, nm, lab, stg in runs:
        o = outer_loop(cl, stg)
        if o is None:
            o = 0.18 if stg == "play" else 0.30
        row = None
        for p_ in ph.split("|"):  # first phase that has the run
            row = row or isaac_row(cl, p_, nm, lab, stg, o)
        if row:
            isaac.append(row)

# ---------------------------------------------------------------- NablaEngine (NablaMimic)


def nabla_split(nsys, update_s):
    """Shares of an update from an nsys stage breakdown, scaled to the untimed update time."""
    S = nsys["stages"]
    a = S.get("actor_step", {})
    ab = a.get("by_class_ms", {})
    fwd = ab.get("engine forward (k_pre/k_post/k_*_fwd)", 0)
    bwd = ab.get("engine backward (k_adjoint)", 0)
    col = S.get("collector", {})
    cfw = col.get("by_class_ms", {}).get("engine forward (k_pre/k_post/k_*_fwd)", 0)
    parts = [("simulation forward", fwd + cfw),
             ("simulation backward (adjoint)", bwd),
             ("policy forward/backward, rewards, observations (XLA)", a.get("wall_ms", 0) - fwd - bwd
              + col.get("wall_ms", 0) - cfw),
             ("critic update", S.get("critic", {}).get("wall_ms", 0)),
             ("other (EMA, statistics, sampler)", sum(S.get(k, {}).get("wall_ms", 0)
                                                      for k in ("ema", "stats", "sampler", "task_update")))]
    tot = sum(v for _, v in parts)
    return [[c, round(update_s * v / tot, 4)] for c, v in parts]


NABLA = [  # cluster, label, scene, learner, phase of the untimed run, run, nsys json (phase/name)
    ("lyra", "NablaMimic recipe", "Sharpa", "nm", "nabla_p1", "nm_plain", "nabla_p1/nm_nsys.json"),
    ("lyra", "reference BPTT learner", "Sharpa", "ref", "nabla_p1", "ref_plain", "nabla_p1/ref_nsys.json"),
    ("lyra", "NablaMimic recipe", "Shadow", "nm", "nabla_p2", "shnm_plain", None),
    ("lyra", "reference BPTT learner", "Shadow", "ref", "nabla_p2", "shref_plain", None),
    ("clariden", "NablaMimic recipe", "Shadow", "nm", "nabla_p2", "shnm_plain", "nabla_p2/shnm_nsys.json"),
    ("clariden", "reference BPTT learner", "Shadow", "ref", "nabla_p2", "shref_plain", "nabla_p2/shref_nsys.json"),
]
nabla = []
for cl, lab, scene, lr, ph, nm, ns in NABLA:
    r = summ(cl, ph).get(nm)
    if not r:
        continue
    nsj = load(os.path.join(RES, cl, ns)) if ns else None
    if nsj is None and scene == "Shadow" and cl == "lyra":  # same learner on Lyra: shares of the Sharpa trace
        nsj = load(os.path.join(RES, "lyra", "nabla_p1", ("nm" if lr == "nm" else "ref") + "_nsys.json"))
        share_src = "Sharpa trace on Lyra"
    else:
        share_src = "own trace"
    nabla.append({"cluster": cl, "label": lab, "scene": scene, "learner": lr, "update_s": r["update_s"],
                  "steps_per_s": r["env_steps_per_s"], "cats": nabla_split(nsj, r["update_s"]) if nsj else None,
                  "share_src": share_src})

# speed-ups on the JAX side (untimed runs, Lyra, Sharpa scene, NablaMimic recipe)
jax_opts = []
OPTL = {"plain": "as configured (bf16 matmuls, XLA CUDA graphs on)", "nocb": "XLA CUDA graphs (command buffers) off",
        "tf32": "TF32 matmuls in place of bf16", "at4": "XLA autotune level 4",
        "opt": "XLA autotune 4, latency-hiding scheduler, while-loop double buffering, log every 50"}
def add_opts(cl, scene, base, arms):
    if not base:
        return
    for key, r in arms:
        if r:
            jax_opts.append({"cluster": cl, "scene": scene, "label": OPTL[key], "update_s": r["update_s"],
                             "rel": base["update_s"] / r["update_s"]})
l1, l2 = summ("lyra", "nabla_p1"), summ("lyra", "nabla_p2")
add_opts("lyra", "Sharpa", l1.get("nm_plain"), [("plain", l1.get("nm_plain")), ("nocb", l2.get("nm_nocb")),
                                               ("tf32", l2.get("nm_tf32")), ("opt", l2.get("nm_opt_plain"))])
c4, c2 = summ("clariden", "nabla_p4"), summ("clariden", "nabla_p2")
add_opts("clariden", "Shadow", c4.get("shnm_base"), [("plain", c4.get("shnm_base")), ("nocb", c4.get("shnm_nocb")),
                                                    ("tf32", c4.get("shnm_tf32")), ("opt", c4.get("shnm_opt"))])
add_opts("clariden", "Shadow", c2.get("shnm_plain"), [("at4", c2.get("shnm_at4"))])

# learning curves (Lyra, evaluations every 50 / 200 updates; wall time without evaluation)
curves = []
for ph, nm, lab in [("nabla_p3", "nm_curve", "NablaMimic recipe, Sharpa"),
                    ("nabla_p3", "ref_curve", "reference learner, Sharpa"),
                    ("nabla_p3", "shnm_curve", "NablaMimic recipe, Shadow"),
                    ("nabla_p2", "shref_plain", "reference learner, Shadow")]:
    e = load(os.path.join(RES, "lyra", ph, nm, "eval_handplay_engine.json"))
    if not e:
        continue
    pts = sorted(((v["wall_s"] / 60, v["success"]) for v in e["results"].values()), key=lambda p: p[0])
    curves.append({"label": lab, "points": [[round(a, 2), round(b, 3)] for a, b in pts]})

# env count and model size (20 min each, evaluations every 50 updates)
SIZES = [("base", "2,048 envs, [512,256,128] networks (as configured)"), ("e1024", "1,024 envs"),
         ("big", "[1024,1024,512,512] actor and critic"), ("e1024big", "1,024 envs and the bigger networks")]
sizes = []
for cl, ph, pre, scene in [("lyra", "nabla_p4", "nm", "Sharpa"), ("clariden", "nabla_p5", "shnm", "Shadow")]:
    sm = summ(cl, ph)
    for key, lab in SIZES:
        nm = f"{pre}_{key}20" if key == "base" else f"{pre}_{key}"
        e = load(os.path.join(RES, cl, ph, nm, "eval_handplay_engine.json"))
        r = sm.get(nm)
        if not r and not e:
            continue
        pts = sorted(((v["wall_s"] / 60, v["success"]) for v in e["results"].values()), key=lambda p: p[0]) if e else []
        def at(m):
            prev = [b for a, b in pts if a <= m + 0.05]
            return prev[-1] if prev else None
        t50 = next((a for a, b in pts if b >= 0.5), None)
        sizes.append({"cluster": cl, "scene": scene, "key": key, "label": lab,
                      "update_s": r["update_s"] if r else None, "steps_per_s": r.get("env_steps_per_s") if r else None,
                      "s10": at(10), "s20": pts[-1][1] if pts else None, "best": max((b for a, b in pts), default=None),
                      "t50": t50, "points": [[round(a, 2), round(b, 3)] for a, b in pts]})

# ---------------------------------------------------------------- extrapolation
ext = []
for cl in ("lyra", "clariden"):
    rows = [r for r in isaac if r["cluster"] == cl]
    pb = next((r for r in rows if r["stage"] == "play" and r["label"] == "authors' setup"), None)
    fb = next((r for r in rows if r["stage"] == "ft" and r["label"] == "authors' setup"), None)
    plays = [r for r in rows if r["stage"] == "play"]
    fts = [r for r in rows if r["stage"] == "ft"]
    if not pb:
        continue
    pbest = min(plays, key=lambda r: r["period_s"])
    play_h = PLAY_EPOCHS * pb["period_s"] / 3600
    play_best_h = PLAY_EPOCHS * pbest["period_s"] / 3600
    # one paper finetune = 1 A6000-day; our GPU vs the A6000 from the play stage (7 days there)
    gpu_ratio = (PAPER_PLAY_DAYS * 24) / play_h
    ft_h = 24 / gpu_ratio
    if fb and fts:
        fbest = min(fts, key=lambda r: r["period_s"])
        ft_best_h = ft_h * fbest["period_s"] / fb["period_s"]
    else:
        fbest, ft_best_h = None, None
    ext.append({"cluster": cl, "play_h": play_h, "play_best_h": play_best_h, "play_best": pbest["label"],
                "gpu_vs_a6000": gpu_ratio, "ft_h": ft_h, "ft_best_h": ft_best_h,
                "ft_best": fbest["label"] if fbest else None,
                "total_h": play_h + N_FT * ft_h,
                "total_best_h": play_best_h + N_FT * (ft_best_h if ft_best_h else ft_h)})

nm_ext = []
for n in nabla:
    if n["learner"] != "nm":
        continue
    sps = n["steps_per_s"]
    nm_ext.append({"cluster": n["cluster"], "scene": n["scene"], "steps_per_s": sps,
                   "same_steps_h": 86.0e9 / sps / 3600,
                   "bptt_4x_h": 86.0e9 / 4 / sps / 3600, "bptt_85x_h": 86.0e9 / 8.5 / sps / 3600})

data = {"isaac": isaac, "nabla": nabla, "jax_opts": jax_opts, "curves": curves, "sizes": sizes, "ext": ext, "nm_ext": nm_ext}
json.dump(data, open(os.path.join(HERE, "data.json"), "w"), indent=1)
tpl = open(os.path.join(HERE, "template.html")).read()
open(os.path.join(HERE, "index.html"), "w").write(tpl.replace("/*DATA*/null", json.dumps(data)))
print(json.dumps({k: (len(v) if isinstance(v, list) else v) for k, v in data.items()}))
for e in ext:
    print(e)
for e in nm_ext:
    print(e)
