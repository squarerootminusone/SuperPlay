"""Builds the compact Clariden benchmark page (bench/index.html) from timing/results/clariden and report/data.json."""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results", "clariden")


def load(p):
    try:
        return json.load(open(p))
    except (OSError, ValueError):
        return None


def log_rows(run_dir, skip):
    rows = []
    p = os.path.join(run_dir, "log.jsonl")
    if os.path.exists(p):
        for line in open(p):
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if r.get("update", 0) >= skip and "update_s" in r:
                rows.append(r)
    return rows


def med(x):
    x = sorted(x)
    return x[len(x) // 2] if x else None


ENGINE_F, ENGINE_B = "engine forward (k_pre/k_post/k_*_fwd)", "engine backward (k_adjoint)"
PARTS = ["NablaEngine forward", "NablaEngine backward",
         "XLA fusions (elementwise: policy activations, rewards, observations, losses, optimizer)",
         "XLA matmuls (policy and target-fit GEMMs)", "device-to-device copies",
         "GPU idle between kernels in the step", "critic fit, EMA, statistics, sampler"]


def split(nsys, update_s):
    """Part times of one update: kernel classes per NVTX stage from nsys, scaled to the measured update time."""
    S = nsys["stages"]
    fwd = bwd = fus = gemm = cp = idle = 0.0
    for st in ("actor_step", "collector"):
        x = S.get(st, {})
        c = x.get("by_class_ms", {})
        f, b_ = c.get(ENGINE_F, 0), c.get(ENGINE_B, 0)
        fu = c.get("triton/xla fusion", 0) + c.get("other", 0)
        g = c.get("gemm", 0)
        m = c.get("memcpy", 0) + c.get("memset", 0)
        fwd, bwd, fus, gemm, cp = fwd + f, bwd + b_, fus + fu, gemm + g, cp + m
        idle += max(0.0, x.get("wall_ms", 0) - (f + b_ + fu + g + m))
    rest = sum(S.get(k, {}).get("wall_ms", 0) for k in ("critic", "ema", "stats", "sampler", "task_update", "wm_fit"))
    v = [fwd, bwd, fus, gemm, cp, idle, rest]
    t = sum(v)
    return [round(update_s * x / t, 4) for x in v] if t else None


def nabla_run(phase, name, envs, horizon=64, collector=4096, nsys_phase=None, nsys_name=None, skip=4):
    d = os.path.join(RES, phase, name)
    rows = log_rows(d, skip)
    if not rows:
        return None
    u = med([r["update_s"] for r in rows])
    ns = load(os.path.join(RES, nsys_phase or phase, (nsys_name or name) + "_nsys.json"))
    steps = envs * horizon
    return {"update_s": u, "steps": steps, "steps_per_s": steps / u, "parts": split(ns, u) if ns else None}


def curve(phase, name):
    e = load(os.path.join(RES, phase, name, "eval_handplay_engine.json"))
    if not e:
        return []
    return [[round(v["wall_s"] / 60, 2), round(v["success"], 3)]
            for v in sorted(e["results"].values(), key=lambda v: v["wall_s"])]


def learn(pts):
    t50 = next((a for a, b in pts if b >= 0.5), None)
    at10 = [b for a, b in pts if a <= 10.05]
    return {"s10": at10[-1] if at10 else None, "s20": pts[-1][1] if pts else None, "t50": t50}


# ---- Isaac (Clariden rows of the full report)
rep = load(os.path.join(HERE, "..", "report", "data.json"))
isaac = [r for r in rep["isaac"] if r["cluster"] == "clariden"]
ext = next(e for e in rep["ext"] if e["cluster"] == "clariden")

# ---- NablaEngine: env count at the default 3 x 6.67 ms (phase 10), and at the old 10 x 2 ms (phase 6) for the chart
ENVS = [20, 40, 80, 160, 320, 640, 1024, 2048, 4096, 8192, 16384, 24576, 32768]


def scale_series(phase, envs):
    out = []
    for n in envs:
        r = nabla_run(phase, f"shnm_n{n}", n)
        if r:
            out.append({"envs": n, "remat": False, **r})
        else:
            r = nabla_run(phase, f"shnm_n{n}r", n)
            if r:
                out.append({"envs": n, "remat": True, **r})
    return out


scaling = scale_series("nabla_p10", ENVS)
scaling_old = scale_series("nabla_p6", ENVS)
oom = load(os.path.join(RES, "nabla_p10", "oom.json")) or {}  # out-of-memory arms: GB XLA asked for

# ---- NablaEngine training configurations at 3 x 6.67 ms: timing (phase 10 nsys) + learning (phase 11, 20 min)
CONF = [  # label, nsys run, envs, 20-min run
    ("2,048 envs, [512,256,128] nets (as configured)", "shnm_n2048", 2048, "shnm_base"),
    ("1,024 envs", "shnm_n1024", 1024, "shnm_e1024"),
    ("[1024,1024,512,512] actor and critic", "shnm_big", 2048, "shnm_big"),
    ("1,024 envs + bigger nets", "shnm_e1024big", 1024, "shnm_e1024big"),
]
configs = []
for lab, nsr, n, nm in CONF:
    t = nabla_run("nabla_p10", nsr, n)
    pts = curve("nabla_p11", nm)
    configs.append({"label": lab, "timing": t, "points": pts, **learn(pts)})

# ---- physics-step series (1,024 envs + bigger nets): timing (nsys) + learning (20 min)
SUB = [("10 × 2 ms (NablaEngine's original)", ("nabla_p6", "shnm_e1024big"), ("nabla_p7", "shnm_dt2")),
       ("5 × 4 ms", ("nabla_p6", "shnm_sub4"), ("nabla_p7", "shnm_dt4")),
       ("4 × 5 ms", ("nabla_p6", "shnm_sub5"), ("nabla_p7", "shnm_dt5")),
       ("3 × 6.67 ms (default)", ("nabla_p9", "shnm_sub667"), ("nabla_p9", "shnm_dt667")),
       ("2 × 8.33 ms at 60 Hz (Isaac's)", ("nabla_p6", "shnm_isaacdt"), ("nabla_p7", "shnm_dtisaac"))]
substeps = []
for lab, (tp, tn), (lp, ln) in SUB:
    t = nabla_run(tp, tn, 1024)
    pts = curve(lp, ln)
    substeps.append({"label": lab, "timing": t, "points": pts, **learn(pts)})

# ---- matched physics steps: Isaac (PhysX) and NablaEngine at the same control rate and substeps
ENV_PY = ("env._get_dones", "env._get_observations", "env._get_rewards", "env._pre_physics_step", "env._reset_idx",
          "env._apply_action", "env.write_sim", "env.scene_update", "env_step")


def isaac_m(phase, name, label):
    r = (load(os.path.join(RES, phase, "summary.json")) or {}).get(name)
    if not r:
        return None
    st = r["stages_s"]
    period = r.get("period_s")
    if period is None:
        return None
    sim = st.get("env.physics", 0)
    return {"sim": "Isaac Lab (PhysX)", "label": label, "envs": 24576, "step_s": period, "steps": 24576 * 16,
            "steps_per_s": 24576 * 16 / period, "sim_fwd_ms": 1000 * sim / 16, "sim_bwd_ms": 0.0,
            "sim_share": sim / period}


def nabla_m(phase, name, label, envs):
    r = nabla_run(phase, name, envs)
    if not r or not r["parts"]:
        return None
    f, b = r["parts"][0], r["parts"][1]
    return {"sim": "NablaEngine (NablaMimic)", "label": label, "envs": envs, "step_s": r["update_s"], "steps": r["steps"],
            "steps_per_s": r["steps_per_s"], "sim_fwd_ms": 1000 * f / 64, "sim_bwd_ms": 1000 * b / 64,
            "sim_share": (f + b) / r["update_s"]}


base_play = next((r for r in isaac if r["stage"] == "play" and r["label"] == "authors' setup"), None)
MATCH = [
    ("2 × 8.33 ms, 60 Hz (Isaac's default)", [
        ("isaac", "isaac_p1", "play_base", "authors' setup"),
        ("isaac", "isaac_p6", "play_tf32oh", "+ TF32 + one-hot lookup"),
        ("nabla", "nabla_p8", "shnm_cfg_isaacdt", "as configured (2,048 envs)", 2048),
        ("nabla", "nabla_p6", "shnm_isaacdt", "1,024 envs + bigger nets", 1024)]),
    ("3 × 6.67 ms, 50 Hz (NablaEngine's default here)", [
        ("isaac", "isaac_p8", "play_base_dt667", "authors' setup"),
        ("isaac", "isaac_p8", "play_tf32oh_dt667", "+ TF32 + one-hot lookup"),
        ("nabla", "nabla_p9", "shnm_cfg_dt667", "as configured (2,048 envs)", 2048),
        ("nabla", "nabla_p9", "shnm_sub667", "1,024 envs + bigger nets", 1024)]),
    ("4 × 5 ms, 50 Hz", [
        ("isaac", "isaac_p7", "play_base_dt5", "authors' setup"),
        ("isaac", "isaac_p7", "play_tf32oh_dt5", "+ TF32 + one-hot lookup"),
        ("nabla", "nabla_p8", "shnm_cfg_dt5", "as configured (2,048 envs)", 2048),
        ("nabla", "nabla_p6", "shnm_sub5", "1,024 envs + bigger nets", 1024)]),
    ("10 × 2 ms, 50 Hz (NablaEngine's original)", [
        ("nabla", "nabla_p6", "shnm_n2048", "as configured (2,048 envs)", 2048),
        ("nabla", "nabla_p6", "shnm_e1024big", "1,024 envs + bigger nets", 1024)]),
]
matched = []
for step, rows in MATCH:
    out = []
    for row in rows:
        if row[0] == "isaac":
            m = isaac_m(row[1], row[2], row[3])
            if m is None and row[2] == "play_base" and base_play:  # no wall stamps there: the full report's row
                m = {"sim": "Isaac Lab (PhysX)", "label": row[3], "envs": 24576, "step_s": base_play["period_s"],
                     "steps": 24576 * 16, "steps_per_s": base_play["samples_per_s"],
                     "sim_fwd_ms": 1000 * base_play["cats"][0][1] / 16, "sim_bwd_ms": 0.0,
                     "sim_share": base_play["cats"][0][1] / base_play["period_s"]}
        else:
            m = nabla_m(row[1], row[2], row[3], row[4])
        if m:
            out.append(m)
    matched.append({"step": step, "rows": out})

data = {"isaac": isaac, "ext": ext, "scaling": scaling, "scaling_old": scaling_old, "oom": oom, "configs": configs,
        "substeps": substeps, "parts": PARTS, "matched": matched}
json.dump(data, open(os.path.join(HERE, "data.json"), "w"), indent=1)
tpl = open(os.path.join(HERE, "template.html")).read()
open(os.path.join(HERE, "index.html"), "w").write(tpl.replace("/*DATA*/null", json.dumps(data)))
print({k: len(v) if isinstance(v, list) else "" for k, v in data.items()})
