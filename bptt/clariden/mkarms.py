"""Writes an arms file: python clariden/mkarms.py NAME "header comment" SETTING=OPTIONS ... (3 seeds each, 6 runs per GPU).
Macros: @B (the best learner so far) and @M (with Muon and muP)."""
import sys
name, head, items = sys.argv[1], sys.argv[2], sys.argv[3:]
lines = [f"# {l}" for l in head.split("|")] + [
    "=B learner.actor.norm=ln1p learner.critic.norm=ln1p",
    "=M learner.optim.muon_rms=0.1 learner.optim.mup_scale=true learner.actor.init=mup learner.actor.out_scale=0.0 "
    "learner.actor.norm=ln1p learner.critic.init=mup learner.critic.out_scale=0.0 learner.critic.norm=ln1p"]
runs = []
for it in items:
    k, v = it.split("=", 1)
    for s in (0, 1, 2):
        runs.append((f"{k}_s{s}", f"{v} run.seed={s}"))
assert len(runs) <= 24, len(runs)
for i, (n, s) in enumerate(runs):
    lines.append(f"{i % 4} {n} {s}")
open(f"clariden/arms_{name}.txt", "w").write("\n".join(lines) + "\n")
print(name, len(runs), "runs")
