"""Success over training time of the policies trained on eight box sizes at once, by environment count.

  python tools/multiplot.py RUNS_R7A RUNS_R7B OUT.png
"""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RAMP = ["#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]   # one hue, light to dark: 1,024 to 16,384 environments
INK, MUTED, GRID = "#1f2328", "#59636e", "#e4e7eb"


def curve(run):
    e = json.load(open(run + "/eval_handplay_engine.json"))["results"]
    e = [e[k] for k in sorted(e, key=int)]
    return [0.0] + [x["wall_s"] for x in e], [0.0] + [100 * x["success"] for x in e]


def main():
    a, b, out = sys.argv[1:4]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    panels = (("Floating hand, 5 min of training", a, "a90_m8_e%d"), ("Hand on the KUKA arm, 10 min of training", b, "a90_arm_m8_e%d"))
    for ax, (title, root, pat) in zip(axes, panels):
        for n, col in zip((1024, 4096, 8192, 16384), RAMP):
            x, y = curve(root + "/" + pat % n)
            ax.plot(x, y, color=col, lw=2, label=f"{n:,} environments", solid_capstyle="round")
        ax.set_title(title, loc="left", fontsize=11, color=INK)
        ax.set_xlabel("training time, seconds", color=MUTED)
        ax.set_ylim(0, 102)
        ax.set_xlim(0, None)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.tick_params(colors=MUTED, length=0)
    axes[0].set_ylabel("success over the eight boxes, %", color=MUTED)
    axes[0].legend(frameon=False, loc="lower right", fontsize=9, labelcolor=INK)
    fig.suptitle("One policy on eight box sizes: more environments make each update slower, not learning faster",
                 x=0.01, ha="left", fontsize=12, color=INK)
    fig.text(0.01, 0.005, "Clariden GH200, one GPU per run, 90° goals, 1,024 evaluation episodes per point, one seed.",
             fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 0.94))
    fig.savefig(out, dpi=160)


if __name__ == "__main__":
    main()
