"""Plots of tools/gradstat.py results: for each run and episode phase, the median and the upper percentiles over
environments of ||dJ_K / da_0|| against the look-ahead K (how many steps of return are differentiated).

  python tools/gradplot.py DIR OUT.png --runs a90_arm_m:"Arm, recipe" ... [--update last|early] [--row 0]
"""
import argparse
import glob
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"
TAIL = [(90, "#84b9f3", "90th percentile"), (99, "#338ced", "99th"), (99.9, "#1b64be", "99.9th"), (100, "#0e3d7e", "largest")]
PHASE = {0: "from the reset\n(reach and grasp)", 20: "from step 20\n(grasp and turn)", 100: "from step 100\n(holding at the goal)"}


def load(d, run, which):
    fs = glob.glob(os.path.join(d, run, "gradstat_u*_t*.npz"))
    us = sorted({int(re.search(r"_u(\d+)_", f).group(1)) for f in fs})
    u = us[-1] if which == "last" else us[0]
    out = {}
    for f in fs:
        if f"_u{u}_" in f:
            z = np.load(f)
            out[int(z["t0"])] = (z["ks"], z["norms"])
    return u, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("out")
    ap.add_argument("--runs", nargs="+", required=True, help="name:label[:early]")
    ap.add_argument("--title", default="")
    a = ap.parse_args()
    cols = []
    for r in a.runs:
        p = r.split(":")
        u, data = load(a.dir, p[0], p[2] if len(p) > 2 else "last")
        cols.append((p[1], u, data))
    rows = sorted(cols[0][2])
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
                         "ytick.color": INK2, "text.color": INK, "font.family": "sans-serif"})
    fig, axs = plt.subplots(len(rows), len(cols), figsize=(3.05 * len(cols) + 1.2, 2.45 * len(rows) + 0.9),
                            sharex=True, sharey=True, squeeze=False)
    for j, (label, u, data) in enumerate(cols):
        for i, t0 in enumerate(rows):
            ax = axs[i, j]
            ks, norms = data[t0]
            first = norms[:, 0, :]                     # (K, n): gradient with respect to the window's first action
            ax.axvline(16, color=GRID, lw=1.0, zorder=0)
            for p, c, _ in TAIL:
                ax.plot(ks, np.maximum(np.percentile(first, p, axis=1), 1e-4), color=c, lw=1.6, marker="o", ms=2.6)
            ax.plot(ks, np.maximum(np.median(first, axis=1), 1e-4), color=INK, lw=2.2, marker="o", ms=3)
            ax.set_xscale("log", base=2)
            ax.set_yscale("log")
            ax.set_xticks([1, 2, 4, 8, 16, 32, 64])
            ax.set_xticklabels(["1", "2", "4", "8", "16", "32", "64"])
            ax.grid(True, which="major", color=GRID, lw=0.6)
            ax.tick_params(length=0)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            if i == 0:
                ax.set_title(f"{label}\n(policy after {u} updates)", fontsize=9.5, color=INK, loc="left")
            if j == 0:
                ax.set_ylabel(PHASE.get(t0, f"from step {t0}") + "\n\ngradient norm", fontsize=8.5)
            if i == len(rows) - 1:
                ax.set_xlabel("steps of look-ahead")
            if i == 0 and j == 0:
                ax.text(16.8, ax.get_ylim()[0] * 1.6 if False else 2e-2, "training\nwindow", fontsize=7.5, color=INK2, va="bottom")
    h = [plt.Line2D([], [], color=INK, lw=2.2, label="median over 1,024 environments")] + [
        plt.Line2D([], [], color=c, lw=1.6, label=l) for _, c, l in TAIL]
    fig.legend(handles=h, loc="lower center", ncol=5, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, 0.0))
    if a.title:
        fig.suptitle(a.title, x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0.045, 1, 0.965 if a.title else 1))
    fig.savefig(a.out, dpi=150, facecolor="white")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
