# SuperPlay Agent Guide

## Hygiene & Repository Rules

Do **NOT** commit clutter, one-off artifacts, or generated files to this repo:

- **No one-off diagnostic, probe, or single-feature check scripts** in `bptt/tools/` or `tools/` (e.g., temporary drop/grip/stall/contact/gradient forensics or ad-hoc `*check.py` scripts). Run one-off investigations from `/tmp` or local scratch, or fold durable regression checks into an existing check script (`smoke.py`, `p2pcheck.py`, `g1check.py`, `g1envcheck.py`, `throw_smoke.py`).
- **No one-off cluster experiment launchers or sweep manifests** in `bptt/clariden/`, `bptt/lyra/`, `clariden/`, or `lyra/` (e.g., dated `arms_*.txt`, `r12_*.sbatch`, `ablation_*.sbatch`, `probe_*.sbatch`). Keep only reusable environment/launcher templates (`env*.sh`, `prebuild.sh`, generic `*.sbatch` templates); generate per-sweep arm files and job scripts on cluster scratch (`$SCRATCH`) or in `/tmp`.
- **No raw benchmark/eval outputs, job logs, or unreferenced binary dumps** (`results/`, `*.out`, `*.jsonl`, `*.json` timing dumps, one-off `.npz` / `.pth` / video files, or completed throwaway studies like `damping/` or `timing/results/`). Only keep small assets actively loaded at runtime under `bptt/handplay/assets/`.
- **No generated `docs/codebase_timeline.html` or duplicated `tools/build_codebase_timeline.py`**: configure milestones and subsystems in `docs/timeline.json`. GitHub Actions (`.github/workflows/codebase-timeline.yml`) pulls the shared builder from `squarerootminusone/squarerootminusone.github.io` and publishes to `gh-pages` (`https://paulm.ist/SuperPlay/codebase_timeline.html`).

## Code Conventions

- **Keep `bptt/tools/` limited to reusable workflow tools**: shared helpers (`_common.py`), training/eval/render/recording CLIs, bank/asset builders, and core parity/smoke checks.
- **Reuse shared helpers instead of handrolling**:
  - SO(3) / quaternions / XML `<option>` patching / hand-object pair masks / body subtrees → `bptt/handplay/geom.py` (`scipy.spatial.transform.Rotation`, `xml.etree.ElementTree`).
  - Run loading, CLI config overrides, PNG/video writing, G1 rollouts, and MuJoCo scene helpers → `bptt/tools/_common.py` (`nablapo.config.resolve`, Pillow / `imageio`).
