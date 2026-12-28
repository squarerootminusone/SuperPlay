# SuperPlay Agent Guide

## Hygiene & Repository Rules

Do **NOT** commit clutter, one-off artifacts, or generated files to this repo:

- **No one-off diagnostic, probe, or single-feature check scripts** in `tools/` (e.g., temporary drop/grip/stall/contact/gradient forensics or ad-hoc `*check.py` scripts). Run one-off investigations from `/tmp` or local scratch, or fold durable regression checks into an existing check script (`check_handplay_smoke.py`, `check_p2p_parity.py`, `check_g1_scene.py`, `check_g1_parity.py`, `check_throw_smoke.py`, `check_determinism.py`).
- **No cluster files**: environment scripts, Slurm launchers and sweep manifests (`env*.sh`, `run_arms.sh`, `*.sbatch`, `arms_*.txt`) stay local or on cluster scratch (`$SCRATCH`).
- **No raw benchmark/eval outputs, job logs, or unreferenced binary dumps** (`results/`, `*.out`, `*.jsonl`, `*.json` timing dumps, one-off `.npz` / `.pth` / video files, or completed throwaway studies). Only keep small assets actively loaded at runtime under `handplay/assets/`.
- **No duplicated `tools/build_codebase_timeline.py`**: configure milestones and subsystems in `docs/timeline.json`. GitHub Actions (`.github/workflows/codebase-timeline.yml`) pulls the shared builder from `squarerootminusone/squarerootminusone.github.io` and updates `codebase_timeline.html` at the repo root.
- **Performance & settings documentation**: before work on speed or physics presets, read `PERFORMANCE.md` (E2E/physics/runtime presets; supersedes `NABLA_SETTINGS.md` and `notes/perf_handoff_20261217.md`), `NablaEngine/PERFORMANCE.md` (engine CUDA/FFI), and `NablaPO/PERFORMANCE.md` (JAX/XLA/learner). Keep durable perf knowledge in git (`PERFORMANCE.md`) rather than harness-private memory (e.g. `~/.claude/.../memory/`).

## Worktrees & Branch Lifecycle

- Keep the primary checkout (`play2perfect-repro`) clean on `main` (synced with `origin/main`). Run parallel agent threads in isolated worktrees under `../_wt/SuperPlay/<task>` rather than flat beside primary repos, and avoid long-lived out-of-tree copies.
- Close the loop at the end of a thread:
  - Merged to `main` → `git worktree remove` + delete the local branch immediately.
  - Paused / abandoned → `git push origin <branch>` (so nothing is lost), then `git worktree remove` so disk holds only live threads.

## Code Conventions

- **Use descriptive `snake_case` filenames**:
  - `tools/`: `<verb>_<subject>.py` (`build_*`, `check_*`, `render_*`, `export_*`, `eval_*`, `warmstart_*`, `distill_*`, `stop_*`, `sample_*`) — no squashed run-on names.
  - `handplay/`: focused `snake_case` modules (`env.py`, `hand_task.py`, `event_split.py`, `ball_play.py`, `so3.py`, `task.py`, `config.py`, `eval.py`, `scene.py`, `scene_objects.py`, `sharpa.py`, `g1.py`, `g1_play.py`, `g1_throw.py`, `g1_goals.py`, `bimanual.py`, `geom.py`, `p2p_objects.py`, `two_hand_objects.py`).
- **Configs are YAML; reuse `base: ...` inheritance** in `configs/` (`_learner.yaml`, `_learner_nm.yaml`, `_p2p_arm.yaml`, `_throw_base.yaml`, `_g1_throw.yaml`, `_p2p_throw.yaml`) instead of copy-pasting learner/task blocks.
- **Keep `tools/` limited to reusable workflow tools**: shared helpers (`_common.py`), training/eval/render/export CLIs, bank/asset builders, and core parity/smoke checks.
- **Reuse shared helpers instead of handrolling**:
  - SO(3) / quaternions / XML `<option>` patching / hand-object pair masks / body subtrees → `handplay/geom.py` (`scipy.spatial.transform.Rotation`, `xml.etree.ElementTree`) and `handplay/so3.py` (JAX).
  - Run loading, CLI config overrides, PNG/video writing, G1 rollouts, and MuJoCo/PA helpers → `tools/_common.py` (`nablapo.config.resolve`, Pillow / `imageio`).
