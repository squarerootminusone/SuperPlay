# SuperPlay Agent Guide

## Hygiene & Repository Rules

- **Do NOT commit one-off diagnostic, probe, or single-feature check scripts** to `bptt/tools/` or `tools/` (e.g., temporary drop/grip/stall/contact/gradient forensics or ad-hoc `*check.py` scripts). Run one-off investigations from `/tmp` or a local scratch directory, or fold durable regression checks into an existing check script (`smoke.py`, `p2pcheck.py`, `g1check.py`, `g1envcheck.py`, `throw_smoke.py`).
- **Keep `bptt/tools/` limited to reusable workflow tools**: shared helpers (`_common.py`), training/eval/render/recording CLIs, bank/asset builders, and core parity/smoke checks.
- **Reuse shared helpers instead of handrolling**:
  - SO(3) / quaternions / XML `<option>` patching / hand-object pair masks / body subtrees → `bptt/handplay/geom.py` (`scipy.spatial.transform.Rotation`, `xml.etree.ElementTree`).
  - Run loading, CLI config overrides, PNG/video writing, G1 rollouts, and MuJoCo scene helpers → `bptt/tools/_common.py` (`nablapo.config.resolve`, Pillow / `imageio`).
- **Codebase timeline**: [docs/codebase_timeline.html](docs/codebase_timeline.html) is built by `tools/build_codebase_timeline.py` and auto-published to GitHub Pages on pushes to `main`.
