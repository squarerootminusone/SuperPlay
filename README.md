# SuperPlay

Dexterous tool play and assembly with a Sharpa hand on a KUKA arm, built on
[Play2Perfect](https://arxiv.org/abs/2606.26428) ([code](https://github.com/kushal2000/play2perfect)).

## Additions over Play2Perfect

- **Differentiable engine:** policies learn through the simulator's gradients, on
  [NablaEngine](https://github.com/squarerootminusone/NablaEngine), heavily modified for hands, tools and assembly.
- **Simpler reward.**
- **Heavy and deformable objects.**
- **Hand self-contact:** the fingers can't pass through each other or the palm (Play2Perfect turns self-collision
  off). 93 frictionless hand-hand pairs, chosen where the visible meshes overlapped in recorded episodes, and contact
  shapes that enclose the meshes, padded 2 mm, for the object and table. On by default since 18 Dec 2026
  (`self_pairs`, `hand_shapes`, `hand_pad`, `reset_clear` in `bptt/configs/p2p_tools.toml`). In 60 min runs it
  costs about 15% more time per update, goals stay the same, and frames with the fingers more than 0.5 mm inside
  each other go from about half to none.
- **Game playing** (future).

## Layout

- `bptt/`: the environment and tasks (`handplay/`), configs, learner patches and cluster scripts.
- `timing/`: speed comparisons against Isaac Lab.
- `clariden/`, `lyra/`: job scripts for the Play2Perfect reproduction in Isaac Lab.
- `tools/`, `notes/`, `figures/`.

## Contributing / Agent Hygiene

See [AGENTS.md](AGENTS.md). In particular, **do not commit one-off diagnostic, probe, or throwaway `*check.py` scripts** into `bptt/tools/` or `tools/` — run them from `/tmp` or local scratch, and keep `bptt/tools/` restricted to reusable training/eval/render/bank/parity tools.
