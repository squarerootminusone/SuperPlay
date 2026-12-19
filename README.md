# SuperPlay

Dexterous tool play and assembly with a Sharpa hand on a KUKA arm, built on
[Play2Perfect](https://arxiv.org/abs/2606.26428) ([code](https://github.com/kushal2000/play2perfect)).

## Additions over Play2Perfect

- **Differentiable engine:** policies learn through the simulator's gradients, on
  [NablaEngine](https://github.com/squarerootminusone/NablaEngine), heavily modified for hands, tools and assembly.
- **Simpler reward.**
- **Heavy and deformable objects.**
- **Game playing** (future).

## Layout

- `bptt/`: the environment and tasks (`handplay/`), configs, learner patches and cluster scripts.
- `timing/`: speed comparisons against Isaac Lab.
- `clariden/`, `lyra/`: job scripts for the Play2Perfect reproduction in Isaac Lab.
- `tools/`, `notes/`, `figures/`.
