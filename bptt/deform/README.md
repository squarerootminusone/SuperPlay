# Deformable objects: reference and reduced models

Step 1 of the dent-plus-modes plan (20 Dec 2026). Bodies of revolution by finite elements with circumferential
harmonics (`axifem.py`, checked by `validate.py` against Lamé, thin-ring theory and Hertz), frictionless contact as an
LCP (`contact.py`).

- `run_ball.py`: squash ball (rubber shell with sealed air), E calibrated to Lewis 2011's plate curve; degree
  compliances c_l, contact tests (`ballrig.py`) and reduced models (modes up to degree L plus a surface layer).
- `run_roll.py`: toilet roll (orthotropic tissue on a cardboard core), radial modulus calibrated to the P&G firmness
  test or given; contact tests (`roll.py`); `fit_roll_layer.py` fits the surface layer and modes on the tests.
- Outputs in `out/` (json; `.G.npy` harmonic compliances of the free roll).
