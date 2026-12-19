# Bench protocol: fingertip contact and the three soft objects

These measurements give the simulation its numbers. They cover the friction between the hand's fingertips and each object, how stiffly a pinch resists twisting, and how the squishy toilet roll, the stress ball and the spatula's rubber end squash and recover. `tools/benchmatch.py` reads them, fits the simulation to them, and checks the gates from the memo (`reports/NablaEngine deformable fingertips and objects.md`).

The hand is the one we transfer to: the Sharpa hand with its gel fingertip caps. Every test runs at room temperature, on clean, dry surfaces. Record each number in `bench/bench_template.json` (copy it to `bench/<date>.json`), with three repeats per setting, each repeat as its own entry.

## Equipment

| Item | Used for | Cheap version |
|---|---|---|
| Force gauge or luggage scale, 0.01 N resolution up to 10 N | pull at slip, pinch force | a 0.01 g kitchen scale under a pulley, hanging weights |
| Pinch-force sensor between the fingertips | the squeeze force F | a 5 kg load cell between two thin plates with an HX711 board, or the hand's own fingertip force readout if it is calibrated |
| Lever arm, 100 mm, light | twist torque | a steel ruler clamped to the object, with weights hung at a marked distance |
| Phone camera at 60 fps, a ruler and a protractor in view | slide, creep and twist angle | |
| Kitchen scale, 0.1 g | squeeze force | |
| Calipers or a dial gauge, 0.05 mm | squeeze deflection and set | |
| Flat board on a lab jack or a screw stand | the squeeze plate | |

With the memo's rig (a load cell on a linear stage, a camera with markers), use it for every test; it also gives the two speeds of the squeeze test exactly.

## Test 1: slip at the friction limit (gate: slip starts at the measured limit)

1. Hold the object in a two-finger pinch (thumb and index fingertip pads, opposite each other), with the pinch axis horizontal. For the spatula, pinch the rubber blade.
2. Set the pinch force F to 1 N, 2 N and 4 N in turn. Check F on the pinch-force sensor before each pull.
3. Pull the object straight down with the force gauge, increasing the pull slowly (about 1 N per second) until it starts to slide. Read the pull at that moment from the gauge's peak hold.
4. Record `press_N` (F) and `pull_N` (the peak pull). The harness adds the object's weight, so enter only the gauge reading, and the object's mass once as `mass_kg`.

The friction coefficient follows as μ = (pull + m g) / (2 F). Do it at all three forces: whether μ falls with load is part of what the gate checks.

## Test 2: creep in a frozen pinch (gate: below 0.1 mm/s)

1. Pinch as in test 1 at F = 2 N.
2. Hang a weight at half the slip pull measured in test 1, at that force.
3. Film the object against a ruler for 10 s, with the hand held still.
4. Record `press_N`, `pull_N` (the hung weight × g), `slide_mm` (the object's drop over the 10 s, read off the video), and `seconds` (10).

Real gel should slide almost nothing. The number goes into the report next to the simulated creep.

## Test 3: twist (gate: torque at slip and stiffness within 15%)

1. Pinch the object as in test 1, at F = 1 N, 2 N and 4 N in turn. For the roll and the ball, pinch across their middle. For the spatula, pinch the blade.
2. Fix the lever arm to the object so it turns the object about the pinch axis, and put a pointer and protractor in the camera's view.
3. Hang weights at a marked distance on the arm, adding about 0.002 N·m at a time, and note the angle after each step until the object spins in the pinch.
4. Record `press_N`, `slip_torque_Nm` (the torque at which it spins), and `stiffness_Nm_rad`: the slope of torque against angle over the first half of the range, before it spins. Give the angle in radians.

Torsional friction follows as μ_spin = torque / (2 F), in metres. The stiffness sets the friction anchor's stiffness `task.anchor`.

## Test 4: squeeze (gates: force within 15%, loop and set within 25%)

The roll lies on its side and is squeezed across, as a hand would. The ball sits on the scale. The spatula's handle is clamped flat at the table's edge, and a narrow probe presses the rubber blade's tip.

1. Put the object on the kitchen scale and tare it, then lower the plate until it just touches (the scale shows 0.02 N or more). That is zero deflection.
2. Press down in steps of 1 to 2 mm, to 12 mm for the roll, 10 mm for the ball and 15 mm for the spatula's blade. At each step read the deflection on the calipers and the force on the scale, waiting 2 s per step. Then come back up through the same steps, reading again.
3. Lift the plate clear. Measure the object's height 10 s later: the height lost against step 1 is the set.
4. Repeat at a second speed. Stepping as above is the slow one (enter `speed_mm_s: 2`). For the fast one, press to the same depth in one smooth move of about a second (`speed_mm_s: 10`), on the stage if there is one, else on the scale filmed at 60 fps.
5. Record for each speed: `down` and `up` as lists of [deflection mm, force N], and `set_mm`.

The loop (energy lost per squeeze) is computed from the two lists, so they need about eight points each over the same range.

## What the harness does with it

```bash
cd bptt
python tools/benchmatch.py bench/<date>.json runs/bench_<date>.json
```

It fits μ, μ_spin, the anchor stiffness and each object's springs (stiffness, damping and friction loss), prints every gate as pass or FAIL, and prints the P2P settings to train with (`SET` lines). `--no_fit` checks the current settings without fitting. `--example bench/example.json` writes a synthetic bench from known parameters; running the harness on it should recover them.
