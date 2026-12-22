# Literature checked 16 Dec 2026 (papers opened as PDFs by a research agent; numbers from text/tables unless noted)
- Bronars, Park, Agrawal 2026 arXiv 2604.02523: imitation, Table II, soft+overdamped region vs other gains (region means, 100 rollouts/cell): stacking 85.1/39.0, dishwasher 70.1/45.6, mug 62.4/40.9, bimanual 35.1/16.5, dishrack load 28.2/14.8, unload 12.7/6.9 %. Val loss opposite (0.071 soft-damped vs 0.016 stiff-light). Real Franka Fig 11: soft+damped 71, soft+light 50, stiff+damped 8, stiff+light 5 %. RL Table I: 99%+ at four corners after retuning action scales (best policy found, not mean). Sim2real Table VIII = trajectory mismatch 0.043 vs 0.010 (NOT reaching error).
- Seo 2026 arXiv 2604.14484: can pick, 3 seeds, tube failure: Kp50 z2 .000, Kp200 z2 .013, Kp50 z.5 .213, Kp200 z.5 .893; val loss .679 .382 .714 .270. Var = s^2 Kp/(2Kd) scalar theory. z is a surrogate (unit inertia). Tube failure, not task success.
- Esser 2024 PMLR v270: Go1 Kp 20, return vs Kd 0/.5/1/2/3: action gain 10: .95 1.00 .95 .47 .16; 30: .52 .60 .68 .78 .65. Other robot evoBOT almost opposite trends.
- Smith 2022 2208.07860: A1 sim Kd 1/5/10/20, chose 10; 5 ends as high but noisier.
- BeyondMimic 2508.08241: 10 Hz, z=2 on motor reflected inertia; ablates only frequency. Action scale .25 tau_max/kp.
- Dean 1710.01688 quote verbatim ok (about an upper bound). Simchowitz 1802.08334 ok (linear, process noise).
- Block 2307.14619 "errors compound at most linearly in problem horizon" with stabilising low-level controllers. Simchowitz 2503.09722: exp error still possible (worst case).
- Metz 2111.05803, Suh 2202.00817 (contact stiffness k=10 vs 1000), SHAC 2204.07137 (best h=16 or 32 on Ant; critic needed). None varies servo gains.
- Hogan 1985 PART III doi 10.1115/1.3140701 pp17-24: optimum damping 0.707 (no velocity penalty; more with one). 1-DoF, white-noise force.
- Chawda & Niemeyer IROS 2017 (Disney): iiwa torque loop z=0.188 at 23.24 Hz, ~40% overshoot, fitted model.
- Lorentz 2611.18365: 0.24 s lag, 107 min data. Spinelli 2410.05093: overshoot 38.10 PI, 6.42 RL, 2.98 RL+history; steady-state error worse with history (1.43 vs .46).
- ImpedanceMimic 2611.19153: capping ankle damping below 2I/h: survival 93.0 vs 89.2 (numerical); +20 ms delay: fixed 93.0->65.6, learned gains 96.9->93.5.
- Kim 2023 2304.09434: cannot learn to walk at full model-based gain; lower gain more robust (15/25 -> 25/25).
- Aljalbout 2312.03673: real reach joint pos 6%, joint vel 100%, torque 64%.
- Chen 2020 2005.05440: delay-aware MBRL (DATS) 154->153 for delay 1->16, RTAC 121->-123.
- BCG 2609.30951: contact stiffness in diffsim; soft contact trains but does not transfer.
- Peng 2017 PD targets beat torques; VICES 1906.08880 variable impedance best at wiping, not faster at door; Bogdanovic 1907.07500.
- FOUND NONE: servo damping varied for learned-dynamics RL, or for differentiable-simulation policy learning (handful of searches).

# Prior work on fitting the hardware to the task (second agent, 16 Dec)
- A caps. Kim 2023 2309.02754: action cap shrunk whenever success >= 80%; fixed small cap fails 2 of 3 domains; real 73% fixed vs 87% curriculum. HAMNET 2502.20843 reuses it. Kiemel & Kroger 2011.00563: iiwa action space that cannot violate limits. Reda 2010.04304: torque-limit curriculum proposed. LCP 2410.11825: low-pass jitter 42.19->7.86, return 28.87->24.98. Warnings: Aljalbout 2312.03673 (rate limiter in sim broke learning, not observed), Emergent Dexterity 2603.15789 (torque clip hurt learning). Not found: per-joint caps from the goal distribution by IK.
- B constant damping. PAKT 2609.25630: double diagonalisation z=.7 on a Franka; controller only 16.6/14.1/9.6 vs 24.8/22.5/16.2 mm; RL comparison confounded (RAM .99 vs .88). Varin 1908.08659: joint inverse dynamics vs PD, steps to criterion lower 5 of 6. VICES 1906.08880, robosuite 2009.12293, Factory 2205.03532: inertia-scaled gains, no ablation. ImpedanceMimic: removing inertia scaling x4 torque jerk. Formula D=2 z Q sqrt(L) Q^T (2506.10239 Eq 44, citing Albu-Schaffer 2003, not read; Cholesky 2611.10778). Not found: clean ablation fixed vs M(q) damping under one policy.
- C learned gains. DiffTune 2209.10021 (3.5x lower error, 12 params), DiffCoTune 2505.24068, co-design 2611.19329 (not robotics), DexCtrl 2505.00991 (policy sets gains, real cube 1.96->9.39 rad), Buchli RSS 2010 PI2, Bogdanovic 1907.07500, VICES door: fixed medium faster. Schwarke 2404.02887 fits PD to data then SHAC. Not found: gains learned by the same backward pass as a SHAC policy on contact-rich manipulation.
- D. ExtremControl 2602.11321: feed-forward kd(eta q*' - q'), delay ~2(1-eta)/wn, eta <= 1 - wn dt/4; ~70 ms less delay; tracking error rose with eta under unchanged rewards. Actuator Dynamics Curriculum 2609.09492: stiff to real at z=1: 975 vs 385 (10 seeds). PHRetune 2610.05755: frozen policy, rescale at const z, LIBERO 78.5->87.9. SAIL 2506.11948. Pitz 2411.13148.
- 0.15 rad/s cap: SimToolReal 2602.16863 q = q_prev + .0025 a at 60 Hz (agent's derivation).
