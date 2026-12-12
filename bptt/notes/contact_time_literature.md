# Accurate contact times and correct gradients across contact switches: literature report

Date: 2026-12-12. Scope: event location in hybrid ODEs, time of impact (TOI) and continuous collision detection (CCD), differentiable simulation through contact, saltation matrices, and adaptive time stepping around contacts. Each section ends with what plausibly helps our setting: MuJoCo-style soft constraints with margins, semi-implicit Euler, 2 ms substeps, contacts detected only at substep starts, boxes on a floor plus fingertips.

Confidence notes: arXiv ids and venues marked (verified) were checked online in this session. The rest are from memory and are standard references, but give them a quick look before citing them in a paper.

---

## 0. The diagnosis in one page

1. The soft-contact ODE that MuJoCo discretises has no state jump at contact onset. It does have a jump in the vector field, i.e. in the acceleration. The MuJoCo docs (verified, modeling chapter) define `a_ref = -b (J v) - k r`, with `r = dist - margin`, `b = 2/(d_w t_c)` and `k = d(r)/(d_w^2 t_c^2 zeta^2)`. The regulariser is `R = (1-d)/d * A_hat`. For a single frictionless row the force is roughly
   `lambda = max(0, (a_ref - J a_free) / (A + R))`.
   At onset (r = 0) the spring term is zero, but the damping term `-b * gdot` and the free-acceleration term are not. So the contact force jumps from 0 to `lambda_plus = max(0, (b|gdot| - gddot_free)/(A+R))`. That is a Filippov-type discontinuity in the right-hand side (RHS). Contact release is different: the normal force reaches 0 continuously, because the cone constraint lambda >= 0 becomes active inside the solver. A release is therefore not a jump at all, and its guard is `lambda = 0`, not `gap = 0`. The docs (verified) also say: "Setting d0 = 0 gives smooth, differentiable dynamics for limits and contacts." The internal clamp is d in [1e-4, 0.9999].
2. The exact first-order sensitivity across a jump in the vector field (reset R = identity) is the saltation matrix
   `Xi = I + (F+ - F-) grad_g^T / (grad_g . F-)`,
   so `dx+ = dx- - (F+ - F-) dt*`, with `dt* = -(grad_g . dx-)/gdot`. Our switch-time term matches this structure only if (a) the "force effect" is the instantaneous jump `F+ - F- = [0; M^-1 J^T lambda_plus]` at t*, evaluated with r = 0, (b) the sign is minus, (c) the guard is the one that actually switches (`dist - margin` for onset, `lambda = 0` for release), and (d) the correction goes in at t* and is propagated through every later Jacobian and every later saltation matrix.
3. At releases, and at any switch whose force is continuous, the correct correction is zero. Adding a `dt* x force` term there is pure error. This is a plausible reason for the ~50% sign agreement.
4. Near grazing, `lambda_plus` goes to 0 in this model: when `|gdot| < gddot_free / b`, there is no force jump at all. So the product `(F+ - F-) * (1/gdot)` stays bounded. If our term blows up at grazing, the "force effect" it multiplies does not vanish as gdot goes to 0. That points to the substep-integrated effect, or the force at the detection substep where r != 0, rather than the onset jump.
5. Theory says fixed-step time stepping gives sensitivities that do not converge to the true ones, however small h is. Stewart & Anitescu, Numer. Math. 2010 (verified via secondary sources) showed this. Smoothing gives convergent sensitivities only if h << smoothing width, and exact switch detection gives them too (FESD, Nurkanović et al., Numer. Math. 2024, arXiv 2205.05337, verified). This matches our finding that adaptive refinement learned the same as plain. Refining h makes the jumps smaller and more numerous, but the within-piece autodiff derivative never contains the dt* term. Only (i) exact switch location built into the forward map, or (ii) a continuous RHS, or smoothing wider than h, fixes this.
6. The staircase in the final state comes from the discrete map: each detection is quantised to substep starts. Make the forward map continuous in the command and plain autodiff produces the saltation term automatically. Two ways to do that: split the substep at t*, or use a C^0 force at onset (d0 to 0, or Hunt-Crossley-type damping proportional to penetration). No hand-added term is then needed. This is the central actionable point.

---

## 1. Event location / zero crossings in hybrid ODE integration

### Classic algorithms
- Shampine, Gladwell & Brankin, "Reliable solution of special event location problems for ODEs", ACM TOMS 17(1), 1991. Shampine & Thompson, "Event location for ordinary differential equations", Computers & Mathematics with Applications 39, 2000 (verified, DOI 10.1016/S0898-1221(00)00045-6). The algorithm:
  1. After each accepted step [t_n, t_{n+1}], build the integrator's dense-output (continuous extension) polynomial u(t).
  2. Form the event function g(u(t)) on it and look for sign changes. Stricter versions also look for interior extrema of the interpolated g, so that an even number of roots inside one step (a near-miss dip) is not missed.
  3. Locate the root with a safeguarded scheme such as Brent or Illinois regula falsi on g(u(t)), and restart the integrator at t*.
  4. The error in t* is the dense-output error divided by |gdot|, so accuracy is lost at grazing.
- Hairer, Nørsett & Wanner, "Solving ODEs I", Springer 1993, Sec. II.6: dense output for RK methods (e.g. the DOPRI5 4th-order interpolant) and event location by root finding on the interpolant. MATLAB `odeset('Events')` and SciPy `solve_ivp(events=...)` do the same.
- Park & Barton, "State event location in differential-algebraic models", ACM TOMS 22(2), 1996. They write the discontinuity function as a polynomial in t and use interval arithmetic to guarantee the first crossing in the step is found. Discontinuity "locking" keeps the mode frozen until the event is processed.
- Esposito, Kumar & Pappas, "Accurate event detection for simulating hybrid systems", HSCC 2001, LNCS 2034 (verified bibliographically). They choose the step size h by treating g along the flow as an output and stabilising its approach to 0 with feedback linearisation. The integrator therefore lands on the guard asymptotically and cannot jump over a tangential crossing. A journal follow-up, "A state event detection algorithm for numerically simulating hybrid systems with model singularities" (ACM TOMACS 2007), handles points where the guard's relative degree drops.
- Biscani & Izzo, "Reliable event detection for Taylor methods in astrodynamics", MNRAS 2022, arXiv 2204.09948 (verified). Taylor-series integrators give each step as an explicit polynomial in t. Composing g with it gives a polynomial whose real roots on [0, h] can be isolated with guarantees using polynomial root isolation (implemented in heyoka). They claim strong detection guarantees at modest cost. This is the cleanest "never miss a near-tangent root" method.

### Simulink, Modelica and FMI
- Simulink, with variable-step solvers: each block registers zero-crossing signals. After a step, a sign change triggers bracketing and root location on the solver's interpolant, and the step is shortened to land just past t*. The "adaptive" zero-crossing algorithm detects consecutive crossings (chattering or Zeno) and relaxes them. Users can set a signal threshold or disable crossings per block. Source: MathWorks docs, "Zero-crossing detection".
- Modelica (Dymola, OpenModelica) and FMI 2.0/3.0 Model Exchange. Relations in the model generate crossing functions, called "event indicators" z(x) in FMI. The solver (e.g. DASSL or CVODE) root-finds z on its dense output. At the event the importer runs event iteration: re-evaluate the discrete equations with pre() values until no further mode changes happen (a fixed point), then reinitialise. Modelica's `noEvent()` and `smooth()` operators suppress event generation, at the price of a possibly inaccurate integration. Background: Cellier & Kofman, "Continuous System Simulation", Springer 2006. Kofman's QSS methods compute event times analytically from piecewise-polynomial quantised trajectories and handle discontinuities cheaply.
- Drake: a `WitnessFunction` (verified, Drake doxygen) triggers when it crosses zero in (t0, t1]. The Simulator isolates the crossing to a small time window, by bisection by default, then hands the event handler the states at both ends of the window. Signed distance between bodies is the canonical example.

### Time stepping versus event-driven integration, and Zeno
- Event-driven integration: Pfeiffer & Glocker, "Multibody Dynamics with Unilateral Contacts", Wiley 1996. Integrate smoothly between events, locate each event, apply the impact law and reinitialise. It is accurate, with high order between events. It breaks down under Zeno accumulation (a bouncing ball coming to rest, a box settling on its corners) and with many nearly simultaneous events.
- Moreau-Jean time stepping: Moreau 1988; Jean, "The non-smooth contact dynamics method", CMAME 177, 1999. Acary & Brogliato, "Numerical Methods for Nonsmooth Dynamical Systems", Springer LNACM 35, 2008, is the standard comparison. Impulses are integrated over the step and events are not located. The method is robust to Zeno but only first order, and event times are known only to O(h). MuJoCo, our simulator, and most RL simulators are in this family, except that they use soft constraints.
- Hybrid strategies with adaptive time stepping: Studer, Leine & Glocker, "Step size adjustment and extrapolation for time-stepping schemes in non-smooth dynamics", IJNME 76, 2008. Studer's monograph "Numerics of Unilateral Contacts and Friction", Springer LNACM 47, 2009. Schindler & Acary, "Timestepping schemes for nonsmooth dynamics based on discontinuous Galerkin methods", Math. Comput. Simul. 2014. These estimate the error on smooth segments and shrink steps near impacts.
- Zeno: Zhang, Johansson, Lygeros & Sastry, "Zeno hybrid systems", Int. J. Robust Nonlinear Control 11, 2001. Johansson, Egerstedt, Lygeros & Sastry, "On the regularization of Zeno hybrid automata", Systems & Control Letters 1999. Or & Ames, "Stability and completion of Zeno equilibria in Lagrangian hybrid systems", IEEE TAC 2011. The standard fix is to detect the accumulation and switch to a constrained (persistent contact) mode.

### Grazing
- Nordmark, "Non-periodic motion caused by grazing incidence in an impact oscillator", J. Sound Vib. 145, 1991. Near a grazing impact, the Poincaré map has a square-root term: the outcome goes like sqrt(delta), where delta is the miss distance, so its derivative is unbounded.
- di Bernardo, Budd, Champneys & Kowalczyk, "Piecewise-smooth Dynamical Systems: Theory and Applications", Springer AMS 163, 2008. Budd, Champneys & di Bernardo, "Grazing and border-collision in piecewise-smooth systems: a unified analytical framework", PRL 86, 2001 (verified bibliographically). Discontinuity mappings (ZDM and PDM) are a local correction that turns "integrate past the guard" into the exact flow. The leading singularity weakens as the system gets smoother: square-root for impacts, higher fractional powers for discontinuous vector fields and kinks. I did not verify the exact exponents for each degree of smoothness online, so treat the specific powers as unverified.
- Fredriksson & Nordmark, "Bifurcations caused by grazing incidence in many degrees of freedom impact oscillators", Proc. R. Soc. A 1997. Dankowicz & Nordmark, "On the origin and bifurcations of stick-slip oscillations", Physica D 2000.
- What this means for us: near a graze the true t*(u) has a square-root singularity. With the quadratic normal form `g(t) ~ g_min + 0.5 * gddot * (t - t_m)^2`:
  - a hit occurs iff g_min < 0;
  - `t* = t_m - sqrt(-2 g_min / gddot)`;
  - `gdot(t*) = -sqrt(-2 g_min gddot)`.
  So dt* = -dg/gdot really does blow up. The state jump it multiplies is what has to vanish. For an impact with a velocity reset it does not vanish, hence Nordmark's square root. For MuJoCo damping-driven onset, the force jump is proportional to |gdot|, so the product stays bounded (Section 0, point 4).

### What helps in our setting
- Use dense output of g and a root finder, with an extremum check inside the step. For semi-implicit Euler, build a cubic Hermite interpolant of each contact's gap from g and gdot = J v at both substep ends. This catches crossings that happen inside a substep, including dip-and-return near misses that "detect only at substep starts" misses entirely. Then root-find on the interpolant.
- Use witness isolation on the full simulator, as Drake does. Re-run the substep from t_k with step theta*h, and bisect or secant on theta until |g| < 1e-9 m. This gives the t* of the simulator's own discrete path, which is what makes the forward map continuous.
- Event iteration (Modelica style): after splitting at t* and activating the contact, re-solve the step. A newly active contact can drive another contact's lambda to 0 (a release) or start another corner. Iterate until the active set is stable.
- How to measure: build a reference integrator (RK45 or Tsit5 at rtol 1e-10, plus Brent root finding on the dense output and a Taylor-polynomial root isolation check). Log every event's true t*, type, and |gdot|. Report |t_hat - t*| by event type (onset, release, stick-slip) and by |gdot| bin, plus missed and spurious event rates.

---

## 2. Continuous collision detection and time of impact

- Conservative advancement (CA): Mirtich, "Impulse-based dynamic simulation of rigid body systems", PhD thesis, UC Berkeley 1996. Given the current distance d and an upper bound mu on the approach speed of any pair of points, advance `t <- t + d/mu` and repeat. For a corner p = x + R r against a plane n: `gdot = n . (v + omega x R r)`, so `mu <= |n.v| + |omega||r|`. CA never overshoots the first contact, but it converges slowly near tangential approach.
- Tang, Kim & Manocha, "C2A: controlled conservative advancement for continuous collision detection of polygonal soups", ICRA 2009. Adds hierarchical bounds and a controllable tolerance.
- Zhang, Redon, Lee & Kim, "Continuous collision detection for articulated models using Taylor models and temporal culling", ACM TOG 26(3), SIGGRAPH 2007 (verified). A Taylor model is a polynomial plus a rigorous interval remainder. They use it to bound the rotating motion of each link under constant-velocity screw motion, combined with conservative advancement, and return the first time of contact plus the witness features.
- Redon, Kheddar & Coquillart, "Fast continuous collision detection between rigid bodies", Computer Graphics Forum 21(3) (Eurographics) 2002. Interval arithmetic on the polynomial (rationally parameterised screw) motion, with guaranteed first-root isolation by subdividing intervals. Earlier: Canny 1986 (quaternion polynomial motion); Snyder et al., "Interval methods for multi-point collisions between time-dependent curved surfaces", SIGGRAPH 1993; Von Herzen, Barr & Zatz, SIGGRAPH 1990 (Lipschitz bounds).
- Exact CCD for linear trajectories: Provot 1997 and Bridson, Fedkiw & Anderson 2002 (cubic coplanarity root). Brochu, Edwards & Bridson, "Efficient geometrically exact continuous collision detection", ACM TOG 31(4), SIGGRAPH 2012, with exact predicates and root parity. Wang et al., "A large-scale benchmark and an inclusion-based algorithm for continuous collision detection", ACM TOG 2021 (Tight Inclusion, conservative to a given tolerance).
- IPC and ACCD:
  - Li et al., "Incremental Potential Contact", ACM TOG 39(4), SIGGRAPH 2020. A C^2-at-activation log barrier, `b(d) = -(d - dhat)^2 ln(d/dhat)` for d < dhat, plus CCD-filtered line search. The vector field stays smooth at activation, so there are no events.
  - Li, Kaufman & Jiang, "Codimensional Incremental Potential Contact", SIGGRAPH 2021, arXiv 2012.04457. Introduces additive CCD (ACCD), conservative advancement on linear trajectories with a tolerance factor s: advance by `(1-s) d / l_p` per iteration.
  - Ferguson et al., "Intersection-free rigid body dynamics", ACM TOG 40(4), SIGGRAPH 2021 (verified). Curved trajectories (rotation-vector interpolation) with conservative curved CCD that reduces to a sequence of linear CCD queries.
- Production engines:
  - Box2D: `b2TimeOfImpact` is conservative advancement on separating-axis functions with a mixed bisection/secant root finder, over rotating sweeps. Catto, "Continuous Collision", GDC 2013.
  - Bullet: `btContinuousConvexCollision` uses conservative advancement with GJK.
  - Rapier/parry: `cast_shapes_nonlinear` takes a `NonlinearRigidMotion` and uses conservative advancement.
- Speculative contacts (Catto; P. Firth's 2011 blog; Box2D v3 "speculative margin"). Contacts within distance d >= 0 are added before touching, with a constraint `v_n >= -d/h`. The solver then lets the bodies close the gap exactly during the step. The contact effectively starts at t* = t_k + d/|v_n|.
- Harmon, Vouga, Smith, Tamstorf & Grinspun, "Asynchronous contact mechanics", ACM TOG 28(3), SIGGRAPH 2009. Asynchronous variational integrators with nested penalty layers. Each layer is integrated at its own rate, and a kinetic data structure schedules events so that no collision is missed. This is per-contact clocks taken to the extreme. Vouga et al., "Asynchronous variational contact mechanics", CMAME 2011.

### What helps in our setting
- For box corners or edges against the floor, and fingertip spheres against box faces, the gap along the simulator's own intra-step motion has a closed form. Semi-implicit Euler gives the new velocity first, then `x(theta) = x_k + theta h v_{k+1}` and `R(theta) = exp(theta h omega_hat_{k+1}) R_k`. So
  `g(theta) = n . (x_k + theta h v + R(theta) r) - margin`,
  which is trigonometric in theta. Root-find it with Newton plus a CA safeguard, or with a 3rd-order Taylor model plus the remainder bound `|omega|^4 |r| (theta h)^4 / 24`. That gives a guaranteed earliest root and also flags near misses.
- At 2 ms substeps with |omega| up to ~10 rad/s, the rotation over a step is about 0.02 rad. The linear-in-time gap model (g/gdot) then errs by roughly `0.5 |omega|^2 |r| (theta h)^2`, about 1e-7 m for r = 3 cm. That is comparable to the tens of micrometres in command space that separate jumps once it is amplified. A quadratic or Taylor model, or exact Rodrigues, removes this error.
- Speculative or predictive detection: generate contacts for pairs with `dist - margin < |v_n| h + 0.5 |omega|^2 |r| h^2 + eps` at the substep start. Then solve for t* inside the step and activate them from t*. This removes the "contact only seen at substep start" quantisation.
- Conservative advancement to the exact TOI, then restart (event-driven), is the most accurate option. It is only practical if the number of events per rollout is moderate. Settling boxes create long switch cascades (Zeno-like), so cap the number of events per substep and fall back to splitting.

---

## 3. Differentiable simulation and contact times

### Time of impact in differentiable simulators
- Hu et al., "DiffTaichi: Differentiable programming for physical simulation", ICLR 2020, arXiv 1910.00935. With elastic impacts and fixed steps, the gradient of the final position with respect to the initial height can have the wrong sign. The fix computes the time of impact inside the step and splits it: integrate to TOI, reflect, then integrate the remaining time. The post-collision position depends continuously on the TOI, so autodiff picks up the dt* effect.
- Zhong, Han & Brikis, "Differentiable physics simulations with contacts: do they have correct gradients w.r.t. position, velocity and control?", arXiv 2207.05060 (2022, verified). Among the simulators compared on the bouncing-ball task, only those implementing TOI gave accurate gradients.
- Zhong, Han, Dey & Brikis, "Improving gradient computation for differentiable physics simulation with contacts", L4DC 2023, arXiv 2305.00092 (verified). TOI-Position, the DiffTaichi approach, is not enough when the contact normal changes. They propose TOI-Velocity for velocity-impulse solvers, which uses TOI to correct the post-collision velocity as well.
- Paulus, Geist, Schumacher, Musil & Martius, "Hard contacts with soft gradients: refining differentiable simulators for learning and control", arXiv 2506.14186; ICLR 2026 as "Differentiable simulation of hard contacts with soft gradients for learning and control" (verified).
  - For MuJoCo penalty contacts (the same `a_ref` model), they show that gradient errors grow with stiffness, contact velocity and step size. The loss oscillates, and the oscillations shrink as h shrinks.
  - For ideal elastic contacts the sign is wrong at any step size.
  - DiffMJX replaces semi-implicit Euler with Diffrax Tsit5 and a PID step controller (P = 0.2, I = 0.4), and smooths the collision masks ("soft_where").
  - "Contacts from distance" (CFD) is a straight-through backward-only model: forward `sg(F)`, backward `F_tilde`, where `F_tilde` extends the impedance spline past r > 0 and uses a softplus.
  - Their experiments use solimp d0 = 0.0, which per the MuJoCo docs is exactly the smooth-onset setting.
  - They report gradient error reduced by orders of magnitude at equal compute on the cube-bounce example. I have not checked whether they locate events exactly. As far as I can tell they rely on step rejection plus a smooth RHS.

### Event functions in learned ODEs
- Chen, Amos & Nickel, "Learning neural event functions for ordinary differential equations", ICLR 2021, arXiv 2011.03902 (verified). An event is where g_theta(t, x) = 0. The event time is differentiated by the implicit function theorem,
  `dt*/dtheta = -(dg/dtheta + dg/dx dx/dtheta) / (dg/dt + dg/dx f)`.
  The state after the instantaneous update is differentiated through, so autodiff reproduces the saltation correction. torchdiffeq's `odeint_event` implements this. Diffrax `Event` with an optimistix root finder also differentiates event times implicitly.
- Poli et al., "Neural hybrid automata", NeurIPS 2021, arXiv 2106.04165. Jia & Benson, "Neural jump stochastic differential equations", NeurIPS 2019, arXiv 1905.10403. Both relate to our learned event model.

### Complementarity-aware engines
- Werling, Omens, Lee, Exarchos & Liu, "Fast and feature-complete differentiable physics for articulated rigid bodies with contact" (Nimble), RSS 2021, arXiv 2103.16021 (verified). Analytical LCP gradients. "Complementarity-aware" gradients choose which contacts count as clamping, sliding or separating per gradient so that optimisation does not stall at saddle points. They also give an analytical approximation of continuous-time gradients through 3D elastic bounces, a TOI-style correction.
- Howell, Le Cleac'h, Brüdigam, Kolter, Schwager & Manchester, "Dojo: a differentiable physics engine for robotics", arXiv 2203.00806. A variational integrator with an interior-point (relaxed complementarity) solver. The implicit function theorem gives gradients at a relaxed central-path parameter kappa, so kappa acts as a tunable smoothing of the contact switch.
- de Avila Belbute-Peres et al., "End-to-end differentiable physics for learning and control", NeurIPS 2018. Geilinger et al., "ADD: analytically differentiable dynamics for multi-body systems with frictional contact", SIGGRAPH Asia 2020, arXiv 2007.00987 (smoothed contact).
- Zhong et al., "Extending Lagrangian and Hamiltonian neural networks with differentiable contact models", NeurIPS 2021, arXiv 2102.06794.

### Smoothing and gradient estimators for jumps
- Suh, Simchowitz, Zhang & Tedrake, "Do differentiable simulators give better policy gradients?", ICML 2022, arXiv 2202.00817. Near discontinuities and stiffness, first-order (pathwise) gradients are biased or high variance ("empirical bias"). They propose an alpha-order interpolation between pathwise and zeroth-order (score-function) estimates, chosen by variance and a robustness check.
- Pang, Suh, Yang & Tedrake, "Global planning for contact-rich manipulation via local smoothing of quasi-dynamic contact models", T-RO 2023, arXiv 2206.10787. Randomised smoothing is equivalent to analytic barrier smoothing of the quasi-dynamic contact problem.
- Le Lidec et al., "Leveraging randomized smoothing for optimal control of nonsmooth dynamical systems", Nonlinear Analysis: Hybrid Systems 2024, arXiv 2203.03986.
- Antonova, Yang, Jatavallabhula & Bohg, "Rethinking optimization with differentiable simulation from a global perspective", CoRL 2022, arXiv 2207.00167.
- Xing et al., "Stabilizing reinforcement learning in differentiable multiphysics simulation" (Rewarped), ICLR 2025, arXiv 2412.12089.
- Schwarke et al., "Learning quadrupedal locomotion via differentiable simulation", arXiv 2404.02887.
- Georgiev et al., "Adaptive horizon actor-critic", ICML 2024, arXiv 2405.17784. Truncates the backpropagation horizon at stiff contacts.
- Son et al., "Gradient informed proximal policy optimization", NeurIPS 2023.
- Analogy with discontinuous integrands in rendering:
  - Li, Aittala, Durand & Lehtinen, "Differentiable Monte Carlo ray tracing through edge sampling", ACM TOG 37(6), SIGGRAPH Asia 2018.
  - Bangaru, Michel, Mu, Bernstein, Li & Ragan-Kelley, "Systematically differentiating parametric discontinuities", ACM TOG 40(4), SIGGRAPH 2021 (Teg).
  - Loubet, Holzschuch & Jakob, "Reparameterizing discontinuous integrands for differentiable rendering", SIGGRAPH Asia 2019.
  - All of these use the Reynolds transport theorem: for J(u) = E_eps[f(u + eps)], with f piecewise smooth across surfaces S_k,
    `grad J = E[grad f]_interior + sum_k integral over S_k of (f+ - f-) n_k p(.) dS`.
  - In our language, the command space is cut by discontinuity surfaces of the discrete simulator, the staircase edges. The correct jump-aware gradient of the noise-smoothed discrete objective is the autodiff gradient plus a boundary term. That term is (measured jump size of the discrete map) x (density of the noise at the boundary) x (boundary normal). It is not `dt* x force`. Edge sampling estimates it by sampling pairs of points straddling each boundary.
  - The saltation term is the h -> 0 limit of this boundary term, where the jumps become infinitely many and infinitesimal.

### Hybrid adjoints and sensitivity jump conditions
- Rozenvasser 1967. Aizerman & Gantmacher 1958, the original saltation matrix.
- Hiskens & Pai, "Trajectory sensitivity analysis of hybrid systems", IEEE TCAS-I 47(2), 2000.
- Galán, Feehery & Barton, "Parametric sensitivity functions for hybrid discrete/continuous systems", Applied Numerical Mathematics 31, 1999. Their jump condition is
  `s+ = dR/dx s- + (f+ - dR/dx f-) dt*/dp`, with `dt*/dp = -(dg/dx s- + dg/dp)/(dg/dx f-)`.
- Corner, Sandu & Sandu, "Adjoint sensitivity analysis of hybrid multibody dynamical systems", Multibody Syst. Dyn. 2020, arXiv 1802.07188 (verified). Adjoint jump condition with the transpose of the jump sensitivity matrix, validated on a five-bar mechanism with contacts. Companion paper on direct sensitivities: arXiv 1710.04292 (Nonlinear Analysis: Hybrid Systems 2019).

---

## 4. Saltation matrices and our switch-time term

### Definition
Kong, Payne, Zhu & Johnson, "Saltation matrices: the essential tool for linearizing hybrid dynamical systems", Proc. IEEE 112(6), 2024, arXiv 2306.06862 (verified). Their Eq. 2:

```
Xi = D_x R + [ (F+ - D_x R F- - D_t R) D_x g ] / [ D_t g + D_x g F- ]
dx(t*+) = Xi dx(t*-)
```

F- is the pre-event vector field and F+ = F_J(t+, R(x-)) the post-event one. The denominator is the time derivative of the guard along the flow, ġ. The correction is a rank-one update. The matrix is undefined when ġ = 0 (grazing) and when several guards are hit at once. In those cases the flow is only piecewise differentiable and the right object is the Bouligand derivative (B-derivative).

Related:
- Leine & Nijmeijer, "Dynamics and Bifurcations of Non-smooth Mechanical Systems", Springer 2004: derivation for Filippov systems with R = I.
- Burden, Revzen, Sastry & Koditschek, "Event-selected vector field discontinuities yield piecewise-differentiable flows", SIAM J. Appl. Dyn. Syst. 15(2), 2016, arXiv 1407.1775. Simultaneous crossings give PC^r flows.
- Pace & Burden, "Piecewise-differentiable trajectory outcomes in mechanical systems subject to unilateral constraints", HSCC 2017, arXiv 1610.05645 (verified). Contact-order changes, e.g. which corner lands first, still give PC^r outcomes with a piecewise-linear B-derivative. Council, Revzen & Burden, arXiv 2102.10702, compute that B-derivative.
- Applications: Kong, Council & Johnson, "iLQR for piecewise-smooth hybrid dynamical systems", CDC 2021, arXiv 2103.14584. Kong et al., Salted Kalman filter (2021), and Payne et al., uncertainty-aware salted KF with uncertain guards, IROS 2022.

### Specialisation to MuJoCo-style soft contacts
There is no reset, so R = I, D_x R = I and D_t R = 0. The guard is time-invariant:
- onset: `g(x) = dist(q) - margin`, with `D_x g = [J_n, 0]` in (q, v) coordinates;
- release: `g(x) = lambda_n(x)`, the solver's normal force.

The vector field changes only in acceleration:

```
F+ - F- = [ 0 ; M^-1 J^T lambda+ ]        (normal and friction rows active at t*)
Xi = I - [0; M^-1 J^T lambda+] [J_n, 0] / |gdot|      (onset; gdot < 0)
dv(t*+) = dv(t*-) - M^-1 J^T lambda+ * dt*,   dt* = -J_n dq / gdot
```

### Why the naive term can point the wrong way
Each item below is a concrete thing to check.
1. Wrong jump. lambda+ must be the force at r = 0 exactly at t*. That is the damping plus free-acceleration part, `max(0, (b|gdot| - J a_free)/(A+R))`, with its friction rows. It is not the force applied over the detection substep (which includes `k r` at the overshoot), and not the change in velocity over that substep. Using a quantity that does not scale with |gdot| gives a correction proportional to 1/gdot that blows up at grazing, which is what we see. In the exact formula the jump is 0 whenever `b|gdot| < J a_free`, so grazing contacts produce no correction at all.
2. Releases and stick-slip carry no term. For a soft contact the normal force goes continuously to 0 at release, so F+ = F- and Xi = I. Stick-to-slip transitions happen inside the solver's cone projection. For the regularised (soft) friction cone they are also continuous in force, so again no term. Adding `dt* x force` at releases injects error of random sign, which is consistent with ~50% agreement.
3. Wrong guard. Using the geometric gap instead of `dist - margin` (or instead of the solver's activation rule, which differs again if `gap` is used) shifts t* by margin/|gdot|. That changes which substep "owns" the event and the sign of the in-step offset.
4. Sign or placement. `dx+ = dx- - (F+ - F-) dt*`: a later onset means less contact effect. The term has to be injected at t* and then multiplied by the Jacobian from t* to the end, and by the saltation matrices of all later events. If it is added to the final-state gradient directly, or with the substep's Jacobian, it misses the knock-on effects. Those are 85-89% of the jump content we measured.
5. Knock-on events need their own saltation terms. The perturbation that reaches the corner-touch event shifts its t* too. Only the product `Phi_N Xi_N ... Phi_1 Xi_1 Phi_0` is correct.
6. Simultaneous events. A box landing flat, or a fingertip and a corner switching in the same substep, makes the outcome PC^r. Its derivative is piecewise linear in the perturbation direction, and the "gradient" changes depending on which side of the simultaneity surface you are on. Inside that region any single summed correction is right only about half the time. The fix is to order events by the predicted t* inside the step (event-split) and accept that the B-derivative is direction dependent, or to smooth.
7. Wrong reference. "Pointing the right way" has to be judged against the continuous-time gradient (FD on an event-split, converged forward), or against an explicitly smoothed discrete objective. It should not be judged against FD of the staircase at an arbitrary scale.

### The clean way to get the saltation term
Make the forward map continuous at each switch and let autodiff produce Xi. This is what DiffTaichi's TOI split and Chen et al.'s event ODEs do.

Fractional onset substep, the cheapest version:
```
theta = (t* - t_k)/h in [0,1)
v_{k+1} = v_k + h a_free + (1 - theta) h * M^-1 J^T lambda_onset + O(h^2)
```
With theta differentiable through the root solve (implicit function theorem: `dtheta = -dg/(h gdot)`), the derivative contains exactly `-M^-1 J^T lambda * dt*`. At theta -> 1 it joins continuously with the next substep's contact, so the staircase step disappears to O(h^2).

The full version splits the substep: step to t* without the contact, then from t* to t_{k+1} with it, re-running the soft-constraint solve. With several events in one substep, sort them by t* and split repeatedly. FESD does the same thing in optimisation form (Section 5).

---

## 5. Adaptive and error-controlled time stepping around contact

- Nurkanović, Sperl, Albrecht & Diehl, "Finite elements with switch detection for direct optimal control of nonsmooth systems" (FESD), Numer. Math. 156, 2024, arXiv 2205.05337 (verified). The finite-element (step) lengths h_n are decision variables. "Cross complementarity" conditions force active-set changes to happen only at element boundaries, and a step-equilibration term removes spurious degrees of freedom. The result has exact switch detection, full integration order, and proven convergence of the numerical sensitivities, which plain time stepping lacks.
  - FESD-J for rigid bodies with impacts and Coulomb friction: arXiv 2305.17003 (verified).
  - Projected dynamical systems: arXiv 2404.05367. Heaviside formulation: arXiv 2307.03482. Toolbox: NOSNOC.
  - This is the optimisation analogue of "event-driven substep split at t*", and it comes with a theorem about gradients.
- Stewart & Anitescu, "Optimal control of systems with discontinuous differential equations", Numer. Math. 114, 2010 (verified via secondary sources). Fixed-step sensitivities are wrong as h -> 0. Smoothing with width epsilon converges when h is small relative to epsilon.
- Kurtz & Castro, "CENIC: Convex Error-controlled Numerical Integration for Contact", arXiv 2511.08771, 2025 (verified), shipped as Drake's `CenicIntegrator`. An implicit, error-controlled, continuous-time integrator built on the convex SAP formulation. Error control picks h to meet an accuracy target, at real-time speeds comparable to discrete simulators.
- Castro, Permenter & Han, "An unconstrained convex formulation of compliant contact" (SAP), IEEE T-RO 2023, arXiv 2110.10107. Castro, Han & Masterjohn, "A theory of irrotational contact fields", arXiv 2312.03908. Elandt et al., "A pressure field model for fast, robust approximation of net contact force and moment between nominally rigid objects", IROS 2019, arXiv 1904.11433 (hydroelastic).
  - Drake's compliant point and hydroelastic contact use Hunt-Crossley dissipation, `f_n = k x_+ (1 + d xdot)_+`. The force is zero at zero penetration, so the RHS is continuous at onset.
  - This is why Drake's error-controlled RK3 and CENIC can resolve contact without event location: there is no vector-field jump to locate, only a kink.
  - Hunt & Crossley, "Coefficient of restitution interpreted as damping in vibroimpact", J. Appl. Mech. 1975.
- DiffMJX (Section 3): an adaptive Tsit5 that works on MuJoCo dynamics once the onset is smoothed (d0 = 0) and the collision masks are soft.
- Studer, Leine & Glocker 2008 (Section 1): step-size adjustment and extrapolation for Moreau time stepping.
- Symplectic and event-driven variational integrators: Fetecau, Marsden, Ortiz & West, "Nonsmooth Lagrangian mechanics and variational collision integrators", SIAM J. Appl. Dyn. Syst. 2(3), 2003. The collision time is an unknown in the discrete action, solved jointly with positions, which gives momentum- and energy-consistent impacts at an accurately located t*. Lew, Marsden, Ortiz & West, "Asynchronous variational integrators", ARMA 2003, is the basis of Harmon 2009.

### Why our adaptive substeps learned the same as plain
Refining only the substeps where the contact pattern changes shrinks each discretisation jump. It does not put dt* into the autodiff derivative, because the contact still activates at a substep boundary chosen by a non-differentiable comparison. By Stewart & Anitescu, that derivative does not converge to the true one. The refinement would help only combined with (a) a continuous onset (d0 -> 0 or Hunt-Crossley) with h well below the onset width, or (b) differentiable placement of the switch (split or fractional substep).

---

## 6. Ranked recommendations for accurate contact times and correct gradients

1. Check whether onset is a jump in our model, and remove it where acceptable.
   - Log the onset jump `lambda+` at r = 0 for every switch, and log release forces. If lambda+ != 0, the RHS is discontinuous.
   - Option A: set solimp d0 -> 0 with a small width, e.g. `solimp = [0, 0.95, 0.001, 0.5, 2]` as in DiffMJX, or use a Hunt-Crossley damping law `b(r) proportional to r`. The RHS becomes continuous, Xi = I at every switch, and plain autodiff on a fine enough or error-controlled integrator gives the right gradient.
   - Measure the staircase: max jump and total variation along command sweeps against h. It should fall as O(h·k·|gdot|·h), not stay flat.
   - Cost: physics near onset softens over about 1 mm of penetration.
2. If the jump is kept: make the forward map continuous with a fractional onset or a substep split at t*, and get the saltation term from autodiff rather than by adding it by hand.
   - Locate t* along the simulator's own intra-step motion (exact rotation, root find on `g(theta)`).
   - Use the onset guard `dist - margin` and solver-consistent release (lambda = 0, no term).
   - Order multiple events inside a step by t* and re-solve after each one (event iteration).
   - Check: the event-split forward should have no jumps at the 1e-9 level along fine command sweeps. Its autodiff gradient should agree with central FD on it, and sign agreement with the converged reference gradient should approach 100% away from simultaneity surfaces.
3. If a hand-added term is kept, use the exact saltation form:
   `dv+ = dv- - M^-1 J^T lambda+_(r=0, t*) * dt*`
   - Apply it at onset only, with zero correction at releases and friction transitions.
   - Inject it at t* and propagate it through later Jacobians and saltation matrices.
   - Writing `lambda+` explicitly as `max(0, b|gdot| - J a_free)/(A+R)` cancels the 1/gdot, so there is no blow-up at grazing.
4. Accurate t* (lowest error first):
   - exact witness bisection or secant on the full simulator to 1e-10 s;
   - closed-form or Taylor-model `g(theta)` for rotating boxes with a remainder bound and conservative advancement for the guaranteed earliest root;
   - cubic Hermite dense output from (g, gdot) at both substep ends, with an interior-extremum check for near misses;
   - linear g/gdot (what we had).
   Validate against an RK45/Tsit5 (rtol 1e-10) reference with Brent event location. Report error by event type and |gdot| bin, plus missed and spurious events.
5. Grazing. Use the quadratic normal form and predict smooth quantities: `g_min`, `t_m`, `gddot`. A hit occurs iff g_min < 0, and `t* = t_m - sqrt(-2 g_min/gddot)` follows analytically. This applies to both the simulator's locator and the learned jump predictor, whose remaining errors are near misses and pair choice. Regressing g_min, which is smooth through the graze, rather than t* and "hit or not" should cut wrong-pair picks near tangency.
6. FESD-style variable substeps: make substep boundaries free variables constrained to land on switches. This is the rigorous version of point 2, with a sensitivity-convergence proof. It costs a nonlinear solve per window.
7. Error-controlled continuous integration (DiffMJX Tsit5, or CENIC/SAP-style implicit with error control), only after the RHS is continuous (point 1) or switches are located (point 2). Otherwise step rejection just reproduces the staircase at a finer scale.
8. Intrinsic roughness. Near simultaneous corner contacts and cascades of switches (Zeno-like settling), the true outcome map is PC^r with a direction-dependent derivative, and for stiff contacts it is close to discontinuous. There, use explicit smoothing in command space: randomized smoothing, Suh's alpha-order mix, or the boundary term from edge sampling with the measured discrete jump. Report which fraction of the remaining gradient error is intrinsic (it survives in the converged reference) and which is discretisation (it disappears in the reference).

### Measurement protocol (common to all of the above)
- Reference forward: same contact law, adaptive RK at rtol 1e-10, exact event location, run in float64.
- t* accuracy: per-event |t_hat - t*_ref|, split by onset, release and stick-slip and by |gdot|; missed and spurious events per rollout.
- Continuity: 1D sweeps of each command direction at 1e5-1e6 points. Count jumps above 1e-9 and compute total variation, as functions of h and of method.
- Gradient: cosine and sign agreement with (i) central FD on the reference (relative step 1e-6) and (ii) the Gaussian-smoothed gradient for sigma in {10 µm, 100 µm, 1 mm}, estimated with 1e4 zeroth-order samples. Also report the loss decrease per update in the policy-learning loop.
