# How physics engines decide when a contact starts or ends: a source survey

Scope: when a contact begins or ends inside a time step, and what each engine does around contacts to keep that accurate. All file paths are relative to each repo's HEAD as cloned on 12 Dec 2026 (shallow sparse clones; MuJoCo HEAD 40fd624, 12 Dec 2026). Where I quote code I checked it in that checkout. Anything I did not check in source is marked "(not verified in source)".

Our setting, for reference: a MuJoCo-like soft-contact simulator with differentiable steps, contacts detected at the start of each substep, 2 ms substeps. We want accurate contact times and are not limited by compute.

---

## 1. MuJoCo C (google-deepmind/mujoco)

### 1a. Margin and gap: how a contact at positive distance enters the constraint
- `src/engine/engine_collision_driver.c`: `getMargin()` and `getGap()` add up `geom_margin` and `geom_gap` for the pair (or take `pair_margin` / `pair_gap`). Narrowphase runs with `margin + gap` as its cutoff, e.g. `ncon[i] = fn(m, d, con, g1, g2, margin + gap)`. Bounding-sphere and AABB filters (`filterSphereStatic`, `filterBox`) also use `margin + gap`.
- Contact setup in the same file, around line 3189: `con->includemargin = includemargin; con->exclude = (con->dist >= includemargin) && !adhesion && !speculative;`
- The docs at HEAD give three regimes (`doc/computation/index.rst` section `coMarginGap`, `doc/XMLreference.rst` `body-geom-gap`). Above `margin+gap` there is no contact. Between `margin` and `margin+gap` the contact is stored but inactive (`efc_address = -1`). Below `margin` the contact is active. Older releases used `includemargin = margin - gap`; at HEAD, forces start at distance `margin`.
- `src/engine/engine_core_constraint.c` sets `efc_pos = con->dist` and `efc_margin = con->includemargin` (around line 1703). `mj_referenceConstraint()` (around line 4253) then computes
  `efc_aref[i] = -kbip[1]*efc_vel[i] - kbip[0]*kbip[2]*(efc_pos[i]-efc_margin[i] + shift*efc_vel[i]);`
  where K and B come from solref, I is the solimp impedance evaluated at `pos - margin`, and `shift = h` only under the new `mjINT_DISCRETE` ("metric") integrator. That integrator also divides by `implicitFactor` (1 + b0 + k0).
- Consequence: whether a contact is on is a hard step function of `dist < margin`, tested once per `mj_fwdPosition` (at step start for Euler/implicit/implicitfast). The force is continuous in `dist` (it is zero at `dist = margin` because `pos - margin = 0`), but the damping term `-B*vel` jumps on at activation.

### 1b. CCD / time of impact: NEW in MuJoCo 4.0.0 (6 Nov 2026), the "speculative" flag
- Enable flag `mjENBL_SPECULATIVE = 1<<7` (`include/mujoco/mjtype.h`). Docs: `doc/computation/speculative.rst`. The changelog calls it experimental ("behavior may still change").
- Pipeline (driver plus `src/engine/engine_collision_continuous.c`):
  1. `geomStepSweep()` / `mjc_geomStepMotion()` estimate how far a geom moves this step from **pre-step qvel only** (`cvel` from `cdof*qvel`, moved to the geom centre). Sweep bound: `s = |dx| + |dw|*rbound`. A geom counts as "fast" only if `s >= min_size` (the smallest AABB half-thickness of the pair). **Slow geoms get no speculative contact.**
  2. `mj_filterSphere()` does a swept bounding-sphere test: closest approach `tau = clip(-(p·v)/|v|^2, 0, 1)`, plus a swept plane test. The broadphase AABBs are inflated directionally by `dx`.
  3. In `mj_collideGeoms` (around line 3435), if discrete narrowphase found **no** active contact (`dist < margin`) and one geom is fast, it calls `mjc_advanceGeomPair()`.
  4. `mjc_advanceGeomPair()` does "directed conservative advancement". GJK gives the distance, witness points and normal n. The closing-speed bound is `dir_sweep = n·(dx1-dx2) + |dw1| r1 + |dw2| r2`. Each step is `step = (dist - target)/dir_sweep`, `t += step`, with `target = margin + 0.02*(dist0 - margin)` and at most `mjRIGID_CCD_MAXITER = 16` iterations. If the cap is hit it falls back to linear extrapolation. Poses are advanced with `advanceGeomPose()` (translation plus an axis-angle rotation, i.e. constant velocity and constant angular velocity). Multicontact clipping runs at the advanced pose.
  5. Line-of-sight check: `isWitnessOccluded()` / `isRayOccluded()` drop contacts hidden behind a third geom.
  6. `contactDist()` produces a synthetic distance by inverting the reference acceleration so the solver removes exactly a `(1-t)` fraction of the normal closing speed in this step and the geom lands on the surface at the end of the step:
     Euler: `delta = (1 - t - b0)/k0 * closing_dist`. Discrete integrator: `rem = 1 - t - t*(b0 + k0)`. In both cases `dist = margin - delta`, with `k0 = k h^2` and `b0 = b h` taken from solref/solimp. `closing_dist = max(vn, (dist0-dist)/t)`. Speculative contacts stay active even when `dist >= margin`.
  7. Contact position is the witness points mapped back to t=0, weighted by each geom's share of the sweep (`w_i = s_i/(s1+s2)`). There is a TODO about lever-arm error for the slower body.
- Stated limitations (from `speculative.rst`): motion is extrapolated from pre-step qvel and ignores acceleration ("O(dt^2)"). Each step is a single pass, so a body hit by a fast neighbour only gets its velocity after the solve. Elastic restitution needs `solref="0 -b"`.
- There is a second CCD: the experimental `ipc` flag (`doc/changelog.rst`, around line 1613) for flexes (cloth, ropes). Each committed position update is checked intersection-free with continuous collision detection. `mjc_advance()` in `engine_collision_continuous.c` (around line 564) does per-pair conservative advancement over vertex-triangle and edge-edge pairs, with a 20%-gap floor (`gtarget = 0.2*g0`), and returns a safe step fraction alpha plus a per-pair time of impact (`toiout`). This is IPC-style line-search filtering (Li et al. 2020), not event detection.

### 1c. Integrators and event detection
- `mjtIntegrator` (`include/mujoco/mjtype.h`): `mjINT_EULER` (semi-implicit), `mjINT_RK4`, `mjINT_IMPLICIT`, `mjINT_IMPLICITFAST`, and the new `mjINT_DISCRETE` ("discrete step map: constraint solve in the effective metric"; `mj_isMetric()`).
- Functions: `mj_Euler` / `mj_EulerSkip`, `mj_RungeKutta(m,d,4)`, `mj_implicit` / `mj_implicitSkip` in `src/engine/engine_forward.c`. `mj_RungeKutta` calls `mj_forwardSkip(m, d, mjSTAGE_NONE, 1)` at every stage, so collision is recomputed at the RK stage states. The step size is still fixed and there is no event location.
- No witness or root-finding exists anywhere in the engine. The only within-step timing logic is the speculative time of impact above.

### 1d. Derivatives: `mjd_transitionFD` (`src/engine/engine_derivative_fd.c`)
- Central or forward differences around `mj_stepSkip`. Position columns use `skipstage = mjSTAGE_NONE`, so collision is re-run and contacts can switch on or off across ±eps (a jump in the finite difference). Velocity columns use `mjSTAGE_POS`, ctrl/act columns use `mjSTAGE_VEL`.
- Implication I inferred from the code: perturbing qvel **does not re-run collision**. Speculative contacts depend on qvel (sweep, time of impact, synthetic distance), so they stay frozen in the qvel columns, and FD misses d(TOI)/dv. I found no special handling (`grep speculative` gives no hit in the derivative files).
- The analytic `mjd_smooth_vel` / `mjd_passive_vel` only cover smooth forces. There is no contact-activation term.

### 1e. MJX and MuJoCo Warp
- MJX (`mjx/mujoco/mjx/_src/`): `collision_driver.py` fills fixed-size contact groups (margin taken from `geom_margin` / `pair_margin`). In `constraint.py`, `_efc_contact_*`: `pos = c.dist - c.includemargin; active = pos < 0`, and rows are multiplied by `active` (a hard mask with zero gradient through activation). `types.py` lists `SPECULATIVE` as unsupported. `io.py` raises for margin/gap on meshes and heightfields.
- MuJoCo Warp (`mujoco_warp/_src/`): it has ported speculative CCD. `collision_speculative.py` contains `_geom_step_motion_kernel`, `_collect_fast_pairs`, `_speculative_narrowphase`, `_contact_dist`, `_is_ray_occluded`. `collision_core.speculative_enabled()` mirrors the C flag. `collision_continuous.py` holds the flex/IPC `mjc_advance` time of impact; `ipc.py` holds IPC.
- Warp differentiability: `diff.py` is a framework where kernels are compiled with `enable_backward=False` and only functions with a registered `AdjointRule` can be taped. In this checkout no rules are registered outside tests, so I see no adjoint through collision or speculative contacts.

---

## 2. NVIDIA PhysX 5 (NVIDIA-Omniverse/PhysX), as used by Isaac Sim / Isaac Lab

- Contact offset vs rest offset (`physx/include/PxShape.h`): contacts are generated when distance < sum of `contactOffset`s (default `0.02*PxTolerancesScale::length`). Bodies come to rest at the sum of `restOffset`s. The narrowphase creates contacts with positive separation before touch, and the solver treats them speculatively (below).
- Solver treatment of separated contacts, PGS (`source/lowleveldynamics/src/DyContactPrepShared.h`, around line 316):
  `penetration = separation - restDistance; isSeparated = penetration >= 0; penetrationInvDt = penetration*invDt` and the bias is `max(maxPenBias, isSeparated ? penetration*invDt : penetration*invDtWithBiasCoefficient)`.
  So a separated contact constrains `v_n >= -separation/dt`: it may close the gap exactly within the step, but no further. Restitution is gated by `bounceThreshold > vrel` and `collidingWithVrel = -vrel > pen/dt` (impact would happen within this step).
- TGS with substeps (`DyTGSContactPrep.cpp`):
  - Prep (around line 397): `ratio = totalDt + (isBounce ? penetration/vrel : -totalDt)`, then `totalError = penetration + targetVelocity*ratio`. This is a **within-step time of impact for restitution**: `-pen/vrel` is the time to impact, and the bounce target velocity only acts over the remaining time.
  - Solve, `solveContact` (around line 1540): `deltaBias = (deltaV + deltaAng) - targetVel*elapsedTime; sep = max(minPen, c.separation + deltaBias); bias = min(-maxPenBias, biasCoefficient*sep)`. Here `deltaV` and `deltaAng` are **accumulated body position deltas projected on the contact normal** since prep. The narrowphase runs once per step, but the separation is updated to first order at every substep and iteration, so a speculative contact becomes active at the substep where the linearized gap closes. `biasCoefficient = -invStepDt` for separated contacts.
- Speculative CCD (`PxRigidBodyFlag::eENABLE_SPECULATIVE_CCD`, `include/PxRigidBody.h`): `BodySim::updateContactDistance()` in `source/simulationcontroller/src/ScCCD.cpp` inflates the per-shape contact distance:
  `contactDistance = |v|*dt (0 if eENABLE_CCD also set) + contactOffset + |w|*dt*boundsExtent`.
  More pairs become speculative contacts and the bias rule above handles them. `maxCCDSeparation` (`DyDynamics.cpp:2227`) is used to zero the bias for bouncing CCD contacts.
- Sweep CCD (`eENABLE_CCD` plus scene flag): `source/lowlevel/software/src/PxsCCD.cpp`. `PxsCCDContext::updateCCD()` runs after the solver. `PxsCCDPair::sweepFindToi()` sweeps from previous to current transform with `gjkRaycastPenetration` (`geomutils/src/ccd/GuCCDSweepPrimitives.cpp::CCDSweep`, linear motion). `sweepAdvanceToToi()` and `PxsRigidBody::advanceToToi()` move the body to the time of impact, apply an impulse (restitution and optional friction) and either clip the rest of the step or advance by `v*dt*(1-toi)`. The threshold `computeCCDThreshold()` is `0.75*` inradius (sphere radius, box min extent, convex in-sphere), and meshes get 0. Rotation is mostly handled by the speculative path ("hybrid mode").
- Isaac Lab (`source/isaaclab_isaacsim/isaaclab_isaacsim/physics/physx_manager_cfg.py`): `solver_type=1` (TGS), `enable_ccd=False`, `bounce_threshold_velocity=0.5`, `friction_offset_threshold=0.04`, `enable_stabilization=False`, `min_position_iteration_count=1`, `min_velocity_iteration_count=0`. Per-shape `contact_offset` / `rest_offset` are in `source/isaaclab/isaaclab/sim/schemas/schemas_cfg.py` (default None, so the USD/PhysX default applies).
- IsaacGymEnvs task YAMLs (fetched raw): Ant `contact_offset 0.02, rest_offset 0.0, bounce_threshold 0.2, dt 1/60, substeps 2`; AllegroHand and ShadowHand `contact_offset 0.002`; FrankaCubeStack `0.005`.

---

## 3. Bullet (bulletphysics/bullet3)

- `src/BulletCollision/NarrowPhaseCollision/btContinuousConvexCollision.cpp::calcTimeOfImpact()` does conservative advancement. It takes lin/ang velocity from from→to transforms, bounds the closing speed as `relLinVel·n + |wA| rA + |wB| rB` (r = `getAngularMotionDisc()`), steps `dLambda = dist/(projectedLinVel + maxAngularProjectedVel)` and integrates transforms with `btTransformUtil::integrateTransform` (constant twist). It stops when `dist < 0.001`, gives up if `lambda` does not increase, and runs at most `MAX_ITERATIONS 64`. Other casters: `btSubsimplexConvexCast` / `btGjkConvexCast` (linear GJK raycast).
- `src/BulletDynamics/Dynamics/btDiscreteDynamicsWorld.cpp`:
  - `integrateTransformsInternal`: if the squared motion exceeds `getCcdSquareMotionThreshold()`, it sweeps a sphere of radius `getCcdSweptSphereRadius()` with `convexSweepTest`. On a hit it clamps integration to `hitFraction` (`predictIntegratedTransform(timeStep*hitFraction)`) and drops the remaining time. "don't apply the collision response right now, it will happen next frame".
  - `createPredictiveContactsInternal` (around line 849): the same sweep, but it adds a **predictive manifold point** with positive `distance` and zero restitution.
- Solver (`btSequentialImpulseConstraintSolver.cpp`, around line 946): `if (penetration > 0) { positionalError = 0; velocityError -= penetration*invTimeStep; }`. This is the standard speculative rule `v_n >= -d/dt`.

## 4. Box2D v3 (erincatto/box2d)

- Constants (`include/box2d/constants.h`): `B2_LINEAR_SLOP = 0.005 m`, `B2_SPECULATIVE_DISTANCE = 4*B2_LINEAR_SLOP` (2 cm). Manifold functions in `src/manifold.c` emit points while `separation < radius + speculativeDistance`.
- Soft step solver (`src/contact_solver.c`, around line 337): the separation is recomputed every substep from anchors, `s = cp->baseSeparation + dot(ds, normal)`, where `ds` is the relative anchor displacement (`dp + R(dqB) rB - R(dqA) rA`). Then `if (s > 0) velocityBias = s*inv_h` (speculative, rigid), else soft: `max(massScale*biasRate*s, -contactSpeed)`. Relax and restitution passes use `s > 0 ? s*inv_h : 0`. `b2ApplyRestitution` uses the stored pre-solve relative velocity and a threshold.
- Time of impact: `src/distance.c::b2TimeOfImpact()` does conservative advancement over separating axes. From GJK closest features it builds a separating function (`b2FindMinSeparation`, `b2EvaluateSeparation`) along an axis fixed to the bodies, then finds the 1D root with alternating bisection and false position (`t = a1 + (target-s1)*(a2-a1)/(s2-s1)`), target `max(slop, totalRadius - slop)`, tolerance `0.25*slop`, up to 20 iterations. Motion is `b2Sweep` (linear centre, nlerp rotation).
- Continuous step (`src/solver.c`): a body is flagged `b2_isFast` if `maxMotion > safetyFactor*minExtent` (around line 710). `b2SolveContinuous()` sweeps against static bodies (bullets also against dynamic ones), moves the body to `context.fraction` and **corrects for lost gravity**: `timeLoss = (1-fraction)*dt; v += -timeLoss*gravityScale*g`.
- Catto, GDC 2013 "Continuous Collision" (box2d.org/files/ErinCatto_ContinuousCollision_GDC2013.pdf) covers conservative advancement vs bilateral advancement and speculative contacts. "Solver2D" / "Soft Step" (box2d.org blog, 2024) covers substepping with relax iterations and soft contacts (not verified in source beyond the code above).

## 5. Rapier / Parry (dimforge)

- Parry `src/query/nonlinear_shape_cast/`. `NonlinearRigidMotion` (`nonlinear_rigid_motion.rs`) holds `start` pose, `local_center`, `linvel`, `angvel`; `position_at_time(t)` gives a constant-twist trajectory. `compute_toi()` in `nonlinear_shape_cast_support_map_support_map.rs` loops: closest points at the current time give normal1. `bisect()` bisects on time for the support-point separation along that fixed normal. It repeats until progress < `eps_tol`, then checks for a separating axis at `end_time`. `NonlinearShapeCastMode::directional_toi` ignores penetrations that are separating.
- Rapier `src/dynamics/ccd/ccd_solver.rs::solve_continuous()` clamps `next_position` of fast bodies to the earliest time of impact. Velocities are left unchanged; the solver resolves the contact next step. `sweeps.rs` uses `NonlinearRigidMotion` and `cast_shapes_nonlinear`. `IntegrationParameters::max_ccd_substeps` (0 turns CCD off).
- Soft CCD (`RigidBody::set_soft_ccd_prediction`): `geometry/narrow_phase/pair_update.rs` (around line 327) enlarges the prediction distance using `linvel.clamp_length_max(pred/dt)` and a moving-AABB test, so contacts become speculative ("predictive constraints instead of shape-cast and substeps").
- Substep gap update (`dynamics/solver/contact_constraint/contact_with_coulomb_friction.rs::update`): `dist = info.dist + (p1 - p2)·n` from current substep poses of stored local points, then `rhs_wo_bias = max(dist,0)*inv_dt`. This is the same linearized per-substep separation as PhysX TGS and Box2D. Restitution is applied once after all substeps.

## 6. Drake (RobotLocomotion/drake)

- Witness functions (`systems/framework/witness_function.h`; `systems/analysis/simulator.cc`):
  - `IntegrateContinuousState()` integrates to the next sample or event time. `DidWitnessTrigger()` compares the signs of witness values at the start and end of the step.
  - `IsolateWitnessTriggers()` bisects: it re-integrates from (t0, x0) to `c = (a+b)/2` with `integrator_->IntegrateNoFurtherThanTime`, keeps the left half while a trigger persists, and stops when `b - a <= GetCurrentWitnessTimeIsolation()`. That tolerance is `max(min step, 0.01*accuracy*max_step)` in fixed-step mode and `0.01*accuracy*1.0` with error control. A TODO says "Speed this process using interpolation between states, more powerful root finding".
- MultibodyPlant does **not** use witnesses for contact. No `MakeWitnessFunction` / `DoGetWitnessFunctions` appears in `multibody/`. In continuous mode, compliant point or hydroelastic forces are evaluated at every integrator stage, and error-controlled integrators shrink steps near onset only implicitly.
- Discrete mode (`multibody/plant/multibody_plant.h`, `DiscreteContactApproximation::{kTamsi, kSap, kSimilar, kLagged}`; solvers in `multibody/contact_solvers/sap`, `icf`, `pgs_solver.cc`): the distance is linearized as `phi ≈ phi0 + h*vn(next)` and the force is `fn ≈ k(-phi0 - h vn)_+` (`multibody/plant/contact_model_doxygen.h`, `hydro_margin` group). With hydroelastic **margin**, geometry is inflated so pairs within margin are reported. These "speculative constraints" only produce force if the convex solve predicts contact within the step. Drake cites Catto 2013 and uses margin to fix discrete flat-on-flat instability, not tunnelling.

## 7. Differentiable engines

- Brax (`google/brax`): `brax/contact.py::get()` calls `mjx.collision`. `generalized/` uses the MJX-style constraint (hard `active` mask). `spring/collisions.py`: `impulse = (-(1+e) vn - baumgarte_erp/dt * dist)/...; apply_n = (dist < 0) & (vn < 0) & (impulse > 0)`. `positional/collisions.py`: PBD with `penetrating = dist < 0`. None of them compute a time of impact; the gradient through activation is zero.
- MuJoCo Warp: speculative time of impact in the forward pass only (see 1e).
- Genesis (`genesis/engine/solvers/rigid/collider/`): `diff_gjk.py::func_gjk_contact` makes contact detection differentiable by running GJK/EPA at perturbed configurations to weight contact points. `collider.backward()` plus `kernel_narrowphase_diff_convex_vs_convex.grad`. Substeps come from `SimOptions.substeps` and there is a SAP solver. No time of impact or speculative contacts found (`grep` for speculative/toi gives nothing).
- Newton (`newton-physics/newton`): speculative contact admission in `newton/_src/geometry/contact_data.py::contact_passes_speculative_gap_check()`. It keeps a contact if `separation <= gap_sum` or if `min(approach_speed*collision_update_dt, max_speculative_extension) - separation >= 0`. Swept AABBs are in `sim/collide.py` (around line 734). The "steel" solver has `contact_speculative_scale` (fraction of a positive gap the contact may close). The MuJoCo solver path inherits MuJoCo Warp. I found no time-of-impact gradient.
- DiffTaichi (`taichi-dev/difftaichi`, examples): `mass_spring.py::advance_toi`: `toi = -(old_x[1]-ground)/old_v[1]; new_x = old_x + toi*old_v + (dt-toi)*new_v`. `rigid_body.py::collide` computes `toi = -(corner_y - ground)/min(corner_vy, -1e-3)` and `apply_impulse(..., toi)` adds `x_inc -= toi*delta_v`, so the position accounts for the impulse acting only after the time of impact. `billiards.py`: `toi = (dist - 2r)/...; x_inc_contrib = min(toi - dt, 0)*imp`. This is the "TOI fix" from Hu et al., ICLR 2020: without it, d(final pos)/d(initial height) has the wrong sign or magnitude.
- Nimble / DART (`keenon/nimblephysics`): `dart/neural/BackpropSnapshot.cpp::getBounceApproximationJacobian()` fits a pos-pos Jacobian X near identity by least squares so that `a_iᵀ X a_i = restitution_i` along bouncing constraint directions (a reflection, i.e. an approximate gradient of a bounce at the time of impact). LCP indices are classified `CLAMPING / NOT_CLAMPING` (`ConstrainedGroupGradientMatrices.hpp`), and gradients are taken through the active set (Werling et al., RSS 2021). There is a "penetration correction" velocity hack.
- Dojo (`dojo-sim/Dojo.jl`): `src/contacts/impact.jl::constraint` gives `distance(collision, next_configuration(p), next_configuration(c)) - slack`. Non-penetration is imposed **implicitly on the end-of-step configuration** and solved by an interior-point method (`solver/mehrotra.jl`, `undercut`, `btol`). Gradients come from the implicit function theorem at a relaxed central-path point, which smooths activation. There is no explicit time of impact.

## 8. Higher-order motion models and adaptive or event-driven stepping
- ipc-toolkit `src/ipc/ccd/nonlinear_ccd.{hpp,cpp}`: `NonlinearTrajectory` / `IntervalNonlinearTrajectory`, with `max_distance_from_linear(t0,t1)` from interval arithmetic and piecewise-linear conservative CCD. Also `additive_ccd.cpp` (ACCD, Li et al. 2021) and `tight_inclusion_ccd.cpp`.
- Tight-Inclusion (`Continuous-Collision-Detection/Tight-Inclusion`, `src/tight_inclusion/interval_root_finder.cpp`): interval root finding with guaranteed conservativeness for linear vertex trajectories.
- rigid-ipc (`ipc-sim/rigid-ipc`, `src/ccd/rigid/`, `redon/`, `piecewise_linear/`): rigid curved trajectories (rotation) handled with interval arithmetic; `redon/` has Redon et al. screw-motion CCD.
- Taylor-model CCD for articulated bodies (Zhang, Redon, Lee, Manocha, SIGGRAPH 2007) (no code checked).
- Event-driven contact (true event location): Siconos `kernel/src/simulationTools/EventDriven.cpp`. `computeg()` supplies gap functions as LSODAR root functions, then `advanceToEvent()`, `detectEvents()`, and `LocalizeFirstEvent()` (Newton/secant in NewMarkAlpha). It changes the index set at the event and applies the impact law.
- Drake witness isolation (section 6) is the only general event isolation in the robotics engines, and contact does not use it.
- No surveyed engine triggers **adaptive substepping from contact onset**. Drake's error control is the closest. MuJoCo, PhysX, Box2D and Rapier use fixed substeps; Box2D and Rapier also have time-of-impact clamping.

---

## Summary table

| engine | contact onset mechanism | sub-step TOI? | gradient through TOI? | relevance to us |
|---|---|---|---|---|
| MuJoCo C (default) | narrowphase at step start; active iff dist < margin; impedance-shaped spring-damper | no | no (FD re-collides on qpos only) | baseline we copy |
| MuJoCo C `speculative` (4.0, Nov 2026) | conservative advancement (GJK, constant twist) → TOI t; synthetic dist so solver removes (1-t)·vn | yes, per fast pair, from pre-step qvel | no (FD qvel columns skip collision) | high: same soft-constraint math as ours; port `contactDist` + CA |
| MuJoCo `ipc` (flex) | CA line-search filter on vertex/edge pairs | yes (safe alpha, per-pair toi) | no | medium (deformables) |
| MJX | fixed contact slots, `active = dist<margin` mask | no | no (mask) | low |
| MuJoCo Warp | as MuJoCo incl. speculative kernels | yes | no adjoint rules yet | high: GPU reference implementation |
| PhysX 5 TGS | contactOffset contacts + speculative bias v_n ≥ -sep/dt; sep updated per substep from body deltas; bounce TOI = -pen/vrel | yes (linearized per substep; sweep CCD for fast) | n/a | high: per-substep linearized gap |
| Bullet | predictive manifold points + sweep clamp to hitFraction; CA in btContinuousConvexCollision | yes (clamp, loses time) | n/a | medium |
| Box2D v3 | speculative distance 4·slop; per-substep s = base + ds·n; TOI via separating-axis root finder | yes (bullets/fast) + gravity time-loss fix | n/a | high: root finder + per-substep gap |
| Rapier/Parry | soft-CCD prediction + nonlinear TOI bisection; per-substep dist update | yes | n/a | high: nonlinear TOI code is clean |
| Drake | continuous: forces at every stage, no witnesses for contact; discrete: phi0 + h·vn, margin speculative | witness bisection exists (unused for contact) | no | medium: event isolation template |
| Siconos | event-driven LSODAR root finding on gaps | yes (exact event) | no | medium: event-driven reference |
| Brax | MJX collision or spring/PBD with dist<0 masks | no | no | low |
| Genesis | differentiable GJK/EPA (perturbed configs) | no | contact geometry yes, TOI no | low-medium |
| Newton | speculative admission by approach_speed·dt; steel solver speculative scale | partial (admission only) | no | medium |
| DiffTaichi | analytic TOI for ground/ball; split integration before and after TOI | yes | yes (core contribution) | high: gradient-correct TOI |
| Nimble | LCP active-set gradients + bounce reflection Jacobian | no | approximate (bounce Jacobian) | medium |
| Dojo | implicit phi(q_{t+1}) ≥ 0 via interior point; IFT gradients | no (end-of-step) | smoothed via central path | medium |
| ipc-toolkit / rigid-ipc / Tight-Inclusion | interval / additive CCD, nonlinear trajectories | yes, conservative | no | medium-high for rotations |

## Mechanisms we could port (with reference code)

1. **Speculative TOI plus synthetic distance (MuJoCo 4.0).** At each substep start, for every approaching pair inside a sweep band, run conservative advancement to get t ∈ (0,1). Then set `dist = margin - (1 - t - b0)/k0 * h|v_n|` (or the `discrete` variant) so the soft constraint removes exactly (1-t)·v_n and the body lands at the end of the substep. This plugs straight into a MuJoCo-style soft solver. For accuracy rather than tunnelling, drop the `min_size` "fast geom" gate so slow contacts also get a TOI. Code: `src/engine/engine_collision_continuous.c` (`mjc_geomStepMotion`, `mjc_advanceGeomPair`, `contactDist`); GPU: `mujoco_warp/_src/collision_speculative.py`.
2. **Per-substep / per-stage linearized gap update.** Keep contact candidates found with a margin, store body-local anchors, and at every substep or RK stage recompute `d = d0 + n·(Δp_A(anchor) - Δp_B(anchor))`. A contact then switches on at the right substep between collision passes. Code: PhysX `DyTGSContactPrep.cpp::solveContact` (`deltaBias`), Box2D `contact_solver.c` (`baseSeparation + dot(ds, normal)`), Rapier `contact_with_coulomb_friction.rs::update`.
3. **Accurate TOI root finding, including rotation.** Use a separating-axis function with alternating bisection and false position (Box2D `b2TimeOfImpact` in `src/distance.c`), or nonlinear constant-twist bisection (Parry `nonlinear_shape_cast_support_map_support_map.rs::compute_toi`/`bisect`, `NonlinearRigidMotion`). Unlike MuJoCo's 16-iteration CA with a 2% target, these converge tightly. Adding the known acceleration (gravity, previous qacc) to the trajectory is cheap; MuJoCo explicitly ignores it. At h = 2 ms gravity contributes about 0.02 mm, which matters only at low impact speeds.
4. **Split the step at the TOI so gradients see it.** Integrate to t*·h, apply the contact response, then continue with post-impact velocity for (1-t*)·h. Equivalently, add the DiffTaichi position correction `x += toi*v_old + (dt - toi)*v_new`. Correct remaining-time effects as Box2D does for gravity (`timeLoss`) and PhysX does for bounce targets (`ratio = totalDt + pen/vrel`). With t* from a differentiable root (implicit function theorem: dt*/dθ = -(∂g/∂θ)/ġ), gradients get the right sign through impacts. Code: difftaichi `examples/mass_spring.py::advance_toi`, `rigid_body.py::collide/apply_impulse`, `billiards.py`; Box2D `solver.c::b2SolveContinuous`; PhysX `DyTGSContactPrep.cpp` (around line 404).
5. **Event isolation by re-integration and bisection.** Integrate a substep. If any gap witness changes sign, bisect by re-integrating from x0 to the midpoint until the interval is below tolerance, process the contact, and continue. This gives near-exact onset and lift-off times (lift-off: witness on the normal force or impulse reaching zero) at extra compute. Code: Drake `systems/analysis/simulator.cc::IsolateWitnessTriggers/DidWitnessTrigger`, Siconos `kernel/src/simulationTools/EventDriven.cpp::computeg/detectEvents/LocalizeFirstEvent`.
6. **(Optional) Conservative curved-trajectory CCD for fast rotations.** Use interval-arithmetic bounds on deviation from linear motion. Code: ipc-toolkit `src/ipc/ccd/nonlinear_ccd.cpp`, rigid-ipc `src/ccd/rigid/`, Tight-Inclusion `interval_root_finder.cpp`.

Caveat for our derivative pipeline: if we take finite-difference gradients the way `mjd_transitionFD` does, the velocity columns must re-run the TOI or collision stage, because MuJoCo's skip-stage trick freezes qvel-dependent speculative contacts.
