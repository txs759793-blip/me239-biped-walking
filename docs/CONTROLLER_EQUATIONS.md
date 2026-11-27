Simulation process + controller equations (our 9-DOF planar biped, actuated ankle)
Source: planar_walk_live.py (baseline) and fast_walk.py (faster version). Note: we did NOT use LQR. The controller is task-space inverse dynamics (computed torque) with PD feedback, on top of an LIPM-based gait plan.

==================== PART 1. SIMULATION PROCESS ====================
Model: MuJoCo, planar (x, z, pitch). 44 kg total: pelvis 8 + torso 20 + 2×(thigh 4, shank 3, foot 1). Thigh = shank = 0.40 m.
q = [x_p, z_p, θ_p, hipL, kneeL, ankleL, hipR, kneeR, ankleR] (3 floating-base + 6 joints, 9 DOF).
6 torque motors: hip ±100, knee ±100, ankle ±60 N·m. Joint damping 1.5. Ground contact: friction 0.8, solved by MuJoCo.
Time step dt = 0.002 s (500 Hz), implicit-fast integrator.

1) Reset: compute the start pose from the gait plan with analytic leg IK (only here; positions are never overwritten afterwards).
2) Every 0.002 s:
   a. Read state q, q̇ from MuJoCo.
   b. Planner gives the reference at time t: pelvis (x, z, pitch) and both feet (x, z, pitch), plus their velocities/accelerations, and which foot is in support.
   c. Controller computes the 6 joint torques (Part 2) and clips them to the motor limits.
   d. MuJoCo integrates one step (mj_step). Only the 6 torques are sent: no pelvis holder, no external force.
   e. Log + safety checks: touchdowns, torques, joint limits, CoP, friction; stop if pelvis height < 0.65 m or |pitch| > 0.6 rad.
3) Timeline: stand 0.5 s → launch 0.52 s (pelvis accelerates) → repeat [single support 0.60 s + double support 0.16 s], step length 0.30 m.
Result (24 steps): 0.395 m/s, peak torque hip 91 / knee 47 / ankle 35 N·m, no saturation.

==================== PART 2. GAIT PLANNING ====================
Pelvis, single support (LIPM, pelvis height 0.899 m):
  ω = √(g / 0.90)
  x_p(t) = x_stance + c + A · sinh(ω(t − Ts/2)) / sinh(ω Ts/2)
  κ = ω / tanh(ω Ts/2),  A = s / (2 + κ Td),  v_end = κA,  a_end = ω²A
  (s = 0.30 m step, Ts = 0.60 s swing, Td = 0.16 s double support, c = 0.035 m)
Pelvis, double support: 5th-order polynomial that matches position, velocity and acceleration at both ends.
Swing foot (u = t/Ts from 0 to 1):
  x_f = x_back + 2s · (3u² − 2u³)          [fast_walk: min-jerk 10u³ − 15u⁴ + 6u⁵]
  z_f = 0.075 + 0.075 · sin²(πu)
  φ_f = 0.405 · sin²(πu) · relax(u)         (toe-down early, flat again before landing)
Pelvis z and pitch: constant (0.899 m, 0 rad). Stance foot: fixed on the ground.
Leg IK (start pose): d² = dx² + dz²,  knee = arccos((d² − 2L²)/(2L²)),  hip = atan2(dx, −dz) + knee/2,  ankle = knee − hip − φ_f

==================== PART 3. CONTROLLER (every 0.002 s) ====================
Task vector (9 tasks = 9 DOF, so J is square):  x = [x_p, z_p, θ_p, x_L, z_L, φ_L, x_R, z_R, φ_R],  ẋ = J q̇

Step 1. PD in task space:
  ẍ_cmd = ẍ_ref + Kp (x_ref − x) + Kd (ẋ_ref − J q̇) − J̇ q̇
  Kp = [100, 200, 140, 400, 400, 200, 400, 400, 200],  Kd = 2√Kp (critical damping)
Step 2. Desired joint accelerations:  q̈_des = J⁻¹ ẍ_cmd
Step 3. Inverse dynamics (computed torque):  Q = M(q) q̈_des + C(q, q̇) q̇ + G(q) − τ_damping
  Q is 9×1: first 3 rows = force/moment the ground must supply to the body (Fx, Fz, My), last 6 = joint torques.
  With exact inverse dynamics, each task error obeys ë + Kd ė + Kp e = 0.
Step 4. Single support only, keep the ground force physically possible:
  Q ← Q + δ · M J⁻¹ e₁   (δ = change of pelvis forward acceleration, smallest |δ| that satisfies:)
    CoP:  x_foot − 0.065 ≤ x_CoP ≤ x_foot + 0.175,  with x_CoP = x_p − (Q_θ + z_p Q_x) / Q_z
    Fz ≥ 50 N,   |Fx| ≤ 0.75 Fz  (friction 0.8 with margin)
Step 5. Split the ground force between the feet (weights w_i):
  single support: w_stance = 1
  double support: w_front = clip((x_CoP − x_back − 0.035) / (x_front − x_back), 0, 1),  w_back = 1 − w_front
  f_i = [w_i Q_x,  w_i Q_z,  w_i · r],  r = Q_θ − [J_cᵀ (Fx, Fz, 0)]_θ
Step 6. Joint torques:  τ = (Q − J_cᵀ f)[joint rows],  then clip to ±100 / ±100 / ±60 N·m.

Ankle torque: there is no separate ankle law. τ_ankle comes out of Step 6 like hip and knee. For the stance foot it is the moment that places the CoP under the sole (≈ Fz × distance from ankle to CoP); Step 4 keeps that CoP inside the foot so the ankle never needs more than the sole can carry. For the swing foot it is only the small torque to move/hold the foot pitch. This is the difference from a spring-leg model without an ankle motor.

==================== PART 4. fast_walk.py CHANGES (0.91 m/s, all within limits) ====================
1. Speed ramp: step length / swing / double-support times blend over ~12 steps to the target gait.
2. Swing foot x uses min-jerk (zero acceleration at lift-off and landing) → hip peak 193 → 104 N·m.
3. Single-support torque-limit QP replaces Step 4. Relax 5 task accelerations δ = [pelvis x, pelvis pitch, swing x, swing z, swing pitch]:
   Q = Q₀ + R δ,   R = M J⁻¹[:, those 5 columns]
   minimize ½ δᵀ W δ,   W = diag(0.2, 1, 10, 40, 4)
   subject to: CoP inside sole, Fz ≥ 50 N, |Fx| ≤ 0.75 Fz, and |τ_j| ≤ τ_max,j for all 6 joints
   (stance wrench f = (J_c,baseᵀ)⁻¹ Q[0:3], τ = Q[joints] − J_c,jointsᵀ f, all linear in δ; solved by a small active-set QP)
Double support is the same as the baseline.

Why not LQR: walking is a time-varying, hybrid (contact switching) motion, so there is no single equilibrium to linearize around. Computed torque cancels the nonlinear dynamics, and each task becomes a decoupled double integrator, so simple PD with Kd = 2√Kp is enough.
