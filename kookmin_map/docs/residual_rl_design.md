# Residual reinforcement learning design (residual on top of base model + PID)

User decision (2026-11-27): **residual RL on top of PID**, without NMPC. The base model (the E2E model of the graduation thesis, to be delivered later) is frozen; only the residual policy is trained.
Execution framework: same structure as the HiP-AD drive mode (model plan → PID → CARLA control), with only the model replaced.

## 1. Control structure
```
6 cameras (Sonata setup) ─► base model (frozen) ─► planned trajectory, target speed ─► PID ─► u_base = (steer, throttle, brake)
                                     │                                                          │
                                     └─► observation o ─► residual policy π_θ ─► Δu ────────────┴─► u = clip(u_base + α·Δu) ─► safety filter ─► CARLA
```
- Δu = (Δsteer, Δacc) ∈ [−1, 1]², with upper bound α = (steering ratio equivalent to 0.15 rad, 3 m/s²). throttle/brake are recomputed after adding Δacc as an acceleration.
- α starts small (0.3α) at the beginning of training and is increased (curriculum) → at first the behaviour is almost the same as base model + PID (safe exploration).
- **Safety filter**: the existing SafetyLayer (AEB, lane keeping) is placed last, but when it intervenes, that step receives a penalty and an "intervention" flag → the policy does not come to rely on the filter.

## 2. Observation o (model-independent + model output)
- ego: speed, acceleration, yaw rate, steering angle, previous u_base and Δu
- PID internals: lateral and longitudinal error, integral term (so that the policy knows why the PID produces its output)
- Model output: 6–10 planned waypoints (ego coordinates), target speed, (if possible) top K=8 detected objects [x, y, vx, vy, length, width, class, confidence]
- Map: curvature and slope of the route centreline over the next 30 m (Kookmin University slopes)
- After normalisation, MLP (2×256). If the model's latent vector is available, it is an optional input (frozen, not trained).

## 3. Reward r_t
| Term | Formula | Purpose |
|---|---|---|
| Progress | + w_p · Δs (route progress, m) | Prevent standstill |
| Collision | − 100, end of episode | Safety |
| TTC | − w_ttc · max(0, 1.5 − TTC)² | Keep a margin (same definition as the scenario metrics) |
| Lane and construction | − w_lane · lane departure, penalty for cone clearance < 0.5 m | Construction zones |
| Comfort | − w_j · jerk², − w_ay · a_lat² | Ride comfort |
| Residual magnitude | − w_r · ‖Δu‖² | Deviate from the base model only when needed |
| Filter intervention | − 5 | Prevent reliance on the filter |
+ 20 on scenario success (same as the success criterion in docs/scenario_metrics.md).

## 4. Training algorithm
- **SAC** (continuous actions, sample efficiency) by default, PPO for comparison. Because this is a residual, the action distribution is initialised near 0: last layer weights 0, low entropy target.
- **Offline warm-up**: fill the replay buffer with base model + PID driving logs (Δu = 0) + pre-train the critic (conservative start).
- **2-stage environment**: (a) fast training environment — replay of recorded model outputs + kinematic (bicycle) model + reproduction of the scenario actors, millions of steps;
  (b) CARLA Kookmin University 3D map — fine-tuning and evaluation at 1/4 simulation speed (sync with fixed dt 0.05 s, because model inference cannot keep up with real time).
- **Curriculum**: trigger TTC 3.0 → 1.5 s, speed 20 → 50 km/h, no occlusion → occlusion, partial closure → full closure, flat → slope.
- **Domain randomisation**: road friction 0.7–1.0, steering delay 0–0.1 s, camera extrinsics ±1° (the level of calibration error on the real Sonata).

## 5. Evaluation
Compare SR, DS, min TTC, collision speed and reaction time from docs/scenario_metrics.md for (a) model+PID, (b) +SafetyLayer, (c) +residual RL on the same seeds,
and report generalisation on road sections and weather not used in training. Residual magnitude statistics (mean ‖Δu‖, intervention frequency) also report "how much the base model was corrected".

## 6. What to do once the model is received
1. Check the model output format (waypoints/speed/objects) → connect it to observation o
2. Collect base driving logs (all scenario types × seeds) → warm-up buffer
3. Build the fast training environment → SAC training → CARLA evaluation
