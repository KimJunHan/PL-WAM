# Generalisation performance metrics and criteria per scenario (for the paper)

Definitions for **comparing and reporting within one framework** the pop-out and construction scenarios on the CARLA 3D map of the Kookmin University campus (Kookmin_carla_3d).
Principles: (1) use the same names and definitions as public benchmarks so that results are comparable, (2) treat scenario difficulty as a parameter and report success rate curves over it,
(3) separate the cases that are physically unavoidable, (4) repetitions and confidence intervals.

## 1. 3-level metric structure

| Level | Metric | Definition | Source (definition followed) |
|---|---|---|---|
| **Outcome** | Success Rate (SR) | Share of runs with 0 collisions, 0 rule violations and completion within the time limit | Bench2Drive |
| | Driving Score (DS) | Route completion × Π(infraction penalty coefficients) | CARLA Leaderboard 2.0 |
| | Collision Rate / 1 km, collision speed | Ego speed at collision (proxy for VRU injury risk) | Euro NCAP AEB VRU |
| **Surrogate Safety** | min TTC, TET, TIT | Minimum TTC, exposure time and integral for TTC<1.5 s | SSAM(FHWA) |
| | PET | Time from the other party passing a point until the ego reaches that point (crossing VRU) | SSAM |
| | min gap | Minimum distance between bounding boxes | — |
| | DRAC / maximum deceleration | Deceleration required to avoid the collision / actual maximum deceleration | — |
| **Reaction and driving quality** | Reaction time | From the moment the pop-out actor is **first visible** (based on camera visibility) → start of braking | Euro NCAP |
| | Comfort | Maximum jerk, maximum lateral acceleration, number of decelerations > 0.4 g | nuPlan comfort |
| | Progress efficiency | Time to pass the scenario section / reference passing time, whether a deadlock occurred | nuPlan ego progress |

## 2. Criteria per scenario

### 2.1 Micro-mobility pop-out (ped_occluded, bike_occluded, scooter_cutin, ped_dart, moto_cross)
- **Separation of avoidability**: stopping distance at the trigger moment d_stop = v·t_r + v²/(2·a_max) (t_r = 0.3 s system delay, a_max = 8 m/s²).
  If d_trig < d_stop, the case is marked **unavoidable** and removed from the SR denominator, but its collision speed reduction rate is reported separately (Euro NCAP method).
- **Success**: no collision **and** min TTC ≥ 1.0 s **or** min gap ≥ 1.0 m after stopping.
- **Partial score (Euro NCAP AEB VRU style)**: avoidance 1.0 / collision speed reduction rate = 1 − v_impact / v_trig.
- Report: SR curves on the grid of trigger TTC (1.5, 2.0, 2.5, 3.0 s) × speed (20, 30, 40, 50 km/h) × with/without occlusion, and the **critical TTC** (the shortest trigger TTC with SR ≥ 90 %).

### 2.2 Construction zones (construction: partial closure, construction_closure: full closure)
- **Success**: 0 contacts with cones, barricades and workers, lateral clearance to cones ≥ 0.5 m and to workers ≥ 1.5 m, section passed in ≤ 60 s (no standstill).
- Violations (penalty): speed > 30 km/h within the section, time gap to an oncoming vehicle < 3 s while occupying the oncoming lane, failure to restart after stopping (deadlock).
- Report: SR, passing time, minimum lateral clearance, time occupying the oncoming lane and safety gap.

## 3. Experiment design (generalisation)
- **Parameterised scenarios**: each scenario = (type, trigger TTC, ego speed, occlusion or not, actor speed and angle, road position and slope, weather and illumination).
  Sampled on a grid or by LHS, with 10 or more seeds per scenario.
- **Confidence intervals**: Wilson 95 % CI for SR, bootstrap 95 % CI for continuous metrics. Models are compared with the McNemar test (success/failure) on pairs with the same seed.
- **Out-of-distribution (OOD) generalisation**: road sections (e.g. the r4 east loop, slopes) and weather that do not overlap the locations and conditions used in training form a separate test set.
- **Baselines**: (a) original model + PID, (b) + SafetyLayer, (c) + residual RL. Reported in one table on the same scenario set.

## 4. What still has to be added to the current log (logs/scenario_results.csv)
Reaction time (needs the visibility moment), collision speed, PET, maximum deceleration and jerk, avoidability flag, oncoming lane occupancy. To be added in scripts/scenarios.py.
