# StradVision 4 problems — experiment design for the Kookmin University campus (CARLA Kookmin_carla_3d)

The existing reports (`report/problem1~4`) were measured with CARLA Town05/Town01 + the B2D rig. Here the same questions are asked again with the **real-vehicle (Sonata DN8) rig and the terrain of the Kookmin University campus**.
Factors specific to the campus: slopes (up to ±4 %, r4 3.8 %), short and curved roads (straight sections of 50 m or more are rare), underground car park B1–B3 (roof, pillars, low illumination), densely parked vehicles, many pedestrians and kick scooters.
Common preparation: `python3 scripts/load_kookmin_world.py` (loads only the world on CARLA 2100; Autoware not needed).

## Problem 1 — 5 % underestimation of mono 3D distance
- Script: `scripts/p1_kookmin.py --out logs/p1k.csv` → `--summary logs/p1k.csv`
- Factors: rig {b2d (training), sonata (real vehicle: field of view 85.7° vs 70°, height 1.43 m vs 1.60 m)} × calibration {A default calib, B calib of the actual rig} × road {flat, up, down, garage} × distance 8–45 m.
- Hypotheses and expectations:
  - H1 (focal length): Sonata rig + condition A → focal ratio f_sonata/f_b2d ≈ 0.72 → the size cue predicts Ẑ/Z ≈ 0.94/0.72 ≈ 1.3 (overestimation). If condition B restores it to about 0.94, this confirms with the real-vehicle rig that "calib mismatch" is the cause.
  - H2 (slope): uphill, the target moves up in the image and the ground contact cue shifts to the far side; downhill is the opposite. If the model relies mainly on the size cue, the effect of slope is < 2 % (check agreement with the earlier Town05 conclusion).
  - H3 (car park): change in recall and bias due to low illumination and occlusion by pillars.
- Measurements: mean Ẑ/Z per distance bin, recall, difference by slope. Mark the conditions that exceed the 5 % criterion.

## Problem 2 — unlabeled objects (elephant, farm machinery) with cameras only
- Campus version: place **unseen objects** that actually appear on campus — construction equipment (a large prop in place of an excavator), a cluster of kick scooters, a handcart, a fallen bicycle, dropped boxes — on the lane and measure HiP-AD recall and distance error in the manner of `scripts/problem2_probe.py` (needs a change so that `--town ""` uses the current world).
- Measure by distance the size and heading errors of labels from 1 LiDAR sweep (simulated Sonata VLP-32C) → upper bound on label quality for the "auto label with LiDAR → train the camera" route.
- Expectation: recall of unseen objects ≈ 0 (reproduces the earlier result); distance based on ground contact 1–4 % vs based on a size prior 12–55 %. On slopes the error of the ground contact method also increases → a failure case specific to the campus.

## Problem 3 — finding lane detection weaknesses in 1 million hours of video
- Campus version: record drives on the Kookmin University routes over 6 weather types × time of day (noon, sunset, night) × section (flat, slope, car park entry road, underground) (`scripts/drive_log.py`, port 2100 unchanged).
- Candidate weakness signals: temporal inconsistency (lane jumps between frames), error against the map (HD map lanelets), combinations of illumination and slope. Check whether the earlier result (location×weather interaction 48 %) is also dominant on campus.
- Comparison of sampling: random vs stratification by combination + temporal NMS; capture rate of difficult events at a 2 % budget.
- Campus-specific points: floor markings in the underground car park (parking stall lines) may be mistaken for lanes; distant lanes disappear at crests.

## Problem 4 — GT / Ignore / Background and 3D box rules
- Campus version: simulate the agreement between labelers (σ noise model of `report/make_figs_p4.py`) for densely parked vehicles in car park B1–B3 (heavy occlusion), pedestrians behind pillars, and people riding kick scooters (pedestrian? two-wheeler?).
- Candidate rules: visible ratio < 30 % → Ignore; kick scooter + person → one two-wheeler box (including the person); vehicles occluded by car park pillars are GT only with LiDAR points ≥ 20.
- Expectation: compared with the binary policy, the Ignore band greatly reduces GT↔BG flips (earlier 9 % → 0.1 %), with a larger effect in the car park.

## Order of work
1. Run problem 1 (current) → summarise the effects of calib and slope from the results.
2. Problem 2: extend `problem2_probe.py` with options for the current world and the Sonata rig, then run it.
3. Problems 3 and 4: collect campus driving records (takes a long time, suitable for running overnight) → analysis.

## Problem 4 results (2026-11-30, `scripts/p4_kookmin.py`, Sonata rig, 40 layouts each)
- Collection: `python3 scripts/p4_kookmin.py --out logs/p4k_garage --road garage --layouts 40` (for flat, `--road flat --seed 1`); analysis: `P4_TAG=_kgarage python3 report/make_figs_p4.py logs/p4k_garage` → `logs/p4_summary_kgarage.txt`, `report/fig/p4_fig*_kgarage.svg`.
- Scene: 16 parked vehicles (perpendicular in the car park / parallel on the surface), 8 pedestrians (between the cars), 3 two-wheeler riders. Visibility = pixels inside the box, with the same semantic tag and within the object depth range (G/B of instance is not the actor id and cannot be used).
- Caution: turning off physics for a walker removes its collider, so the LiDAR does not see it. Parking actors at −200 m makes them disappear through kill-Z → keep them waiting at surface spawn points, and call set_transform only once per tick.

| | Town05 (B2D 64ch) | Campus flat | Campus car park |
|---|---|---|---|
| Share with visibility < 0.5 | 30 % | 58 % | 68 % |
| Share at the boundary (0.3–0.7) | 29 % | 32 % | 23 % |
| Harmful disagreement of binary policy A @σ=0.15 | 9.0 % | 13.7 % | 9.7 % |
| GT/Ignore/BG policy B @σ=0.15 | 0.1 % | 0.2 % | 0.2 % |
| Distance with pedestrian LiDAR ≥ 10 points | 40 m | 10 m | 20 m |
| Occluded in the camera but LiDAR ≥ 10 points (cars) | 3.9 % | 3.9 % | 8.5 % |
| Pedestrians with points outside the box > 5 % | — | 81 % | 66 % |

- Conclusions: (1) The Ignore band policy also reduces harmful disagreement on campus by a factor of 50–70 (car park 9.7 → 0.2 %). (2) With the 32 ch LiDAR of the real vehicle, pedestrians have fewer than 10 points from 15 m on → the rule "GT only with LiDAR points ≥ 20" discards 73 % of the pedestrians in the car park → apply the point count rule to vehicles only, and use camera visibility for pedestrians. (3) Occlusion in the car park comes not from pillars (static 0–2 %) but from parked vehicles (dynamic 52–68 %); the car park pillars in this map model hardly enter the field of view. (4) Cars invisible to the camera but visible to the LiDAR are 2 times as frequent in the car park (8.5 %) → set them to Ignore in labels for camera training. (5) The share of pedestrians whose limbs extend outside the box is 66–81 % → the box convention (whether limbs are included) must be stated.

## Problem 1 combined solution (2026-11-30): vcam (crop to the training field of view) + distance correction
- 368 rows of Sonata vcam, condition A. Before correction: bias −4.0 %, |error| 5.1 % (1.01 at short range → 0.89 at 50 m).
- Using the correction formula fitted on the condition B rows as it is: +1.9 % / 3.0 % (overcorrection at short range, 1.05: vcam is already 1.01 at short range, so the formula differs).
- Refitted on the vcam rows (leave-one-site-out): **bias 0.0 %, |error| 1.9 %, 0.99–1.01 in every distance bin**.
- Conclusion: deployment on the real vehicle = Sonata camera → virtual camera crop to the training field of view → a 1st-order distance correction fitted on that rig. The correction formula must be refitted for each rig.
