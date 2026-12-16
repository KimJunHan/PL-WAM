# Preparation of the NAVSIM version of v4HS2 (2026-12-15)

v4HS2, currently being trained on nuScenes, has been prepared so that it can start immediately on NAVSIM. No GPU was used, and the chain has not been run.
The recipe is the same as for nuScenes: fp32, SDPA math, LoRA r16/α32, 2+2 epochs, effective batch 16 (2 GPUs), β2 0.95, layer 20, CE + 0.1·head + 0.1·sensor.

## Running

```
nohup bash scripts/navsim/chain_v4hs2_navsim_20261215.sh > /dev/null 2>&1 &
```

- Order: targets → da → feats → head → sft → merge → cache → check → tau. Markers and logs are in `results/teacher_v4hs2_navsim/`.
- By default it waits for `results/NUSC_EVAL_DONE` (the end of the nuScenes pipeline). To start immediately, use `WAIT_FILE=""`.
- Stop: `touch results/teacher_v4hs2_navsim/STOP` (takes effect from the next stage). On failure the chain writes the reason to `FAIL` and exits. After fixing the problem, delete `FAIL` and run again to resume.
- Disable recomputation: `NO_GRAD_CKPT=1` (default 0 = recomputation enabled). Measure first with `scripts/navsim/measure_grad_ckpt_v4hs2.sh 0,1` (after the da stage).

## Files (`tools/teacher_v4hs2_navsim/`)

| File | What it does |
|---|---|
| `head_v4hs2_navsim.py` | Inherits the regression head (3 cameras, 7 classes, 1920×1080 projection, sampling heights) |
| `sft_v4hs2_navsim.py` | Dataset, fold selection, denominators, replacement of nuScenes modules |
| `targets_v4hs2_navsim.py`, `da_navsim.py` | Sensor targets, Depth-Anything depth |
| `common_run.py`, `extract_feats_navsim.py` | Prefix forward pass up to layer 20, features for head pre-training |
| `train_head_v4hs2_navsim.py`, `run_sft_v4hs2_navsim.py` | Entry points that call the nuScenes training loops as they are |
| `make_cache_inputs.py`, `extract_cache_navsim.py`, `check_cache_navsim.py`, `tau_navsim.py` | Cache inputs, extraction and check, τ |
| `test_v4hs2_navsim_cpu.py` | CPU tests |

Merging and merge verification use the existing `merge_v3.py` and `verify_merge_v4hs2.py` as they are.

Already generated in `data/vla_teacher/v4hs2_navsim/`: 133,478 rows of LiDAR targets, calibration values, per-fold denominators, cache inputs (navtrain 152,495 · navtest 17,872 · navhard 14,780). The DA targets and `targets_train.json` are created after the GPU stage, and SFT cannot start before then.

## Differences from nuScenes

| Item | NAVSIM | Reason |
|---|---|---|
| Input | 3 front cameras × [t−1.0 s, t], 1,536 current tokens | Existing NAVSIM setup |
| Sampling heights | −0.035 / 0.965 / 1.965 / 2.965 m | The coordinate origin is the rear axle, so the ground is at −0.375 m (nuScenes −1.84 m). Heights above the ground are matched |
| Sensor target rows | 102,364 for SFT + 31,114 for previous frames only | SFT uses only scene frames, so some samples had no target for the previous frame |
| Radar | None. The radar term is always 0 | The radial velocity output is learned only from annotated velocity |
| Denominators (object/LiDAR) | A 26.72/23.12, B 26.82/23.31 | Calculated on the NAVSIM training samples. Stops if the file is missing |
| Mean moving-object weight w̄ | 1.2597 | Calculated from the NAVSIM head targets |
| Held-out evaluation interval | 1,450 updates | There are many held-out samples (5,178/3,928), so about 2 times per epoch (the same ratio as nuScenes) |
| Cache length | context 2,468 (1,536 image + 932 text) | nuScenes has 3,999 |
| Image paths | `/mnt/nas2/…` is remapped to the path on this server when reading | The existing v4 loading function does not remap it and therefore cannot find the files |

## CPU test results

- 20 real samples per fold: item and collate shapes, joint loss and backward pass (synthetic hidden states), folds and splits, 2 updates of head pre-training, and τ scoring all passed.
- Cell-by-cell comparison of the head-input projection and the sensor-target projection: the depth is the same in all 51,368 cells of the current frame and all 51,208 cells of the previous frame.
- With the real initial model (fold A), the process ran end to end on the CPU: 1 SFT update (recomputation enabled) → resumed with 1 update of phase 2 (`--no_grad_ckpt`) → merge and verification → cache of 1 sample. This is not a test of accuracy.
- With fake executables, the chain was verified for STOP, stopping after a failure, one resumption of SFT, and resumed execution.

## Still to be verified on the GPU

1. The full DA run (400,434 images). Only 240 images were run on the CPU.
2. SFT s/step, peak memory (recomputation enabled/disabled), DDP on 2 GPUs, and numerical stability on the GPU.
3. Speed and convergence of head pre-training, and the speed and process count (2 per GPU) of feature and cache extraction.
4. The cache of the fully trained model and the actual τ.

## Decisions needed

1. **SFT time.** 4 epochs per fold = A 11,568 · B 11,748 updates, which is 3.5 times nuScenes (about 3,264). At the current nuScenes speed (46.2 s/update) this takes about 6 days. NAVSIM has shorter inputs (5,428 tokens) and should be faster, but this must be measured. It must be decided whether to keep 2+2 epochs or reduce them (`stage_plan.txt`).
2. **Length of head pre-training.** With the same 12,000 updates, NAVSIM gets about 8.3 epochs (nuScenes about 29 epochs). For now the number of updates is kept the same.
3. **Cache coverage.** Everything (185,147 frames) takes about 1.44 TB, and the features of both folds together take about 0.48 TB. If only a part is needed, reduce it with `SPLITS`.
4. **Radial velocity.** Whether to leave the radar object term at 0 or fill it from the annotated velocity. It is currently 0.
5. **Reference point range.** The initial positions of the 300 queries cover the full 50 m radius as on nuScenes, but the NAVSIM ground truth lies almost entirely in front (y < 0 is 0.2 %). This was left as is to keep the recipe the same.
6. **Record of the fold A initial model.** The QA-stage record (`qa_meta.json`) is not in its original place, and the hash of the remaining copy differs from the record. Based on that copy, the overlap with the assignment log is 0. Fold B was verified with the original and has 0 overlap.

The previous frame of a synthetic navhard frame is searched for only within the same synthetic trajectory. The first frame of a trajectory repeats the current frame (dt 0). The 1,066 frames that overlap with navtest use the same input as navtest. A config for the NAVSIM driving model to read the new cache is not within this scope.
