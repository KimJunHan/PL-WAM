# Preparation of the Bench2Drive driving model and closed loop (2026-12-15)

These are the stages **after** vision-language model training and caching (`docs/b2d_v4hs2_port_20261215.md`) are finished. The code and CPU tests are done, and nothing has been run. Nothing has been verified on a GPU.

## 1. Stages

Chain: `scripts/b2d/chain_driving_v4hs2_b2d_20261215.sh` (results in `results/b2d_pipeline_v4hs2/`)

| Stage | What it does | Device |
|---|---|---|
| prep | Anchor links, ego input table, config generation | CPU (already run once, 30 s) |
| wait | `results/teacher_v4hs2_b2d/DONE`. If `FAIL` exists, it is logged and the chain keeps waiting. The GPU lock is acquired when a GPU is first used | |
| geom | 3D head output → geometric priors and calibration table, cross-check of the ego table against the cache | CPU |
| preflight | Short run of the whole process on the real cache: 60 iterations each of stages 1 and 2, then on a small dataset (12 segments) dump → MCMC targets → 30 fine-tuning iterations → 10 GRPO steps. Loss, memory and speed are recorded in `preflight.txt` | 4 GPUs |
| stage1, stage2 | EMA checkpoint after training | 4 GPUs |
| mcmc | Save the plan candidates of the stage 2 model over the whole training set (dump) → generate MCMC targets → 8,803 fine-tuning iterations → EMA | 4 GPUs, target generation on the CPU |
| grpo | Reference values of the initial model → measure the reward scale σ → GRPO 3,000 steps (seed 0) → EMA | 1 GPU (no. 2). The other 3 are idle |
| clverify | Check that the output of the online vision-language model for the closed loop matches the cache | 1 GPU |
| closedloop | 220 routes, 1 CARLA server per GPU | 4 GPUs |
| score | Official aggregation (driving score, success rate, per-ability results, efficiency and comfort) | CPU |

- Run: `nohup bash scripts/b2d/chain_driving_v4hs2_b2d_20261215.sh > /dev/null 2>&1 &`
- Disable stages: `MCMC=0`, `GRPO=0`. The closed loop drives with the EMA of the last enabled stage (GRPO → MCMC fine-tuning → stage 2). Each model has its own result folder, so earlier results are kept even if a stage is enabled later.
  With `MCMC=0 GRPO=1`, GRPO starts from the stage 2 model and only the imitation target is changed to the human trajectory.
- Stop: `touch results/b2d_pipeline_v4hs2/STOP`. During training, the chain stops after that training run finishes; during the closed loop, it cleans up the routes in progress and stops.
- On failure the chain writes the reason to `FAIL` and stops. After fixing the problem, delete `FAIL` and run the same command to resume.
- When re-run, only stages with the same input signature (preceding stage, checkpoint, config, code, data) are skipped. If a long-running stage has results but its inputs have changed, the chain stops before using a GPU. `REDO_OK=1` redoes the stage, and `KEEP="stage1"` (or `all`) uses the results as they are. Redoing a stage also redoes the later stages, and the old results are kept as `<name>.old_<time>`.
- Partial run: `UNTIL=<stage>` (e.g. `stage2`, `mcmc`, `grpo`). The chain stops there even if the given stage has already finished. Closed-loop fold: `CL_FOLD=A|B`. CARLA servers per GPU: `WPG`.

**The number of epochs is changed in one place, `tools/b2d_v4hs2/schedule.json`** (currently 6, 3 — approved by the user on 2026-12-15. The original setting was 12, 6). The iteration counts, save intervals and EMA values are calculated from it. If a value is changed for a stage that is finished or in progress, the chain stops and asks.

## 2. Files

| Location | Contents |
|---|---|
| `configs/b2d/c2_final_v4hs2/` | Stage 1, stage 2, MCMC fine-tuning (`sft_mcmc_ddp4.py` for 4-GPU training, `sft_mcmc.py` as the model config for GRPO), GRPO (`grpo_gate.py`, `grpo_s0.py`, `grpo_s0_gt.py`), evaluation configs (all generated files) |
| `tools/b2d_v4hs2/` | Config generation, cache loader, map prior, geometric priors and calibration, data preparation, fake cache, GRPO executable (`grpo_entry.py`), small dataset for the preflight check (`make_preflight.py`), load check between stages (`check_stage_load.py`), input signature (`sig_list.py`), 2 CPU tests |
| `closed-loop/b2d_plwam/` | Online vision-language model, agent, pose chaining, CARLA launch, 220-route runner, aggregation, cache cross-check, CPU tests |
| `closed-loop/b2d_official_routes_55831bf/` | Official route and weather xml files and aggregation tools. Repository commit `55831bf43c8097404157753afb21990a192c7a6d`; hashes are in `SOURCE.json` |
| `data/infos/b2d_v4hs2_20261215/`, `data/kmeans/b2d_*.npy` | Ego input table, anchor links |

## 3. Training settings

| Item | Stage 1 | Stage 2 |
|---|---|---|
| Batch | 4 × 16 = 64 | 4 × 8 = 32 |
| Iterations | 3,668 × 6 = 22,008 | 7,336 × 3 = 22,008 |
| Warmup / save interval | 500 / 917 | 500 / 1,834 |
| EMA decay / warmup | 0.999601 / 1,003 | 0.999601 / 1,003 |
| Learning rate / weight decay | 2e-4 / 1e-3 | 2e-4 / 0.01 |

| Item | MCMC fine-tuning | GRPO |
|---|---|---|
| Starting point | Stage 2 EMA | MCMC fine-tuning EMA |
| Batch | 4 × 8 = 32 | Existing unified B2D config as is (`configs/grpo_unified/b2d_s0.py`) |
| Iterations | 8,803 | 3,000 steps, seed 0 |
| Learning rate | 2e-5, constant | Existing config as is |

- The learning-rate warmup of stages 1 and 2 is fixed at 500 iterations, so it stays the same when the number of epochs is reduced (1.1 % → 2.3 % of the total). The end of the cosine decay follows the new iteration count.
- MCMC fine-tuning: the number of samples matches the existing B2D run of 35,212 iterations on 1 GPU (batch 8), and only the batch is 4 times larger. The learning rate 2e-5 is unchanged from the 1-GPU run (not scaled up for the 4 times larger batch). 8,803 was originally set as 0.2 times stage 2 (44,016) and was not changed after stage 2 was halved (it is now 0.4 times).
- GRPO uses training scenes from train only. If a monitoring criterion (stop rate, progress ratio) triggers early stopping, the EMA at that point is used and this is recorded in `chain.log`.
- The fixed-order kernel is not enabled for dumps, training or GRPO (the existing tools reject it). It is enabled only in the closed loop.

Same as the current nuScenes model: vision-language model hidden-state and query-feature inputs, detection denoising training, occupancy scene prior, structure and losses of the learned map prior, planning diffusion, geometric prior rule (top 8 by score, constant velocity).
Different in B2D: the learning rate, batch, resolution and anchors are the existing B2D settings. There are 4 map classes (dashed line, solid line, double solid line, center line), so the map prior also has 4 outputs. The nuScenes code is fixed at 3, so using it as is would drop the center-line targets.

## 4. Time and disk

**There are no values measured on B2D yet.** Once preflight finishes, replace them with the values in `preflight.txt`.

| Stage | Time (4 GPUs) | Basis |
|---|---|---|
| geom | a few minutes (not measured) | Most of the 39 s for 6,470 entries was spent reading infos. The full set has 49,929 entries |
| stage1, 6 epochs | about 13–15 h | 15 h = half of the assumption in the port document (30 h for 12 epochs). 13.3 h = 2.17 s/iteration measured on the previous nuScenes model (batch 16, RTX PRO 6000) × 22,008 |
| stage2, 3 epochs | about 7.5–10 h | 7.5 h = same assumption. 8.2 h = 1.34 s/iteration measured on the previous nuScenes model (batch 8) × 22,008. 10.0 h = 1.63 s/iteration measured on the previous B2D model (H200, batch 8, 1 GPU) × 22,008 |
| mcmc: dump | about 5 h (rough estimate) | 0.83 s/frame measured on the previous B2D dump (H200, per process) × about 258,000 frames including warm-up ÷ 12 processes. The speed with 3 processes sharing one GPU was not measured |
| mcmc: target generation | not measured | No B2D measurement on record (32 CPUs) |
| mcmc: fine-tuning | about 4 h | 1.63 s/iteration measured on the previous B2D model (H200, batch 8, 1 GPU) × 8,803. Close to a lower bound because 4-GPU synchronization and the new modules are not included |
| grpo: reference values and σ | 10–20 min (estimate) | No measurement. Converted from the GRPO step time below |
| grpo: training | about 3.3 h | Mean of 3.98 s/step measured on the previous B2D GRPO (1 H200) × 3,000. The lane-departure condition added in the unified config is not included |
| closedloop | 20–34 h | 22–37 min per route. Image rendering was measured on the old server, the vision-language model was measured at 2.27 s/call, and the driving model is an estimate |
| Total | about 53–72 h + target generation | Includes about 9 h for mcmc and about 3.5 h for grpo. About 41–59 h with both disabled. The preceding vision-language model (2 epochs) takes an additional 58 h, as estimated in the port document |

The reason the stage 2 values diverge is unknown (there is no record of whether the GPU was shared with other jobs during the measurement). This server has H200s, so the time may be closer to 10 h. Preflight will settle this.

All measurements are from previous models and do not include multi-GPU synchronization or the newly added map prior.

Disk: in addition to the cache of about 0.63 TB (created by the vision-language chain), space is needed for checkpoints and driving records (size not measured; the chain checks for 200 GB of free space before training). Free space is currently 9.5 TB.

## 5. CPU test results

| Test | Result |
|---|---|
| `tools/b2d_v4hs2/test_cpu.py`: configs, loss and backward pass of stages 1 and 2 with real val frames + fake cache (two frames each), evaluation forward pass | Passed. The output is the same whether the geometric prior is read from a file or supplied online, and removing the prior changes the scene features |
| Geometric priors and calibration (`build_geom.py`, `calib_geom.py`) | Ran to completion with 6,470 fake head outputs. Stops if a keyframe is missing |
| Ego input table | All 234,769 training and 12,806 evaluation frames agree with the cache assignment rule |
| `closed-loop/b2d_plwam/test_agent_cpu.py`: 31 ticks of a recorded clip (untrained weights) | Passed. Given the same source images, the text tokens and image values are exactly the same as in the cache extraction path. The agent's driving-model input differs only in the images (a difference of 0.006 from one additional JPEG pass) and the keyframe-corrected position (at most 0.021 m); everything else is the same. GPS noise was not added |
| Runner and aggregation (fake CARLA and evaluator, 220 routes) | Resumption, STOP, hang detection, abort when the same route fails repeatedly, refusal to score incomplete results |
| Chain (fake training, dump, GRPO and CARLA, 43 items) | Passed. Start to finish, resumption, 3 ways of disabling stages, `UNTIL`, stopping when inputs change, `KEEP` and `REDO_OK`, redoing later stages when an earlier one is redone, retry counts for failures with and without progress, GRPO monitoring stop, load check failure, abnormal nvidia-smi output, STOP, child processes and lock after forced termination, vision-language chain failure |
| `tools/b2d_v4hs2/test_mcmc_grpo_cpu.py`: untrained weights + fake cache, dump → MCMC targets → fine-tuning → GRPO on 2 training clips (60 frames each) | Passed. Changing the MCMC targets changes only one planning loss (temporal anchor regression). 3 GRPO steps followed by 1 resumed step, only planning-path weights change, strict loading of the final EMA, 1 step with the `MCMC=0` config |

These tests have two limitations.
- The tolerance for the split dump in the real run (mean 0.03 m on the selected trajectories) could not be verified. It was only observed that the difference between candidate trajectories falls from 0.85 m to 0.035 m over 10 warm-up frames. The real run uses 500 warm-up frames and is checked against the original tolerance; if it is exceeded, the chain stops.
- With the untrained model, every sample left the lane, so the reward was 0. Whether the GRPO gradient flows was verified by artificially substituting the reward. Whether it learns from real rewards was not observed.

The actual forward pass of the vision-language model, GPU training and the real CARLA have not been tested.

## 6. Remaining differences between training and the closed loop

- **Pose**: the evaluation GPS has about 0.55 m of noise, so the position relative to the frame 1.0 s earlier has a median error of 0.92 m (simulated noise). The pose is therefore obtained by chaining speedometer and compass readings. On recorded clips the error has a median of 0.015 m and a 95 % value of 0.091 m. Pitch cannot be obtained with this method. The pitch change over 1.0 s has a median of 0.12° and a 95 % value of 1.2°, and in one example of hard acceleration the previous-camera projection was off by about 11 pixels (at a width of 1,600).
- **Target point**: calculated from the noisy GPS, as in the existing agent.
- **Steering in the ego state**: training uses the value of the same frame, while the closed loop uses the value of the previous tick (same as the existing method).

## 7. What to verify on the GPU

1. Whether CARLA camera images are produced after the Vulkan loader (`libvulkan.so.1`) is installed. At present the loader is missing, so the closed loop stops before it starts.
2. preflight: 4-GPU training, memory, speed.
3. clverify: agreement between the online model and the cache.
4. Run a few routes on the real CARLA first to measure time and memory. The runner has been tested only with a fake CARLA.
   `run_220.py --routes <xml with a few routes> --expect <count>`
5. The fixed-order kernel (`daf_det`) was compiled on this server and tested on a GPU (2026-12-15). The closed loop enables it automatically if the compiled file exists. Its behavior inside the closed loop has not been observed yet.
6. mcmc and grpo stages: only a few frames and a few steps were verified on the CPU. The speed of the multi-process dump and the memory and speed of GRPO are measured for the first time in preflight. One dump process uses about 8 GB of main memory (about 100 GB for 12).

## 8. Decisions to make

| Decision | Current value |
|---|---|
| Installing the Vulkan loader | Not done (a prerequisite for the closed loop) |
| Number of epochs | Decided: 6, 3. The vision-language model SFT is also a single phase of 2 epochs (`stage_plan.txt` = `2`) |
| Length of MCMC fine-tuning | 8,803 iterations (about 4 h). Halving it like stage 2 gives 4,402 iterations (about 2 h) |
| Vision-language model fold for the closed loop | A. The driving model is trained on the outputs of both folds |
| Learning rate | Existing B2D value 2e-4. nuScenes stage 1 uses 3e-4 |
| MCMC target fine-tuning, GRPO | Both included (the order in the thesis). If time is short, `MCMC=0`, `GRPO=0`. Together they take about 12.5 h + target generation |
| CARLA servers per GPU | 1. Try 2 after measuring with 10 routes |
