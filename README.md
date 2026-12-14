# PL-WAM (Physical Language World Action Model)

PL-WAM is a camera-only, end-to-end driving model.
A geometry vision-language model (VLM) learns 3D scene geometry in language form. Its hidden states and 3D outputs then drive a Gaussian current/future scene model and a diffusion planner.
The perception and planning decoder builds on the sparse-query single-decoder architecture of [HiP-AD](https://github.com/nullmax-vision/HiP-AD).
LiDAR, radar and depth are used only as training targets. Inference uses cameras only.

![Overview](docs/assets/overview.png)

*Simple overview: multi-view images $I_{t-1}, I_t$ and the driving command $c_t$ → C1 geometry VLM → C2 current and future scene → C3 planning → trajectory $\hat\xi_t$ → vehicle command $u_t$.*

![Architecture](docs/assets/architecture.png)

*Detailed architecture: one band per contribution (C1, C2, C3), plus training order and low-level control.*

## Contributions

- **C1: geometry vision-language model.**
  - Qwen2-VL-2B with LoRA (r=16, trained in fp32). It reads six cameras at two times ($t-1.0$ s and $t$, 448×896 each) together with an instruction that holds the command and the ego state (927 tokens).
  - It is trained to answer geometry questions: object position, size, heading, speed and displacement, map geometry and intent.
  - At inference it does not generate an answer. One prefix pass to layer 20 gives the context states $H_{\mathrm{ctx}}$ (3,999×1,536).
  - A DETR-style 3D regression head (300 queries, β-NLL with β=1, speed weighting) gives $Q_{\mathrm{reg}}$ (300×256) and 3D boxes.
  - $H=[H_{\mathrm{ctx}};Q_{\mathrm{reg}}]$ is cached and enters every decoder layer through zero-initialized gated language-query fusion.
- **C2: current and future scene.**
  - The VLM's boxes and map are used as a geometric prior to place 3D Gaussians. Eigenentropy $E$ and the principal eigenvector $\epsilon_1$ then refine them (EntON).
  - From this scene, a one-step MeanFlow model predicts future occupancy $\hat S$ (0.5, 1 and 2 s; 3×128×128 on a 0.8 m grid) and a scene key $K$ (64 channels). These correct perception.
- **C3: planning.**
  - Structured noise is set by $E$ and $\epsilon_1$. A sparse query decoder adds the MeanFlow ego prior $\hat\tau$ and runs one truncated-diffusion step, which gives 16 candidates per command.
  - Candidates are rescored by score×(1−P), where $P=\hat S\times\mathrm{trust}(E)$. The result is the trajectory $\hat\xi_t$: 6 waypoints, 0.5 s apart.
  - Low-level control turns the trajectory into steering, throttle and brake: MPC at 10 Hz, PP+PID at 20 Hz, and residual PPO.

**Training order:** VLM SFT (fp32, 2+2 epochs) → feature cache → stage 1 and stage 2 → MCMC target fine-tuning → GRPO. Only final-stage results are reported.

## Status (2026-12-14)

| Benchmark | Metric | Status |
|---|---|---|
| nuScenes | detection, map, open-loop planning | v4HS2 VLM training in progress; evaluation due 2026-12-18 |
| NAVSIM | EPDMS (navtest, navhard) | 2026-12-18 – 12-25. Previous official result: navtest 91.08, navhard 36.03 |
| Bench2Drive | closed-loop driving score | 2026-12-18 – 12-25 |

Numbers will be added once the final stage is evaluated. Results are not reported before then.

## Qualitative results (previous model)

**nuScenes (open loop, val scene-0268)**

![nuScenes](docs/assets/videos/nuscenes.gif)

**NAVSIM (navtest, one token)**

![NAVSIM](docs/assets/videos/navsim.gif)

**Bench2Drive (CARLA closed loop, route 25381)**

![Bench2Drive](docs/assets/videos/bench2drive.gif)

The clips are rendered from saved evaluation outputs of the previous model (v2, seed 0) and are shown for illustration only.
The nuScenes and NAVSIM (nuPlan/OpenScene) imagery comes from datasets licensed under CC BY-NC-SA 4.0. It is shown here for non-commercial research purposes, with attribution to Motional (nuScenes, nuPlan) and the OpenScene/NAVSIM authors. Bench2Drive frames are rendered in CARLA.

## Code layout

- `mmdet3d_plugin/`: model code. Language-query fusion is in `models/decoder/language_fusion/`, and the decoder is in `models/decoder/`.
- `configs/`: mmcv-style configs for `nuscenes/`, `navsim/` and `b2d/`.
- `tools/teacher_v4hs2/`: the current geometry VLM. It covers SFT (DDP), the 3D regression head, the prefix-pass feature cache and geometry metrics. (The folder name is historical.)
- `tools/`: training and evaluation (`train.py`, `test.py`), VLM feature caching (`qwen_cache*.py`), MCMC target fine-tuning (`mcmc_sft/`), GRPO (`grpo_unified/`), residual RL (`residual_rl/`) and geometry metrics for NAVSIM and Bench2Drive (`geom_metrics_20261214/`).
- `scripts/`: run scripts per dataset and stage. `scripts/teacher_v4hs2/` holds the automatic training chain, and `scripts/backup/` holds the backup script.
- `bench2drive/`: Bench2Drive leaderboard and CARLA agents (`leaderboard/team_code/`).
- `docs/schedule_20261214_1225.md`: schedule up to 2026-12-25.

**Installation:** follow the HiP-AD setup (`requirements.txt`; compile `mmdet3d_plugin/ops`), then see `configs/` and `scripts/`.

## Checkpoints and data

Checkpoints and cached VLM features are on Hugging Face:

- [`kimjunhan/PL-WAM-v4hs2`](https://huggingface.co/kimjunhan/PL-WAM-v4hs2): models
- [`kimjunhan/PL-WAM-v4hs2-data`](https://huggingface.co/kimjunhan/PL-WAM-v4hs2-data): caches

## Acknowledgements

This code builds on [HiP-AD](https://github.com/nullmax-vision/HiP-AD), [SparseDrive](https://github.com/swc-17/SparseDrive), [DiffusionDrive](https://github.com/hustvl/DiffusionDrive), [Bench2Drive](https://github.com/Thinklab-SJTU/Bench2Drive), [NAVSIM](https://github.com/autonomousvision/navsim), [nuScenes](https://www.nuscenes.org/) and [Qwen2-VL](https://github.com/QwenLM/Qwen2-VL). See `LICENSE`.

## Citation

A thesis describing this work is in preparation. A citation entry will be added later.
