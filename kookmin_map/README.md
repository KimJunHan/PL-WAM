# Kookmin Campus Autonomous Driving Testbed

> **EN** — HD-map building from a single campus drive (Sonata DN8 test vehicle), a CARLA 0.9.15 + Autoware digital twin of Kookmin University,
> HiP-AD (Bench2Drive) end-to-end model as a 3D detector / driver, risk-constrained residual RL (PPO-Lagrangian) for pop-out & construction scenarios,
> and camera-perception studies on the real vehicle rig. Code comments are in Korean.

This is the complete source of an autonomous driving research testbed for the Kookmin University campus.

> **Location**: this folder (`kookmin_map/`) is the campus map, simulation and reinforcement learning part integrated into the thesis repository PseudoLanguage-WAM.
> The WAM (LaQ-AD) closed-loop experiments (`rl/wam_cl/`) use `bench2drive/` at the repository root (B2D evaluator and agents). The path `third_party/PseudoLanguage-WAM` in the scripts means the repository root.
> Checkpoints, maps and experiment results are in the `kookmin_map/` folder (private) of Hugging Face `SelfDriving-VLA/PL-WAM-local-pc`, at the same version. Versions are matched by the git tag `kookmin-map-vYYYY-MM-DD`.

| Component | Location | Contents |
|---|---|---|
| Automatic HD map building | `sonata/hdmap/`, `sonata/map/tools/`, `sonata/slam/` | Driving bag → GLIM SLAM → RTK registration → 3D auto labeling → RGB segmentation → vector map → Lanelet2 → HiP-AD map |
| Simulation | `scripts/`, `config/`, `ros/` | Loading the CARLA Kookmin University world, Autoware integration, HiP-AD ROS 2 node, pop-out scenarios |
| HiP-AD detector harness | `calib.py`, `hipad_runner.py`, `sweep.py`, `aw_convert.py` | Monocular 3D detection experiments under camera rig changes (conditions A/B) |
| Residual reinforcement learning | `rl/` | PPO residual on top of PID + occlusion-aware observation + risk constraint (PPO-Lagrangian, RSS cost, budget normalised by reference driving) + passing-width observation after entry and deadlock penalty (post); CARLA closed-loop evaluation `rl/carla_rl_eval.py` |
| Continued training with dense objects (dense) | `rl/run_dense_ft*.sh`, `rl/eval_*_all.sh` | Continued training (ft → ft2) on scenarios with added rows of parked vehicles, groups of pedestrians and oncoming buses |
| Test reports and presentation | `report/` | `make_report.sh <policy>` → automatic generation of the 2D + CARLA test PDF; `make_stats_ctrl.py`, `make_fig_ctrl.py`, `make_ppt.py` for the presentation material |
| WAM low-level control | `rl/pid_track/`, `rl/wam_cl/`, `rl/teacher_lite/` | WAM trajectory tracking: B2D PID → hierarchical control (MPC + PP/PID, inverse pedal map) + residual PPO, controller replacement and safety merge in the B2D closed loop, fast teacher server |
| Perception experiments (campus version of the StradVision 4 problems) | `scripts/p1_kookmin.py`, `problem2_probe.py`, `p4_kookmin.py`, `docs/` | Distance bias and correction on the real-vehicle rig, unseen objects, labeling policy |
| Runtime environment | `docker/`, `docker-compose.yml`, `env/` | CARLA 0.9.15 + ROS 2 Humble/Autoware + HiP-AD venv |

## Quick start
```bash
cp env/.env.example .env
sudo bash docker/install_sysctl.sh
docker compose build sv && docker compose up -d
docker compose exec sv bash
python smoke_test.py --dummy
```
For detailed versions and installation see [`env/ENVIRONMENT.md`](env/ENVIRONMENT.md); for development notes see [`CLAUDE.md`](CLAUDE.md).

## Data and models (Hugging Face)
The code repository contains no data. Maps, the CARLA world and experiment logs are in the HF dataset, and the reinforcement learning checkpoints are in the HF model repository (`release/upload_hf.sh`).
- Extract the maps under `~/autoware_data/maps/`; `docker-compose.yml` mounts them at `/root/autoware_data`.
- Download the HiP-AD checkpoint (`hipad_stage2.pth`) as described in the [original HiP-AD repository](https://github.com/nullmax-vision/HiP-AD).

## Main results (2026-11-30, details: `sonata/hdmap/paper/kookmin_hdmap_stages.pdf`)
- Residual RL: PPO 53.4 % → PPO + occl + rlag 68.2 % success rate (8 scenarios, p = 0.002), collisions 2.3 → 1.6 %. Construction and lane closure remain unsolved.
- Monocular distance on the real-vehicle rig: crop to the training field of view + per-rig 1st-order correction gives bias 0.0 %, |error| 1.9 %.
- Labeling policy: the Ignore band reduces GT↔background flips between labelers 9.7 → 0.2 % (underground car park).

## Additional results (2026-12-02 ~ 12-08, presentation: HF `kookmin_map/data/paper/kookmin_hdmap_rl_presentation.pdf`)
- Dense objects (dense): the final policy collapses to 30.2 % on 2D dense → continued training ft2(s0) raises CARLA dense 50.8 → 80.8 % and keeps 90.0 % on the basic set. Large variation between seeds (2D dense 40–82 %).
- WAM trajectory tracking benchmark (216 runs): cascade + residual PPO has lateral error 0.08 m, jerk 4.2 (B2D PID 0.13 m, 13.4).
- WAM B2D closed loop, 6 routes (only the controller replaced): DS B2D PID 83.5 → cascade 72.3 → + residual 52.4. Cause = late and weak braking for sudden-stop plans, and the training distribution of the residual.
- Safety merge (`WAM_SAFE=1`, steering from cascade, stopping and starting from the B2D rules): merge only DS 68.7 → + launch assist (`WAM_SAFE_LAUNCH=1`) **86.7** (higher than B2D PID 83.5, RC 100). Adding brake hold (`WAM_SAFE_HOLD=0.5`) lowered it to 72.4, so it was not adopted.
- Lighter teacher and student (no retraining, `rl/teacher_lite/context_engine.py`, `token_reduce.py`): with the final model's method (Qwen layer 18 context, no answer generation), a teacher call on 448×896 × 6 images takes 442 ms (current v2 answer generation: 4,129 ms). Of the token reduction methods from the literature (HiSC, SMVP and Geo3DPruner types), only 25 % merging is borderline in precision (−40 ms). Per-stage timing of the student tick `rl/wam_cl/stage_timer.py`: the bottleneck is CPU preprocessing → `WAM_LITE_PRE=1` (`rl/wam_cl/student_lite.py`, parallel JPEG + GPU preprocessing) brings the student 496 → 206 ms/tick, with DS 86.7 unchanged on the same 6 routes and wall clock/game time 21 → 15 times. `WAM_LITE_IO=1` turns off visualisation and the per-tick json.
- Teacher and student together at 50 ms/tick (12-08, no retraining): teacher bf16 + `torch.compile` on the visual path + LM W8A8 (excluding down_proj, torchao) → 403 → 308 ms/call, image cos 0.898 relative to fp32 (bf16 itself 0.897). Visual SmoothQuant W8A8 gives 0.84, and ShortGPT block pruning gives cos 0.58–0.70 relative to bf16 → not adopted (`rl/teacher_lite/bench_quant.py`). Student: the closed-loop decoder has a time bank of 10 entries (0.5 s spacing), so if inference runs every P ticks and run_step is advanced by P, the output at the inference ticks is bit-identical to 20 Hz → `WAM_STUDENT_HZ=2/4/10` + `WAM_STUDENT_GRAPH=1` (CUDA Graph, 145 → 76 ms/call, `rl/wam_cl/student_graph.py`, verification `check_student_graph.py`). Joint execution (`rl/wam_cl/bench_joint.py`, one GPU, replay of 240 recorded closed-loop ticks), mean ms/tick: original 20 Hz 248 → 10 Hz 95.7 → 4 Hz 57.5 → **2 Hz 44.0**; ticks with a teacher call take up to ~450 ms (synchronous call). Closed-loop DS on the 6 routes (safety merge + launch assist): 10 Hz 86.7 · 4 Hz 86.7 (same as 20 Hz down to the per-route scores) · 2 Hz 68.8 (collisions on the sudden-stop and pedestrian routes) → recommended `WAM_STUDENT_HZ=4` (mean 55–58 ms/tick).

```bash
# WAM closed loop (sv container, host CARLA 2500, absolute paths)
WAM_LITE_PRE=1 WAM_LITE_IO=1 WAM_SAFE=1 WAM_SAFE_LAUNCH=1 bash rl/wam_cl/run_cl.sh <name> $PWD/rl/wam_cl/routes_ctrl6.xml $PWD/rl/wam_cl/wam_cascade_agent.py
python3 report/make_stats_ctrl.py && python3 report/make_fig_ctrl.py
```

## Summary of reproduction commands
```bash
python3 rl/train_compare.py --algo ppo --seed 0 --steps 1500000 --reward_v 6 --mods occl,rlag   # → rl/runs_v6/ppo+occl+rlag_s0/
python3 rl/summary_ablation.py
python3 rl/diag_fail.py runs_v6/ppo+occl+rlag_s0                    # breakdown of failure causes in construction and closure
python3 scripts/load_kookmin_world.py && python3 rl/carla_rl_eval.py --policies base,ppo+occl+rlag_s0 --eps 5   # CARLA Kookmin University 3D closed loop
python3 scripts/p1_kookmin.py --out logs/p1k.csv && python3 scripts/p1_range_correction.py logs/p1k.csv
python3 scripts/p4_kookmin.py --out logs/p4k_garage --road garage --layouts 40
```

## What is not released
Raw driving bags and camera images (personal information: pedestrians, licence plates), the VWorld API key (injected through the `VWORLD_KEY` environment variable), and third-party checkpoints and documents.

## License
Source code: Apache License 2.0 (`LICENSE`). Map and experiment data (Hugging Face dataset): CC BY 4.0. Reinforcement learning checkpoints (Hugging Face model): Apache-2.0.
Parts of the map were made with reference to orthophotos and digital topographic maps of the Spatial Information Open Platform (VWorld) of the Ministry of Land, Infrastructure and Transport, Korea (source: VWorld, Spatial Information Open Platform (공간정보 오픈플랫폼 브이월드)).
Dependencies follow their own licenses: CARLA (MIT, assets CC-BY), Autoware (Apache-2.0), HiP-AD (license of the original repository, checkpoint not included), Stable-Baselines3 (MIT).
Absolute paths in the scripts have been replaced with `/home/user/...`; adjust them to your environment.
