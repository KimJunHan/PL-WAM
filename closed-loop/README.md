# closed-loop — PL-WAM Bench2Drive closed-loop driving (2026-12-14)

This is closed-loop evaluation code for the PL-WAM student (HiP-AD based) and the LaQ-AD Qwen2-VL teacher on Bench2Drive (CARLA 0.9.15).

The control chain is:
1. The WAM plan (`plan_temp`/`plan_spat`) goes to the cascade controller: MPC → Pure Pursuit + PID.
2. That output is merged with safety rules: B2D PID shadow braking, launch assist, parking exit and obstacle bypass.

**Goal:** beat the original HiP-AD on DS and SR on B2D 220. **Not reached yet** (see the numbers below).

## Layout
| Folder | Contents |
|---|---|
| `wam_cl/` | Closed-loop agents (`wam_cascade_agent.py`, `wam_b2d_agent.py`), run scripts (`run_cl.sh`, `run_dev.sh`, `run_b220.sh`), the dev44 route set and tuning routes, comparison and diagnostic tools (`cmp_runs.py`, `*_trace.py`), the student CUDA graph and lightweighting (`student_graph.py`, `student_lite.py`), a tick recorder (`recorder.py`) and a student ablation tool (`student_ablate.py`) |
| `pid_track/` | Controllers (`controllers.py`: MPC/PP/PID), the B2D PID, the safety merge (`safe_merge.py`), the front guard, and the residual RL environment and training |
| `park_out/` | Obstacle tracker (`tracker.py`), collision-checked MPC (`avoid_mpc.py`), parking exit (`park_agent.py`), opposite-lane bypass of stopped obstacles (`bypass.py`, `bypass_agent.py`), the simulator environments (`park_env.py`, `bypass_env.py`) and ResFiT-style off-policy residual/decision RL (`train_resfit.py`, `val.py`) |
| `teacher_lite/` | Teacher speed-ups: a fast server (`laq_teacher_server_fast.py`: visual-feature reuse, CUDA graphs, constrained decoding, optional distillation dump), a context-only engine, quantization and token-reduction benchmarks, and the image-free text re-encoding test (`textonly_probe.py`) |
| `tests/` | Unit tests for the parking, bypass and controller code |

The paths assume the container layout `/workspace/sv/rl/<folder>` (hipad venv: torch 1.13; teacher venv: torch 2.5 + transformers 4.46). Checkpoints, run logs and recordings are not included.

### Usage examples
```bash
# Inside the sv container: dev44 (44 routes) with one config
bash rl/wam_cl/run_dev.sh safel_g4
# Another route set
ROUTES_XML=/workspace/sv/rl/wam_cl/routes_byp6.xml TAG=byp6 bash rl/wam_cl/run_dev.sh byp_g4
# Compare runs
python3 rl/wam_cl/cmp_runs.py dev44 safel_g4 byp_g4
# Bypass simulator check (400 scenes)
cd rl/park_out && RL_ENV=bypass_env python val.py 5000-5400 base
```

## Current numbers (honest)
| Item | HiP-AD | PL-WAM best (`safel_g4`) |
|---|---|---|
| dev44 DS / SR | **87.22 / 72.73 %** | 78.31 / 56.82 % |

- **dev44 losses:** on 6 of the routes, HiP-AD scores 100 and we time out because of a "stop" plan behind a stopped obstacle. The fix is the obstacle bypass (`byp_g4`, `WAM_BYPASS=1`). It triggers after a 12 s stop when a never-moved obstacle is in our lane. The MPC then goes around it through the opposite lane, with an oncoming-car gate, a road-edge bound, reversing out of deadlocks, and handing control back to WAM when it finds no path.
- **Bypass, 6 real routes (`routes_byp6.xml`):**
  - DS / SR: `park_g4` 80.46 / 66.7 % vs `byp_g4` 80.18 / 66.7 %. Route 25896 went from 60 to 100, but 2643 went from 100 to 59 (the car held 75 s with no path). The no-path fix is being re-run.
  - Simulator success: 49 % before the fixes, 74–75 % after.
  - These 6 routes are outside dev44 but **inside B2D 220**. To avoid tuning on the final benchmark, tuning will move to the training and validation routes.
- **Residual / decision RL:** five attempts (parking ×3, bypass residual, bypass wait/go/reverse decision) gave **no gain** over the rule + MPC (bypass decision RL: 75.0 % vs 75.0 %), so none of them is used for driving.

### Compute (3080 Ti, GPU capped at 200 W / 1400 MHz)
| Item | Time |
|---|---|
| Student (CUDA graph) | about 16 ms per tick on average (76 ms per call at 4 Hz) |
| Controller | 1–2 ms per tick |
| Teacher, one call (generation 4.4 s) | 4.9 s |
| Teacher, per-tick average | about 403 ms |

- **Target:** teacher + student within 50 ms.
- **Ruled out:**
  - Generation cannot fit: decoding alone takes ≥ 1.1 s.
  - An asynchronous (stale) teacher lowers DS (ctrl6: 80 → 63–69).
- **Under test: image-free text re-encoding.**
  - With the fixed 766-token prefix in the KV cache, only 609 tokens remain per call, through 18 layers.
  - The answer tokens reach cosine 0.92–0.97 against the real teacher. For comparison, the teacher's own batch noise gives 0.97.
  - Next steps: measure the effect on the student plan (`student_ablate.py`) and the GPU time.
