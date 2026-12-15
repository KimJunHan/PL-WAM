# 신규(2026-12-15): 폐쇄 루프 공용 환경(source 로 읽음). CARLA 0.9.15 새 위치 + 저장소 leaderboard.
REPO=/home1/irteam/data-vol1/github/PseudoLanguage-WAM
source /home1/irteam/data-vol1/hipad_env.sh >/dev/null 2>&1
export CARLA_HOME=/home1/irteam/data-vol1/carla_0915 CARLA_ROOT=/home1/irteam/data-vol1/carla_0915/sim
B=$REPO/bench2drive
export PYTHONPATH=$CARLA_HOME/pyapi:$CARLA_ROOT/PythonAPI/carla:$B/leaderboard:$B/leaderboard/team_code:$B/scenario_runner:$REPO/closed-loop/b2d_plwam:$REPO
export SCENARIO_RUNNER_ROOT=$B/scenario_runner LEADERBOARD_ROOT=$B/leaderboard CHALLENGE_TRACK_CODENAME=SENSORS IS_BENCH2DRIVE=True PLANNER_TYPE=traj
export OPENBLAS_CORETYPE=SkylakeX TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} MKL_NUM_THREADS=${MKL_NUM_THREADS:-4} CUDA_DEVICE_ORDER=PCI_BUS_ID
# 주행 모델의 고정 순서 커널은 컴파일된 확장이 있을 때만 켠다(projects/mmdet3d_plugin/ops/daf_det, 2026-12-15 이 서버에서 컴파일됨)
if ls $REPO/projects/mmdet3d_plugin/ops/daf_det/deformable_aggregation_det_ext*.so >/dev/null 2>&1; then export HIPAD_DAF_DETERMINISTIC=1; else unset HIPAD_DAF_DETERMINISTIC; fi
export LAQ_TEACHER_BUILDER=vlm_online_b2d:build
PY=/home1/irteam/data-vol1/anaconda3/envs/hipad_bw/bin/python
export LD_LIBRARY_PATH=${LD_LIBRARY_PATH:+$LD_LIBRARY_PATH:}/home1/irteam/data-vol1/envs/vulkan_only   # Vulkan 로더(run_220.py 의 시작 전 검사용)
