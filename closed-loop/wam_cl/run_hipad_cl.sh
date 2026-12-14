#!/usr/bin/env bash
# HiP-AD 원본(B2D stage2 체크포인트, 모델 단독 + B2D PID) 폐쇄루프 — run_cl.sh 와 같은 호스트 CARLA·평가기(외부 서버판)로 같은 기계 비교용.
#   코드·설정·가중치 = /opt/HiP-AD (hipad_b2d_agent.py 원본), 평가기 = PseudoLanguage-WAM bench2drive(외부 CARLA 접속판, py3.10 호환).
#   (sv 컨테이너) bash rl/wam_cl/run_hipad_cl.sh <이름> <routes.xml 절대경로>
source "$(dirname "${BASH_SOURCE[0]}")/../../scripts/gpu_power_guard.sh" || exit 1   # 전력 상한 확인
set -u
NAME=${1:?이름}; ROUTES=${2:?routes}
R=/workspace/sv/third_party/PseudoLanguage-WAM; H=/opt/HiP-AD
PORT=${PORT:-2500}; TM_PORT=${TM_PORT:-8500}; GPU=${GPU:-1}; HOST=${CARLA_HOST_IP:-172.18.0.1}
OUT=/workspace/sv/rl/wam_cl/runs/$NAME; mkdir -p "$OUT/save"
export PYTHONPATH=$H:/workspace/sv/third_party/carla_pyapi:$R/bench2drive/leaderboard:$R/bench2drive/scenario_runner${PYTHONPATH:+:$PYTHONPATH}
export SCENARIO_RUNNER_ROOT=$R/bench2drive/scenario_runner LEADERBOARD_ROOT=$R/bench2drive/leaderboard CHALLENGE_TRACK_CODENAME=SENSORS
export IS_BENCH2DRIVE=True PLANNER_TYPE=traj OMP_NUM_THREADS=4
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU SAVE_PATH=$OUT/save ROUTES=$ROUTES
export CARLA_ROOT=/workspace/sv/third_party/carla_pyapi
cd $H
/opt/hipad-venv/bin/python $R/bench2drive/leaderboard/leaderboard/leaderboard_evaluator.py --routes="$ROUTES" --repetitions=1 --track=SENSORS \
    --checkpoint="$OUT/ckpt.json" --debug-checkpoint="$OUT/live.txt" --agent=$H/bench2drive/leaderboard/team_code/hipad_b2d_agent.py \
    --agent-config="$H/projects/configs/hipad_b2d_stage2.py+$H/ckpts/hipad_stage2.pth+$NAME" \
    --debug=0 --record= --resume=True --host=$HOST --port=$PORT --traffic-manager-port=$TM_PORT --gpu-rank=$GPU > "$OUT/eval.log" 2>&1
echo "[$(date '+%F %T')] 평가기 종료 rc=$?"
