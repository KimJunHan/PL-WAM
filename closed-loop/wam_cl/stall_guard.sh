#!/usr/bin/env bash
# dev44 대기열 감시: eval.log 가 20 분 넘게 안 바뀌면 걸린 평가기만 강제 종료 → run_dev.sh 가 --resume 로 이어 감 (12-11 05:53 CARLA 사망 후 4 시간 멈춤)
while docker exec sv-sv-1 pgrep -f 'run_dev.sh' >/dev/null; do
  L=$(ls -t ~/sv/rl/wam_cl/runs/*/eval.log | head -1); age=$(( $(date +%s) - $(stat -c %Y "$L") ))
  if [ $age -gt 1200 ]; then
    echo "$(date '+%F %T') $L ${age}s 동안 변화 없음 → 평가기 종료"
    docker exec sv-sv-1 pkill -9 -f 'leaderboard_evaluator[.]py'; sleep 600
  fi
  sleep 60
done
echo "$(date '+%F %T') 대기열 끝"
