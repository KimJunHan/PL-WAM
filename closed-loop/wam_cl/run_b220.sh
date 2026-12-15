#!/usr/bin/env bash
# B2D 220 경로 (공식 bench2drive220.xml) WAM 폐루프: 학생 LaQ-AD GRPO full_s0 + v2 병합 교사 fold A, 제어기만 바꿈.
#   cascade_b220     = 계층 제어(MPC 속도 + PP 조향·PID, 페달 역맵)
#   cascade_res_b220 = 위 + 잔차 PPO (rl/pid_track/runs/res_v2/best.zip, 6 경로 비교와 같은 정책)
#   작업자 1 개(GPU0 CARLA 8.3 GB / GPU1 교사 6.1 + 학생 2.2 GB — 둘째 작업자 VRAM 없음). 학생 20 Hz, 전처리 경량화(같은 DS 확인)만 켬.
#   평가기가 죽으면(CARLA 세그폴트 등) --resume 으로 이어 감(호스트 carla_watchdog.sh 2500:0 가 CARLA 재기동). 같은 진행에서 3 번 막히면 멈춤.
#   집계: python3 rl/wam_cl/b220_summary.py  (B2D tools/merge_route_json.py 와 같은 DS·SR 정의)
#   (sv 컨테이너) nohup bash rl/wam_cl/run_b220.sh [이름:정책 ...] > /tmp/run_b220.out 2>&1 &
source "$(dirname "${BASH_SOURCE[0]}")/../../scripts/gpu_power_guard.sh" || exit 1   # 전력 상한 확인
cd /workspace/sv
X=/workspace/sv/third_party/PseudoLanguage-WAM/bench2drive/leaderboard/data/bench2drive220.xml
[ -n "${WAIT_FILE:-}" ] && while [ ! -f "$WAIT_FILE" ]; do sleep 60; done
CFGS=("$@"); [ ${#CFGS[@]} -eq 0 ] && CFGS=("cascade_b220:" "cascade_res_b220:/workspace/sv/rl/pid_track/runs/res_v2/best.zip")
nrec() { python3 -c "import json,sys;print(len(json.load(open(sys.argv[1]))['_checkpoint']['records']))" "$1" 2>/dev/null || echo 0; }
for cfg in "${CFGS[@]}"; do
  N=${cfg%%:*}; POL=${cfg#*:}; prev=-1; stall=0
  for att in $(seq 1 400); do
    n=$(nrec rl/wam_cl/runs/$N/ckpt.json)
    echo "[$(date '+%F %T')] $N 시도 $att, 기록 $n/220"
    [ "$n" -ge 220 ] && break
    if [ "$n" = "$prev" ]; then stall=$((stall+1)); else stall=0; fi
    [ $stall -ge 3 ] && { echo "[$N] 같은 경로에서 3 번 막힘 — 멈춤"; break; }
    prev=$n
    [ -f rl/wam_cl/runs/$N/eval.log ] && cat rl/wam_cl/runs/$N/eval.log >> rl/wam_cl/runs/$N/eval_all.log
    WAM_RES_POLICY=$POL WAM_LITE_PRE=1 WAM_LITE_IO=1 \
      bash rl/wam_cl/run_cl.sh $N $X /workspace/sv/rl/wam_cl/wam_cascade_agent.py >> /tmp/$N.out 2>&1
    sleep 90                                              # CARLA 재기동 여유(watchdog 60 s)
  done
done
echo "[$(date '+%F %T')] 끝"
