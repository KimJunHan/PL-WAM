#!/usr/bin/env bash
# 개발 세트(기본 dev44 = 시나리오 종류마다 1 경로, make_dev44.py) 폐쇄루프 대기열. 평가기가 죽으면 --resume 로 이어 감, 3 번 막히면 멈춤.
#   설정 이름 → 실행:  hipad = HiP-AD 원본(run_hipad_cl.sh)
#                      safel_g4 = WAM + cascade + 안전 병합 + 출발 보조, 학생 4 Hz CUDA graph (6 경로 DS 86.7 설정)
#                      res3_g4 = safel_g4 + 잔차 PPO v3 (rl/pid_track/runs/res_v3/best.zip)
#                      guard2_g4 = safel_g4 + 앞차·교차 차량 제약(학생 검출; guard_g4 = 12-10 첫 판, 앞차만), res4_g4 = guard_g4 + 잔차 PPO v4
#                      guard3_g4 = 제약 + 재출발(FG.Restart) + 도착 시각 기준 교차 양보 (12-11)
#                      park_g4 = safel_g4 + 주차 칸 출발 회피 MPC, parkrl_g4 = 거기에 잔차 RL (12-12)
#                      byp_g4 = park_g4 + 정지물 비켜 가기 MPC(후진 포함), bypp_g4 = 거기에 잔차 RL (12-14)
#                      그 밖의 이름은 아래 case 에 추가.  결과 runs/<설정>_dev44, 집계: python3 rl/wam_cl/b220_summary.py --total 44 <이름...>
#   (sv 컨테이너) nohup bash rl/wam_cl/run_dev.sh hipad safel_g4 > /tmp/run_dev.out 2>&1 &
source "$(dirname "${BASH_SOURCE[0]}")/../../scripts/gpu_power_guard.sh" || exit 1   # 전력 상한 확인
cd /workspace/sv
X=${ROUTES_XML:-/workspace/sv/rl/wam_cl/routes_dev44.xml}; TAG=${TAG:-dev44}
TOT=$(grep -c '<route ' $X)
nrec() { python3 -c "import json,sys;print(len(json.load(open(sys.argv[1]))['_checkpoint']['records']))" "$1" 2>/dev/null || echo 0; }
for C in "$@"; do
  N=${C}_$TAG; prev=-1; stall=0
  for att in $(seq 1 100); do
    n=$(nrec rl/wam_cl/runs/$N/ckpt.json)
    echo "[$(date '+%F %T')] $N 시도 $att, 기록 $n/$TOT"
    [ "$n" -ge "$TOT" ] && break
    if [ "$n" = "$prev" ]; then stall=$((stall+1)); else stall=0; fi
    [ $stall -ge 3 ] && { echo "[$N] 같은 경로에서 3 번 막힘 — 멈춤"; break; }
    prev=$n
    [ -f rl/wam_cl/runs/$N/eval.log ] && cat rl/wam_cl/runs/$N/eval.log >> rl/wam_cl/runs/$N/eval_all.log
    case $C in
      hipad) bash rl/wam_cl/run_hipad_cl.sh $N $X ;;
      safel_g4) WAM_STUDENT_HZ=4 WAM_STUDENT_GRAPH=1 WAM_SAFE=1 WAM_SAFE_LAUNCH=1 WAM_LITE_PRE=1 WAM_LITE_IO=1 \
                  bash rl/wam_cl/run_cl.sh $N $X /workspace/sv/rl/wam_cl/wam_cascade_agent.py ;;
      res3_g4) WAM_RES_POLICY=${RES3:-/workspace/sv/rl/pid_track/runs/res_v3/best.zip} WAM_STUDENT_HZ=4 WAM_STUDENT_GRAPH=1 WAM_SAFE=1 WAM_SAFE_LAUNCH=1 \
                  WAM_LITE_PRE=1 WAM_LITE_IO=1 bash rl/wam_cl/run_cl.sh $N $X /workspace/sv/rl/wam_cl/wam_cascade_agent.py ;;
      park_g4|parkrl_g4) P=""; [ $C = parkrl_g4 ] && P=${PARK:-/workspace/sv/rl/park_out/runs/best.ts}
                  WAM_PARK=1 WAM_PARK_POLICY=$P WAM_DET=1 WAM_DET_LOG=1 WAM_STUDENT_HZ=4 WAM_STUDENT_GRAPH=1 WAM_SAFE=1 WAM_SAFE_LAUNCH=1 \
                  WAM_LITE_PRE=1 WAM_LITE_IO=1 bash rl/wam_cl/run_cl.sh $N $X /workspace/sv/rl/wam_cl/wam_cascade_agent.py ;;
      byp_g4|bypp_g4) P=""; [ $C = bypp_g4 ] && P=${BYP:-/workspace/sv/rl/park_out/runs/byp_best.ts}
                  WAM_BYPASS=1 WAM_BYPASS_POLICY=$P WAM_PARK=1 WAM_DET=1 WAM_DET_LOG=1 WAM_STUDENT_HZ=4 WAM_STUDENT_GRAPH=1 WAM_SAFE=1 WAM_SAFE_LAUNCH=1 \
                  WAM_LITE_PRE=1 WAM_LITE_IO=1 bash rl/wam_cl/run_cl.sh $N $X /workspace/sv/rl/wam_cl/wam_cascade_agent.py ;;
      guard3_g4) WAM_RESTART=1 WAM_DET=1 WAM_DET_LOG=1 WAM_GUARD=1 WAM_STUDENT_HZ=4 WAM_STUDENT_GRAPH=1 WAM_SAFE=1 WAM_SAFE_LAUNCH=1 \
                  WAM_LITE_PRE=1 WAM_LITE_IO=1 bash rl/wam_cl/run_cl.sh $N $X /workspace/sv/rl/wam_cl/wam_cascade_agent.py ;;
      guard2_g4|guard_g4) WAM_DET=1 WAM_DET_LOG=1 WAM_GUARD=1 WAM_STUDENT_HZ=4 WAM_STUDENT_GRAPH=1 WAM_SAFE=1 WAM_SAFE_LAUNCH=1 \
                  WAM_LITE_PRE=1 WAM_LITE_IO=1 bash rl/wam_cl/run_cl.sh $N $X /workspace/sv/rl/wam_cl/wam_cascade_agent.py ;;
      res4_g4) WAM_RES_POLICY=${RES4:-/workspace/sv/rl/pid_track/runs/res_v4/best.zip} WAM_DET=1 WAM_DET_LOG=1 WAM_GUARD=1 WAM_STUDENT_HZ=4 \
                  WAM_STUDENT_GRAPH=1 WAM_SAFE=1 WAM_SAFE_LAUNCH=1 WAM_LITE_PRE=1 WAM_LITE_IO=1 bash rl/wam_cl/run_cl.sh $N $X \
                  /workspace/sv/rl/wam_cl/wam_cascade_agent.py ;;
      *) echo "모르는 설정 $C"; break ;;
    esac >> /tmp/$N.out 2>&1
    sleep 90
  done
done
echo "[$(date '+%F %T')] 끝"
