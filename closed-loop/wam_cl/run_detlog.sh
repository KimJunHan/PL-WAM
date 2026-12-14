#!/usr/bin/env bash
# 검출 품질 진단(6 경로, 제어는 safel_g4 와 같음): 학생 검출 박스와 실제 차량 위치를 함께 기록
#   → runs/detlog_safel_g4_ctrl6/save/det_*.pkl   (sv 컨테이너) bash rl/wam_cl/run_detlog.sh
cd /workspace/sv
WAM_DET=1 WAM_DET_LOG=1 WAM_STUDENT_HZ=4 WAM_STUDENT_GRAPH=1 WAM_SAFE=1 WAM_SAFE_LAUNCH=1 WAM_LITE_PRE=1 WAM_LITE_IO=1 \
  bash rl/wam_cl/run_cl.sh detlog_safel_g4_ctrl6 /workspace/sv/rl/wam_cl/routes_ctrl6.xml /workspace/sv/rl/wam_cl/wam_cascade_agent.py > /tmp/detlog.out 2>&1
