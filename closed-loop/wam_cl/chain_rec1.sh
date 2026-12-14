#!/bin/bash
# byp2 가 끝나면 교사 경량화 시험용 기록 주행 1 경로(24330, safel_g4): 학생 입력·출력(WAM_RECORD 400 호출) + 교사 기록(640×360).
cd ~/sv
until ! docker exec sv-sv-1 pgrep -f 'run_de[v].sh' >/dev/null; do sleep 60; done
sleep 60
docker exec -d sv-sv-1 bash -c "cd /workspace/sv; WAM_RECORD=/workspace/sv/data/wam_rec/rec1 WAM_RECORD_N=400 ROUTES_XML=/workspace/sv/rl/wam_cl/routes_rec1.xml TAG=rec1 bash rl/wam_cl/run_dev.sh safel_g4 > /tmp/run_rec1.out 2>&1"
echo "rec1 started $(date)"
