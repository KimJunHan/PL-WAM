#!/usr/bin/env bash
# 비교용 safel_g4 주차 4 경로가 끝나면 추적기 버전 park_g4 를 다시 돌리고 비교를 낸다
W=/workspace/sv/rl/wam_cl
q() { docker exec sv-sv-1 pgrep -f 'run_de[v].sh' >/dev/null; }
while q; do sleep 30; done
docker exec sv-sv-1 mv $W/runs/park_g4_park4 $W/runs/park_g4v2_park4
docker exec -d sv-sv-1 bash -c "cd /workspace/sv; ROUTES_XML=$W/routes_park4.xml TAG=park4 bash rl/wam_cl/run_dev.sh park_g4 > /tmp/run_park4b.out 2>&1"
sleep 20; setsid nohup bash ~/sv/rl/wam_cl/stall_guard.sh >> ~/sv/logs/stall_guard.log 2>&1 < /dev/null &
sleep 30; while q; do sleep 30; done
date; docker exec sv-sv-1 python3 $W/cmp_runs.py park4 safel_g4 park_g4v2 park_g4; grep -h ParkOut ~/sv/rl/wam_cl/runs/park_g4_park4/eval*.log
