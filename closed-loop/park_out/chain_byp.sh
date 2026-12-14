#!/usr/bin/env bash
# 기준(park_g4) 비켜 가기 6 경로가 끝나면 byp_g4 를 돌리고 비교
W=/workspace/sv/rl/wam_cl
q() { docker exec sv-sv-1 pgrep -f 'run_de[v].sh' >/dev/null; }
while q; do sleep 60; done
docker exec -d sv-sv-1 bash -c "cd /workspace/sv; ROUTES_XML=$W/routes_byp6.xml TAG=byp6 bash rl/wam_cl/run_dev.sh byp_g4 > /tmp/run_byp6b.out 2>&1"
sleep 60; while q; do sleep 60; done
date; docker exec sv-sv-1 python3 $W/cmp_runs.py byp6 park_g4 byp_g4; grep -h '\[Bypass\]' ~/sv/rl/wam_cl/runs/byp_g4_byp6/eval*.log
