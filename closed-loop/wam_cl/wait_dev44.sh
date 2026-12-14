#!/usr/bin/env bash
# 사용: wait_dev44.sh <설정> — 그 설정의 dev44 가 끝나면(또는 대기열이 멈추면) 집계. 대기열 전체가 끝났으면 CARLA 종료
C=$1; n() { docker exec sv-sv-1 python3 -c "import json;print(len(json.load(open('/workspace/sv/rl/wam_cl/runs/${C}_dev44/ckpt.json'))['_checkpoint']['records']))" 2>/dev/null || echo 0; }
alive() { docker exec sv-sv-1 pgrep -f 'run_dev.sh res4_g4 guard2_g4' >/dev/null; }
while alive && [ "$(n)" -lt 44 ]; do sleep 60; done
date; docker exec sv-sv-1 cat /tmp/run_dev44.out | tail -8
docker exec sv-sv-1 bash -c 'cd /workspace/sv; python3 rl/wam_cl/b220_summary.py --total 44 hipad_dev44 safel_g4_dev44 res4_g4_dev44 guard2_g4_dev44'
alive || bash ~/sv/rl/pid_track/carla_stop.sh
