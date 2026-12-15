#!/usr/bin/env bash
# v4 체크포인트 선택·재확인 후 CARLA 종료
docker exec sv-sv-1 bash -ic 'cd /workspace/sv; python3 rl/pid_track/select_v4.py' 2>&1 | grep -v '^bash:'
bash ~/sv/rl/pid_track/carla_stop.sh; date
