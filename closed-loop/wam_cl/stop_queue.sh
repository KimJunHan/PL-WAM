#!/usr/bin/env bash
# 평가 대기열만 멈춤(기록은 남아 같은 명령으로 이어 감). CARLA 는 그대로
docker exec sv-sv-1 bash -c 'pkill -f "wam_cl/run_de[v].sh"; sleep 1; pkill -f "wam_cl/run_c[l].sh"; pkill -9 -f "leaderboard_evaluato[r].py"; sleep 3; pkill -f "laq_teacher_serve[r]"; sleep 2; pgrep -af "run_de[v]|evaluato[r]|teacher_serve[r]" | cut -c1-120'
