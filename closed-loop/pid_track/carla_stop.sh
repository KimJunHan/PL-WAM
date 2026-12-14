#!/usr/bin/env bash
# 호스트에서 띄운 CARLA(watchdog 포함)를 모두 내린다. 유휴 CARLA 도 GPU 당 약 150 W 를 쓰므로 평가·학습이 끝나면 실행.
#   bash rl/pid_track/carla_stop.sh
for p in $(pgrep -f 'carla_watchdog\.sh [0-9]'); do
  [ "$p" != "$$" ] && [ "$(ps -o comm= -p "$p")" = bash ] && ps -o args= -p "$p" | grep -q '^bash [^ ]*carla_watchdog\.sh' && kill "$p"
done
sleep 1
pkill -KILL -x CarlaUE4-Linux- 2>/dev/null
sleep 3
pgrep -x CarlaUE4-Linux- > /dev/null && echo "CARLA 남아 있음" || echo "CARLA 종료됨"
