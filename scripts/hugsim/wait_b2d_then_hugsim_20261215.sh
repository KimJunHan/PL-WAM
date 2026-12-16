#!/usr/bin/env bash
# 신규(2026-12-15): HUGSIM 을 Bench2Drive 뒤로(사용자 순서). 잠금을 미리 쥐지 않고 B2D 끝 표식을 기다린 뒤 실행기를 띄운다.
cd /home1/irteam/data-vol1/github/PseudoLanguage-WAM || exit 1
while [ ! -f results/b2d_pipeline_v4hs2/DONE ]; do sleep 60; done
exec python3 -I scripts/hugsim/run_hugsim_nusc.py --wpg 1 --timeout_min 120 --max_hours 12 --wait_file results/b2d_pipeline_v4hs2/DONE
