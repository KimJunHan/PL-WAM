#!/usr/bin/env bash
# 2026-12-18: Bench2Drive moves to another server in January, so HUGSIM now starts after NAVSIM scoring (results/NAVSIM_EVAL_DONE).
cd /home1/irteam/data-vol1/github/PseudoLanguage-WAM || exit 1
while [ ! -f results/NAVSIM_EVAL_DONE ]; do sleep 60; done
exec python3 -I scripts/hugsim/run_hugsim_nusc.py --wpg 1 --timeout_min 120 --max_hours 12 --wait_file results/NAVSIM_EVAL_DONE
