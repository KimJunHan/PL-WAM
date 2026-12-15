#!/usr/bin/env bash
# 신규(2026-12-15): v4HS2 B2D 글 정답·머리 정답(CPU). 생성기 = tools/teacher_v4h_b2d/gen_teacher_gt_v4h_b2d.py(무수정), 끝나면 전수 검사. nice 15, 작업자 24.
set -eu
cd /home1/irteam/data-vol1/github/PseudoLanguage-WAM
source /home1/irteam/data-vol1/hipad_env.sh >/dev/null 2>&1
export CUDA_VISIBLE_DEVICES="" PYTHONPATH=. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
O=data/vla_teacher/v4h_b2d; mkdir -p $O
for s in val train; do
  [ -f $O/gen_stats_$s.json ] && [ "$(python -c "import json;print(json.load(open('$O/gen_stats_$s.json'))['limit'])")" = 0 ] && continue
  nice -n 15 python -W ignore tools/teacher_v4h_b2d/gen_teacher_gt_v4h_b2d.py --split $s --workers 24 --out_dir $O
done
nice -n 15 python -W ignore tools/teacher_v4h_b2d/check_teacher_gt_v4h_b2d.py --dir $O
echo "DONE $(date '+%F %T')"
