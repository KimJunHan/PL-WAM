#!/usr/bin/env bash
# 신규(2026-12-15): NAVSIM 준비(CPU 전용, nice 10) — SFT 정답 → 정답 검사 → 헤드 정답 → LiDAR 센서 표적. 실패하면 멈춘다(끝난 단계는 건너뜀).
#   GPU 는 쓰지 않는다(nuScenes SFT·학습 우선). 출력 data/vla_teacher/v4h_navsim, 로그 results/navsim_prep/.
set -u
cd /home1/irteam/data-vol1/github/PseudoLanguage-WAM || exit 1
source /home1/irteam/data-vol1/hipad_env.sh >/dev/null 2>&1
export CUDA_VISIBLE_DEVICES="" PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
PY=/home1/irteam/data-vol1/anaconda3/envs/hipad_bw/bin/python; T=tools/teacher_v4h_navsim; R=results/navsim_prep; mkdir -p $R
step(){ local n=$1; shift; [ -f $R/$n.done ] && return 0
  echo "[$(date '+%F %T')] $n 시작"; nice -n 10 "$@" > $R/$n.log 2>&1 || { rc=$?; echo "[$(date '+%F %T')] $n 실패 rc=$rc"; exit 1; }
  touch $R/$n.done; echo "[$(date '+%F %T')] $n 끝"; }
step gt       $PY $T/gen_teacher_gt_v4_navsim.py --workers 24
step head_gt  $PY $T/build_head_gt_v4h_navsim.py --workers 24
step lidar    $PY $T/build_sensor_targets_navsim.py --workers 24
step sensor   $PY $T/sensor_targets_v4hs_navsim.py --jobs 24
echo "[$(date '+%F %T')] 전부 끝"; touch $R/ALL_DONE
