#!/usr/bin/env bash
# 신규(2026-12-16): 발표용 절제의 채점·영상·요약(CPU 전용, GPU 잠금과 무관 → NAVSIM 시작을 늦추지 않는다).
#   results/present/abl/<이름>/INFER_DONE 이 생기는 대로 채점(동시에 8 개, 하나 약 70 분). 끝: results/PRESENTATION_DONE 이 있고 남은 채점이 없을 때. 다시 실행하면 이어서 한다(다시 띄우기 전에 남은 채점 프로세스도 끝낼 것).
set -u
cd /home1/irteam/data-vol1/github/PseudoLanguage-WAM || exit 1
source /home1/irteam/data-vol1/hipad_env.sh >/dev/null 2>&1
export PYTHONPATH=. CUDA_VISIBLE_DEVICES="" TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=4
PY=/home1/irteam/data-vol1/anaconda3/envs/hipad_bw/bin/python; PV=/home1/irteam/data-vol1/envs/deck/bin/python
R=results/present; A=$R/abl; CFG=configs/nuscenes/dn_final/c2_final_v4hs2/test_seq.py; V=${VID:-/home1/irteam/data-vol1/presentation/videos/final}; mkdir -p $A $V $R/logs
EV=results/eval_hipad_nusc_c2final_v4hs2_stage3_sft_mcmc_s0_val
exec 9>$R/.post_lock; flock -n 9 || { echo "이미 실행 중"; exit 1; }
log(){ echo "[$(date '+%F %T')] $*" | tee -a $R/post.log; }
score(){ local d=$A/$1 ck; ck=$($PY -c "import json;print(json.load(open('$d/INFER_DONE'))['checkpoint'])")
  case $1 in flog_*) touch $d/SCORED; return 0;; esac
  [ -f $d/metrics_summary.json ] && [ -f $d/EVAL_OK ] || { $PY tools/present/ablate_nusc.py eval --variant ${V_OF[$1]:-$1} --ckpt $ck --out $d > $d/eval_$(date +%m%d_%H%M).log 2>&1 && touch $d/EVAL_OK || return 1; }
  $PY tools/eval_nusc_planning.py $CFG $d/results.pkl --out $d/planning_nusc.json > $d/planning.log 2>&1 || return 1
  $PY tools/teacher_v4hs2/summary_nusc_v4hs2.py --eval_dir $d --out $d/summary.json > $d/summary.log 2>&1 || return 1
  $PY tools/present/plan_ablation.py --dir $d --check $d/planning_nusc.json > $d/plan_ablation.log 2>&1 || return 1
  touch $d/SCORED; }
declare -A V_OF=()
vid(){ # vid <출력 이름> <장면> <설명> [추가 인자...]
  local o=$V/$1; [ -f $o.mp4 ] && return 0
  $PV tools/present/render_nusc_plwam.py --scene $2 --subtitle "$2 · $3" --out $o.mp4 --poster $o.png "${@:4}" > $R/logs/video_$1.log 2>&1 && log "영상 $1" || log "[주의] 영상 $1 실패($R/logs/video_$1.log)"; }
videos(){ local P="PL-WAM=$EV/results.pkl" N=$A/ref/scene_npz; [ -f $EV/results.pkl ] || return 0
  vid c1_scene-0553 scene-0553 "교차로 대기, 대형 트럭, 횡단보도 보행자" --pred "$P" &
  vid c3_scene-0103 scene-0103 "회전 차량 대기, 우측 보행자, 자전거" --pred "$P" &
  vid nusc_scene-0268 scene-0268 "공사 구간, 적색 신호 정지, 주차 차량" --pred "$P" &
  vid nusc_scene-0271 scene-0271 "주차 차량 추월, 주차 자전거" --pred "$P" &
  vid nusc_scene-0906 scene-0906 "비, 보행자·콘, 교차로 우회전" --pred "$P" &
  wait; }
videos2(){ [ -f $A/ref/INFER_DONE ] && [ -f $A/k_off/INFER_DONE ] || return 1
  vid c2_scene-0796 scene-0796 "추월 차량, 버스·트럭, 교차로 통과" --pred "장면 키 끔=$A/k_off/results.pkl" --pred "PL-WAM=$A/ref/results.pkl" --npz $A/ref/scene_npz
  vid c2_scene-0906 scene-0906 "비, 보행자·콘" --pred "장면 키 끔=$A/k_off/results.pkl" --pred "PL-WAM=$A/ref/results.pkl" --npz $A/ref/scene_npz; }
rm -f $R/geom.tried $A/*/SCORE_FAIL $A/*/.scoring.*      # 잠금을 얻었으므로 이전 실행의 표시만 지운다
log "시작 pid $$"; v1=0 v2=0
while :; do
  if [ $v1 = 0 ] && [ -f results/NUSC_EVAL_DONE ]; then (videos) 9>&- & v1=1; fi
  if [ $v1 = 1 ] && [ ! -f $R/geom_accuracy.json ] && [ ! -f $R/geom.tried ]; then touch $R/geom.tried
    ($PY tools/present/geom_accuracy.py --cache data/nuscenes/laq_cache_v4hs2 --tau_dir results/teacher_v4hs2/tau --results $EV/results.pkl --out $R/geom_accuracy.json > $R/logs/geom.log 2>&1 && log "기하 정확도 끝" || log "[주의] 기하 정확도 실패") 9>&- &
  fi
  if [ $v2 = 0 ] && [ -f $A/ref/INFER_DONE ] && [ -f $A/k_off/INFER_DONE ]; then (videos2) 9>&- & v2=1; fi
  pd=0; [ -f results/PRESENTATION_DONE ] && pd=1; left=0      # 끝 표시를 먼저 읽는다
  for d in $A/*/; do n=$(basename $d); [ -f $d/INFER_DONE ] && [ ! -f $d/SCORED ] && [ ! -f $d/SCORE_FAIL ] || continue; left=1
    [ -f $d/.scoring.$$ ] && continue
    [ $(ls $A/*/.scoring.$$ 2>/dev/null | wc -l) -lt 8 ] || break
    touch $d/.scoring.$$; (if score $n; then log "채점 $n 끝"; else touch $d/SCORE_FAIL; log "[주의] 채점 $n 실패($d)"; fi; rm -f $d/.scoring.$$; $PY tools/present/collect_present.py > /dev/null 2>&1) 9>&- &
  done
  if [ $pd = 1 ] && [ $left = 0 ]; then break; fi
  sleep 30 9>&-
done
wait; $PY tools/present/collect_present.py | tee -a $R/post.log; date > $R/POST_DONE; log "끝"
