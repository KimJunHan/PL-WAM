#!/usr/bin/env bash
# 신규(2026-12-15): 21일 발표용 장면 영상·절제 실험 대기열(사용자 순서: nuScenes → 발표용 → NAVSIM → Bench2Drive → HUGSIM → AlpaSim).
#   results/NUSC_EVAL_DONE 뒤 GPU 잠금을 쥐고 scripts/present/jobs/*.sh 를 이름 순서로 실행(작업 하나 = GPU 하나, 인자 $1 = GPU 번호, 동시에 4 개).
#   작업 하나는 JOB_H 시간, 전체는 MAX_H 시간까지만. 작업이 실패해도 다음으로 넘어가고, 끝나면 잠금을 놓고 results/PRESENTATION_DONE 을 쓴다(NAVSIM 이 이 표식을 기다린다).
#   작업 파일이 하나도 없으면 바로 표식을 써서 GPU 를 놀리지 않는다. 중지: touch results/present/STOP (새 작업을 시작하지 않고 표식을 쓴다).
set -u
cd /home1/irteam/data-vol1/github/PseudoLanguage-WAM || exit 1
R=${R:-results/present}; W=${W:-results/NUSC_EVAL_DONE}; D=${D:-results/PRESENTATION_DONE}; J=${J:-scripts/present/jobs}; L=${L:-results/.gpu_chain.lock}
MAX_H=${MAX_H:-16}; JOB_H=${JOB_H:-6}; POLL=${POLL:-10}; mkdir -p $R/logs $R/state
log(){ echo "[$(date '+%F %T')] $*" | tee -a $R/queue.log; }
exec 9>$R/.lock; flock -n 9 || { echo "이미 실행 중"; exit 1; }
trap 'for c in $(jobs -p); do kill $c 2>/dev/null; done' EXIT; trap 'exit 143' TERM INT
log "시작 pid $$ — $W 대기"
while [ ! -f $W ]; do sleep $POLL 9>&-; done
exec 8>$L; until flock -n 8; do sleep $POLL 9>&-; done; log "GPU 잠금 얻음"
END=$((SECONDS + MAX_H * 3600))
slot(){ local g=$1 f n left; for f in $J/*.sh; do [ -f "$f" ] || continue; n=$(basename $f .sh)
    [ -f $R/STOP ] && return; left=$((END - SECONDS)); [ $left -gt 60 ] || return
    [ -f $R/state/$n.ok ] && continue; mkdir $R/state/$n.run.$$ 2>/dev/null || continue
    log "GPU$g $n 시작"; [ $left -gt $((JOB_H * 3600)) ] && left=$((JOB_H * 3600))
    if CUDA_VISIBLE_DEVICES=$g timeout -k 60 $left bash $f $g > $R/logs/$n.log 2>&1; then date > $R/state/$n.ok; log "GPU$g $n 끝"; else log "[주의] GPU$g $n 실패($R/logs/$n.log)"; fi
  done; }
p=(); for g in 0 1 2 3; do slot $g 8>&- 9>&- & p+=($!); sleep 1; done; wait "${p[@]}"
exec 8>&-; date '+%F %T' > $D; log "끝 — $D"
