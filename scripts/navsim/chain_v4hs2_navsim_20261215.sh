#!/usr/bin/env bash
# 신규(2026-12-15, 준비만 — 사용자 승인 뒤에만 실행): v4HS2 NAVSIM 비전-언어 모델 학습 체인. 본 = scripts/teacher_v4hs2/chain_v4hs2_20261214.sh, scripts/nusc_pipeline/post_sft_20261215_s1g4.sh.
#   실행: nohup bash scripts/navsim/chain_v4hs2_navsim_20261215.sh > /dev/null 2>&1 &
#   단계(표식 $R/markers/<단계>.done, 있으면 건너뜀. 다시 실행하면 이어서):
#     targets  센서 정답 LiDAR·보정값·분모·캐시 입력(CPU, 없을 때만) + SFT 자료 검사
#     da       Depth-Anything 깊이(GPU, 조각 이어 하기) → da_dmin/da_dmed/src(CPU) → targets_train.json
#     feats    출발 병합 모델 20 층 특징, fold 마다 자기 학습·보류 표본(GPU)
#     head     머리 사전 학습 12,000 갱신 A·B(GPU 1 장씩)
#     sft      fold 당 GPU 2 장, 단계 계획 $R/stage_plan.txt(기본 "2 2" 에폭)
#     merge    fp32 병합 + 검산(CPU)
#     cache    보류(τ) + navtest + navhard + navtrain, GPU 4 장 × PPG 프로세스
#     check    캐시 전수 검사 + 교사별 색인 합치기(CPU)
#     tau      fold 별 τ(CPU)
#   시작 조건: WAIT_FILE(기본 results/NUSC_EVAL_DONE = nuScenes 파이프라인 끝)이 있을 때까지 대기 — nuScenes 단계 사이 잠깐 빈 GPU 를 가로채지 않게.
#     WAIT_FILE="" 면 기다리지 않는다. 그 뒤 GPU 단계마다 빈 메모리 ≥ NEED_MB 를 기다린다.
#   중지: touch $R/STOP(새 단계·새 작업을 시작하지 않음). 실패: $R/FAIL(이유) 후 종료 — 원인을 고친 뒤 FAIL 을 지우고 다시 실행.
#   SFT 는 기반 오류면 latest 에서 한 번 자동 재개, 비유한(NaN)이면 다시 하지 않고 멈춘다. 실행 중 이 파일을 고치지 않는다.
#   설정(환경 변수): GPUS=0,1,2,3  NO_GRAD_CKPT=0|1  SPLITS="navtest navhard navtrain"  PPG=2  WORKERS=4
set -u
ROOT=/home1/irteam/data-vol1/github/PseudoLanguage-WAM; cd $ROOT || exit 1
source /home1/irteam/data-vol1/hipad_env.sh >/dev/null 2>&1
export PYTHONPATH=. CUDA_DEVICE_ORDER=PCI_BUS_ID TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8 HIPAD_ALLOW_GPU0=1
unset V4HS2_NAV_TGT_DIR V4HS2_TGT_DIR
PY=/home1/irteam/data-vol1/anaconda3/envs/hipad_bw/bin/python; C=tools/teacher_v4hs2_navsim
R=results/teacher_v4hs2_navsim; LG=$R/logs; MK=$R/markers; T=data/vla_teacher/v4hs2_navsim; F=data/vla_teacher/v4hs2_navsim_headfeats
BASE=results/vla_teacher/navsim_merged_fold; CR=data/navsim
IFS=, read -r -a GP <<< "${GPUS:-0,1,2,3}"; NG=${#GP[@]}
NO_GRAD_CKPT=${NO_GRAD_CKPT:-0}; SPLITS=${SPLITS:-"navtest navhard navtrain"}; PPG=${PPG:-2}; WORKERS=${WORKERS:-4}
NEED_MB=${NEED_MB:-100000}; WAIT_FILE=${WAIT_FILE-results/NUSC_EVAL_DONE}; HOLDOUT_EVERY=2000   # 에폭(2,892·2,937) 중간 한 번 + 에폭 끝. 1450 은 에폭 끝 직전·직후와 겹쳐 같은 평가를 여섯 번 더 했다
mkdir -p $LG $MK
log(){ echo "[$(date '+%F %T')] $*" | tee -a $R/chain.log; }
die(){ log "[중단] $*"; echo "$(date '+%F %T') $*" > $R/FAIL; exit 1; }
done_(){ [ -f $MK/$1.done ]; }
mark(){ date '+%F %T' > $MK/$1.done; log "== $1 끝"; }
stopchk(){ [ -f $R/STOP ] && { log "STOP — 새 단계를 시작하지 않고 종료"; exit 3; }; return 0; }
exec 9>$R/.lock; flock -n 9 || { echo "이미 실행 중"; exit 1; }
killtree(){ local c; for c in $(pgrep -P $1 2>/dev/null); do killtree $c; done; kill $1 2>/dev/null; }
cleanup(){ local j; for j in $(jobs -p); do killtree $j; done; }
trap cleanup EXIT; trap 'exit 143' TERM INT
[ -f $R/FAIL ] && { echo "FAIL 있음 — 원인을 고친 뒤 지우고 다시 실행: $(cat $R/FAIL)"; exit 1; }
[ $NG = 4 ] || die "GPU 4 장 구성만 지원(GPUS=${GPUS:-})"
[ -f $R/stage_plan.txt ] || echo "2 2" > $R/stage_plan.txt
echo $$ > $R/chain.pid; log "시작 pid $$ GPU ${GP[*]} NO_GRAD_CKPT=$NO_GRAD_CKPT 캐시 [$SPLITS]"
wait_gpus(){ local t0=0 ok g; while :; do ok=1; for g in "${GP[@]}"; do
      [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i $g)" -ge $NEED_MB ] || ok=0; done
    [ $ok = 1 ] && return 0; stopchk
    [ $(( $(date +%s) - t0 )) -ge 1800 ] && { log "GPU 대기(빈 메모리 ≥ $NEED_MB MiB)"; t0=$(date +%s); }; sleep 60; done; }

# 작업 대기열: queue <이름> <GPU 당 프로세스> <작업...>; 작업 하나 = run_<이름> <gpu> <작업>. 끝난 작업은 건너뛰고, 하나라도 실패하면 새 작업을 시작하지 않는다.
#   청구·실패 표식은 실행(pid)마다 새 폴더에 둔다 → 지난 실행 것을 지울 필요가 없다.
queue(){ local n=$1 ppg=$2 q=$R/queue_$1 s p rc=0 pids=(); shift 2; local J=("$@") c; c=$q/run_$$_$(date +%s); mkdir -p $c
  slot(){ local g=$1 j; for j in "${J[@]}"; do
      [ -f $q/$j.done ] && continue; ls $c/*.failed >/dev/null 2>&1 && return 1; [ -f $R/STOP ] && return 3
      mkdir $c/$j.claim 2>/dev/null || continue
      if run_$n $g $j >> $LG/$n.$j.log 2>&1; then touch $q/$j.done; else touch $c/$j.failed; return 1; fi; done; }
  for s in $(seq 0 $((NG * ppg - 1))); do slot ${GP[$((s % NG))]} & pids+=($!); sleep 5; done
  for p in "${pids[@]}"; do wait $p || rc=1; done
  stopchk; [ $rc = 0 ] || die "$n 작업 실패: $(cd $c && ls *.failed 2>/dev/null | tr '\n' ' ')(로그 $LG/$n.*.log)"
  for s in "${J[@]}"; do [ -f $q/$s.done ] || die "$n 미완료 $s"; done; }

# ---- 1) CPU 정답
if ! done_ targets; then
  stopchk
  [ -f $T/frame_meta_navhard.pkl ] && [ -f $T/denoms_foldB.json ] || CUDA_VISIBLE_DEVICES="" $PY $C/targets_v4hs2_navsim.py --meta --denoms > $LG/targets.log 2>&1 || die "보정값·분모 실패($LG/targets.log)"
  [ -f $T/targets_lidar.json ] || CUDA_VISIBLE_DEVICES="" $PY $C/targets_v4hs2_navsim.py --lidar >> $LG/targets.log 2>&1 || die "LiDAR 정답 실패($LG/targets.log)"
  [ -f $T/cache_inputs/stats.json ] || CUDA_VISIBLE_DEVICES="" $PY $C/make_cache_inputs.py >> $LG/targets.log 2>&1 || die "캐시 입력 실패($LG/targets.log)"
  for f in A B; do CUDA_VISIBLE_DEVICES="" $PY $C/run_sft_v4hs2_navsim.py --fold $f --navsim_sft_dir data/vla_teacher/v4h_navsim/sft --base $BASE${f}_qa --max_answer_tokens 1400 \
    --batch 1 --accum 16 --epochs 2 --adam_beta2 0.95 --system data --prev on --out $R/sft_fold${f}_s1 --dry_run >> $LG/targets.log 2>&1 || die "SFT 자료 검사 $f 실패($LG/targets.log)"; done
  mark targets
fi
if [ -n "$WAIT_FILE" ]; then while [ ! -f "$WAIT_FILE" ]; do stopchk; sleep 300; done; log "$WAIT_FILE 확인"; fi
# 데이터셋 체인끼리 GPU 4 장을 한 번에 하나만 쓴다(B2D 체인도 같은 잠금). 이 프로세스가 끝나면 풀린다.
exec 8>results/.gpu_chain.lock; until flock -n 8; do stopchk; log "다른 체인이 GPU 잠금을 쥐고 있음 → 대기"; sleep 300; done; log "GPU 잠금 얻음"

# ---- 2) DA
run_da(){ CUDA_VISIBLE_DEVICES=$1 $PY $C/da_navsim.py --part $2/4; }
if ! done_ da; then
  stopchk; wait_gpus; log "DA 시작"; queue da 1 0 1 2 3
  [ -f $T/targets_train.json ] || CUDA_VISIBLE_DEVICES="" $PY $C/targets_v4hs2_navsim.py --da --jobs 32 > $LG/da_cells.log 2>&1 || die "DA 칸 정답 실패($LG/da_cells.log)"
  mark da
fi

# ---- 3) 특징
run_feats(){ local f=${2%%_*} k=${2##*_}; CUDA_VISIBLE_DEVICES=$1 $PY $C/extract_feats_navsim.py --fold $f --model_fp32 $BASE${f}_qa --out $F/fold$f --shard $k/8 --workers $WORKERS; }
if ! done_ feats; then
  stopchk; wait_gpus; log "특징 추출 시작"; queue feats $PPG {A,B}_{0,1,2,3,4,5,6,7}; mark feats
fi

# ---- 4) 머리 사전 학습
run_head(){ [ -f $R/head_fold$2/final.pt ] || CUDA_VISIBLE_DEVICES=$1 $PY $C/train_head_v4hs2_navsim.py --fold $2 --cache $F/fold$2 --out $R/head_fold$2; }
if ! done_ head; then
  stopchk; wait_gpus; log "머리 사전 학습 시작"; queue head 1 A B; mark head
  log "머리: A $(cut -c1-60 $R/head_foldA/best.json) / B $(cut -c1-60 $R/head_foldB/best.json)"
fi

# ---- 5) SFT
sft_stage(){ local f=$1 gpus=$2 port=$3 k=$4 ep=$5 prev=$6 o=$R/sft_fold$1_s$4 l=$LG/sft_$1_s$4.log try=0 res="" from x
  [ -f $o/final_ema/adapter_model.safetensors ] && { log "SFT $f 단계 $k 이미 끝"; return 0; }
  if [ $k = 1 ]; then x=(--head_init $R/head_fold$f/best.pt); else x=(--stage_from $prev); fi
  [ $NO_GRAD_CKPT = 1 ] && x+=(--no_grad_ckpt --max_vram_gb 130)
  [ -f $o/latest/trainer_state.pt ] && res="--resume"
  while :; do
    touch $l; from=$(( $(wc -l < $l) + 1 )); log "SFT $f 단계 $k ($ep 에폭) GPU $gpus ${res:-새로}"
    CUDA_VISIBLE_DEVICES=$gpus $PY -m torch.distributed.run --nproc_per_node 2 --master_port $port $C/run_sft_v4hs2_navsim.py --fold $f \
      --navsim_sft_dir data/vla_teacher/v4h_navsim/sft --base $BASE${f}_qa --max_answer_tokens 1400 --batch 1 --accum 16 --epochs $ep --adam_beta2 0.95 \
      --system data --prev on --save_every 50 --holdout_every $HOLDOUT_EVERY --out $o "${x[@]}" $res >> $l 2>&1 && return 0
    grep -qE "비유한|FloatingPointError" <(tail -n +$from $l) && { log "SFT $f 단계 $k: 비유한 → 멈춤($l)"; return 1; }
    try=$((try + 1)); [ $try -ge 2 ] && return 1; [ -f $R/STOP ] && return 3
    res=""; [ -f $o/latest/trainer_state.pt ] && res="--resume"; log "SFT $f 단계 $k 실패 → 60 s 뒤 한 번 다시"; sleep 60
  done; }
fold_chain(){ local f=$1 gpus=$2 port=$3 prev="" k=0 ep
  for ep in "${EP[@]}"; do k=$((k + 1)); [ -f $R/STOP ] && return 3
    sft_stage $f $gpus $port $k $ep "$prev" || return 1
    prev=$R/sft_fold${f}_s$k/final; log "SFT $f 단계 $k 끝"; done
  ln -sfn sft_fold${f}_s$k $R/sft_fold${f}_last; }
if ! done_ sft; then
  stopchk; read -r -a EP < $R/stage_plan.txt; wait_gpus; log "SFT 단계 계획 ${EP[*]}"
  fold_chain A ${GP[0]},${GP[1]} 29711 & pa=$!; fold_chain B ${GP[2]},${GP[3]} 29712 & pb=$!
  wait $pa; ra=$?; wait $pb; rb=$?
  [ $ra = 0 ] && [ $rb = 0 ] || { stopchk; die "SFT 실패 A=$ra B=$rb($LG/sft_*.log)"; }
  mark sft
fi

# ---- 6) 병합 + 검산
merge_one(){ local f=$1 a=$R/sft_fold$1_last/final_ema o=$R/merged_fold$1_fp32 t
  if [ ! -f $o/config.json ]; then t=$o.tmp_$(date +%s); $PY tools/vla_teacher_v3/merge_v3.py --adapter $a --out $t --dtype fp32 && mv $t $o || return 1; fi
  $PY tools/teacher_v4hs2/verify_merge_v4hs2.py --adapter $a --merged $o; }
if ! done_ merge; then
  stopchk; log "병합"; for f in A B; do CUDA_VISIBLE_DEVICES="" merge_one $f > $LG/merge_$f.log 2>&1 || die "병합·검산 $f 실패($LG/merge_$f.log)"; done; mark merge
fi

# ---- 7) 캐시
run_cache(){ local s f k n root; IFS=_ read -r s f k n <<< "$2"
  case $s in holdout) root=$CR/laq_cache_v4hs2_holdout;; navhard) root=$CR/laq_cache_v4hs2_navhard;; *) root=$CR/laq_cache_v4hs2;; esac
  CUDA_VISIBLE_DEVICES=$1 $PY $C/extract_cache_navsim.py --teacher $f --split $s --model_fp32 $R/merged_fold${f}_fp32 --head $R/sft_fold${f}_last/final_ema/reghead.pt \
    --out_root $root --shard $k/$n --workers $WORKERS; }
SK=$(echo $SPLITS | tr ' ' '\n' | sort | paste -sd-)   # 완료 표식에 구간 이름을 넣는다 → SPLITS 를 바꿔 다시 돌리면 새 구간만 만든다(끝난 작업은 queue 표식으로 건너뜀)
if ! done_ cache_$SK; then
  stopchk; wait_gpus; J=(holdout_A_0_1 holdout_B_0_1)
  for s in $SPLITS; do n=2; [ $s = navtrain ] && n=16; for k in $(seq 0 $((n - 1))); do J+=(${s}_A_${k}_$n ${s}_B_${k}_$n); done; done
  log "캐시 작업 ${#J[@]} 개"; queue cache $PPG "${J[@]}"; mark cache_$SK
fi

# ---- 8) 검사·색인, 9) τ
if ! done_ check_$SK; then
  stopchk; main=""; : > $LG/check.log; for s in $SPLITS; do [ $s = navhard ] || main="$main $s"; done
  if [ -n "$main" ]; then CUDA_VISIBLE_DEVICES="" $PY $C/check_cache_navsim.py --root $CR/laq_cache_v4hs2 --splits $main --jobs 32 --out $R/cache_check.json >> $LG/check.log 2>&1 || die "캐시 검사 실패($LG/check.log)"; fi
  if [[ " $SPLITS " == *" navhard "* ]]; then CUDA_VISIBLE_DEVICES="" $PY $C/check_cache_navsim.py --root $CR/laq_cache_v4hs2_navhard --splits navhard --jobs 32 --out $R/cache_check_navhard.json >> $LG/check.log 2>&1 || die "navhard 캐시 검사 실패($LG/check.log)"; fi
  log "$(grep -h OK $LG/check.log | tr '\n' ' ')"; mark check_$SK
fi
if ! done_ tau; then
  stopchk; for f in A B; do CUDA_VISIBLE_DEVICES="" $PY $C/tau_navsim.py --root $CR/laq_cache_v4hs2_holdout --fold $f --out $R/tau > $LG/tau_$f.log 2>&1 || die "τ $f 실패($LG/tau_$f.log)"; log "$(tail -1 $LG/tau_$f.log)"; done; mark tau
fi
touch $R/DONE; log "전부 끝"
