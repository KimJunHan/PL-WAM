#!/usr/bin/env bash
# 신규(2026-12-15): chain_v4hs2_20261214.sh 사본 — 서버 재시작 뒤 이어 가기용(원본은 다시 켜면 --resume 없이 처음부터 학습한다). 원본 체인이 살아 있으면 잠금 때문에 시작하지 않는다.
#   바뀐 것: (1) latest 가 있으면 첫 시도부터 --resume, (2) fold 별 GPU 를 GA/GB 로 지정(장수는 자동; 전역 accum 16 을 나누므로 1·2·4·8 장), (3) chain.pid 를 스스로 쓴다.
#   4 장: 그대로 실행. 8 장: GA=0,1,2,3 GB=4,5,6,7.  실행: setsid nohup bash 이 파일 >> results/teacher_v4hs2/logs/chain.log 2>&1 < /dev/null &
# 수정(2026-12-14): v4HS2 기하정보 언어 모델 자동 체인(새 서버). 특징 추출 끝 → 머리 사전 학습(A·B 병렬) → 다단계 SFT(fold 당 GPU 2장, 순수 fp32).
#   단계 구분은 시작 시점에 results/teacher_v4hs2/stage_plan.txt 를 읽는다(예: "2 2" = 2 에폭 + 2 에폭, 합 4 에폭 이상이어야 함).
#   실패 규칙: 기반 오류로 죽으면 latest 에서 한 번 자동 재개, 두 번째 실패면 멈춘다. 이 스크립트는 실행 중 고치지 않는다.
set -u
ROOT=/home1/irteam/data-vol1/github/PseudoLanguage-WAM; cd $ROOT
source /home1/irteam/data-vol1/hipad_env.sh
export PYTHONPATH=. OMP_NUM_THREADS=8 HIPAD_ALLOW_GPU0=1
R=results/teacher_v4hs2; L=$R/logs; F=data/vla_teacher/v4hs2_headfeats
T=/home1/irteam/data-vol1/hfprivate/nuscenes-v2-teacher
log(){ echo "[$(date '+%F %T')] $*"; }
die(){ log "[중단] $*"; touch $R/CHAIN_FAIL; exit 1; }
exec 9>$R/.chain.lock; flock -n 9 || { echo "다른 체인이 실행 중"; exit 1; }   # CHAIN_FAIL 을 만들지 않는다(실행 중인 체인·감시 스크립트에 영향 없게)
echo $$ > $R/chain.pid
GA=${GA:-0,1}; GB=${GB:-2,3}

# 1) 특징 추출 끝 대기(추출 프로세스 종료 + 파일 수 = 할 일 합)
need(){ grep -h "할 일" $L/feats_$1_?.log | sed -E 's/.*할 일 ([0-9]+).*/\1/' | awk '{s+=$1} END{print s}'; }
while pgrep -f "extract_feats_v4hs2.py --fold" >/dev/null; do sleep 120; done
for f in A B; do
  n=$(ls $F/fold$f/context | grep -c '\.pt$'); m=$(need $f)
  [ "$n" -ge "$m" ] || die "fold $f 특징 $n < $m (추출 실패 조각 확인)"
  log "fold $f 특징 $n / $m"
done

# 2) 머리 사전 학습 A(GPU0) · B(GPU1)
head_one(){ local f=$1 g=$2 o=$R/head_fold$1
  [ -f $o/best.pt ] && [ -f $o/final.pt ] && { log "머리 $f 이미 있음"; return 0; }
  CUDA_VISIBLE_DEVICES=$g python tools/teacher_v4hs2/train_head_v4hs2.py --fold $f --cache $F/fold$f --out $o > $L/head_$f.log 2>&1; }
log "머리 사전 학습 시작"
head_one A 0 & pa=$!; head_one B 1 & pb=$!
wait $pa || die "머리 A 실패($L/head_A.log)"; wait $pb || die "머리 B 실패($L/head_B.log)"
log "머리 사전 학습 끝: $(cat $R/head_foldA/best.json 2>/dev/null) / $(cat $R/head_foldB/best.json 2>/dev/null)"

# 3) 다단계 SFT
read -r -a EP < $R/stage_plan.txt || die "stage_plan.txt 없음"
tot=$(printf '%s\n' "${EP[@]}" | awk '{s+=$1} END{print s}')
awk -v t="$tot" 'BEGIN{exit !(t >= 4)}' || die "총 에폭 $tot < 4 (사용자 규칙)"
log "단계 계획: ${EP[*]} (합 $tot 에폭)"
sft_stage(){ local f=$1 gpus=$2 port=$3 k=$4 ep=$5 prev=$6 o=$R/sft_fold$1_s$4
  [ -f $o/final_ema/adapter_model.safetensors ] && { log "SFT $f 단계 $k 이미 끝"; return 0; }
  local extra=""; [ "$k" = 1 ] && extra="--head_init $R/head_fold$f/best.pt" || extra="--stage_from $prev"
  local try=0 res=""
  if [ -d $o ] && [ ! -f $o/latest/trainer_state.pt ] && ls -d $o/latest.tmp $o/latest.old >/dev/null 2>&1; then log "SFT $f 단계 $k: latest 교체 중 끊긴 흔적 — 손으로 복구 필요"; return 1; fi
  [ -f $o/latest/trainer_state.pt ] && { res="--resume"; log "SFT $f 단계 $k: latest 에서 이어서"; }
  while :; do
    CUDA_VISIBLE_DEVICES=$gpus python -m torch.distributed.run --nproc_per_node $(echo $gpus | tr "," "\n" | wc -l) --master_port $port \
      tools/teacher_v4hs2/run_sft_v4hs2b.py --fold $f --data_dir data/vla_teacher/v4 --special_tokens data/vla_teacher/v2/special_tokens.txt \
      --base $T/merged_fold${f}_qa --denoms_dir data/vla_teacher/v4hs2 --max_answer_tokens 1400 --batch 1 --accum 16 --epochs $ep \
      --adam_beta2 0.95 --system data --prev on --save_every 50 --out $o $extra $res >> $L/sft_${f}_s$k.log 2>&1 && return 0
    # 수정(2026-12-14): 독립 검토 — 실제 오류 문구(FloatingPointError: 비유한 …)에 맞춤, torchrun 요약이 길어 200줄
    grep -qE "비유한|FloatingPointError" <(tail -n 200 $L/sft_${f}_s$k.log) && { log "SFT $f 단계 $k: NaN/발산 → 멈춤"; return 1; }
    try=$((try + 1)); [ $try -ge 2 ] && return 1
    res=""; [ -f $o/latest/trainer_state.pt ] && res="--resume"   # latest 없으면 처음부터 한 번 더
    log "SFT $f 단계 $k 실패 → 한 번 다시(${res:-처음부터})"; sleep 60
  done; }
fold_chain(){ local f=$1 gpus=$2 port=$3 prev="" k=0
  for ep in "${EP[@]}"; do k=$((k + 1))
    log "SFT $f 단계 $k ($ep 에폭) 시작 GPU $gpus"
    sft_stage $f $gpus $port $k $ep "$prev" || { log "SFT $f 단계 $k 실패"; return 1; }
    prev=$R/sft_fold${f}_s$k/final; log "SFT $f 단계 $k 끝"
  done
  ln -sfn sft_fold${f}_s$k $R/sft_fold${f}_last; touch $R/SFT_${f}_DONE; }
fold_chain A $GA 29611 & pa=$!; fold_chain B $GB 29612 & pb=$!
wait $pa; ra=$?; wait $pb; rb=$?
[ $ra = 0 ] && [ $rb = 0 ] || die "SFT 실패 A=$ra B=$rb"
log "SFT 전부 끝 → 다음: 병합·v4HS2 캐시 추출(별도 스크립트)"; touch $R/SFT_DONE
