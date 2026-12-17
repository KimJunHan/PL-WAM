#!/usr/bin/env bash
# 2026-12-18: copy of post_sft_20261215_s1g4.sh for the 12-18 deadline. Differences: stage 2 and MCMC fine-tuning run on 4 GPUs
#   (stage2_train_ddp4.py 5,860 iterations, sft_mcmc_ddp4.py 1,172 iterations; same effective batch 48 and optimizer steps), and a training run that stops
#   because storage cannot be written waits until a 10 GB test write succeeds and resumes from latest (up to 6 times) instead of ending the pipeline.
#   Markers and folders are shared with the original, so it continues from the first unfinished stage.
# 사본(2026-12-15, 준비만 — 사용자 승인 뒤에만 실행): post_sft_20261215.sh 와 같고 1 단계만 GPU 4 장(stage1_train_ddp4.py, 4×12=48, WD1 …_ddp4). 표식·로그 폴더 공유(이어 실행).
# 신규(2026-12-14): v4HS2 SFT 뒤 nuScenes 자동 파이프라인(사용자: "기존 18일 학습일정에 안밀리게 진행해라"). 실행 중 고치지 않는다(고칠 땐 STOP → 끝난 뒤 사본).
#   시작 조건: results/teacher_v4hs2/SFT_DONE(체인 chain_v4hs2_20261214.sh 끝 표식) ∧ CHAIN_FAIL 없음. 체인은 건드리지 않는다.
#   단계(표식 results/nusc_pipeline/markers/<단계>.done — 있으면 건너뜀, 다시 실행하면 이어서):
#     merge     fold 별 fp32 병합 W_0 + (α/r)BA(merge_v3.py, CPU) + 검산(verify_merge_v4hs2.py)  → results/teacher_v4hs2/merged_fold{A,B}_fp32
#     preflight 주행 모델 사전 점검(가짜 캐시, 실제 config·도구 짧게; GPU) — merge 와 동시. 실패해도 캐시는 계속, 1 단계 전에 멈춤
#     cache     v4HS2 캐시(20 층 접두 순전파, 2-fold 교차 배정) train+val 34,149 + τ 용 보류 장면 — GPU 4 장 × 2 프로세스, 작업 대기열
#     check     캐시 무결성(개수·모양·dtype·유한성·교차 배정·meta, 전부 열어 봄) + 교사별 색인 합치기(finalize_cache_v4hs_A.py)
#     tau       fold 별 τ(보류 장면 F1@2 m 최대) → results/teacher_v4hs2/tau
#     geom      교사 기하 사전 재구성(CPU, geom_v4hs2.sh) → results/nusc_pipeline/geom
#     stage1    1 단계 처음부터(58,533 회, 배치 4 × 12 = 48, GPU G1) → EMA → results/hipad_nusc_c2final_v4hs2_stage1_final_ema.pth
#     stage2    2 단계(ddp2, 17,580 회) → EMA → ..._stage2_final_ema.pth
#     mcmc      train 전체 덤프 → MCMC 정답(v2.3, 기존 인자) → MCMC 정답 미세조정(7,032 회) → EMA
#     eval      val 1 회(순차 규약 test_seq, 결정적 커널): 검출 mAP·NDS, 지도 mAP, 추적 AMOTA, 모션 minADE, 계획 L2·충돌 → 요약
#     hf        HF kimjunhan/PL-WAM-v4hs2 에 주행 모델 체크포인트·평가 결과 업로드(캐시·병합본은 hf_sync_v4hs2.py 가 이미 계속 올림)
#   끝: results/backup_paths_20261218.txt(단계마다 덧붙임) + results/NUSC_EVAL_DONE. 실패: results/nusc_pipeline/PIPE_FAIL(이유) 후 종료.
#   중지: results/nusc_pipeline/STOP(새 단계를 시작하지 않음). 로그 results/nusc_pipeline/{pipeline.log,logs/}.
set -u
ROOT=/home1/irteam/data-vol1/github/PseudoLanguage-WAM; cd $ROOT || exit 1
source /home1/irteam/data-vol1/hipad_env.sh >/dev/null 2>&1
export PYTHONPATH=. CUDA_DEVICE_ORDER=PCI_BUS_ID PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 HIPAD_ALLOW_GPU0=1
PYB=/home1/irteam/data-vol1/anaconda3/envs/hipad_bw/bin; PY=$PYB/python
P=results/nusc_pipeline; LG=$P/logs; MK=$P/markers; mkdir -p $LG $MK
TV=results/teacher_v4hs2; T=/home1/irteam/data-vol1/hfprivate/nuscenes-v2-teacher
CACHE=data/nuscenes/laq_cache_v4hs2; HOLD=data/nuscenes/laq_cache_v4hs2_holdout; NSH=19   # 작업 수 2 + 2×19 = 40 = 슬롯 8 × 5 바퀴(마지막 바퀴에 빈 슬롯이 없게)
D=configs/nuscenes/dn_final/c2_final_v4hs2; TEST=$D/test_seq.py
G1=${G1:-0,1,2,3}; G2=${G2:-0,1,2,3}; GS=${GS:-1}                      # 1 단계 ddp4(4×12=48, 사용자 승인 시) · 2 단계 ddp2 · 단일 GPU 단계
WD1=results/hipad_nusc_c2final_v4hs2_stage1_ddp4; IT1=58533; FIN1=results/hipad_nusc_c2final_v4hs2_stage1_final_ema.pth
WD2=results/hipad_nusc_c2final_v4hs2_stage2_ddp4; IT2=5860; FIN2=results/hipad_nusc_c2final_v4hs2_stage2_final_ema.pth
WD3=results/hipad_nusc_c2final_v4hs2_stage3_sft_mcmc_ddp4_s0; IT3=1172; OLD3=results/hipad_nusc_c2final_v4hs2_stage3_sft_mcmc_s0; TGT=results/mcmc_sft/c2final_v4hs2_v23
DUMP=results/hipad_nusc_c2final_v4hs2_stage2_ema_plan_scorer/dump_train
EV=results/eval_hipad_nusc_c2final_v4hs2_stage3_sft_mcmc_s0_val
BK=results/backup_paths_20261218.txt
LOG=$P/pipeline.log
log(){ echo "[$(date '+%F %T')] $*" | tee -a $LOG; }
die(){ log "[중단] $*"; echo "$(date '+%F %T') $*" > $P/PIPE_FAIL; exit 1; }
done_(){ [ -f $MK/$1.done ]; }
mark(){ date '+%F %T' > $MK/$1.done; log "== $1 끝"; }
stopchk(){ [ -f $P/STOP ] && { log "STOP 표식 — 새 단계를 시작하지 않고 종료"; exit 3; }; return 0; }
bk(){ local p; for p in "$@"; do [ -e "$p" ] || continue; grep -qxF "$p" $BK 2>/dev/null || echo "$p" >> $BK; done; }
exec 9>$P/.lock; flock -n 9 || { echo "이미 실행 중"; exit 1; }
# 수정(2026-12-14): 검토 1 — 끝·실패 때 배경 작업의 자식(추출기·병합 python, sleep)까지 남기지 않는다: 프로세스 트리를 아래에서부터 끈다.
killtree(){ local c; for c in $(pgrep -P $1 2>/dev/null); do killtree $c; done; kill $1 2>/dev/null; }
cleanup(){ local j; for j in $(jobs -p); do killtree $j; done; }
trap cleanup EXIT
[ -f $P/PIPE_FAIL ] && { echo "PIPE_FAIL 있음 — 원인 확인 후 지우고 다시 실행: $(cat $P/PIPE_FAIL)"; exit 1; }
log "시작 pid $$ (G1=$G1 G2=$G2 GS=$GS)"

gpu_free_mb(){ nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i $1; }
wait_gpus(){ local need=$1; shift; local g ok t0; t0=$(date +%s)   # wait_gpus <MiB> <gpu...>: 모두 빈 메모리 ≥ need 일 때까지(다른 작업과 겹치지 않게)
    while :; do ok=1; for g in "$@"; do [ "$(gpu_free_mb $g)" -ge $need ] || ok=0; done
        [ $ok = 1 ] && return 0; stopchk
        [ $(( $(date +%s) - t0 )) -ge 600 ] && { log "GPU $* 빈 메모리 부족(필요 $need MiB) — 대기 중: $(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader | tr '\n' ';')"; t0=$(date +%s); }
        sleep 60; done; }
ndev(){ echo $1 | tr ',' '\n' | wc -l; }

# ---- 0) SFT 끝 대기
if ! done_ merge; then
  while [ ! -f $TV/SFT_DONE ]; do
    [ -f $TV/CHAIN_FAIL ] && die "체인 실패 표식 $TV/CHAIN_FAIL — SFT 를 확인"
    if ! kill -0 "$(cat $TV/chain.pid 2>/dev/null)" 2>/dev/null && ! pgrep -f chain_v4hs2_20261214.sh >/dev/null; then
      sleep 120; [ -f $TV/SFT_DONE ] || die "체인이 SFT_DONE 없이 끝남($TV/logs/chain.log)"
    fi
    stopchk; sleep 300
  done
  [ -f $TV/CHAIN_FAIL ] && die "SFT_DONE 과 CHAIN_FAIL 이 함께 있음"
  log "SFT_DONE 확인: $(tail -n 1 $TV/logs/chain.log)"
fi

# ---- 1) 병합(CPU) ‖ 사전 점검(GPU)
merge_one(){ local f=$1 a=$TV/sft_fold$1_last/final_ema o=$TV/merged_fold$1_fp32 tmp=$TV/.merged_fold$1_fp32.tmp
  [ -f $a/adapter_model.safetensors ] && [ -f $a/reghead.pt ] && [ -f $a/teacher_meta.json ] || { echo "어댑터 없음 $a"; return 1; }
  if [ ! -f $o/config.json ]; then
    rm -rf $tmp
    CUDA_VISIBLE_DEVICES="" $PY tools/vla_teacher_v3/merge_v3.py --adapter $a --out $tmp --dtype fp32 || return 1
    mv $tmp $o || return 1
  fi
  CUDA_VISIBLE_DEVICES="" $PY tools/teacher_v4hs2/verify_merge_v4hs2.py --adapter $a --merged $o || return 1
  touch $o.ready; }
run_preflight(){   # 수정(2026-12-14): 검토 1 — 병합 블록 밖에서도 부를 수 있게(실패 뒤 다시 실행하면 1 단계 앞에서 다시 점검)
  done_ preflight && return 0
  [ -f $MK/preflight.failed ] && return 1
  wait_gpus 60000 0 1 2 3
  log "사전 점검 시작(GPU, 가짜 캐시)"
  if S1CFG=stage1_train_ddp4 GPUS3=$G1 GPUS2=$G2 GPU1=$GS bash scripts/nusc_pipeline/preflight_v4hs2.sh > $LG/preflight.log 2>&1; then mark preflight; return 0; fi
  touch $MK/preflight.failed; log "[주의] 사전 점검 실패($P/dryrun/preflight/run.log) — 캐시는 계속, 1 단계 전에 멈춤"; return 1; }
if ! done_ merge; then
  stopchk; log "병합 A·B 시작(CPU)"
  merge_one A > $LG/merge_A.log 2>&1 & pa=$!; merge_one B > $LG/merge_B.log 2>&1 & pb=$!
  run_preflight || true
  wait $pa || die "병합 A 실패($LG/merge_A.log)"; wait $pb || die "병합 B 실패($LG/merge_B.log)"
  log "병합 검산: $(tail -n 1 $LG/merge_A.log) / $(tail -n 1 $LG/merge_B.log)"
  mark merge
fi

# ---- 2) 캐시(GPU 4 장 × 2 프로세스, 작업 대기열; 작업 = 보류 A·B + 교사별 연속 구간 NSH 개)
if ! done_ cache; then
  stopchk
  C=$P/cache; mkdir -p $C/claim $C/jobs; rm -rf $C/claim/*; rm -f $C/jobs/*.failed   # 수정(2026-12-14): 검토 1 — 지난 실행의 실패 표식도 지움(추출기는 구간 색인에서 이어서). 잠금은 이 스크립트 하나만 돌 때(flock)라 남은 청구는 지난 실행의 것
  JOBS=(holdout:A:0 holdout:B:0); for k in $(seq 0 $((NSH - 1))); do JOBS+=(cross:A:$k cross:B:$k); done
  run_job(){ local g=$1 j=$2 as f k root sh
    IFS=: read -r as f k <<< "$j"
    if [ $as = holdout ]; then root=$HOLD; sh=(); else root=$CACHE; sh=(--shard $k/$NSH); fi
    CUDA_VISIBLE_DEVICES=$g $PY tools/teacher_v4hs2/extract_cache_v4hs2.py --teacher $f --assign $as --model_fp32 $TV/merged_fold${f}_fp32 \
      --head $TV/sft_fold${f}_last/final_ema/reghead.pt --out_root $root "${sh[@]}" --batch 1 --max_vram_gb 60 >> $C/jobs/$as.$f.$k.log 2>&1; }
  slot(){ local s=$1 g=$2 j
    for j in "${JOBS[@]}"; do
      [ -f $C/jobs/$j.done ] && continue
      ls $C/jobs/*.failed >/dev/null 2>&1 && return 1
      [ -f $P/STOP ] && return 3
      mkdir $C/claim/$j 2>/dev/null || continue
      echo "[$(date '+%F %T')] 슬롯 $s GPU$g 시작 $j" >> $C/slots.log
      if run_job $g $j; then touch $C/jobs/$j.done; echo "[$(date '+%F %T')] 슬롯 $s 끝 $j $(grep DONE $C/jobs/${j//:/.}.log | tail -1 | cut -c1-120)" >> $C/slots.log
      else touch $C/jobs/$j.failed; echo "[$(date '+%F %T')] 슬롯 $s 실패 $j" >> $C/slots.log; return 1; fi
    done; }
  wait_gpus 40000 0 1 2 3
  log "캐시 시작: 작업 ${#JOBS[@]} 개, 슬롯 8(GPU 0–3 × 2)"
  pids=(); for s in 0 1 2 3 4 5 6 7; do slot $s $((s % 4)) & pids+=($!); sleep 20; done
  rc=0; for p_ in "${pids[@]}"; do wait $p_ || rc=1; done
  [ -f $P/STOP ] && { log "STOP — 캐시 중단(다시 실행하면 이어서)"; exit 3; }
  [ $rc = 0 ] || die "캐시 작업 실패: $(ls $C/jobs/*.failed 2>/dev/null | xargs -n1 basename | tr '\n' ' ') (로그 $C/jobs/)"
  for j in "${JOBS[@]}"; do [ -f $C/jobs/$j.done ] || die "캐시 작업 미완료 $j"; done
  mark cache
fi

# ---- 3) 무결성 검사 + 색인 합치기
if ! done_ check; then
  stopchk
  CUDA_VISIBLE_DEVICES="" $PY tools/teacher_v4hs2/check_cache_v4hs2.py --root $CACHE --shards $NSH --jobs 48 --out $P/cache_check.json > $LG/check.log 2>&1 \
    || die "캐시 검사 실패($LG/check.log, $P/cache_check.json)"
  CUDA_VISIBLE_DEVICES="" $PY tools/teacher_v4hs/finalize_cache_v4hs_A.py --root $CACHE --shards $NSH >> $LG/check.log 2>&1 || die "색인 합치기 실패($LG/check.log)"
  log "캐시 검사: $(grep -h 'check v4HS2\|finalize' $LG/check.log | tail -2 | tr '\n' ' ' | cut -c1-300)"
  mark check
fi

# ---- 4) τ
if ! done_ tau; then
  stopchk
  for f in A B; do
    [ -f $TV/tau/tau_v4HS2_$f.json ] || CUDA_VISIBLE_DEVICES="" $PY tools/teacher_v4hs2/tau_v4hs2.py --root $HOLD --fold $f --out $TV/tau --jobs 32 > $LG/tau_$f.log 2>&1 \
      || die "τ $f 실패($LG/tau_$f.log)"
  done
  log "τ: A $($PY -c "import json;print(json.load(open('$TV/tau/tau_v4HS2_A.json'))['best'])") / B $($PY -c "import json;print(json.load(open('$TV/tau/tau_v4HS2_B.json'))['best'])")"
  mark tau
fi

# ---- 5) 교사 기하 사전(CPU)
if ! done_ geom; then
  stopchk
  MODE=real bash scripts/nusc_pipeline/geom_v4hs2.sh > $LG/geom.log 2>&1 || die "기하 사전 실패($P/geom/run.log)"
  [ -f $P/geom/DONE ] || die "기하 사전 DONE 없음"
  bk $P/geom; mark geom
fi

# ---- 주행 모델 학습 공통
wait_disk(){   # wait until 10 GB can really be written (quota is not visible from inside the pod)
  local t=$P/.write_test n=0
  while :; do
    if dd if=/dev/zero of=$t bs=16M count=640 conv=fsync 2>/dev/null; then rm -f $t; return 0; fi
    rm -f $t; n=$((n + 1)); [ $((n % 10)) = 1 ] && echo "[$(date '+%F %T')] [주의] 저장공간에 쓸 수 없음 — 1 분마다 다시 확인" >> $LOG 2>/dev/null
    stopchk; sleep 60
  done; }
train(){   # train <cfg> <wd> <gpus> <max_iter> <port>: 끝(iter_N + ema_iter_N)이면 건너뜀, latest 에서 이어 학습, 기반 오류는 latest 에서 한 번 더
  local cfg=$1 wd=$2 g=$3 mx=$4 port=$5 n try=0 dq=0 rc; n=$(ndev $g); mkdir -p $wd
  while :; do
    [ -f $wd/iter_$mx.pth ] && [ -f $wd/ema_iter_$mx.pth ] && return 0
    local args=(--no-validate --work-dir $wd --seed 0); [ -f $wd/latest.pth ] && args+=(--resume-from $wd/latest.pth)
    local tl=$wd/train_stdout_$(date +%m%d_%H%M).log
    log "학습 $cfg → $wd GPU[$g] ${args[*]:5}"
    if [ $n = 1 ]; then CUDA_VISIBLE_DEVICES=$g $PY tools/train.py $cfg "${args[@]}" > $tl 2>&1
    else CUDA_VISIBLE_DEVICES=$g $PYB/torchrun --nproc_per_node=$n --master_port=$port tools/train.py $cfg --launcher pytorch "${args[@]}" > $tl 2>&1; fi
    rc=$?
    [ -f $wd/iter_$mx.pth ] && [ -f $wd/ema_iter_$mx.pth ] && return 0
    grep -qiE "loss is nan|non-finite|FloatingPointError" <(tail -n 300 $tl) && die "학습 발산(NaN) $tl"
    if grep -qE "Disk quota exceeded|No space left" <(tail -n 400 $tl 2>/dev/null) || ! dd if=/dev/zero of=$P/.write_test bs=16M count=64 conv=fsync 2>/dev/null; then
      rm -f $P/.write_test; dq=$((dq + 1)); [ $dq -ge 7 ] && die "저장공간 오류로 7 번 멈춤($tl)"
      log "[주의] 저장공간 오류로 학습이 멈춤($tl) → 쓸 수 있을 때까지 기다린 뒤 latest 에서 이어 학습($dq)"; wait_disk; sleep 5; continue
    fi; rm -f $P/.write_test
    try=$((try + 1)); [ $try -ge 2 ] && die "학습 실패 rc=$rc 두 번($tl) — 원인 확인 후 다시 실행하면 latest 에서 이어 학습"
    log "[주의] 학습 실패 rc=$rc($tl) → 60 s 뒤 latest 에서 한 번 더"; sleep 60
  done; }
ema(){ [ -f $1/iter_$2_ema.pth ] || CUDA_VISIBLE_DEVICES="" $PY tools/ema_to_ckpt.py $1 $2 --config $3 >> $LG/ema.log 2>&1 || die "EMA 실패 $1"; }
link(){ [ -L $1 ] || ln -s "$(basename $2)/iter_$3_ema.pth" $1 || die "링크 실패 $1"; [ -f "$(readlink -f $1)" ] || die "링크 대상 없음 $1"; log "링크 $1 → $(readlink $1)"; }
eta(){ $PY - "$1" "$2" <<'EOF' 2>/dev/null   # eta <wd> <max_iter>: log.json 의 최근 200 회 반복 시간 중앙값으로 끝 시각 추정
import glob, json, statistics, sys, time
r = [json.loads(l) for f in sorted(glob.glob(sys.argv[1] + "/*.log.json")) for l in open(f) if '"mode": "train"' in l]
if len(r) < 3: sys.exit()
t = statistics.median([x["time"] for x in r[-200:]]); it = r[-1]["iter"]; mx = int(sys.argv[2])
print(f"iter {it}/{mx}, {t:.3f} s/iter, 끝 예상 {time.strftime('%m-%d %H:%M', time.localtime(time.time() + (mx - it) * t))}")
EOF
}
watch_eta(){ while sleep 1800; do e=$(eta $1 $2); [ -n "$e" ] && echo "[$(date '+%F %T')] $3 $e" >> $P/eta.log; done; }

# ---- 6) 1 단계
if ! done_ stage1; then
  stopchk
  run_preflight || die "사전 점검이 통과하지 않음($P/dryrun/preflight/run.log) — 고친 뒤 markers/preflight.failed 와 PIPE_FAIL 을 지우고 다시 실행(1 단계 앞에서 다시 점검)"
  wait_gpus 60000 ${G1//,/ }
  watch_eta $WD1 $IT1 "1 단계" 9>&- & we=$!   # 감시 루프는 잠금 fd 를 들지 않음(검토 2)
  train $D/stage1_train_ddp4.py $WD1 $G1 $IT1 30331
  kill $we 2>/dev/null
  ema $WD1 $IT1 $D/stage1_train_ddp4.py; link $FIN1 $WD1 $IT1
  bk $WD1/iter_${IT1}_ema.pth; mark stage1
fi

# ---- 7) 2 단계
if ! done_ stage2; then
  stopchk; wait_gpus 40000 ${G2//,/ }
  watch_eta $WD2 $IT2 "2 단계" 9>&- & we=$!
  train $D/stage2_train_ddp4.py $WD2 $G2 $IT2 30341
  kill $we 2>/dev/null
  ema $WD2 $IT2 $D/stage2_train_ddp4.py; link $FIN2 $WD2 $IT2
  bk $WD2/iter_${IT2}_ema.pth; mark stage2
fi

# ---- 8) train 덤프 → MCMC 정답 → MCMC 정답 미세조정
if ! done_ mcmc; then
  stopchk
  if [ ! -f $TGT/targets_mcmc.npz ]; then
    mkdir -p $(dirname $DUMP) $(dirname $TGT); wait_gpus 30000 $GS
    log "train 덤프 GPU$GS"
    CUDA_VISIBLE_DEVICES=$GS PLAN_SCORER_ALLOW_GPU=$GS $PY tools/plan_scorer/dump_plan_feats.py $TEST $FIN2 --split train --out $DUMP --workers 8 \
      > $LG/dump_train.log 2>&1 || die "덤프 실패($LG/dump_train.log)"
    INFO=$($PY -c "import json; print(json.load(open('$DUMP/manifest.json'))['ann_file'])") || die "덤프 manifest"
    log "MCMC 정답 생성(CPU, info $INFO)"
    CUDA_VISIBLE_DEVICES="" $PY tools/mcmc_sft/gen_mcmc_targets.py --dump $DUMP --info $INFO --out $TGT \
      --eps 0.5 --n_steps 10 --seed 20261105 --workers 24 --proposal smooth --corr_len_s 1.0 --speed_bins 0.5,3,6,9 \
      --no_reverse_m 0.05 > $LG/gen_mcmc.log 2>&1 || die "MCMC 정답 생성 실패($LG/gen_mcmc.log)"
  fi
  wait_gpus 40000 ${G1//,/ }
  train $D/sft_mcmc_ddp4.py $WD3 $G1 $IT3 30351
  ema $WD3 $IT3 $D/sft_mcmc_ddp4.py
  # presentation jobs read the old path; give them a link to the new final weights
  mkdir -p $OLD3; [ -e $OLD3/iter_7032_ema.pth ] || ln -s ../$(basename $WD3)/iter_${IT3}_ema.pth $OLD3/iter_7032_ema.pth || die "링크 실패 $OLD3"; [ -f "$(readlink -f $OLD3/iter_7032_ema.pth)" ] || die "링크 대상 없음 $OLD3"
  bk $WD3/iter_${IT3}_ema.pth $TGT; mark mcmc
fi

# ---- 9) val 1 회(최종 단계만 보고)
if ! done_ eval; then
  stopchk; mkdir -p $EV
  if [ ! -f $EV/metrics_summary.json ]; then
    [ -f $P/val_use.jsonl ] && die "val 사용 기록이 이미 있음($P/val_use.jsonl) — 재측정 금지, 수동 확인"
    wait_gpus 30000 $GS
    echo "{\"time\": \"$(date '+%F %T')\", \"checkpoint\": \"$WD3/iter_${IT3}_ema.pth\", \"out\": \"$EV\"}" >> $P/val_use.jsonl
    log "val 1 회 GPU$GS"
    CUDA_VISIBLE_DEVICES=$GS HIPAD_DAF_DETERMINISTIC=1 $PY tools/test.py $TEST $WD3/iter_${IT3}_ema.pth --eval bbox --out $EV/results.pkl \
      --cfg-options evaluation.jsonfile_prefix=$EV cudnn_benchmark=False > $EV/eval_$(date +%m%d_%H%M).log 2>&1 || die "val 실패($EV)"
    [ -f $EV/metrics_summary.json ] || die "metrics_summary.json 없음($EV)"
  fi
  [ -f $EV/planning_nusc.json ] || CUDA_VISIBLE_DEVICES="" $PY tools/eval_nusc_planning.py $TEST $EV/results.pkl --out $EV/planning_nusc.json > $EV/planning_eval.log 2>&1 \
    || die "계획 평가 실패($EV/planning_eval.log)"
  CUDA_VISIBLE_DEVICES="" $PY tools/teacher_v4hs2/summary_nusc_v4hs2.py --eval_dir $EV --out $P/summary_final.json > $LG/summary.log 2>&1 || die "요약 실패($LG/summary.log)"
  log "최종 결과:"; tee -a $LOG < $P/summary_final.txt
  bk $EV $P/summary_final.json $P/summary_final.txt; mark eval
fi

# ---- 10) HF 업로드(kimjunhan 만; 토큰은 hf 로그인 저장소, 출력하지 않음)
if ! done_ hf; then
  if CUDA_VISIBLE_DEVICES="" $PY - $FIN1 $FIN2 $WD3/iter_${IT3}_ema.pth $EV $P/geom $P/summary_final.json $P/summary_final.txt > $LG/hf.log 2>&1 <<'EOF'
import os, sys
from huggingface_hub import HfApi
a = HfApi()
who = a.whoami().get("name")
if who != "kimjunhan":
    sys.exit(f"HF 로그인 계정 {who!r} != kimjunhan — 올리지 않음")
for p in sys.argv[1:]:
    rp = "nusc_driving/" + os.path.basename(os.path.normpath(p))
    if os.path.isdir(p):
        a.upload_folder(repo_id="kimjunhan/PL-WAM-v4hs2", folder_path=p, path_in_repo=rp, commit_message=f"nuScenes v4HS2 driving: {p}",
                        ignore_patterns=["*.tmp", "*.lock"])
    else:
        a.upload_file(path_or_fileobj=os.path.realpath(p), path_in_repo=rp, repo_id="kimjunhan/PL-WAM-v4hs2", commit_message=f"nuScenes v4HS2 driving: {p}")
    print("올림", p, "→", rp, flush=True)
EOF
  then mark hf
  else touch $P/HF_FAIL; log "[주의] HF 업로드 실패($LG/hf.log) — 평가 끝 표식은 남김(백업 스크립트가 backup_paths 를 다시 올림)"; fi
  pgrep -f "hf_sync_v4hs2.py" >/dev/null || { log "[주의] hf_sync_v4hs2.py 가 돌지 않음 → 한 번 실행(캐시·병합본)"; CUDA_VISIBLE_DEVICES="" $PY tools/hf_sync_v4hs2.py --once >> $LG/hf_sync_once.log 2>&1 || log "[주의] hf_sync --once 실패"; }
fi

bk $P/geom $P/logs $P/summary_final.json $P/summary_final.txt $P/pipeline.log $EV
touch results/NUSC_EVAL_DONE
log "끝 — results/NUSC_EVAL_DONE, 백업 목록 $BK ($(wc -l < $BK) 줄)"
