#!/usr/bin/env bash
# 신규(2026-12-15, 준비만 — 사용자 승인 뒤에만 실행): B2D 비전-언어 모델 체인이 끝난 뒤의 주행 모델·폐쇄 루프 체인. 틀·표식·STOP·실패 규칙 = scripts/b2d/chain_v4hs2_b2d_20261215.sh.
#   실행: nohup bash scripts/b2d/chain_driving_v4hs2_b2d_20261215.sh > /dev/null 2>&1 &
#   단계(표식 $R/markers/<단계>.done, 있으면 건너뜀. 다시 실행하면 이어서):
#     prep       앵커 링크, 자차 입력 표, config 생성(CPU, 기다리기 전에 바로)
#     (대기)     $TV/DONE. $TV/FAIL 이 생기면 멈춘다. 그다음 GPU 잠금 results/.gpu_chain.lock
#     geom       교사 기하 사전 npz + 보정표, 자차 표 ↔ 캐시 색인 대조(CPU)
#     preflight  1·2 단계를 진짜 캐시로 PF_IT 회씩 돌려 손실·메모리·속도 확인 → $R/preflight.txt
#     stage1     1 단계 → EMA → results/hipad_b2d_c2final_v4hs2_stage1_final_ema.pth
#     stage2     2 단계 → EMA → ..._stage2_final_ema.pth
#     clverify   실시간 비전-언어 모델 = 캐시 확인(GPU 1 장)
#     closedloop 220 경로(GPU 마다 CARLA WPG 개) → $R/closedloop_fold<F>
#     score      공식 집계 → $R/closedloop_fold<F>/score/summary.json
#   에폭 수: tools/b2d_v4hs2/schedule.json 한 곳. 각 단계를 시작할 때 config 를 다시 만든다. 시작한 단계의 반복 수가 바뀌었으면 멈춘다.
#   중지: touch $R/STOP. 실패: $R/FAIL(이유) 후 종료 — 원인을 고친 뒤 FAIL 을 지우고 다시 실행. 실행 중 이 파일을 고치지 않는다.
#   설정(환경 변수): GPUS=0,1,2,3  CL_FOLD=A|B(폐쇄 루프 비전-언어 모델 fold)  WPG=1(GPU 당 CARLA)  UNTIL=stage2(그 단계까지만)
set -u
ROOT=${CHAIN_ROOT:-/home1/irteam/data-vol1/github/PseudoLanguage-WAM}; cd $ROOT || exit 1
source /home1/irteam/data-vol1/hipad_env.sh >/dev/null 2>&1
export PYTHONPATH=. CUDA_DEVICE_ORDER=PCI_BUS_ID PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 HIPAD_ALLOW_GPU0=1
PYB=${PYB:-/home1/irteam/data-vol1/anaconda3/envs/hipad_bw/bin}; PY=$PYB/python; C=tools/b2d_v4hs2; D=configs/b2d/c2_final_v4hs2; CL=closed-loop/b2d_plwam
R=${R:-results/b2d_pipeline_v4hs2}; LG=$R/logs; MK=$R/markers; TV=${TV:-results/teacher_v4hs2_b2d}; CACHE=data/bench2drive/laq_cache_v4hs2; EGO=data/infos/b2d_v4hs2_20261215
WD1=results/hipad_b2d_c2final_v4hs2_stage1_ddp4; FIN1=results/hipad_b2d_c2final_v4hs2_stage1_final_ema.pth
WD2=results/hipad_b2d_c2final_v4hs2_stage2_ddp4; FIN2=results/hipad_b2d_c2final_v4hs2_stage2_final_ema.pth
GPUS=${GPUS:-0,1,2,3}; IFS=, read -r -a GP <<< "$GPUS"; NG=${#GP[@]}; F=${CL_FOLD:-A}; WPG=${WPG:-1}; UNTIL=${UNTIL:-}; NEED_MB=${NEED_MB:-100000}; PF_IT=${PF_IT:-60}; POLL=${POLL:-300}
mkdir -p $LG $MK
log(){ echo "[$(date '+%F %T')] $*" | tee -a $R/chain.log; }
die(){ log "[중단] $*"; echo "$(date '+%F %T') $*" > $R/FAIL; exit 1; }
done_(){ [ -f $MK/$1.done ]; }
mark(){ date '+%F %T' > $MK/$1.done; log "== $1 끝"; [ "$UNTIL" = $1 ] && { log "UNTIL=$1 — 여기서 끝"; exit 0; }; return 0; }
stopchk(){ [ -f $R/STOP ] && { log "STOP — 새 단계를 시작하지 않고 종료"; exit 3; }; return 0; }
exec 9>$R/.lock; flock -n 9 || { echo "이미 실행 중"; exit 1; }
killtree(){ local c; for c in $(pgrep -P $1 2>/dev/null); do killtree $c; done; kill $1 2>/dev/null; }
cleanup(){ local j; for j in $(jobs -p); do killtree $j; done; }
trap cleanup EXIT; trap 'exit 143' TERM INT
[ -f $R/FAIL ] && { echo "FAIL 있음 — 원인을 고친 뒤 지우고 다시 실행: $(cat $R/FAIL)"; exit 1; }
[ $NG = 4 ] || die "GPU 4 장 구성만 지원(GPUS=$GPUS)"
case $F in A|B) ;; *) die "CL_FOLD=A|B" ;; esac
echo $$ > $R/chain.pid; log "시작 pid $$ GPU $GPUS, 폐쇄 루프 fold $F, GPU 당 CARLA $WPG${UNTIL:+, UNTIL $UNTIL}"
wait_gpus(){ local t0=0 ok g; while :; do ok=1; for g in "${GP[@]}"; do
      [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i $g)" -ge $NEED_MB ] || ok=0; done
    [ $ok = 1 ] && return 0; stopchk
    [ $(( $(date +%s) - t0 )) -ge 1800 ] && { log "GPU 대기(빈 메모리 ≥ $NEED_MB MiB)"; t0=$(date +%s); }; sleep 60; done; }
disk(){ local a; a=$(df -BG --output=avail $ROOT | tail -1 | tr -dc 0-9); [ "$a" -ge $1 ] || die "디스크 여유 ${a} GB < $1 GB"; }
cpu(){ local l=$1; shift; CUDA_VISIBLE_DEVICES="" nice -n 10 $PY -W ignore "$@" >> $LG/$l.log 2>&1 || die "$l 실패($LG/$l.log)"; }
iters(){ CUDA_VISIBLE_DEVICES="" $PY -W ignore -c "from mmcv import Config;print('ITERS',Config.fromfile('$1',import_custom_modules=False).runner.max_iters)" 2>/dev/null | awk '/^ITERS/{print $2}'; }

# ---- 1) CPU 준비(기다리기 전에)
if ! done_ prep; then stopchk; log "자료 준비"; cpu prep $C/prep_data.py; cpu prep $C/make_configs.py; mark prep; fi
ldconfig -p 2>/dev/null | grep -q libvulkan.so.1 || log "[주의] libvulkan.so.1 이 없다 — 이대로면 closedloop 단계 앞에서 멈춘다(설치는 사용자 결정). 학습은 그대로 진행"

# ---- 2) 비전-언어 모델 체인 대기 + GPU 잠금
t0=0; while [ ! -f $TV/DONE ]; do stopchk; [ -f $TV/FAIL ] && die "비전-언어 모델 체인 실패: $(cat $TV/FAIL)"
  [ $(( $(date +%s) - t0 )) -ge 21600 ] && { log "$TV/DONE 대기"; t0=$(date +%s); }; sleep $POLL; done; log "$TV/DONE 확인"

# ---- 3) 교사 기하 사전(CPU)
if ! done_ geom; then
  stopchk; log "교사 기하 사전"; cpu geom $C/build_geom.py --cache_root $CACHE --tau_dir $TV/tau --out $R/geom/teacher_geom_b2d.npz
  cpu geom $C/calib_geom.py --geom $R/geom/teacher_geom_b2d.npz --out $R/geom/calib_teacher_geom_b2d.json
  for s in train val; do cpu geom tools/b2d/build_b2d_ego_input.py check_index $EGO/b2d_ego_input_$s.pkl $CACHE; done; mark geom
fi
exec 8>results/.gpu_chain.lock; until flock -n 8; do stopchk; log "다른 체인이 GPU 잠금을 쥐고 있음 → 대기"; sleep $POLL; done; log "GPU 잠금 얻음"

# ---- 4) 사전 점검: 진짜 캐시·config 로 짧게
pf(){ local s=$1 l=$LG/preflight_stage$1.log o=$R/preflight_stage$1_$(date +%m%d_%H%M%S) x=(); [ $s = 2 ] && x=(load_from=None)
  CUDA_VISIBLE_DEVICES=$GPUS $PYB/torchrun --nproc_per_node=4 --master_port=3034$s tools/train.py $D/stage${s}_train_ddp4.py --launcher pytorch --no-validate --work-dir $o --seed 0 \
    --cfg-options runner.max_iters=$PF_IT log_config.interval=10 "${x[@]}" > $l 2>&1 8>&- 9>&- || die "사전 점검 $s 단계 실패($l)"
  CUDA_VISIBLE_DEVICES="" $PY - $o $s $(iters $D/stage${s}_train_ddp4.py) <<'EOF' >> $R/preflight.txt || die "사전 점검 $s 단계 기록 이상($l)"
import glob, json, math, statistics, sys
r = [x for f in glob.glob(sys.argv[1] + "/*.log.json") for x in map(json.loads, open(f)) if x.get("mode") == "train"]
assert len(r) >= 3 and all(math.isfinite(x["loss"]) and "lm_loss_occ" in x for x in r), "손실 기록"
t = statistics.median(x["time"] for x in r[len(r) // 2:]); n = int(sys.argv[3])
print(f"{sys.argv[2]} 단계: {t:.3f} s/iter(사전 점검, 자료 적재 {r[-1].get('data_time', 0):.3f}), 최대 메모리 {r[-1].get('memory')} MiB, 전체 {n} 회 ≈ {t * n / 3600:.1f} h, 손실 {r[0]['loss']:.2f} → {r[-1]['loss']:.2f}")
EOF
  log "$(tail -1 $R/preflight.txt)"; }
if ! done_ preflight; then stopchk; wait_gpus; cpu prep $C/make_configs.py; log "사전 점검"; pf 1; stopchk; pf 2; mark preflight; fi

# ---- 5) 학습
train(){ local cfg=$1 wd=$2 port=$3 try=0 rc mx tl args; cpu prep $C/make_configs.py; mx=$(iters $cfg); [ -n "$mx" ] || die "$cfg 반복 수를 읽지 못함"
  mkdir -p $wd; [ -f $wd/PLAN_ITERS ] || echo $mx > $wd/PLAN_ITERS; [ "$(cat $wd/PLAN_ITERS)" = $mx ] || die "$wd 는 $(cat $wd/PLAN_ITERS) 회로 시작했는데 config 는 $mx 회 — schedule.json 을 되돌리거나 폴더를 옮긴다"
  while ! { [ -f $wd/iter_$mx.pth ] && [ -f $wd/ema_iter_$mx.pth ]; }; do
    args=(--no-validate --work-dir $wd --seed 0); [ -f $wd/latest.pth ] && args+=(--resume-from $wd/latest.pth)
    tl=$wd/train_stdout_$(date +%m%d_%H%M%S).log; log "학습 $cfg → $wd ($mx 회) ${args[*]:5}"
    CUDA_VISIBLE_DEVICES=$GPUS $PYB/torchrun --nproc_per_node=4 --master_port=$port tools/train.py $cfg --launcher pytorch "${args[@]}" > $tl 2>&1 8>&- 9>&-; rc=$?
    [ -f $wd/iter_$mx.pth ] && [ -f $wd/ema_iter_$mx.pth ] && break
    grep -qiE "loss is nan|non-finite|FloatingPointError|비유한" <(tail -n 300 $tl) && die "학습 발산(NaN) $tl"
    try=$((try + 1)); [ $try -ge 2 ] && die "학습 실패 rc=$rc 두 번($tl) — 원인을 고친 뒤 다시 실행하면 latest 에서 이어 학습"
    stopchk; log "[주의] 학습 실패 rc=$rc($tl) → 60 s 뒤 latest 에서 한 번 더"; sleep ${RETRY_S:-60}; done
  [ -f $wd/iter_${mx}_ema.pth ] || cpu ema tools/ema_to_ckpt.py $wd $mx --config $cfg
  [ -L $4 ] || ln -s $(basename $wd)/iter_${mx}_ema.pth $4; [ "$(readlink $4)" = $(basename $wd)/iter_${mx}_ema.pth ] && [ -f $4 ] || die "링크 $4 가 이번 결과가 아니다"; }
if ! done_ stage1; then stopchk; disk 200; wait_gpus; train $D/stage1_train_ddp4.py $WD1 30351 $FIN1; mark stage1; fi
if ! done_ stage2; then stopchk; disk 200; wait_gpus; train $D/stage2_train_ddp4.py $WD2 30352 $FIN2; mark stage2; fi

# ---- 6) 폐쇄 루프
CO=$R/closedloop_fold$F
cl(){ ( source ${CL_ENV:-$CL/env.sh}; export PLWAM_VLM=$ROOT/$TV/merged_fold${F}_fp32 PLWAM_HEAD=$ROOT/$TV/sft_fold${F}_last/final_ema/reghead.pt PLWAM_FOLD=$F PLWAM_TAU=$ROOT/$TV/tau PLWAM_CACHE=$ROOT/$CACHE
  exec "$@" 8>&- 9>&- ); }
if ! done_ closedloop; then
  stopchk; mkdir -p $CO; cl $PY $CL/run_220.py --ckpt $FIN2 --out $CO --gpus $GPUS --wpg $WPG --check > $LG/closedloop_check.log 2>&1 || die "폐쇄 루프 준비 안 됨: $(tail -1 $LG/closedloop_check.log | cut -c1-300)"
  wait_gpus
  if ! done_ clverify; then CUDA_VISIBLE_DEVICES=${GP[0]} cl $PY -W ignore $CL/verify_vs_cache.py --out $R/verify_vs_cache_fold$F.json > $LG/clverify.log 2>&1 || die "실시간 비전-언어 모델이 캐시와 다르다($LG/clverify.log)"; mark clverify; fi
  log "폐쇄 루프 220 경로 시작($CO/run.log)"; cl $PY $CL/run_220.py --ckpt $FIN2 --out $CO --gpus $GPUS --wpg $WPG >> $LG/closedloop.log 2>&1 & p=$!
  while kill -0 $p 2>/dev/null; do [ -f $R/STOP ] && touch $CO/STOP; sleep ${CLPOLL:-30}; done; wait $p; rc=$?; stopchk
  [ $rc = 0 ] && [ -f $CO/ROUTES_DONE ] || die "폐쇄 루프 rc $rc: $(cat $CO/FAIL 2>/dev/null | tail -1) ($CO/run.log; 고친 뒤 $CO/FAIL 도 지운다)"; mark closedloop
fi
if ! done_ score; then stopchk; cl $PY $CL/score.py $CO > $LG/score.log 2>&1 || die "집계 실패($LG/score.log)"; log "$(tail -2 $LG/score.log | head -1)"; mark score; fi
touch $R/DONE; log "전부 끝"
