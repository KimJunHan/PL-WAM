#!/usr/bin/env bash
# 신규(2026-12-15, 준비만 — 실행은 사용자 승인 뒤): NAVSIM 기하정보 언어 모델 사슬 뒤의 주행 모델 사슬. 본보기 = scripts/nusc_pipeline/post_sft_20261215_s1g4.sh.
#   시작 조건: results/teacher_v4hs2_navsim/DONE ∧ navtrain 지표 캐시 완료 표식. 그 뒤 GPU 잠금(results/.gpu_chain.lock, fd 8)을 얻고 끝까지 쥔다.
#   단계(표식 results/navsim_pipeline_v4hs2/markers/<단계>.done — 있으면 건너뜀, 다시 실행하면 이어서):
#     geom      교사 기하 사전(navtrain·navtest·navhard) + 보정표(CPU)
#     preflight 실제 캐시로 짧게 끝까지(1·2 단계 학습, 덤프, MCMC 정답, GRPO, 선택 덤프·채점). PREFLIGHT=0 이면 건너뜀
#     stage1    1 단계(GPU 4 장 × 16 = 64, 43,551 step) → EMA
#     stage2    2 단계(STAGE2_GPUS=1|2|4, 모두 48 표본 × 21,510 step) → EMA
#     mcmc      navtrain 덤프 → MCMC 정답(CPU) → 미세조정 25,812 iter → EMA
#     grpo      초기 모델 덤프·기준값 → σ_ref → GRPO 3,000 step → final_ema
#     seldump   선택 스택 학습용 navtrain 덤프 + navtest·navhard 추론·덤프(GPU 4 장 작업 대기열)
#     select    안전 헤드·교체 판정기 다시 학습(navtrain 만) → 보류 1 회 확인(CPU)
#     eval      navtest·navhard 에 안전 필터 → EC → 판정기 적용, 공식 EPDMS(선택 전·뒤), 요약
#   끝: results/navsim_pipeline_v4hs2/DONE 과 results/NAVSIM_EVAL_DONE(B2D 사슬이 기다리는 표식). 실패: PIPE_FAIL(이유) 후 종료(잠금 풀림).
#   중지: touch results/navsim_pipeline_v4hs2/STOP(새 단계·새 작업을 시작하지 않음). 재개: PIPE_FAIL/STOP 을 치우고 다시 실행(학습은 latest 에서).
#   확인만: DRY=1 bash 이 파일(입력 파일·config 를 확인하고 끝. GPU·잠금 안 씀).
#   실행(승인 뒤): setsid nohup bash scripts/navsim/post_vlm_v4hs2_20261215.sh > results/navsim_pipeline_v4hs2/chain.out 2>&1 < /dev/null &
set -u
ROOT=/home1/irteam/data-vol1/github/PseudoLanguage-WAM; cd $ROOT || exit 1
source /home1/irteam/data-vol1/hipad_env.sh >/dev/null 2>&1
export PYTHONPATH=. CUDA_DEVICE_ORDER=PCI_BUS_ID PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 OPENBLAS_CORETYPE=SkylakeX HIPAD_ALLOW_GPU0=1
unset HIPAD_DAF_DETERMINISTIC
PYB=/home1/irteam/data-vol1/anaconda3/envs/hipad_bw/bin; PY=$PYB/python
STAGE2_GPUS=${STAGE2_GPUS:-1}; PREFLIGHT=${PREFLIGHT:-1}; DRY=${DRY:-0}
P=results/navsim_pipeline_v4hs2; LG=$P/logs; MK=$P/markers; TV=results/teacher_v4hs2_navsim
D=configs/navsim/c2_final_v4hs2; J=tools/navsim/pipeline_v4hs2; C2=tools/navsim/c2_final
MCACHE=/home1/irteam/data-vol1/datasets/navsim/exp/metric_cache_navtrain
CACHE=data/navsim/laq_cache_v4hs2; CACHE_NH=data/navsim/laq_cache_v4hs2_navhard
I_TR=data/infos/navsim_20261019/navsim_navtrain.pkl; I_TE=data/infos/navsim_20261019/navsim_navtest.pkl; I_NH=data/infos/navsim_navhard_20261105/navsim_navhard_two_stage.pkl
CH=$P/chains/chains_ext.npz; EGO=$P/chains/ego_infos_ext.npz
RULE=results/navsim_safety_scorer_safe_20261117/rule_chosen.json; ECS=results/navsim_ec_consistency_20261123/select_s0
WD1=results/hipad_navsim_c2final_v4hs2_stage1_ddp4; IT1=43551; FIN1=results/hipad_navsim_c2final_v4hs2_stage1_final_ema.pth
case $STAGE2_GPUS in 1) G2=0; IT2=129060;; 2) G2=0,1; IT2=64530;; 4) G2=0,1,2,3; IT2=21510;; *) echo "STAGE2_GPUS=1|2|4"; exit 1;; esac
WD2=results/hipad_navsim_c2final_v4hs2_stage2_ddp$STAGE2_GPUS; FIN2=results/hipad_navsim_c2final_v4hs2_stage2_final_ema.pth
WD3=results/hipad_navsim_c2final_v4hs2_stage3_sft_mcmc; IT3=25812; CK3=$WD3/iter_${IT3}_ema.pth
GR=$P/grpo; CK4=$GR/run_s0/final_ema.pth; SEL=$P/select; EV=$P/eval
GD=3   # 한 장 단계(덤프·미세조정·GRPO)의 GPU. 도구 규칙 때문에 3 번(1 번은 MCMC 덤프·GRPO 도구가 막음)

inputs_ok(){ local f bad=0
  for f in $D/{stage1_train_ddp4,stage2_train_ddp$STAGE2_GPUS,sft_mcmc,test,test_navtrain,grpo_s0}.py $J/{grpo_entry,make_navhard_cfg,make_preflight_sft,build_geom_reghead,calib_geom,select_fit,apply_judge_split,summary,dump_plan_parallel}.py \
    $I_TR $I_TE $I_NH $CH $EGO $RULE $ECS/chosen.json $ECS/learned_head.pkl scripts/navsim/navsim_env.sh; do [ -e $f ] || { echo "없음: $f"; bad=1; }; done
  CUDA_VISIBLE_DEVICES="" $PY $J/make_configs.py --check > /dev/null 2>&1 || { echo "config 가 생성기와 다르다"; bad=1; }; return $bad; }
if [ $DRY = 1 ]; then
  inputs_ok && echo "INPUTS_OK"; for f in $TV/DONE $MCACHE/.complete.json $CACHE/_index $CACHE_NH/_index; do [ -e $f ] && echo "있음 $f" || echo "아직 없음 $f"; done
  echo "2 단계 GPU $G2, $IT2 iter; 표식: $(ls $MK 2>/dev/null | tr '\n' ' ')"; exit 0
fi

mkdir -p $LG $MK; LOG=$P/pipeline.log
log(){ echo "[$(date '+%F %T')] $*" | tee -a $LOG; }
die(){ log "[중단] $*"; echo "$(date '+%F %T') $*" > $P/PIPE_FAIL; exit 1; }
done_(){ [ -f $MK/$1.done ]; }
mark(){ date '+%F %T' > $MK/$1.done; log "== $1 끝"; }
stopchk(){ [ -f $P/STOP ] && { log "STOP 표식 — 새 단계를 시작하지 않고 종료"; exit 3; }; return 0; }
exec 9>$P/.lock; flock -n 9 || { echo "이미 실행 중"; exit 1; }
killtree(){ local c; for c in $(pgrep -P $1 2>/dev/null); do killtree $c; done; kill $1 2>/dev/null; }
cleanup(){ local j; for j in $(jobs -p); do killtree $j; done; }
trap cleanup EXIT; trap 'exit 143' TERM INT
[ -f $P/PIPE_FAIL ] && { echo "PIPE_FAIL 있음 — 원인을 고친 뒤 치우고 다시 실행: $(cat $P/PIPE_FAIL)"; exit 1; }
if [ -f $MK/stage2_gpus ] && [ "$(cat $MK/stage2_gpus)" != $STAGE2_GPUS ]; then die "2 단계를 이미 GPU $(cat $MK/stage2_gpus) 장으로 시작했다(지금 $STAGE2_GPUS)"; fi
inputs_ok >> $LOG 2>&1 || die "입력 확인 실패($LOG)"
echo $$ > $P/chain.pid; log "시작 pid $$ (2 단계 GPU $STAGE2_GPUS 장, 사전 점검 $PREFLIGHT)"
navpy(){ ( source scripts/navsim/navsim_env.sh; export CUDA_VISIBLE_DEVICES="" PYTHONPATH=.; $NAVSIM_PY "$@" ) 8>&- 9>&-; }   # CPU 도구는 잠금 fd 를 물려받지 않는다
gpuenv(){ echo "CUDA_VISIBLE_DEVICES=$1 HEADROOM_ALLOW_GPU=$1 C2NAV_ALLOW_GPU=$1 UNIFIED_GRPO_GPU=$1 EPDMS92_ALLOW_GPU2=1"; }
wait_gpus(){ local need=$1 g ok t0=0; shift
  while :; do ok=1; for g in "$@"; do [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i $g)" -ge $need ] || ok=0; done
    [ $ok = 1 ] && return 0; stopchk
    [ $(( $(date +%s) - t0 )) -ge 1800 ] && { log "GPU $* 대기(빈 메모리 ≥ $need MiB)"; t0=$(date +%s); }; sleep 60; done; }

# ---- 0) 기다림 → GPU 잠금
n=0; while [ ! -f $TV/DONE ]; do
  [ -f $TV/FAIL ] && [ $((n % 180)) = 0 ] && log "[주의] 앞 사슬 실패 표식 $TV/FAIL — 고쳐서 다시 돌면 이어서 기다린다"
  stopchk; n=$((n + 1)); sleep 10; done   # 10 초 간격: 앞 사슬이 잠금을 놓은 직후 바로 얻으려고
exec 8>results/.gpu_chain.lock; n=0
until flock -n 8; do stopchk; [ $((n % 60)) = 0 ] && log "다른 체인이 GPU 잠금을 쥐고 있음 → 대기"; n=$((n + 1)); sleep 10; done; log "GPU 잠금 얻음"
n=0; while [ ! -f $MCACHE/.complete.json ]; do stopchk; [ $((n % 30)) = 0 ] && log "navtrain 지표 캐시 대기"; n=$((n + 1)); sleep 60; done

# ---- 1) 교사 기하 사전
if ! done_ geom; then
  stopchk; mkdir -p $P/geom
  for s in navtrain navtest navhard; do
    case $s in navtrain) i=$I_TR; c=$CACHE;; navtest) i=$I_TE; c=$CACHE;; navhard) i=$I_NH; c=$CACHE_NH;; esac
    CUDA_VISIBLE_DEVICES="" $PY $J/build_geom_reghead.py --cache_root $c --split $s --pkl $i --tau_dir $TV/tau --out $P/geom/teacher_geom_$s.npz --jobs 24 > $LG/geom_$s.log 2>&1 || die "기하 사전 $s($LG/geom_$s.log)"
  done
  CUDA_VISIBLE_DEVICES="" $PY $J/calib_geom.py --geom $P/geom/teacher_geom_navtrain.npz --chains $CH --out $P/geom/calib_teacher_geom.json > $LG/calib.log 2>&1 || die "보정표($LG/calib.log)"
  mark geom
fi
mkdir -p $EV/navhard; NHC=$EV/navhard/navhard_test.py
[ -f $NHC ] || CUDA_VISIBLE_DEVICES="" $PY $J/make_navhard_cfg.py --base $D/test.py --out $NHC --cache_root $CACHE_NH --jsonfile_prefix $EV/navhard/top1 >> $LG/navhard_cfg.log 2>&1 || die "navhard config($LG/navhard_cfg.log)"

# ---- 학습 공통(nuScenes 사슬과 같음)
train(){ # train <cfg> <wd> <gpus> <max_iter> <port> [--cfg-options ...]
  local cfg=$1 wd=$2 g=$3 mx=$4 port=$5 n try=0 rc tl; shift 5; n=$(echo $g | tr ',' '\n' | wc -l); mkdir -p $wd
  while :; do
    [ -f $wd/iter_$mx.pth ] && [ -f $wd/ema_iter_$mx.pth ] && return 0
    local a=(--no-validate --work-dir $wd --seed 0); [ -f $wd/latest.pth ] && a+=(--resume-from $wd/latest.pth)
    tl=$wd/train_stdout_$(date +%m%d_%H%M%S).log; log "학습 $cfg → $wd GPU[$g] ${a[*]:5}"
    if [ $n = 1 ]; then env $(gpuenv $g) $PY tools/train.py $cfg "${a[@]}" "$@" > $tl 2>&1 &
    else CUDA_VISIBLE_DEVICES=$g $PYB/torchrun --nproc_per_node=$n --master_port=$port tools/train.py $cfg --launcher pytorch "${a[@]}" "$@" > $tl 2>&1 & fi
    wait $!; rc=$?
    [ -f $wd/iter_$mx.pth ] && [ -f $wd/ema_iter_$mx.pth ] && return 0
    tail -n 300 $tl | grep -qiE "loss is nan|non-finite|FloatingPointError" && die "학습 발산(NaN) $tl"
    try=$((try + 1)); [ $try -ge 2 ] && die "학습 실패 rc=$rc 두 번($tl)"
    log "[주의] 학습 실패 rc=$rc($tl) → 60 초 뒤 latest 에서 한 번 더"; sleep 60
  done; }
ema(){ [ -f $1/iter_$2_ema.pth ] || CUDA_VISIBLE_DEVICES="" $PY tools/ema_to_ckpt.py $1 $2 --config $3 >> $LG/ema.log 2>&1 || die "EMA 실패 $1($LG/ema.log)"; }
link(){ [ -L $1 ] || ln -s "$(basename $2)/iter_$3_ema.pth" $1 || die "링크 실패 $1"; [ "$(readlink -f $1)" = "$(readlink -f $2/iter_$3_ema.pth)" ] || die "링크 $1 이 다른 파일을 가리킨다"; }
chk(){ CUDA_VISIBLE_DEVICES="" $PY tools/navsim/grpo/check_load.py --config $1 --ckpt $2 >> $LG/check_load.log 2>&1 || die "엄격 적재 실패 $1 ← $2($LG/check_load.log)"; }
watch_eta(){ while sleep 1800; do $PY - $1 $2 "$3" >> $P/eta.log 2>/dev/null <<'PYEOF'
import glob, json, statistics, sys, time
r = [json.loads(l) for f in sorted(glob.glob(sys.argv[1] + "/*.log.json")) for l in open(f) if '"mode": "train"' in l]
if len(r) >= 3:
    t = statistics.median(x["time"] for x in r[-200:]); it, mx = r[-1]["iter"], int(sys.argv[2])
    print(time.strftime("[%F %T]"), sys.argv[3], f"iter {it}/{mx}, {t:.3f} s/iter, 끝 예상", time.strftime("%m-%d %H:%M", time.localtime(time.time() + (mx - it) * t)), flush=True)
PYEOF
  done; }
grpo(){ local m=$1; shift; env $(gpuenv $GD) $PY $J/grpo_entry.py $m "$@"; }

# ---- 2) 사전 점검(실제 캐시, 짧게) — 수치는 쓰지 않는다
if [ $PREFLIGHT = 1 ] && ! done_ preflight; then
  stopchk; wait_gpus 60000 0 1 2 3; F=$P/preflight; mkdir -p $F; log "사전 점검 시작"
  pf(){ local n=$1; shift; "$@" > $F/$n.log 2>&1 || die "사전 점검 $n($F/$n.log)"; log "  사전 점검 $n 통과"; }
  O="checkpoint_config.interval=30 log_config.interval=5"
  train $D/stage1_train_ddp4.py $F/s1 0,1,2,3 30 30351 --cfg-options runner.max_iters=30 $O; ema $F/s1 30 $D/stage1_train_ddp4.py
  train $D/stage2_train_ddp$STAGE2_GPUS.py $F/s2 $G2 30 30361 --cfg-options runner.max_iters=30 $O load_from=$F/s1/iter_30_ema.pth; ema $F/s2 30 $D/stage2_train_ddp$STAGE2_GPUS.py
  K=$F/s2/iter_30_ema.pth; T=$(date +%H%M%S)   # 덤프 도구는 빈 폴더를 요구한다 → 실행마다 새 폴더
  pf dump_plan env $(gpuenv $GD) $PY $C2/dump_plan_modes_navsim_c2.py $D/test_navtrain.py $K --out $F/dump_$T --workers 8 --smoke_samples 2000
  pf mcmc navpy tools/mcmc_sft/gen_mcmc_targets_navsim.py --dump $F/dump_$T --info $I_TR --metric_cache $MCACHE --out $F/mcmc_$T --arms mcmc --workers 16 --limit_chain 100 --allow_smoke_dump --speed_bins ""
  # 미세조정·GRPO config 는 MCMC 정답 파일(아직 없음)을 읽는다 → 명령 확인용 임시 목표(사람 궤적)를 쓰는 config
  pf sft_cfg env CUDA_VISIBLE_DEVICES="" $PY $J/make_preflight_sft.py --info $I_TR --out $F/sft_cfg; PS=$F/sft_cfg/preflight_sft.py
  train $PS $F/s3 $GD 12 0 --cfg-options runner.max_iters=12 checkpoint_config.interval=12 log_config.interval=6 load_from=$K; ema $F/s3 12 $PS
  pf grpo_dump grpo dump --model-config $PS --ckpt $K --out $F/grpo_dump_$T --scene-select hash_first:60 --max-rl-frames 100
  pf grpo_sigma grpo train $D/grpo_s0.py --model-config $PS --init-ckpt $K --work-dir $F/grpo_$T --measure-sigma-ref 2 --no-b0 --no-mu-ref --no-resume
  pf grpo_train grpo train $D/grpo_s0.py --model-config $PS --init-ckpt $K --work-dir $F/grpo_t_$T --smoke --max-steps 2 --sigma-ref 1.0 --no-b0 --no-mu-ref --no-resume
  pf feat env $(gpuenv 0) HIPAD_DAF_DETERMINISTIC=1 $PY $C2/dump_eval_features_agent_c2.py $D/test.py $K --out $F/feat_$T --start 5000 --count 24
  pf feat_score navpy tools/navsim/headroom/score_modes.py --modes $F/feat_$T/modes.npz --out $F/feat_$T/score --workers 8
  pf chain env $(gpuenv 2) HIPAD_DAF_DETERMINISTIC=1 $PY $C2/dump_chain_windows_agent_c2.py $D/test.py $K --chains $CH --out $F/chain_$T --start 0 --count 24
  pf chain_score navpy tools/navsim/ec_consistency/score_chain_states.py --modes $F/chain_$T/modes.npz --out $F/chain_$T/score --workers 8
  mark preflight
fi

# ---- 3) 1 단계, 4) 2 단계
if ! done_ stage1; then
  stopchk; wait_gpus 60000 0 1 2 3; watch_eta $WD1 $IT1 "1 단계" 9>&- 8>&- & we=$!
  train $D/stage1_train_ddp4.py $WD1 0,1,2,3 $IT1 30371; killtree $we
  ema $WD1 $IT1 $D/stage1_train_ddp4.py; link $FIN1 $WD1 $IT1; mark stage1
fi
if ! done_ stage2; then
  stopchk; echo $STAGE2_GPUS > $MK/stage2_gpus; wait_gpus 40000 ${G2//,/ }; watch_eta $WD2 $IT2 "2 단계" 9>&- 8>&- & we=$!
  train $D/stage2_train_ddp$STAGE2_GPUS.py $WD2 $G2 $IT2 30381; killtree $we
  ema $WD2 $IT2 $D/stage2_train_ddp$STAGE2_GPUS.py; link $FIN2 $WD2 $IT2; chk $D/sft_mcmc.py $FIN2; chk $D/test.py $FIN2; mark stage2
fi

# ---- 5) navtrain 덤프 → MCMC 정답 → 미세조정
if ! done_ mcmc; then
  stopchk; M=$P/mcmc
  if [ ! -f $M/.gen_done ]; then
    if [ ! -f $P/dump_navtrain/.dump_done ]; then
      DP=(0 2 3); NP=$(( ${#DP[@]} * ${DUMP_PPG:-4} )); wait_gpus 60000 ${DP[@]}; mkdir -p $P/dump_navtrain   # 1 번 GPU 는 덤프 도구가 막음
      if [ -f $P/dump_navtrain/parts ] && [ "$(cat $P/dump_navtrain/parts)" != $NP ]; then die "navtrain 덤프를 $(cat $P/dump_navtrain/parts) 구간으로 시작했다(지금 $NP)"; fi
      echo $NP > $P/dump_navtrain/parts; log "navtrain 덤프 GPU ${DP[*]} 구간 $NP 개"; pids=()
      for k in $(seq 0 $((NP - 1))); do
        env $(gpuenv ${DP[$((k % ${#DP[@]}))]}) OMP_NUM_THREADS=2 $PY $J/dump_plan_parallel.py run $k $NP $D/test_navtrain.py $FIN2 --out $P/dump_navtrain --workers 4 --scenes_per_shard 100 >> $LG/dump_navtrain_$k.log 2>&1 & pids+=($!); done
      for k in ${!pids[@]}; do wait ${pids[$k]} || die "navtrain 덤프 구간 $k($LG/dump_navtrain_$k.log)"; done
      CUDA_VISIBLE_DEVICES="" $PY $J/dump_plan_parallel.py merge $NP $P/dump_navtrain > $LG/dump_merge.log 2>&1 || die "덤프 합치기($LG/dump_merge.log)"
      touch $P/dump_navtrain/.dump_done
    fi
    stopchk; mkdir -p $M; log "MCMC 정답 생성(CPU 16)"
    navpy tools/mcmc_sft/gen_mcmc_targets_navsim.py --dump $P/dump_navtrain --info $I_TR --metric_cache $MCACHE --out $M --arms mcmc --workers 16 >> $LG/gen_mcmc.log 2>&1 || die "MCMC 정답($LG/gen_mcmc.log)"
    $PY - $M >> $LG/gen_mcmc.log 2>&1 <<'PYEOF' || die "MCMC 정답 파일 검사($LG/gen_mcmc.log)"
import json, sys, numpy as np
d = sys.argv[1]
for a in ("gt", "mcmc"):
    z = np.load(f"{d}/targets_{a}.npz"); assert not bool(z["smoke"]) and len(z["token"]) == 152495 and z["gt_ego_plan_sft_2hz"].shape == (152495, 8, 2), a
st = json.load(open(f"{d}/stats.json")); assert not st["smoke"] and st["n_run"] == st["status_counts"]["chain"], st["status_counts"]
print("정답 파일 확인", st["status_counts"], "수용률", round(st["mcmc"]["accept_rate"], 3))
PYEOF
    touch $M/.gen_done; log "$(tail -n 1 $LG/gen_mcmc.log)"
  fi
  stopchk; wait_gpus 40000 $GD; train $D/sft_mcmc.py $WD3 $GD $IT3 0; ema $WD3 $IT3 $D/sft_mcmc.py; mark mcmc
fi

# ---- 6) GRPO(시드 0)
if ! done_ grpo; then
  stopchk; chk $D/sft_mcmc.py $CK3; mkdir -p $GR; wait_gpus 40000 $GD
  [ -f $GR/dump_all/DONE ] || { log "GRPO 초기 모델 덤프 GPU$GD"; grpo dump --model-config $D/sft_mcmc.py --ckpt $CK3 --out $GR/dump_all --scene-select all >> $LG/grpo_dump.log 2>&1 || die "GRPO 덤프($LG/grpo_dump.log)"; }
  [ -f $GR/b0_stats.json ] || navpy tools/navsim/grpo/gate_score.py b0 --dump $GR/dump_all/dump.npz --out $GR --metric-cache $MCACHE --workers 16 > $LG/grpo_b0.log 2>&1 || die "GRPO 기준값($LG/grpo_b0.log)"
  if [ ! -f $GR/sigma_wd/sigma_ref.json ]; then
    stopchk; grpo train $D/grpo_s0.py --model-config $D/sft_mcmc.py --init-ckpt $CK3 --work-dir $GR/sigma_wd --measure-sigma-ref 10 --no-b0 --no-mu-ref --no-resume > $LG/grpo_sigma.log 2>&1 || die "σ_ref($LG/grpo_sigma.log)"
  fi
  SR=$($PY -c "import json; print(json.load(open('$GR/sigma_wd/sigma_ref.json'))['sigma_ref'])") || die "σ_ref 읽기"
  if [ ! -f $GR/run_s0/DONE ] && [ ! -f $GR/run_s0/G3_STOP.json ]; then
    stopchk; try=0
    while :; do
      log "GRPO 학습 GPU$GD σ_ref $SR(시도 $try)"
      grpo train $D/grpo_s0.py --model-config $D/sft_mcmc.py --init-ckpt $CK3 --work-dir $GR/run_s0 --sigma-ref $SR --b0-stats $GR/b0_stats.json --mu-ref $GR/dump_all/mu_ref.npz >> $LG/grpo_train.log 2>&1; rc=$?
      [ $rc = 0 ] && break
      [ $rc = 3 ] && { log "[주의] GRPO 감시 중단(G3) — 중단 시점 EMA 를 쓴다. 보고에 적을 것"; break; }
      try=$((try + 1)); { [ $rc -lt 128 ] || [ $try -ge 3 ]; } && die "GRPO 실패 rc=$rc($LG/grpo_train.log)"; sleep 60   # 시그널 종료만 다시(latest 에서)
    done
  fi
  [ -f $CK4 ] || die "$CK4 없음"; chk $D/test.py $CK4; chk $NHC $CK4; mark grpo
fi

# ---- 7) 선택 스택·평가 덤프: 작업 대기열(GPU 4 장, GPU 당 SLOTS 개)
#   top1_* 는 공식 예측 파일(navsim_pred.pkl), ev_* 는 그 파일과 비트 일치를 확인하며 16 후보를 남긴다 → ev_* 는 같은 작업 안에서 top1 뒤에 돈다.
job(){ local g=$1 j=$2 o=$SEL/dump/$2 s n k cfg; local DE="env $(gpuenv $g) HIPAD_DAF_DETERMINISTIC=1 OMP_NUM_THREADS=2"
  case $j in
    feat_*) IFS=_ read -r k s n <<< $j; $DE $PY $C2/dump_eval_features_agent_c2.py $D/test.py $CK4 --out $o --start $s --count $n --workers 5 || return 1
            navpy tools/navsim/headroom/score_modes.py --modes $o/modes.npz --out $o/score --workers 12;;
    tune_*|held_*) IFS=_ read -r k s n <<< $j; $DE $PY $C2/dump_chain_windows_agent_c2.py $D/test.py $CK4 --chains $CH --out $o --start $s --count $n --workers 5 || return 1
            navpy tools/navsim/ec_consistency/score_chain_states.py --modes $o/modes.npz --out $o/score --workers 12;;
    navtest|navhard) cfg=$D/test.py; [ $j = navhard ] && cfg=$NHC; mkdir -p $EV/$j/top1
            [ -f $EV/$j/top1/.done ] || { $DE $PY tools/test.py $cfg $CK4 --eval bbox --out $EV/$j/top1/results.pkl --cfg-options evaluation.jsonfile_prefix=$EV/$j/top1 cudnn_benchmark=False && [ -f $EV/$j/top1/navsim_pred.pkl ] && touch $EV/$j/top1/.done; } || return 1
            [ -d $o ] && [ ! -f $o/DONE ] && mv $o $o.part_$(date +%s)
            [ -f $o/DONE ] || $DE $PY $C2/dump_eval_split_agent_c2.py $cfg $CK4 --ref-pred $EV/$j/top1/navsim_pred.pkl --out $o --workers 5;;
  esac; }
JOBS=(navtest navhard feat_5000_7500 feat_12500_7500 feat_20000_7500 feat_27500_7500 tune_0_9052 tune_9052_9051 tune_18103_9051 tune_27154_9051 held_36205_9005)
if ! done_ seldump; then
  stopchk; wait_gpus 60000 0 1 2 3; Q=$SEL/queue; R=$Q/run_$$_$(date +%s); mkdir -p $R $SEL/dump; log "선택·평가 덤프 작업 ${#JOBS[@]} 개"
  slot(){ local g=$1 j; for j in "${JOBS[@]}"; do
      [ -f $Q/$j.done ] && continue; ls $R/*.failed >/dev/null 2>&1 && return 1; [ -f $P/STOP ] && return 3
      mkdir $R/$j.claim 2>/dev/null || continue
      if job $g $j >> $LG/sel_$j.log 2>&1; then touch $Q/$j.done; log "  $j 끝(GPU$g)"; else touch $R/$j.failed; log "  $j 실패($LG/sel_$j.log)"; return 1; fi; done; }
  pids=(); for k in $(seq ${SLOTS:-3}); do for g in 0 1 2 3; do slot $g & pids+=($!); done; done
  for p_ in "${pids[@]}"; do wait $p_; done; stopchk
  for j in "${JOBS[@]}"; do [ -f $Q/$j.done ] || die "선택·평가 덤프 $j 미완료($LG/sel_$j.log)"; done; mark seldump
fi

# ---- 8) 선택 스택 다시 학습(navtrain 만)
X=$SEL/dump; H=$SEL/heads_x/heads.pt
SA="--chains $CH --ego $EGO --heads $H --ec-chosen $ECS/chosen.json --ec-learned $ECS/learned_head.pkl --out $SEL/judge"
if ! done_ select; then
  stopchk; log "안전 헤드 → 교체 판정기(CPU)"
  [ -f $H ] || CUDA_VISIBLE_DEVICES="" $PY tools/navsim/safety_scorer/train_heads.py --extra --threads 12 --train $X/feat_* --out $SEL/heads_x > $LG/heads.log 2>&1 || die "안전 헤드($LG/heads.log)"
  [ -f $SEL/judge/judge.pkl ] || navpy $J/select_fit.py fit --dirs $X/tune_0_9052 $X/tune_9052_9051 $X/tune_18103_9051 $X/tune_27154_9051 $SA > $LG/judge_fit.log 2>&1 || die "판정기 학습($LG/judge_fit.log)"
  [ -f $SEL/judge/held_eval.json ] || navpy $J/select_fit.py held --dirs $X/held_36205_9005 $SA > $LG/judge_held.log 2>&1 || die "보류 확인($LG/judge_held.log)"
  log "$(tail -n 1 $LG/judge_held.log)"; mark select
fi

# ---- 9) 적용 → 공식 채점(선택 전·뒤)
newdir(){ [ -d $1 ] && mv $1 $1.part_$(date +%s); return 0; }
score_one(){ local sp=$1 d=$2 i=$3; [ -f $d/.scored ] && return 0; newdir $d/epdms
  if [ $sp = navtest ]; then ( source scripts/navsim/navsim_env.sh; THREADS=8 bash tools/navsim/run_navsim_eval_cpu8.sh $d/navsim_pred.pkl $d/epdms $i ) > $d/score.log 2>&1 8>&- 9>&-
  else THREADS=8 bash scripts/navsim/run_navhard_eval_cpu8.sh $d/navsim_pred.pkl $d/epdms $i > $d/score.log 2>&1 8>&- 9>&-; fi && touch $d/.scored; }
if ! done_ eval; then
  stopchk
  for sp in navtest navhard; do
    i=$I_TE; [ $sp = navhard ] && i=$I_NH; E=$EV/$sp; ref=$E/top1/navsim_pred.pkl; L=$LG/apply_$sp.log
    [ -f $E/sf/navsim_pred.pkl ] || { newdir $E/sf; CUDA_VISIBLE_DEVICES="" $PY tools/navsim/safety_scorer/apply_split.py --modes-dir $X/$sp --ref-pred $ref --heads $H --rule-json $RULE --out-dir $E/sf >> $L 2>&1; } || die "안전 필터 $sp($L)"
    [ -f $E/sf_ec/navsim_pred.pkl ] || { newdir $E/sf_ec; navpy tools/navsim/ec_consistency/apply_ec_split.py --modes-dir $X/$sp --ref-pred $ref --filter-pred $E/sf/navsim_pred.pkl --heads $H --rule-json $RULE \
        --chosen $ECS/chosen.json --learned $ECS/learned_head.pkl --infos $i --mapping $sp --out-dir $E/sf_ec >> $L 2>&1; } || die "EC $sp($L)"
    [ -f $E/sf_ec_ag/apply_stats.json ] || { newdir $E/sf_ec_ag; navpy $J/apply_judge_split.py --modes-dir $X/$sp --ref-pred $ref --ec-dir $E/sf_ec --heads $H --rule-json $RULE --ec-chosen $ECS/chosen.json \
        --ec-learned $ECS/learned_head.pkl --models $SEL/judge/judge.pkl --infos $i --seed 0 --mapping $sp --out-dir $E/sf_ec_ag >> $L 2>&1; } || die "판정기 $sp($L)"
  done
  log "공식 채점(CPU)"
  for d in top1 sf_ec_ag; do for sp in navtest navhard; do i=$I_TE; [ $sp = navhard ] && i=$I_NH; stopchk; score_one $sp $EV/$sp/$d $i || die "채점 $sp $d($EV/$sp/$d/score.log)"; done; done
  $PY $J/summary.py --eval $EV --held $SEL/judge/held_eval.json --grpo $GR/run_s0 --out $P/summary_final.json > $LG/summary.log 2>&1 || die "요약($LG/summary.log)"
  tee -a $LOG < $LG/summary.log; mark eval
fi
touch $P/DONE; date '+%F %T' > results/NAVSIM_EVAL_DONE; log "끝 — results/NAVSIM_EVAL_DONE"
