#!/usr/bin/env bash
# 신규(2026-12-15, 준비만 — 실행은 사용자 승인 뒤): NAVSIM 기하정보 언어 모델 사슬 뒤의 주행 모델 사슬. 본보기 = scripts/nusc_pipeline/post_sft_20261215_s1g4.sh.
#   시작 조건: navtrain 지표 캐시 완료 표식 → results/teacher_v4hs2_navsim/DONE. 둘 다 생긴 뒤에 GPU 잠금(results/.gpu_chain.lock, fd 8)을 얻고 GPU 를 쓰는 마지막 단계(seldump)까지 쥔다.
#   단계:
#     geom      교사 기하 사전(navtrain·navtest·navhard) + 보정표(CPU)
#     preflight 실제 캐시로 짧게 끝까지(1·2 단계 학습, 덤프, MCMC 정답, GRPO, 선택 덤프·채점). 실행마다 새 폴더. PREFLIGHT=0 이면 건너뜀
#     stage1    1 단계(GPU 4 장 × 16 = 64, 43,551 step) → EMA
#     stage2    2 단계(STAGE2_GPUS=4(기본)|2|1, 모두 48 표본 × 21,510 step) → EMA. 시작 전에 1 단계 EMA 의 적재를 엄격히 검사
#     mcmc      navtrain 덤프 → MCMC 정답(CPU) → 미세조정 25,812 iter → EMA
#     grpo      초기 모델 덤프·기준값 → σ_ref → GRPO 3,000 step → final_ema
#     seldump   선택 스택 학습용 navtrain 덤프 + navtest·navhard 추론·덤프(GPU 4 장 작업 대기열) → 끝나면 GPU 잠금을 놓는다
#     select    안전 헤드·교체 판정기 다시 학습(navtrain 만) → 보류 1 회 확인(CPU)
#     eval      navtest·navhard 에 안전 필터 → EC → 판정기 적용, 공식 EPDMS(선택 전·뒤), 점수 검사, 요약
#   다시 실행하면 이어서 한다. 작은 단계마다 입력 서명(앞 단계 번호·체크포인트·config 와 그 부모·코드)을 markers/<이름>.{begin,done} 에 적고, 서명이 같을 때만 건너뛰거나
#     중간부터 잇는다. 달라졌으면 옛 산출물을 <이름>.old_<시각> 으로 옮기고 다시 한다. 앞 단계를 다시 하면 뒤 단계도 모두 다시 한다.
#     단, 긴 학습(stage1·stage2·sft·grpo)의 산출물이 있는데 앞 학습을 다시 하지 않았는데도 서명이 다르면 멈추고 무엇이 바뀌었는지 적는다:
#       REDO_OK=1        → 다시 학습      KEEP="stage1 stage2" → 결과에 영향 없는 변경이라고 보고 그 단계의 산출물을 그대로 쓴다(KEEP=all = 모든 단계. 기록이 남는다)
#   끝: results/navsim_pipeline_v4hs2/DONE 과 results/NAVSIM_EVAL_DONE(B2D 사슬이 기다리는 표식). 실패: PIPE_FAIL(이유) 후 종료(잠금 풀림).
#   중지: touch results/navsim_pipeline_v4hs2/STOP(새 단계·새 작업을 시작하지 않음). 바로 끝내기: kill <chain.pid 의 값> — 자식까지 모두 끝낸다. 재개: PIPE_FAIL/STOP 을 치우고 다시 실행.
#   확인만: DRY=1 bash 이 파일(입력 파일·config 를 확인하고 끝. GPU·잠금 안 씀).
#   실행(승인 뒤): setsid nohup bash scripts/navsim/post_vlm_v4hs2_20261215.sh > results/navsim_pipeline_v4hs2/chain.out 2>&1 < /dev/null &
set -u
ROOT=/home1/irteam/data-vol1/github/PseudoLanguage-WAM; cd $ROOT || exit 1
source /home1/irteam/data-vol1/hipad_env.sh >/dev/null 2>&1
export PYTHONPATH=. CUDA_DEVICE_ORDER=PCI_BUS_ID PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 OPENBLAS_CORETYPE=SkylakeX HIPAD_ALLOW_GPU0=1
unset HIPAD_DAF_DETERMINISTIC
PYB=/home1/irteam/data-vol1/anaconda3/envs/hipad_bw/bin; PY=$PYB/python
STAGE2_GPUS=${STAGE2_GPUS:-4}; PREFLIGHT=${PREFLIGHT:-1}; DRY=${DRY:-0}; REDO_OK=${REDO_OK:-0}; KEEP=${KEEP:-}
P=results/navsim_pipeline_v4hs2; LG=$P/logs; MK=$P/markers; TV=results/teacher_v4hs2_navsim
D=configs/navsim/c2_final_v4hs2; J=tools/navsim/pipeline_v4hs2; C2=tools/navsim/c2_final; N=tools/navsim
MCACHE=/home1/irteam/data-vol1/datasets/navsim/exp/metric_cache_navtrain; MB=build_metric_cache_navtrain_20261215.sh
CACHE=data/navsim/laq_cache_v4hs2; CACHE_NH=data/navsim/laq_cache_v4hs2_navhard
ID=data/infos/navsim_20261019; NHD=data/infos/navsim_navhard_20261105; I_TR=$ID/navsim_navtrain.pkl; I_TE=$ID/navsim_navtest.pkl; I_NH=$NHD/navsim_navhard_two_stage.pkl
TM=/home1/irteam/data-vol1/nas_mirror/nuscenes_original_junhan/phd_thesis/navsim/teacher/navsim_gt_v2sensor_20261019; KM=/home1/irteam/data-vol1/src/HiP-AD/data/kmeans
IN_TR="$I_TR $TM/teacher_map_navtrain.pkl $ID/navsim_ego_input_navtrain.pkl $KM/navsim_v2_det_900.npy $KM/navsim_v2_map_100.npy $KM/navsim_v2_motion_6.npy $KM/navsim_v2_plan_temp_3x16.npy"
IN_TE="$I_TE $TM/teacher_map_navtest.pkl $ID/navsim_ego_input_navtest.pkl"; IN_NH="$I_NH $NHD/teacher_map_navhard.pkl $NHD/navsim_ego_input_navhard.pkl"
NUIM=ckpts/cascade_mask_rcnn_r50_fpn_coco-20e_20e_nuim_20201009_124951-40963960.pth   # 1 단계 영상 백본 초기값
CH=$P/chains/chains_ext.npz; EGO=$P/chains/ego_infos_ext.npz
RULE=results/navsim_safety_scorer_safe_20261117/rule_chosen.json; ECS=results/navsim_ec_consistency_20261123/select_s0;
WD1=results/hipad_navsim_c2final_v4hs2_stage1_ddp4; IT1=43551; FIN1=results/hipad_navsim_c2final_v4hs2_stage1_final_ema.pth
case $STAGE2_GPUS in 1) G2=0; IT2=129060;; 2) G2=0,1; IT2=64530;; 4) G2=0,1,2,3; IT2=21510;; *) echo "STAGE2_GPUS=1|2|4"; exit 1;; esac
WD2=results/hipad_navsim_c2final_v4hs2_stage2_ddp$STAGE2_GPUS; FIN2=results/hipad_navsim_c2final_v4hs2_stage2_final_ema.pth; CF2=$D/stage2_train_ddp$STAGE2_GPUS.py
WD3=results/hipad_navsim_c2final_v4hs2_stage3_sft_mcmc; IT3=25812; CK3=$WD3/iter_${IT3}_ema.pth
GR=$P/grpo; CK4=$GR/run_s0/final_ema.pth; SEL=$P/select; EV=$P/eval; NHC=$EV/navhard/navhard_test.py
GD=3   # 한 장 단계(덤프·미세조정·GRPO)의 GPU. 도구 규칙 때문에 3 번(1 번은 MCMC 덤프·GRPO 도구가 막음)
# 서명에 넣는 코드: 모델·데이터 코드, 채점 코드, 선택 스택 코드
MODEL="mmdet3d_plugin models tools/c2_navsim_register.py tools/c2_final_v4h_A_register.py tools/c2_r_register.py tools/c2_re_register.py tools/c2_rp_register.py tools/det_dn_register.py
  tools/map_gap_register.py tools/navsim_v2_teacher_register.py tools/nusc_pilot_register.py tools/plan_diffusion_map_register.py $J/register.py $J/lang_map_navsim.py"
SCORER="$MCACHE/.complete.json $N/grpo_scorer.py"; SELCODE="$N/safety_scorer $N/ec_consistency $N/epdms90 $N/epdms91 $N/epdms92 $N/epdms92_lang $J/atomic_feats.py"

inputs_ok(){ local f bad=0
  for f in $D/{stage1_train_ddp4,stage2_train_ddp$STAGE2_GPUS,sft_mcmc,test,test_navtrain,grpo_s0}.py \
    $J/{grpo_entry,make_navhard_cfg,make_preflight_sft,build_geom_reghead,calib_geom,select_fit,apply_judge_split,summary,dump_plan_parallel,check_stage_load,check_scores,atomic_feats,sig_list}.py \
    $IN_TR $IN_TE $IN_NH $NUIM ckpts/resnet50-19c8e357.pth $CH $EGO $RULE $ECS/chosen.json $ECS/learned_head.pkl scripts/navsim/navsim_env.sh; do [ -s $f ] || { echo "없음(또는 빈 파일): $f"; bad=1; }; done
  CUDA_VISIBLE_DEVICES="" $PY $J/make_configs.py --check 2>/dev/null | grep -qx CONFIGS_OK || { echo "config 가 생성기와 다르거나, 옛 경로가 남았거나, config 가 읽는 파일이 없다: $PY $J/make_configs.py --check"; bad=1; }; return $bad; }
if [ $DRY = 1 ]; then
  inputs_ok && echo "INPUTS_OK"; for f in $TV/DONE $MCACHE/.complete.json $CACHE/_index $CACHE_NH/_index; do [ -e $f ] && echo "있음 $f" || echo "아직 없음 $f"; done
  echo "2 단계 GPU $G2, $IT2 iter; 끝난 단계: $(cd $MK 2>/dev/null && ls *.done 2>/dev/null | sed 's/.done//' | tr '\n' ' ')"; exit 0
fi

# ---- 공통
mkdir -p $LG $MK; LOG=$P/pipeline.log
log(){ echo "[$(date '+%F %T')] $*" | tee -a $LOG; }
die(){ log "[중단] $*"; echo "$(date '+%F %T') $*" > $P/PIPE_FAIL; exit 1; }
stopchk(){ [ -f $P/STOP ] && { log "STOP 표식 — 새 단계를 시작하지 않고 종료"; exit 3; }; return 0; }
# 오래 도는 명령은 모두 뒤에서 돌리고 wait 한다 → TERM 을 바로 받는다. 자식은 잠금 fd(8·9)를 물려받지 않는다.
run(){ "$@" 8>&- 9>&- & wait $!; }
nap(){ run sleep $1; }
tree(){ local c; echo $1; for c in $(pgrep -P $1 2>/dev/null); do tree $c; done; }
alive(){ [ -e /proc/$1 ] && ! grep -q '^State:[[:space:]]*Z' /proc/$1/status 2>/dev/null; }
endtree(){ # 프로세스들과 그 자손을 TERM, 30 초 안에 안 끝나면 KILL
  local a q i; a=$(for q in "$@"; do tree $q; done); [ -n "$a" ] || return 0; kill $a 2>/dev/null
  for i in $(seq 60); do for q in $a; do alive $q && { sleep 0.5; continue 2; }; done; break; done
  for q in $a; do alive $q && kill -9 $q 2>/dev/null; done; return 0; }
cleanup(){ trap '' TERM INT; endtree $(jobs -p); }
reap(){ # 앞 실행이 남긴 프로세스 정리: 인자 가운데 $1(작업 폴더)이 그대로 있고, 내 것이고, 이 저장소에서 도는 python 만
  local p a=(); for p in $(pgrep -u $(id -u) -f -- "$1" 2>/dev/null); do
    [ "$(readlink /proc/$p/cwd)" = "$(readlink -f $ROOT)" ] && [[ "$(readlink /proc/$p/exe)" == *python* ]] && tr '\0' '\n' 2>/dev/null < /proc/$p/cmdline | grep -qxF -- "$1" && a+=($p); done
  [ ${#a[@]} = 0 ] && return 0; log "[정리] $1 을 쓰던 남은 프로세스 ${a[*]} 를 끝낸다"; endtree "${a[@]}"; }
navpy(){ ( source scripts/navsim/navsim_env.sh; export CUDA_VISIBLE_DEVICES="" PYTHONPATH=.; exec $NAVSIM_PY "$@" ); }
cpupy(){ env CUDA_VISIBLE_DEVICES="" $PY "$@"; }
gpuenv(){ echo "CUDA_VISIBLE_DEVICES=$1 HEADROOM_ALLOW_GPU=$1 C2NAV_ALLOW_GPU=$1 UNIFIED_GRPO_GPU=$1 EPDMS92_ALLOW_GPU2=1"; }

exec 9>$P/.lock; flock -n 9 || { echo "이미 실행 중"; exit 1; }
trap cleanup EXIT; trap 'exit 143' TERM INT
[ -f $P/PIPE_FAIL ] && { echo "PIPE_FAIL 있음 — 원인을 고친 뒤 치우고 다시 실행: $(cat $P/PIPE_FAIL)"; exit 1; }
inputs_ok >> $LOG 2>&1 || die "입력 확인 실패($LOG)"
rm -f -- "${P:?}/DONE" results/NAVSIM_EVAL_DONE   # 이 실행이 끝까지 확인한 뒤 다시 쓴다
echo $$ > $P/chain.pid; log "시작 pid $$ (2 단계 GPU $STAGE2_GPUS 장, 사전 점검 $PREFLIGHT)"

# ---- 서명: need 이름 산출물... -- 입력... → 0 = 해야 함(산출물 자리는 비었거나 같은 입력의 중간 결과), 1 = 같은 입력으로 이미 끝남.  finish 이름 = 끝냄
TRAIN="stage1 stage2 sft grpo"
same(){ [ -f $1 ] && [ -f $2 ] && cmp -s <(grep -v '^# ' $1) $2; }
stale(){ local m; m=$(diff <(grep -v '^# ' $2) $MK/$1.now | grep '^[<>]' | awk '{print $3}' | sort -u | head -6 | tr '\n' ' ')
  die "$1: 이미 학습한 결과가 있는데 입력이 달라졌다(${m}… 전체 $P/changed.log). 다시 학습하려면 REDO_OK=1, 그대로 쓰려면 KEEP=\"$1\"(모든 단계면 KEEP=all)"; }
pre(){ # 사전 점검에 GPU 를 쓰기 전에, 끝난 학습의 서명이 달라졌는지 미리 본다. 1 = 이 학습부터는 어차피 다시 하므로 뒤는 볼 필요 없음
  local n=$1 k="${MK:?}/${1:?}" o=$2; shift 2; { [ -f $k.done ] && [ -e $o ] && [ $REDO_OK != 1 ] && [ ! -f $k.redo ]; } || return 1
  [[ " $KEEP " == *" $n "* || "$KEEP" = all ]] && return 0
  $PY $J/sig_list.py $MK "$@" > $k.now || die "서명 계산 실패 $n"; same $k.done $k.now || { diff <(grep -v '^# ' $k.done) $k.now >> $P/changed.log; stale $n $k.done; }; rm -f -- "${k:?}.now"; return 0; }
need(){ local n=$1 k="${MK:?}/${1:?}" o=() x old="" miss=0 have=0 ts m later=0; shift; while [ "$1" != -- ]; do o+=("$1"); shift; done; shift
  $PY $J/sig_list.py $MK "$@" > $k.now || die "서명 계산 실패 $n"
  for x in ${o[@]+"${o[@]}"}; do if [ -e $x ]; then have=1; else miss=1; fi; done
  if [ $miss = 0 ] && same $k.done $k.now; then rm -f -- "${k:?}.now" "${k:?}.redo"; return 1; fi
  for x in done begin; do [ -f $k.$x ] && { old=$k.$x; break; }; done
  if [ -n "$old" ] && ! same $old $k.now; then
    { echo "[$(date '+%F %T')] $n 입력이 달라짐:"; diff <(grep -v '^# ' $old) $k.now; } >> $P/changed.log
    if [[ " $KEEP " == *" $n "* || "$KEEP" = all ]] && { [ $miss = 0 ] || [[ $old == *.begin ]]; }; then
      log "[주의] $n: 입력이 달라졌지만 KEEP 지정이라 산출물을 그대로 쓴다($P/changed.log)"
      { cat $k.now; grep '^# ' $old; echo "# KEEP $(date '+%F %T')"; } > $k.tmp; mv $k.tmp $old
      if [[ $old == *.done ]]; then rm -f -- "${k:?}.now"; return 1; fi
    elif [[ " $TRAIN " == *" $n "* ]] && [ $have = 1 ] && [ $REDO_OK != 1 ] && [ ! -f $k.redo ]; then   # 지킬 산출물이 있을 때만 묻는다
      stale $n $old
    fi
  fi
  if [[ " $TRAIN " == *" $n "* ]]; then for m in $TRAIN; do [ $later = 1 ] && touch $MK/$m.redo; [ $m = $n ] && later=1; done; fi   # 앞 학습을 다시 하면 뒤 학습은 묻지 않고 다시 한다
  if [ ! -f $k.done ] && same $k.begin $k.now; then rm -f -- "${k:?}.now"; log "$n: 같은 입력의 중간 결과에서 이어서"; return 0; fi
  ts=$(date +%m%d_%H%M%S_%N)
  for x in ${o[@]+"${o[@]}"}; do if [ -L $x ]; then rm -- "${x:?}"; elif [ -e $x ]; then log "$n: 옛 산출물 $x → $x.old_$ts"; mv $x $x.old_$ts || die "옮기기 실패 $x"; fi; done
  rm -f -- "${k:?}.done" "${k:?}.redo"; mv $k.now $k.begin; return 0; }
finish(){ local k="${MK:?}/${1:?}"; [ -f $k.begin ] || die "표식 순서 오류 $1"
  { { cat $k.begin; echo "# id $(date +%s%N)"; echo "# 끝 $(date '+%F %T')"; } > $k.tmp && mv $k.tmp $k.done && rm -- "${k:?}.begin"; } || die "표식 쓰기 실패 $1"; log "== $1 끝"; }

# ---- GPU 잠금·빈 GPU
LOCKED=0
lock8(){ [ $LOCKED = 1 ] && return 0; exec 8>results/.gpu_chain.lock; local n=0
  until flock -n 8; do stopchk; [ $((n % 60)) = 0 ] && log "다른 체인이 GPU 잠금을 쥐고 있음 → 대기"; n=$((n + 1)); nap 10; done; LOCKED=1; rm -f -- "${P:?}/GPU_PART_DONE"; log "GPU 잠금 얻음"; }
wait_gpus(){ local need=$1 g v ok bad=0 t0=0; shift; lock8
  while :; do ok=1
    for g in "$@"; do v=$(timeout 60 nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i $g 2>/dev/null 8>&- 9>&- | tr -d ' ')
      if [[ $v =~ ^[0-9]+$ ]]; then [ $v -ge $need ] || { [ $ok = 1 ] && ok=0; }; else ok=-1; log "[주의] GPU $g 의 nvidia-smi 출력이 숫자가 아니다: '${v:0:80}'"; fi; done
    if [ $ok = -1 ]; then bad=$((bad + 1)); [ $bad -ge 5 ] && die "nvidia-smi 를 5 번 잇달아 읽지 못했다"; else bad=0; fi
    [ $ok = 1 ] && return 0; stopchk
    [ $(( $(date +%s) - t0 )) -ge 1800 ] && { log "GPU $* 대기(빈 메모리 ≥ $need MiB)"; t0=$(date +%s); }; nap 60; done; }

# ---- 0) 지표 캐시(잠금 전에) → 언어 모델 사슬 → GPU 잠금
builder_alive(){ local p a; for p in $(pgrep -u $(id -u) -f "$MB|run_metric_caching.py" 2>/dev/null); do a=$(tr '\0' '\n' 2>/dev/null < /proc/$p/cmdline) || continue
    { sed -n 2p <<< "$a" | grep -q "$MB\$"; } && return 0
    { sed -n 2p <<< "$a" | grep -q 'run_metric_caching.py$' && grep -qx "metric_cache_path=$MCACHE" <<< "$a"; } && return 0; done; return 1; }
n=0; dead=0
while [ ! -f $MCACHE/.complete.json ]; do stopchk
  if builder_alive; then dead=0; else dead=$((dead + 1)); fi
  [ $dead -ge 3 ] && [ ! -f $MCACHE/.complete.json ] && die "navtrain 지표 캐시가 완성되지 않았고 만드는 프로세스도 없다(scripts/navsim/$MB, 로그 $P/prep/metric_cache_navtrain.log)"
  [ $n -ge 1440 ] && die "navtrain 지표 캐시를 24 시간 넘게 기다렸다"; [ $((n % 30)) = 0 ] && log "navtrain 지표 캐시 대기"; n=$((n + 1)); nap 60; done
grep -q '"tokens": 103288\b' $MCACHE/.complete.json || die "지표 캐시 완료 표식의 token 수가 103,288 이 아니다: $(head -c 200 $MCACHE/.complete.json)"
n=0; while [ ! -f $TV/DONE ]; do
  [ -f $TV/FAIL ] && [ $((n % 180)) = 0 ] && log "[주의] 앞 사슬 실패 표식 $TV/FAIL — 고쳐서 다시 돌면 이어서 기다린다"
  stopchk; n=$((n + 1)); nap 10; done   # 10 초 간격: 앞 사슬이 잠금을 놓은 직후 바로 얻으려고
[ -f $P/GPU_PART_DONE ] || lock8        # GPU 단계가 모두 끝난 뒤의 재개(CPU 만)면 잡지 않는다. GPU 가 필요해지면 wait_gpus 가 잡는다

# ---- 1) 교사 기하 사전
if need geom $P/geom -- t:$TV/DONE $(ls $TV/tau/* 2>/dev/null) $I_TR $I_TE $I_NH $CH $J/build_geom_reghead.py $J/calib_geom.py; then
  stopchk; mkdir -p $P/geom
  for s in navtrain navtest navhard; do
    case $s in navtrain) i=$I_TR; c=$CACHE;; navtest) i=$I_TE; c=$CACHE;; navhard) i=$I_NH; c=$CACHE_NH;; esac
    run cpupy $J/build_geom_reghead.py --cache_root $c --split $s --pkl $i --tau_dir $TV/tau --out $P/geom/teacher_geom_$s.npz --jobs 24 > $LG/geom_$s.log 2>&1 || die "기하 사전 $s($LG/geom_$s.log)"
  done
  run cpupy $J/calib_geom.py --geom $P/geom/teacher_geom_navtrain.npz --chains $CH --out $P/geom/calib_teacher_geom.json > $LG/calib.log 2>&1 || die "보정표($LG/calib.log)"
  finish geom
fi
if need navhard_cfg $NHC -- cfg:$D/test.py $J/make_navhard_cfg.py; then
  mkdir -p $EV/navhard; run cpupy $J/make_navhard_cfg.py --base $D/test.py --out $NHC --cache_root $CACHE_NH --jsonfile_prefix $EV/navhard/top1 >> $LG/navhard_cfg.log 2>&1 || die "navhard config($LG/navhard_cfg.log)"; finish navhard_cfg
fi

# ---- 학습 공통
at(){ local r; r=$(readlink $1/latest.pth 2>/dev/null); r=${r##*_}; r=${r%.pth}; [[ $r =~ ^[0-9]+$ ]] && echo $r || echo 0; }
train(){ # train <cfg> <wd> <gpus> <max_iter> <port> [--cfg-options ...] — 실패하면 latest 에서 한 번 더. 그사이 latest 가 나아갔으면 횟수를 다시 센다
  local cfg=$1 wd=$2 g=$3 mx=$4 port=$5 n try=0 rc tl from; shift 5; n=$(echo $g | tr ',' '\n' | wc -l); mkdir -p $wd
  while :; do
    [ -f $wd/iter_$mx.pth ] && [ -f $wd/ema_iter_$mx.pth ] && return 0
    reap $wd; from=$(at $wd)
    local a=(--no-validate --work-dir $wd --seed 0); [ -f $wd/latest.pth ] && a+=(--resume-from $wd/latest.pth)
    tl=$wd/train_stdout_$(date +%m%d_%H%M%S).log; log "학습 $cfg → $wd GPU[$g] ${a[*]:5}"
    if [ $n = 1 ]; then run env $(gpuenv $g) $PY tools/train.py $cfg "${a[@]}" "$@" > $tl 2>&1
    else run env CUDA_VISIBLE_DEVICES=$g $PYB/torchrun --nproc_per_node=$n --master_port=$port tools/train.py $cfg --launcher pytorch "${a[@]}" "$@" > $tl 2>&1; fi; rc=$?
    [ -f $wd/iter_$mx.pth ] && [ -f $wd/ema_iter_$mx.pth ] && return 0
    tail -n 300 $tl | grep -qiE "loss is nan|non-finite|FloatingPointError" && die "학습 발산(NaN) $tl"
    [ $(at $wd) -gt $from ] && { log "  이번 시도에서 $from → $(at $wd) iter 로 나아감 → 재시도 횟수를 다시 센다"; try=0; }
    try=$((try + 1)); [ $try -ge 2 ] && die "학습 실패 rc=$rc, 나아가지 못하고 두 번($tl)"
    log "[주의] 학습 실패 rc=$rc($tl) → 60 초 뒤 latest 에서 한 번 더"; stopchk; nap 60
  done; }
ema(){ [ -f $1/iter_$2_ema.pth ] || run cpupy tools/ema_to_ckpt.py $1 $2 --config $3 >> $LG/ema.log 2>&1 || die "EMA 실패 $1($LG/ema.log)"; }
link(){ ln -sfn "$(basename $2)/iter_$3_ema.pth" $1 || die "링크 실패 $1"; [ "$(readlink -f $1)" = "$(readlink -f $2/iter_$3_ema.pth)" ] || die "링크 $1 이 다른 파일을 가리킨다"; }
chk(){ run cpupy $N/grpo/check_load.py --config $1 --ckpt $2 >> $LG/check_load.log 2>&1 || die "엄격 적재 실패 $1 ← $2($LG/check_load.log)"; }
chk12(){ run cpupy $J/check_stage_load.py --config $CF2 --ckpt $1 >> $LG/check_load.log 2>&1 || die "1 단계 → 2 단계 적재 검사 실패 $1($LG/check_load.log)"; }
watch_eta(){ while sleep 1800 && kill -0 $$ 2>/dev/null; do $PY - $1 $2 "$3" >> $P/eta.log 2>/dev/null <<'PYEOF'
import glob, json, statistics, sys, time
r = [json.loads(l) for f in sorted(glob.glob(sys.argv[1] + "/*.log.json")) for l in open(f) if '"mode": "train"' in l]
if len(r) >= 3:
    t = statistics.median(x["time"] for x in r[-200:]); it, mx = r[-1]["iter"], int(sys.argv[2])
    print(time.strftime("[%F %T]"), sys.argv[3], f"iter {it}/{mx}, {t:.3f} s/iter, 끝 예상", time.strftime("%m-%d %H:%M", time.localtime(time.time() + (mx - it) * t)), flush=True)
PYEOF
  done; }
grpo(){ local m=$1; shift; env $(gpuenv $GD) $PY $J/grpo_entry.py $m "$@"; }

# 긴 학습 네 개의 입력
DN=$P/dump_navtrain; M=$P/mcmc
S1="@geom cfg:$D/stage1_train_ddp4.py tools/train.py $MODEL $IN_TR $NUIM"; S2="@stage1 @geom $FIN1 cfg:$CF2 tools/train.py $MODEL $IN_TR"
S3="@mcmc_targets @stage2 @geom $FIN2 $M/targets_mcmc.npz cfg:$D/sft_mcmc.py tools/train.py $MODEL $IN_TR"
GI="@sft @geom $CK3 cfg:$D/sft_mcmc.py $MODEL $IN_TR $M/targets_mcmc.npz $N/grpo $J/grpo_entry.py"
S4="@grpo_dump @grpo_b0 @grpo_sigma $GI cfg:$D/grpo_s0.py tools/grpo_unified $SCORER"   # 보상 가중치는 grpo_s0.py 의 부모(configs/grpo_unified/navsim_base.py)에 있고, cfg: 항목이 부모까지 서명에 넣는다
pre stage1 $FIN1 $S1 && pre stage2 $FIN2 $S2 && pre sft $CK3 $S3 && pre grpo $CK4 $S4

# ---- 2) 사전 점검(실제 캐시, 짧게) — 수치는 쓰지 않는다. 폴더는 실행마다 새로 만든다
if [ $PREFLIGHT = 1 ] && need preflight -- @geom cfg:$D/stage1_train_ddp4.py cfg:$CF2 cfg:$D/sft_mcmc.py cfg:$D/test.py cfg:$D/test_navtrain.py cfg:$D/grpo_s0.py $MODEL $J $C2 $N/grpo tools/grpo_unified; then
  stopchk; wait_gpus 60000 0 1 2 3; F=$P/preflight/run_$(date +%m%d_%H%M%S)_$$; mkdir -p $F; log "사전 점검 시작($F)"
  pf(){ local n=$1; shift; run "$@" > $F/$n.log 2>&1 || die "사전 점검 $n($F/$n.log)"; log "  사전 점검 $n 통과"; stopchk; }
  O="checkpoint_config.interval=30 log_config.interval=5"
  train $D/stage1_train_ddp4.py $F/s1 0,1,2,3 30 30351 --cfg-options runner.max_iters=30 $O; ema $F/s1 30 $D/stage1_train_ddp4.py; chk12 $F/s1/iter_30_ema.pth
  train $CF2 $F/s2 $G2 30 30361 --cfg-options runner.max_iters=30 $O load_from=$F/s1/iter_30_ema.pth; ema $F/s2 30 $CF2
  K=$F/s2/iter_30_ema.pth
  pf dump_plan env $(gpuenv $GD) $PY $C2/dump_plan_modes_navsim_c2.py $D/test_navtrain.py $K --out $F/dump --workers 8 --smoke_samples 2000
  pf mcmc navpy tools/mcmc_sft/gen_mcmc_targets_navsim.py --dump $F/dump --info $I_TR --metric_cache $MCACHE --out $F/mcmc --arms mcmc --workers 16 --limit_chain 100 --allow_smoke_dump --speed_bins ""
  # 미세조정·GRPO config 는 MCMC 정답 파일(아직 없음)을 읽는다 → 명령 확인용 임시 목표(사람 궤적)를 쓰는 config
  pf sft_cfg cpupy $J/make_preflight_sft.py --info $I_TR --out $F/sft_cfg; PS=$F/sft_cfg/preflight_sft.py
  train $PS $F/s3 $GD 12 0 --cfg-options runner.max_iters=12 checkpoint_config.interval=12 log_config.interval=6 load_from=$K; ema $F/s3 12 $PS
  pf grpo_dump grpo dump --model-config $PS --ckpt $K --out $F/grpo_dump --scene-select hash_first:60 --max-rl-frames 100
  pf grpo_sigma grpo train $D/grpo_s0.py --model-config $PS --init-ckpt $K --work-dir $F/gs --measure-sigma-ref 2 --no-b0 --no-mu-ref --no-resume
  pf grpo_train grpo train $D/grpo_s0.py --model-config $PS --init-ckpt $K --work-dir $F/gt --smoke --max-steps 2 --sigma-ref 1.0 --no-b0 --no-mu-ref --no-resume
  pf feat env $(gpuenv 0) HIPAD_DAF_DETERMINISTIC=1 $PY $C2/dump_eval_features_agent_c2.py $D/test.py $K --out $F/feat --start 5000 --count 24
  pf feat_score navpy $N/headroom/score_modes.py --modes $F/feat/modes.npz --out $F/feat/score --workers 8
  pf chain env $(gpuenv 2) HIPAD_DAF_DETERMINISTIC=1 $PY $C2/dump_chain_windows_agent_c2.py $D/test.py $K --chains $CH --out $F/chain --start 0 --count 24
  pf chain_score navpy $N/ec_consistency/score_chain_states.py --modes $F/chain/modes.npz --out $F/chain/score --workers 8
  finish preflight
fi

# ---- 3) 1 단계, 4) 2 단계
if need stage1 $WD1 $FIN1 -- $S1; then
  stopchk; wait_gpus 60000 0 1 2 3; watch_eta $WD1 $IT1 "1 단계" 9>&- 8>&- & we=$!
  train $D/stage1_train_ddp4.py $WD1 0,1,2,3 $IT1 30371; endtree $we
  ema $WD1 $IT1 $D/stage1_train_ddp4.py; link $FIN1 $WD1 $IT1; finish stage1
fi
if need stage2 $WD2 $FIN2 -- $S2; then
  stopchk; chk12 $FIN1; wait_gpus 40000 ${G2//,/ }; watch_eta $WD2 $IT2 "2 단계" 9>&- 8>&- & we=$!
  train $CF2 $WD2 $G2 $IT2 30381; endtree $we
  ema $WD2 $IT2 $CF2; link $FIN2 $WD2 $IT2; chk $D/sft_mcmc.py $FIN2; chk $D/test.py $FIN2; finish stage2
fi

# ---- 5) navtrain 덤프 → MCMC 정답 → 미세조정
DP=(0 2 3); NP=$(( ${#DP[@]} * ${DUMP_PPG:-4} ));   # 1 번 GPU 는 덤프 도구가 막음
if need dump_navtrain $DN -- @stage2 @geom $FIN2 cfg:$D/test_navtrain.py =구간$NP $MODEL $IN_TR $C2/dump_plan_modes_navsim_c2.py $J/dump_plan_parallel.py; then
  stopchk; wait_gpus 60000 ${DP[@]}; mkdir -p $DN; log "navtrain 덤프 GPU ${DP[*]} 구간 $NP 개"; pids=()
  part(){ local k=$1 t; for t in 1 2; do kill -0 $$ 2>/dev/null || return 1   # 사슬이 죽었으면 고아로 남아 다시 시작하지 않는다
      env $(gpuenv ${DP[$((k % ${#DP[@]}))]}) OMP_NUM_THREADS=2 $PY $J/dump_plan_parallel.py run $k $NP $D/test_navtrain.py $FIN2 --out $DN --workers 4 --scenes_per_shard 100 >> $LG/dump_navtrain_$k.log 2>&1 && return 0
      [ $t = 1 ] && { log "[주의] navtrain 덤프 구간 $k 실패 → 30 초 뒤 한 번 더"; sleep 30; }; done; return 1; }
  reap $DN; for k in $(seq 0 $((NP - 1))); do part $k 8>&- 9>&- & pids+=($!); done
  for k in ${!pids[@]}; do wait ${pids[$k]} || die "navtrain 덤프 구간 $k 두 번 실패($LG/dump_navtrain_$k.log)"; done
  run cpupy $J/dump_plan_parallel.py merge $NP $DN > $LG/dump_merge.log 2>&1 || die "덤프 합치기($LG/dump_merge.log)"; finish dump_navtrain
fi
if need mcmc_targets $M -- @dump_navtrain $I_TR $SCORER tools/mcmc_sft; then
  stopchk; mkdir -p $M; log "MCMC 정답 생성(CPU 16)"; reap $M
  run navpy tools/mcmc_sft/gen_mcmc_targets_navsim.py --dump $DN --info $I_TR --metric_cache $MCACHE --out $M --arms mcmc --workers 16 >> $LG/gen_mcmc.log 2>&1 || die "MCMC 정답($LG/gen_mcmc.log)"
  $PY - $M >> $LG/gen_mcmc.log 2>&1 8>&- 9>&- <<'PYEOF' || die "MCMC 정답 파일 검사($LG/gen_mcmc.log)"
import json, sys, numpy as np
d = sys.argv[1]
for a in ("gt", "mcmc"):
    z = np.load(f"{d}/targets_{a}.npz"); assert not bool(z["smoke"]) and len(z["token"]) == 152495 and z["gt_ego_plan_sft_2hz"].shape == (152495, 8, 2), a
st = json.load(open(f"{d}/stats.json")); assert not st["smoke"] and st["n_run"] == st["status_counts"]["chain"], st["status_counts"]
print("정답 파일 확인", st["status_counts"], "수용률", round(st["mcmc"]["accept_rate"], 3))
PYEOF
  log "$(tail -n 1 $LG/gen_mcmc.log)"; finish mcmc_targets
fi
if need sft $WD3 -- $S3; then
  stopchk; wait_gpus 40000 $GD; train $D/sft_mcmc.py $WD3 $GD $IT3 0; ema $WD3 $IT3 $D/sft_mcmc.py; chk $D/sft_mcmc.py $CK3; finish sft
fi

# ---- 6) GRPO(시드 0)
if need grpo_dump $GR/dump_all -- $GI; then
  stopchk; mkdir -p $GR; wait_gpus 40000 $GD; reap $GR/dump_all; log "GRPO 초기 모델 덤프 GPU$GD"
  run grpo dump --model-config $D/sft_mcmc.py --ckpt $CK3 --out $GR/dump_all --scene-select all >> $LG/grpo_dump.log 2>&1 || die "GRPO 덤프($LG/grpo_dump.log)"
  [ -f $GR/dump_all/DONE ] || die "GRPO 덤프에 DONE 이 없다"; finish grpo_dump
fi
if need grpo_b0 $GR/b0_stats.json -- @grpo_dump $SCORER $N/grpo; then
  run navpy $N/grpo/gate_score.py b0 --dump $GR/dump_all/dump.npz --out $GR --metric-cache $MCACHE --workers 16 > $LG/grpo_b0.log 2>&1 || die "GRPO 기준값($LG/grpo_b0.log)"; finish grpo_b0
fi
if need grpo_sigma $GR/sigma_wd -- $GI cfg:$D/grpo_s0.py tools/grpo_unified $SCORER; then
  stopchk; wait_gpus 40000 $GD; reap $GR/sigma_wd
  run grpo train $D/grpo_s0.py --model-config $D/sft_mcmc.py --init-ckpt $CK3 --work-dir $GR/sigma_wd --measure-sigma-ref 10 --no-b0 --no-mu-ref --no-resume > $LG/grpo_sigma.log 2>&1 || die "σ_ref($LG/grpo_sigma.log)"; finish grpo_sigma
fi
if need grpo $GR/run_s0 -- $S4; then
  SR=$($PY -c "import json; print(json.load(open('$GR/sigma_wd/sigma_ref.json'))['sigma_ref'])") || die "σ_ref 읽기"
  if [ ! -f $GR/run_s0/DONE ] && [ ! -f $GR/run_s0/G3_STOP.json ]; then
    stopchk; wait_gpus 40000 $GD; try=0
    while :; do
      reap $GR/run_s0; log "GRPO 학습 GPU$GD σ_ref $SR(시도 $try)"
      run grpo train $D/grpo_s0.py --model-config $D/sft_mcmc.py --init-ckpt $CK3 --work-dir $GR/run_s0 --sigma-ref $SR --b0-stats $GR/b0_stats.json --mu-ref $GR/dump_all/mu_ref.npz >> $LG/grpo_train.log 2>&1; rc=$?
      [ $rc = 0 ] && break
      [ $rc = 3 ] && { log "[주의] GRPO 감시 중단(G3) — 중단 시점 EMA 를 쓴다. 보고에 적을 것"; break; }
      try=$((try + 1)); { [ $rc -lt 128 ] || [ $try -ge 3 ]; } && die "GRPO 실패 rc=$rc($LG/grpo_train.log)"; log "[주의] GRPO 가 시그널로 끝남 rc=$rc → 60 초 뒤 latest 에서 다시"; stopchk; nap 60
    done
  fi
  [ -f $CK4 ] || die "$CK4 없음"; chk $D/test.py $CK4; chk $NHC $CK4; finish grpo
fi

# ---- 7) 선택 스택·평가 덤프: 작업 대기열(GPU 4 장, GPU 당 SLOTS 개). 작업마다 서명이 있고, 실패하면 한 번 더 한다
#   top1 은 공식 예측 파일(navsim_pred.pkl), 덤프는 그 파일과 비트 일치를 확인하며 16 후보를 남긴다 → 덤프는 같은 작업 안에서 top1 뒤에 돈다.
X=$SEL/dump
JOBS=(navtest navhard feat_5000_7500 feat_12500_7500 feat_20000_7500 feat_27500_7500 tune_0_9052 tune_9052_9051 tune_18103_9051 tune_27154_9051 held_36205_9005)
need_job(){ local j=$1; local I="@grpo @geom $CK4 $MODEL $C2 $N/headroom"
  case $j in navtest) I+=" cfg:$D/test.py $IN_TE tools/test.py $N/epdms92";; navhard) I+=" @navhard_cfg cfg:$NHC $IN_NH tools/test.py $N/epdms92";;
    feat_*) I+=" cfg:$D/test.py $IN_TR $SCORER";; *) I+=" cfg:$D/test.py $IN_TR $CH $SCORER $N/ec_consistency $N/epdms92";; esac
  case $j in navtest|navhard) need sel_$j $X/$j $EV/$j/top1 -- $I;; *) need sel_$j $X/$j -- $I;; esac; }
job(){ local g=$1 j=$2 o=$X/$2 s n k cfg t; local DE="env $(gpuenv $g) HIPAD_DAF_DETERMINISTIC=1 OMP_NUM_THREADS=2"
  reap $o; reap $o/score; case $j in
    feat_*) IFS=_ read -r k s n <<< $j; $DE $PY $C2/dump_eval_features_agent_c2.py $D/test.py $CK4 --out $o --start $s --count $n --workers 5 || return 1
            navpy $N/headroom/score_modes.py --modes $o/modes.npz --out $o/score --workers 12;;
    tune_*|held_*) IFS=_ read -r k s n <<< $j; $DE $PY $C2/dump_chain_windows_agent_c2.py $D/test.py $CK4 --chains $CH --out $o --start $s --count $n --workers 5 || return 1
            navpy $N/ec_consistency/score_chain_states.py --modes $o/modes.npz --out $o/score --workers 12;;
    navtest|navhard) cfg=$D/test.py; [ $j = navhard ] && cfg=$NHC; t=$EV/$j/top1; mkdir -p $t; reap $t/results.pkl
            [ -f $t/.done ] || { $DE $PY tools/test.py $cfg $CK4 --eval bbox --out $t/results.pkl --cfg-options evaluation.jsonfile_prefix=$t cudnn_benchmark=False && [ -s $t/navsim_pred.pkl ] && touch $t/.done; } || return 1
            [ -d $o ] && [ ! -f $o/DONE ] && mv $o $o.part_$(date +%s)
            [ -f $o/DONE ] || $DE $PY $C2/dump_eval_split_agent_c2.py $cfg $CK4 --ref-pred $t/navsim_pred.pkl --out $o --workers 5;;
  esac; }
stopchk; todo=(); for j in "${JOBS[@]}"; do need_job $j && todo+=($j); done
if [ ${#todo[@]} -gt 0 ]; then
  wait_gpus 60000 0 1 2 3; R=$SEL/queue/run_$(date +%m%d_%H%M%S)_$$; mkdir -p $R $X; log "선택·평가 덤프 작업 ${#todo[@]} 개: ${todo[*]}"
  slot(){ local g=$1 j t; for j in "${todo[@]}"; do
      kill -0 $$ 2>/dev/null || return 1; ls $R/*.failed >/dev/null 2>&1 && return 1; [ -f $P/STOP ] && return 3
      mkdir $R/$j.claim 2>/dev/null || continue
      for t in 1 2; do kill -0 $$ 2>/dev/null || return 1
        if job $g $j >> $LG/sel_$j.log 2>&1; then finish sel_$j; touch $R/$j.ok; continue 2; fi
        [ $t = 1 ] && { log "[주의] $j 실패(GPU$g) → 30 초 뒤 한 번 더"; sleep 30; }; done
      touch $R/$j.failed; log "  $j 두 번 실패($LG/sel_$j.log)"; return 1; done; }
  pids=(); for k in $(seq ${SLOTS:-3}); do for g in 0 1 2 3; do slot $g 8>&- 9>&- & pids+=($!); done; done
  for p_ in "${pids[@]}"; do wait $p_; done; stopchk
  for j in "${todo[@]}"; do [ -f $R/$j.ok ] || die "선택·평가 덤프 $j 미완료($LG/sel_$j.log)"; done
fi
touch $P/GPU_PART_DONE; if [ $LOCKED = 1 ]; then exec 8>&-; LOCKED=0; log "GPU 단계 끝 → GPU 잠금을 놓음(나머지는 CPU)"; fi

# ---- 8) 선택 스택 다시 학습(navtrain 만)
newdir(){ [ -e $1 ] && mv $1 $1.part_$(date +%s%N); return 0; }
H=$SEL/heads_x/heads.pt; SJ=$SEL/judge; EC="$ECS/chosen.json $ECS/learned_head.pkl"
SA="--chains $CH --ego $EGO --heads $H --ec-chosen $ECS/chosen.json --ec-learned $ECS/learned_head.pkl --out $SJ"
FE=(); TU=(); for j in "${JOBS[@]}"; do case $j in feat_*) FE+=($j);; tune_*) TU+=($j);; esac; done
if need heads $SEL/heads_x -- ${FE[@]/#/@sel_} $N/safety_scorer; then
  # 옛 보류 5,000 개(해시 순 0–4999) 목록 파일은 이 서버에 없어 도구의 겹침 검사는 건너뛴다. 학습 창은 5000 부터라 겹치지 않는다
  stopchk; log "안전 헤드 학습(CPU)"; HT=$SEL/heads_x.tmp_$(date +%s)_$$
  run cpupy $N/safety_scorer/train_heads.py --extra --threads 12 --train ${FE[@]/#/$X/} --out $HT > $LG/heads.log 2>&1 || die "안전 헤드($LG/heads.log)"
  [ -s $HT/heads.pt ] || die "$HT/heads.pt 없음"; newdir $SEL/heads_x; mv $HT $SEL/heads_x || die "안전 헤드 옮기기"; finish heads   # 폴더째 이름을 바꾼다(원자적)
fi
if need judge $SJ -- @heads $H ${TU[@]/#/@sel_} $CH $EGO $EC $SELCODE $J/select_fit.py; then
  stopchk; log "교체 판정기 학습(CPU)"; run navpy $J/select_fit.py fit --dirs ${TU[@]/#/$X/} $SA > $LG/judge_fit.log 2>&1 || die "판정기 학습($LG/judge_fit.log)"; finish judge
fi
if need held $SJ/held_eval.json $SJ/ec_held.npz -- @judge @heads @sel_held_36205_9005 $CH $EGO $EC $SELCODE $J/select_fit.py; then
  stopchk; newdir $SJ/held_eval.json   # 표식을 쓰기 전에 끊긴 결과
  run navpy $J/select_fit.py held --dirs $X/held_36205_9005 $SA > $LG/judge_held.log 2>&1 || die "보류 확인($LG/judge_held.log)"; log "$(tail -n 1 $LG/judge_held.log)"; finish held
fi

# ---- 9) 적용 → 공식 채점(선택 전·뒤). 적용은 마지막에 쓰는 apply_stats.json 이 있어야 끝난 것으로 본다
ap(){ # ap <이름> <폴더> <명령...>
  local n=$1 d=$2; shift 2; stopchk; newdir $d; run "$@" --out-dir $d >> $L 2>&1 || die "$n($L)"; { [ -s $d/apply_stats.json ] && [ -s $d/navsim_pred.pkl ]; } || die "$n: 산출물이 없다($d)"; finish $n; }
score_cmd(){ if [ $1 = navtest ]; then ( source scripts/navsim/navsim_env.sh; THREADS=8 exec bash $N/run_navsim_eval_cpu8.sh $2/navsim_pred.pkl $2/epdms $3 ); else THREADS=8 bash scripts/navsim/run_navhard_eval_cpu8.sh $2/navsim_pred.pkl $2/epdms $3; fi; }
for sp in navtest navhard; do
  i=$I_TE; [ $sp = navhard ] && i=$I_NH; E=$EV/$sp; ref=$E/top1/navsim_pred.pkl; L=$LG/apply_$sp.log; B="@sel_$sp $ref $H $RULE"
  need sf_$sp $E/sf -- $B @heads $N/safety_scorer && ap sf_$sp $E/sf cpupy $N/safety_scorer/apply_split.py --modes-dir $X/$sp --ref-pred $ref --heads $H --rule-json $RULE
  need ec_$sp $E/sf_ec -- @sf_$sp $B $EC $i $SELCODE && ap ec_$sp $E/sf_ec navpy $N/ec_consistency/apply_ec_split.py --modes-dir $X/$sp --ref-pred $ref --filter-pred $E/sf/navsim_pred.pkl --heads $H --rule-json $RULE \
    --chosen $ECS/chosen.json --learned $ECS/learned_head.pkl --infos $i --mapping $sp
  need ag_$sp $E/sf_ec_ag -- @ec_$sp @judge $SJ/judge.pkl $B $EC $i $SELCODE $J/apply_judge_split.py && ap ag_$sp $E/sf_ec_ag navpy $J/apply_judge_split.py --modes-dir $X/$sp --ref-pred $ref --ec-dir $E/sf_ec \
    --heads $H --rule-json $RULE --ec-chosen $ECS/chosen.json --ec-learned $ECS/learned_head.pkl --models $SJ/judge.pkl --infos $i --seed 0 --mapping $sp
done
for d in top1 sf_ec_ag; do for sp in navtest navhard; do
  i=$I_TE; src=@ag_$sp; [ $sp = navhard ] && i=$I_NH; [ $d = top1 ] && src=@sel_$sp; e=$EV/$sp/$d
  if need score_${sp}_$d $e/epdms $e/score.log -- $src $e/navsim_pred.pkl $i $J/check_scores.py $N/run_navsim_eval_cpu8.sh $N/navsim_check_pdm_csv.py $N/navsim_laq_agent.py scripts/navsim/run_navhard_eval_cpu8.sh $N/navhard_pred_tools.py; then
    stopchk; log "공식 채점(CPU) $sp $d"; newdir $e/epdms
    run score_cmd $sp $e $i > $e/score.log 2>&1 || die "채점 $sp $d($e/score.log)"
    run cpupy $J/check_scores.py --split $sp --csv-dir $e/epdms --log $e/score.log --infos $i >> $e/score.log 2>&1 || die "채점 검사 $sp $d($e/score.log)"; finish score_${sp}_$d
  fi; done; done
run cpupy $J/summary.py --eval $EV --held $SJ/held_eval.json --grpo $GR/run_s0 --out $P/summary_final.json > $LG/summary.log 2>&1 || die "요약($LG/summary.log)"
tee -a $LOG < $LG/summary.log
touch $P/DONE; date '+%F %T' > results/NAVSIM_EVAL_DONE; log "끝 — results/NAVSIM_EVAL_DONE"
