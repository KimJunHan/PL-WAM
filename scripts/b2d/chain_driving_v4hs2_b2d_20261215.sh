#!/usr/bin/env bash
# 신규(2026-12-15, 준비만 — 사용자 승인 뒤에만 실행): B2D 비전-언어 모델 체인이 끝난 뒤의 주행 모델·폐쇄 루프 체인. 재개·서명·잠금 규칙 = scripts/navsim/post_vlm_v4hs2_20261215.sh.
#   실행: setsid nohup bash scripts/b2d/chain_driving_v4hs2_b2d_20261215.sh > /dev/null 2>&1 < /dev/null &
#   단계:
#     prep       앵커 링크, 자차 입력 표, config 생성(CPU, 기다리기 전에 바로)
#     (대기)     $TV/DONE. $TV/FAIL 이 있으면 기록하고 계속 기다린다(고쳐서 다시 돌면 이어짐)
#     geom       교사 기하 사전 npz + 보정표, 자차 표 ↔ 캐시 색인 대조(CPU). 그다음 GPU 잠금 results/.gpu_chain.lock
#     preflight  진짜 캐시로 짧게 끝까지(1·2 단계 PF_IT 회, 작은 자료의 덤프 → MCMC 정답 → 미세조정 → GRPO). 속도는 $R/preflight.txt. 실행마다 새 폴더. PREFLIGHT=0 이면 건너뜀
#     stage1     1 단계 → EMA
#     stage2     1 단계 EMA 의 적재를 엄격히 검사 → 2 단계 → EMA
#     mcmc       train 덤프(GPU 4 장 × DUMP_PPG) → MCMC 정답(CPU) → 미세조정 8,803 step(GPU 4 장) → EMA.   MCMC=0 이면 뺀다
#     grpo       시작 모델 기준값 → σ_ref → GRPO 3,000 step(시드 0, GPU 2 번 한 장) → final_ema.           GRPO=0 이면 뺀다
#     clverify   실시간 비전-언어 모델 = 캐시 확인(GPU 1 장)
#     closedloop 220 경로(GPU 마다 CARLA WPG 개). 주행 모델 = 켜져 있는 마지막 단계의 EMA(GRPO → MCMC → 2 단계). 결과 폴더는 모델마다 따로
#     score      공식 집계 → $R/closedloop_<모델>_fold<F>/score/summary.json
#   MCMC=0 GRPO=1: 2 단계 EMA 에서 시작하고 GRPO 모방 항의 목표만 사람 궤적으로 바꾼다(MCMC 정답이 없으므로). 결과는 grpo_nomcmc 에 따로 둔다.
#   다시 실행하면 이어서 한다. 작은 단계마다 입력 서명(앞 단계 번호·체크포인트·config 와 부모·코드)을 markers/<이름>.{begin,done} 에 적고 서명이 같을 때만 건너뛰거나 중간부터 잇는다.
#     달라졌으면 옛 산출물을 <이름>.old_<시각> 으로 옮기고 다시 한다. 앞 단계를 다시 하면 뒤 단계도 다시 한다. 단, 오래 걸리는 단계(1·2 단계, 덤프, 미세조정, GRPO, 폐쇄 루프)의 산출물이 있는데
#     앞 단계를 다시 하지 않았는데도 서명이 다르면 멈추고 무엇이 바뀌었는지 적는다:  REDO_OK=1 → 다시 한다   KEEP="stage1 stage2"(또는 all) → 결과에 영향 없는 변경이라고 보고 그대로 쓴다(기록이 남는다)
#   에폭 수: tools/b2d_v4hs2/schedule.json 한 곳. 학습 단계를 시작할 때 config 를 다시 만든다.
#   중지: touch $R/STOP(새 단계를 시작하지 않음. 폐쇄 루프는 진행 중인 경로를 정리하고 멈춤). 바로 끝내기: kill <$R/chain.pid 의 값> — 자식까지 모두 끝낸다.
#   실패: $R/FAIL(이유) 후 종료. 재개: 원인을 고치고 FAIL·STOP 을 치운 뒤 다시 실행. 실행 중 이 파일을 고치지 않는다.
#   설정(환경 변수): GPUS=0,1,2,3  MCMC=1  GRPO=1  CL_FOLD=A|B(폐쇄 루프 비전-언어 모델 fold)  WPG=1(GPU 당 CARLA)  DUMP_PPG=3(GPU 당 덤프 프로세스)  UNTIL=<단계>(그 단계까지만)
set -u
ROOT=${CHAIN_ROOT:-/home1/irteam/data-vol1/github/PseudoLanguage-WAM}; cd $ROOT || exit 1
source /home1/irteam/data-vol1/hipad_env.sh >/dev/null 2>&1
export PYTHONPATH=. CUDA_DEVICE_ORDER=PCI_BUS_ID PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 OPENBLAS_CORETYPE=SkylakeX HIPAD_ALLOW_GPU0=1
unset HIPAD_DAF_DETERMINISTIC       # 학습·덤프·GRPO 에는 쓰지 않는다. 폐쇄 루프만 env.sh 가 켠다
PYB=${PYB:-/home1/irteam/data-vol1/anaconda3/envs/hipad_bw/bin}; PY=$PYB/python; C=tools/b2d_v4hs2; D=configs/b2d/c2_final_v4hs2; CL=closed-loop/b2d_plwam
R=${R:-results/b2d_pipeline_v4hs2}; LG=$R/logs; MK=$R/markers; TV=${TV:-results/teacher_v4hs2_b2d}; CACHE=data/bench2drive/laq_cache_v4hs2; EGO=data/infos/b2d_v4hs2_20261215
GPUS=${GPUS:-0,1,2,3}; IFS=, read -r -a GP <<< "$GPUS"; NG=${#GP[@]}; F=${CL_FOLD:-A}; WPG=${WPG:-1}; UNTIL=${UNTIL:-}; NEED_MB=${NEED_MB:-100000}; PF_IT=${PF_IT:-60}; POLL=${POLL:-300}
MCMC=${MCMC:-1}; GRPO=${GRPO:-1}; DUMP_PPG=${DUMP_PPG:-3}; PREFLIGHT=${PREFLIGHT:-1}; REDO_OK=${REDO_OK:-0}; KEEP=${KEEP:-}; N_TRAIN=234769
IN_TR="data/infos/b2d_infos_train.pkl data/infos/b2d_map_infos.pkl $EGO/b2d_ego_input_train.pkl data/kmeans/b2d_det_900.npy data/kmeans/b2d_map_100.npy data/kmeans/b2d_motion_6.npy data/kmeans/b2d_plan_spat_6x8_2m.npy data/kmeans/b2d_plan_spat_6x8_5m.npy"
NUIM=ckpts/cascade_mask_rcnn_r50_fpn_coco-20e_20e_nuim_20201009_124951-40963960.pth; GT_IN="data/vla_teacher/v4h_b2d/teacher_gt_b2d_train.jsonl data/vla_teacher/v4h_b2d/teacher_gt_b2d_val.jsonl"
N=results/hipad_b2d_c2final_v4hs2
WD1=${N}_stage1_ddp4; FIN1=${N}_stage1_final_ema.pth; WD2=${N}_stage2_ddp4; FIN2=${N}_stage2_final_ema.pth; WD3=${N}_stage3_sft_mcmc_ddp4; FIN3=${N}_stage3_sft_mcmc_final_ema.pth
GD=2   # GRPO 는 한 장. 기존 도구가 2 번만 받는다(기준값 덤프) / 1 번을 막는다(학습)
if [ "$MCMC" = 1 ]; then GX=grpo; INIT=$FIN3; GC=$D/grpo_s0.py; else GX=grpo_nomcmc; INIT=$FIN2; GC=$D/grpo_s0_gt.py; fi
GR=$R/$GX; CK4=$GR/run_s0/final_ema.pth; DN=$R/dump_train; M=$R/mcmc
if [ "$GRPO" = 1 ]; then CM=$GX; FIN=$CK4; elif [ "$MCMC" = 1 ]; then CM=mcmc; FIN=$FIN3; else CM=stage2; FIN=$FIN2; fi
CO=$R/closedloop_${CM}_fold$F; CLN=closedloop_${CM}_fold$F
# 서명에 넣는 코드
MODEL="mmdet3d_plugin models tools/c2_b2d_register.py tools/b2d_teacher_register.py tools/b2d_mcmc_sft_register.py tools/c2_final_v4h_A_register.py tools/c2_r_register.py tools/c2_re_register.py
  tools/c2_rp_register.py tools/det_dn_register.py tools/plan_diffusion_map_register.py $C/register.py $C/loading_b2d_rh.py $C/lang_map_b2d.py"
DUMPCODE="tools/mcmc_sft/dump_plan_modes_b2d_c2.py"; GENCODE="tools/mcmc_sft/gen_mcmc_targets_b2d.py tools/mcmc_sft/dump_plan_modes_b2d.py"
GRPOCODE="$C/grpo_entry.py tools/b2d/grpo tools/grpo_unified tools/navsim/grpo/rollout.py tools/navsim/grpo/ar1.py"

# ---- 공통
mkdir -p $LG $MK
log(){ echo "[$(date '+%F %T')] $*" | tee -a $R/chain.log; }
die(){ log "[중단] $*"; echo "$(date '+%F %T') $*" > $R/FAIL; exit 1; }
stopchk(){ [ -f $R/STOP ] && { log "STOP — 새 단계를 시작하지 않고 종료"; exit 3; }; return 0; }
upto(){ [ "$UNTIL" = $1 ] && { log "UNTIL=$1 — 여기서 끝"; exit 0; }; return 0; }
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
cpupy(){ env CUDA_VISIBLE_DEVICES="" nice -n 10 $PY -W ignore "$@"; }
cpu(){ local l=$1; shift; run cpupy "$@" >> $LG/$l.log 2>&1 || die "$l 실패($LG/$l.log)"; }
disk(){ local a; a=$(df -BG --output=avail $ROOT | tail -1 | tr -dc 0-9); [ "$a" -ge $1 ] || die "디스크 여유 ${a} GB < $1 GB"; }
cfgs(){ cpu prep $C/make_configs.py; }
iters(){ cpupy -c "from mmcv import Config;print('ITERS',Config.fromfile('$1',import_custom_modules=False).runner.max_iters)" 2>/dev/null | awk '/^ITERS/{print $2}'; }

exec 9>$R/.lock; flock -n 9 || { echo "이미 실행 중"; exit 1; }
trap cleanup EXIT; trap 'exit 143' TERM INT
[ -f $R/FAIL ] && { echo "FAIL 있음 — 원인을 고친 뒤 지우고 다시 실행: $(cat $R/FAIL)"; exit 1; }
case $F in A|B) ;; *) die "CL_FOLD=A|B" ;; esac
[[ "$MCMC$GRPO$PREFLIGHT" =~ ^[01]{3}$ ]] || die "MCMC·GRPO·PREFLIGHT 는 0 또는 1"
[ $NG = 4 ] || die "GPU 4 장 구성만 지원(GPUS=$GPUS)"; [ $GRPO = 0 ] || [[ ",$GPUS," == *",$GD,"* ]] || die "GRPO 는 GPU $GD 번이 필요하다(GPUS=$GPUS)"
ST="prep geom"; [ $PREFLIGHT = 1 ] && ST+=" preflight"; ST+=" stage1 stage2"; [ $MCMC = 1 ] && ST+=" mcmc"; [ $GRPO = 1 ] && ST+=" grpo"; ST+=" clverify closedloop score"
[ -z "$UNTIL" ] || [[ " $ST " == *" $UNTIL "* ]] || die "UNTIL=$UNTIL — 이번 설정의 단계: $ST"
rm -f -- "${R:?}/DONE"
echo $$ > $R/chain.pid; log "시작 pid $$ GPU $GPUS, 단계: $ST, 폐쇄 루프 모델 $CM·fold $F, GPU 당 CARLA $WPG${UNTIL:+, UNTIL $UNTIL}"

# ---- 서명: need 이름 산출물... -- 입력... → 0 = 해야 함(산출물 자리는 비었거나 같은 입력의 중간 결과), 1 = 같은 입력으로 이미 끝남.  finish 이름 = 끝냄
LONG="stage1 stage2 dump_train sft $GX $CLN"
same(){ [ -f $1 ] && [ -f $2 ] && cmp -s <(grep -v '^# ' $1) $2; }
stale(){ local m; m=$(diff <(grep -v '^# ' $2) $MK/$1.now | grep '^[<>]' | awk '{print $3}' | sort -u | head -6 | tr '\n' ' ')
  die "$1: 이미 만든 결과가 있는데 입력이 달라졌다(${m}… 전체 $R/changed.log). 다시 하려면 REDO_OK=1, 그대로 쓰려면 KEEP=\"$1\"(모든 단계면 KEEP=all)"; }
keep(){ [[ " $KEEP " == *" $1 "* || "$KEEP" = all ]]; }
sig(){ $PY $C/sig_list.py $MK "$@" 8>&- 9>&-; }
pre(){ # GPU 를 쓰기 전에, 끝난 긴 단계의 서명이 달라졌는지 미리 본다. 1 = 이 단계부터는 어차피 해야 하므로 뒤는 볼 필요 없음
  local n=$1 k="${MK:?}/${1:?}" o=$2; shift 2; { [ -f $k.done ] && [ -e $o ] && [ $REDO_OK != 1 ] && [ ! -f $k.redo ]; } || return 1
  keep $n && return 0
  sig "$@" > $k.now || die "서명 계산 실패 $n"; same $k.done $k.now || { diff <(grep -v '^# ' $k.done) $k.now >> $R/changed.log; stale $n $k.done; }; rm -f -- "${k:?}.now"; return 0; }
need(){ local n=$1 k="${MK:?}/${1:?}" o=() x old="" miss=0 have=0 ts m later=0; shift; while [ "$1" != -- ]; do o+=("$1"); shift; done; shift
  sig "$@" > $k.now || die "서명 계산 실패 $n"
  for x in ${o[@]+"${o[@]}"}; do if [ -e $x ]; then have=1; else miss=1; fi; done
  if [ $miss = 0 ] && same $k.done $k.now; then rm -f -- "${k:?}.now" "${k:?}.redo"; return 1; fi
  for x in done begin; do [ -f $k.$x ] && { old=$k.$x; break; }; done
  if [ -n "$old" ] && ! same $old $k.now; then
    { echo "[$(date '+%F %T')] $n 입력이 달라짐:"; diff <(grep -v '^# ' $old) $k.now; } >> $R/changed.log
    if keep $n && { [ $miss = 0 ] || [[ $old == *.begin ]]; }; then
      log "[주의] $n: 입력이 달라졌지만 KEEP 지정이라 산출물을 그대로 쓴다($R/changed.log)"
      { cat $k.now; grep '^# ' $old; echo "# KEEP $(date '+%F %T')"; } > $k.tmp; mv $k.tmp $old
      if [[ $old == *.done ]]; then rm -f -- "${k:?}.now"; return 1; fi
    elif [[ " $LONG " == *" $n "* ]] && [ $have = 1 ] && [ $REDO_OK != 1 ] && [ ! -f $k.redo ]; then stale $n $old; fi   # 지킬 산출물이 있을 때만 묻는다
  fi
  if [ ! -f $k.done ] && same $k.begin $k.now; then rm -f -- "${k:?}.now"; log "$n: 같은 입력의 중간 결과에서 이어서"; return 0; fi
  if [[ " $LONG " == *" $n "* ]]; then for m in $LONG; do [ $later = 1 ] && touch $MK/$m.redo; [ $m = $n ] && later=1; done; fi   # 앞 단계를 다시 하면 뒤 긴 단계는 묻지 않고 다시 한다
  ts=$(date +%m%d_%H%M%S_%N)
  for x in ${o[@]+"${o[@]}"}; do if [ -L $x ]; then rm -- "${x:?}"; elif [ -e $x ]; then log "$n: 옛 산출물 $x → $x.old_$ts"; mv $x $x.old_$ts || die "옮기기 실패 $x"; fi; done
  rm -f -- "${k:?}.done" "${k:?}.redo"; mv $k.now $k.begin; return 0; }
finish(){ local k="${MK:?}/${1:?}"; [ -f $k.begin ] || die "표식 순서 오류 $1"
  { { cat $k.begin; echo "# id $(date +%s%N)"; echo "# 끝 $(date '+%F %T')"; } > $k.tmp && mv $k.tmp $k.done && rm -- "${k:?}.begin"; } || die "표식 쓰기 실패 $1"; log "== $1 끝"; }

# ---- GPU 잠금·빈 GPU
LOCKED=0
lock8(){ [ $LOCKED = 1 ] && return 0; exec 8>results/.gpu_chain.lock; local n=0
  until flock -n 8; do stopchk; [ $((n % 60)) = 0 ] && log "다른 체인이 GPU 잠금을 쥐고 있음 → 대기"; n=$((n + 1)); nap ${LOCK_S:-10}; done; LOCKED=1; log "GPU 잠금 얻음"; }
unlock8(){ [ $LOCKED = 1 ] && { exec 8>&-; LOCKED=0; log "GPU 단계 끝 → GPU 잠금을 놓음"; }; return 0; }
wait_gpus(){ local g v ok bad=0 t0=0; lock8
  while :; do ok=1
    for g in "$@"; do v=$(timeout 60 nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i $g 2>/dev/null 8>&- 9>&- | tr -d ' ')
      if [[ $v =~ ^[0-9]+$ ]]; then [ $v -ge $NEED_MB ] || { [ $ok = 1 ] && ok=0; }; else ok=-1; log "[주의] GPU $g 의 nvidia-smi 출력이 숫자가 아니다: '${v:0:80}'"; fi; done
    if [ $ok = -1 ]; then bad=$((bad + 1)); [ $bad -ge 5 ] && die "nvidia-smi 를 5 번 잇달아 읽지 못했다"; else bad=0; fi
    [ $ok = 1 ] && return 0; stopchk
    [ $(( $(date +%s) - t0 )) -ge 1800 ] && { log "GPU $* 대기(빈 메모리 ≥ $NEED_MB MiB)"; t0=$(date +%s); }; nap ${GPU_S:-60}; done; }

# ---- 1) CPU 준비(기다리기 전에)
if need prep -- $GT_IN data/infos/b2d_infos_train.pkl data/infos/b2d_infos_val.pkl $C/prep_data.py tools/b2d/build_b2d_ego_input.py; then stopchk; log "자료 준비"; cpu prep $C/prep_data.py; finish prep; fi
cfgs
for f in $IN_TR $EGO/b2d_ego_input_val.pkl $NUIM $MODEL $DUMPCODE $GENCODE $GRPOCODE $D/{stage1_train_ddp4,stage2_train_ddp4,sft_mcmc,sft_mcmc_ddp4,grpo_s0,grpo_s0_gt,grpo_gate,test}.py tools/mcmc_sft/verify_parallel_dump_b2d.py \
  tools/navsim/grpo/check_load.py $C/{sig_list,check_stage_load,make_preflight}.py $CL/{run_220,score,verify_vs_cache}.py; do [ -s $f ] || [ -d $f ] || die "입력 없음(또는 빈 파일): $f"; done
ldconfig -p 2>/dev/null | grep -q libvulkan.so.1 || log "[주의] libvulkan.so.1 이 없다 — 이대로면 closedloop 단계 앞에서 멈춘다(설치는 사용자 결정). 학습은 그대로 진행"
upto prep

# ---- 2) 비전-언어 모델 체인 대기
n=0; t0=0; while [ ! -f $TV/DONE ]; do stopchk
  if [ -f $TV/FAIL ]; then [ $n = 0 ] && log "[주의] 비전-언어 모델 체인 실패 표식: $(head -c 200 $TV/FAIL) — 고쳐서 다시 돌면 이어서 기다린다"; n=1; else n=0; fi
  [ $(( $(date +%s) - t0 )) -ge 21600 ] && { log "$TV/DONE 대기"; t0=$(date +%s); }; nap $POLL; done; log "$TV/DONE 확인"

# ---- 3) 교사 기하 사전(CPU)
if need geom $R/geom -- t:$TV/DONE $(ls $TV/tau/* 2>/dev/null) $(ls $CACHE/_index/* 2>/dev/null) data/infos/b2d_infos_train.pkl data/infos/b2d_infos_val.pkl $EGO/b2d_ego_input_train.pkl $EGO/b2d_ego_input_val.pkl $C/build_geom.py $C/calib_geom.py; then
  stopchk; log "교사 기하 사전"; cpu geom $C/build_geom.py --cache_root $CACHE --tau_dir $TV/tau --out $R/geom/teacher_geom_b2d.npz
  cpu geom $C/calib_geom.py --geom $R/geom/teacher_geom_b2d.npz --out $R/geom/calib_teacher_geom_b2d.json
  for s in train val; do cpu geom tools/b2d/build_b2d_ego_input.py check_index $EGO/b2d_ego_input_$s.pkl $CACHE; done; finish geom
fi
upto geom

# ---- 학습 공통
at(){ local r; r=$(readlink $1/latest.pth 2>/dev/null); r=${r##*_}; r=${r%.pth}; [[ $r =~ ^[0-9]+$ ]] && echo $r || echo 0; }
train(){ # train <cfg> <wd> <max_iter> <port> [--cfg-options ...] — 실패하면 latest 에서 한 번 더. 그사이 latest 가 나아갔으면 횟수를 다시 센다
  local cfg=$1 wd=$2 mx=$3 port=$4 try=0 rc tl from; shift 4; [[ $mx =~ ^[0-9]+$ ]] || die "$cfg 반복 수를 읽지 못함"; mkdir -p $wd
  while :; do
    [ -f $wd/iter_$mx.pth ] && [ -f $wd/ema_iter_$mx.pth ] && break
    reap $wd; from=$(at $wd); local a=(--no-validate --work-dir $wd --seed 0); [ -f $wd/latest.pth ] && a+=(--resume-from $wd/latest.pth)
    tl=$wd/train_stdout_$(date +%m%d_%H%M%S).log; log "학습 $cfg → $wd ($mx 회) ${a[*]:5}"
    run env CUDA_VISIBLE_DEVICES=$GPUS $PYB/torchrun --nproc_per_node=4 --master_port=$port tools/train.py $cfg --launcher pytorch "${a[@]}" "$@" > $tl 2>&1; rc=$?
    [ -f $wd/iter_$mx.pth ] && [ -f $wd/ema_iter_$mx.pth ] && break
    grep -qiE "loss is nan|non-finite|FloatingPointError|비유한" <(tail -n 300 $tl) && die "학습 발산(NaN) $tl"
    [ $(at $wd) -gt $from ] && { log "  이번 시도에서 $from → $(at $wd) 회로 나아감 → 재시도 횟수를 다시 센다"; try=0; }
    try=$((try + 1)); [ $try -ge 2 ] && die "학습 실패 rc=$rc, 나아가지 못하고 두 번($tl) — 원인을 고친 뒤 다시 실행하면 latest 에서 이어 학습"
    stopchk; log "[주의] 학습 실패 rc=$rc($tl) → 60 s 뒤 latest 에서 한 번 더"; nap ${RETRY_S:-60}; done
  [ -f $wd/iter_${mx}_ema.pth ] || cpu ema tools/ema_to_ckpt.py $wd $mx --config $cfg; }
link(){ ln -sfn "$(basename $2)/iter_$3_ema.pth" $1 || die "링크 실패 $1"; [ -f $1 ] && [ "$(readlink -f $1)" = "$(readlink -f $2/iter_$3_ema.pth)" ] || die "링크 $1 이 다른 파일을 가리킨다"; }
chk(){ run cpupy tools/navsim/grpo/check_load.py --config $1 --ckpt $2 >> $LG/check_load.log 2>&1 || die "엄격 적재 실패 $1 ← $2($LG/check_load.log)"; }
chk12(){ run cpupy $C/check_stage_load.py --config $D/stage2_train_ddp4.py --ckpt $1 >> $LG/check_load.log 2>&1 || die "1 단계 → 2 단계 적재 검사 실패 $1($LG/check_load.log)"; }
dump(){ # dump <config> <체크포인트> <폴더> <샤드당 구간> <예열 프레임> <GPU 당 프로세스> <이름> — 기존 덤프 도구의 나눠 돌리기(어느 프로세스가 맡아도 같은 절차). 프로세스마다 한 번 더
  local cfg=$1 ck=$2 o=$3 rps=$4 wf=$5 ppg=$6 l=$LG/$7 k pids=(); mkdir -p $o; reap $o; rm -f -- "${o:?}"/*.claim
  dpart(){ local g=${GP[$(($1 % NG))]} t; for t in 1 2; do kill -0 $$ 2>/dev/null || return 1   # 사슬이 죽었으면 고아로 남아 다시 시작하지 않는다
      env CUDA_VISIBLE_DEVICES=$g C2B2D_ALLOW_GPU=$g OMP_NUM_THREADS=2 $PY $DUMPCODE $cfg $ck --split train --out $o --workers 4 --runs_per_shard $rps --parallel --warmup_frames $wf >> ${l}_$1.log 2>&1 && return 0
      [ $t = 1 ] && { log "[주의] 덤프 프로세스 $1 실패(${l}_$1.log) → 30 초 뒤 한 번 더"; sleep ${RETRY_S:-30}; }; done; return 1; }
  for k in $(seq 0 $((NG * ppg - 1))); do dpart $k 8>&- 9>&- & pids+=($!); done
  for k in ${!pids[@]}; do wait ${pids[$k]} || die "덤프 프로세스 $k 두 번 실패(${l}_$k.log)"; done; }
vdump(){ local o=$1; shift; run cpupy tools/mcmc_sft/verify_parallel_dump_b2d.py --dump $o --out $o/verify_parallel.json "$@" > $o/verify_parallel.log 2>&1 || die "덤프 검사 실패($o/verify_parallel.log)"; }
gen(){ local l=$1; shift; run cpupy tools/mcmc_sft/gen_mcmc_targets_b2d.py "$@" >> $LG/$l.log 2>&1 || die "MCMC 정답($LG/$l.log)"; }
grpo(){ local m=$1; shift; env CUDA_VISIBLE_DEVICES=$GD UNIFIED_GRPO_GPU=$GD $PY -W ignore $C/grpo_entry.py $m "$@"; }
rate(){ # rate <이름> <폴더> <전체 회수> — 사전 점검 속도 기록
  cpupy - "$1" $2 $3 >> $R/preflight.txt 8>&- 9>&- <<'EOF' || die "사전 점검 $1 기록 이상($2)"
import glob, json, math, statistics, sys
r = [x for f in glob.glob(sys.argv[2] + "/*.log.json") for x in map(json.loads, open(f)) if x.get("mode") == "train"]
assert len(r) >= 3 and all(math.isfinite(x["loss"]) and "lm_loss_occ" in x for x in r), "손실 기록"
t = statistics.median(x["time"] for x in r[len(r) // 2:]); n = int(sys.argv[3])
print(f"{sys.argv[1]}: {t:.3f} s/iter(사전 점검, 자료 적재 {r[-1].get('data_time', 0):.3f}), 최대 메모리 {r[-1].get('memory')} MiB, 전체 {n} 회 ≈ {t * n / 3600:.1f} h, 손실 {r[0]['loss']:.2f} → {r[-1]['loss']:.2f}")
EOF
  log "$(tail -1 $R/preflight.txt)"; }

# 오래 걸리는 단계의 입력
S1="@geom cfg:$D/stage1_train_ddp4.py tools/train.py $MODEL $IN_TR $NUIM"; S2="@stage1 @geom $FIN1 cfg:$D/stage2_train_ddp4.py tools/train.py $MODEL $IN_TR"
SD="@stage2 @geom $FIN2 cfg:$D/test.py $MODEL $IN_TR $DUMPCODE"; S3="@mcmc_targets @stage2 @geom $FIN2 $M/targets_mcmc.npz cfg:$D/sft_mcmc_ddp4.py tools/train.py $MODEL $IN_TR"
GI="@geom $INIT cfg:$D/sft_mcmc.py $MODEL $IN_TR $GRPOCODE"; if [ $MCMC = 1 ]; then GI+=" @sft $M/targets_mcmc.npz"; else GI+=" @stage2"; fi
S4="@${GX}_gate @${GX}_sigma $GI cfg:$GC"
case $CM in stage2) LAST=@stage2;; mcmc) LAST=@sft;; *) LAST=@$GX;; esac
VL="t:$TV/DONE $CL closed-loop/b2d_official_routes_55831bf/bench2drive220.xml"; SC="$LAST $FIN cfg:$D/test.py $MODEL $VL"
chain_pre(){ # 0 = 긴 단계가 모두 끝나 있다(사전 점검도 필요 없음)
  pre stage1 $FIN1 $S1 && pre stage2 $FIN2 $S2 || return 1
  if [ $MCMC = 1 ]; then pre dump_train $DN $SD && pre sft $FIN3 $S3 || return 1; fi
  if [ $GRPO = 1 ]; then pre $GX $CK4 $S4 || return 1; fi; pre $CLN $CO/ROUTES_DONE $SC; }
chain_pre && PREFLIGHT=0

# ---- 4) 사전 점검: 진짜 캐시·config 로 짧게 끝까지. 수치는 쓰지 않는다
if [ $PREFLIGHT = 1 ] && need preflight -- =MCMC$MCMC,GRPO$GRPO @geom cfg:$D/stage1_train_ddp4.py cfg:$D/stage2_train_ddp4.py cfg:$D/sft_mcmc_ddp4.py cfg:$D/test.py cfg:$GC cfg:$D/grpo_gate.py $MODEL $DUMPCODE $GENCODE $GRPOCODE $C/make_preflight.py; then
  stopchk; wait_gpus "${GP[@]}"; P=$R/preflight/run_$(date +%m%d_%H%M%S)_$$; mkdir -p $P; log "사전 점검 시작($P)"
  O="checkpoint_config.interval=$PF_IT log_config.interval=10"
  train $D/stage1_train_ddp4.py $P/s1 $PF_IT 30341 --cfg-options runner.max_iters=$PF_IT $O; rate "1 단계" $P/s1 $(iters $D/stage1_train_ddp4.py); chk12 $P/s1/iter_${PF_IT}_ema.pth; stopchk
  train $D/stage2_train_ddp4.py $P/s2 $PF_IT 30342 --cfg-options runner.max_iters=$PF_IT $O load_from=$P/s1/iter_${PF_IT}_ema.pth; rate "2 단계" $P/s2 $(iters $D/stage2_train_ddp4.py); stopchk
  K=$P/s2/iter_${PF_IT}_ema.pth; chk $D/test.py $K
  if [ $MCMC = 1 ] || [ $GRPO = 1 ]; then cpu preflight_set $C/make_preflight.py --out $P/set; fi
  if [ $MCMC = 1 ]; then   # 검사의 허용 차는 넓힌다: 거의 학습하지 않은 모델이라 후보 점수가 비슷하다
    t=$(date +%s); dump $P/set/pf_test.py $K $P/dump 10 100 1 preflight_dump; vdump $P/dump --tol_mean 100 --tol_sel 1 --tol_gross 1000; log "  사전 점검 덤프 통과($(( $(date +%s) - t )) s, 적재 포함)"
    gen preflight_gen --dump $P/dump --out $P/set/mcmc --workers 16 --min_bin 20; stopchk
    train $P/set/pf_sft_mcmc_ddp4.py $P/s3 30 30343 --cfg-options runner.max_iters=30 checkpoint_config.interval=30 log_config.interval=5 load_from=$K; rate "MCMC 미세조정" $P/s3 $(iters $D/sft_mcmc_ddp4.py); K=$P/s3/iter_30_ema.pth; stopchk
  fi
  if [ $GRPO = 1 ]; then G=(--model-config $P/set/pf_sft_mcmc.py --init-ckpt $K)
    run grpo gate $D/grpo_gate.py "${G[@]}" --work-dir $P/gate_wd --gate-dump $P/gates --gate-max-frames 100 --no-resume > $LG/preflight_gate.log 2>&1 || die "사전 점검 GRPO 기준값($LG/preflight_gate.log)"
    run grpo train $GC "${G[@]}" --work-dir $P/sigma_wd --measure-sigma-ref 2 --sigma-warmup 3 --no-b0 --no-mu-ref --no-resume > $LG/preflight_sigma.log 2>&1 || die "사전 점검 σ_ref($LG/preflight_sigma.log)"
    run grpo train $GC "${G[@]}" --work-dir $P/grpo_run --smoke --max-steps 10 --sigma-ref 1.0 --b0-stats $P/gates/b0_stats.json --mu-ref $P/gates/mu_ref.npz --no-resume > $LG/preflight_grpo.log 2>&1 || die "사전 점검 GRPO($LG/preflight_grpo.log)"
    chk $D/test.py $P/grpo_run/final_ema.pth
    cpupy - $P/grpo_run/log.jsonl >> $R/preflight.txt 8>&- 9>&- <<'EOF' || die "사전 점검 GRPO 기록 이상"
import json, math, statistics, sys
r = [json.loads(x) for x in open(sys.argv[1])]; assert len(r) == 10 and all(math.isfinite(x["grad_norm"]) for x in r)
t = statistics.median(x["t_step"] for x in r[2:]); print(f"GRPO: {t:.2f} s/step(사전 점검), 최대 메모리 {max(max(x['mem_mb_peak_mib']) for x in r):.0f} MiB, 전체 3000 step ≈ {t * 3000 / 3600:.1f} h")
EOF
    log "$(tail -1 $R/preflight.txt)"
  fi
  finish preflight
fi
upto preflight

# ---- 5) 1 단계, 2 단계
cfgs
if need stage1 $WD1 $FIN1 -- $S1; then stopchk; disk 200; wait_gpus "${GP[@]}"; I=$(iters $D/stage1_train_ddp4.py); train $D/stage1_train_ddp4.py $WD1 $I 30351; link $FIN1 $WD1 $I; chk12 $FIN1; finish stage1; fi
upto stage1; cfgs
if need stage2 $WD2 $FIN2 -- $S2; then
  stopchk; disk 200; chk12 $FIN1; wait_gpus "${GP[@]}"; I=$(iters $D/stage2_train_ddp4.py); train $D/stage2_train_ddp4.py $WD2 $I 30352; link $FIN2 $WD2 $I
  for c in test sft_mcmc sft_mcmc_ddp4; do chk $D/$c.py $FIN2; done; finish stage2
fi
upto stage2

# ---- 6) train 덤프 → MCMC 정답 → 미세조정
if [ $MCMC = 1 ]; then
  if need dump_train $DN -- $SD; then stopchk; wait_gpus "${GP[@]}"; log "train 덤프 GPU $GPUS × $DUMP_PPG"; dump $D/test.py $FIN2 $DN 100 500 $DUMP_PPG dump_train; vdump $DN; finish dump_train; fi
  if need mcmc_targets $M -- @dump_train $GENCODE; then
    stopchk; mkdir -p $M; log "MCMC 정답 생성(CPU 32)"; reap $M; gen gen_mcmc --dump $DN --out $M --workers 32
    cpupy - $M $N_TRAIN >> $LG/gen_mcmc.log 2>&1 8>&- 9>&- <<'EOF' || die "MCMC 정답 파일 검사($LG/gen_mcmc.log)"
import json, sys, numpy as np
d, n = sys.argv[1], int(sys.argv[2]); z = np.load(f"{d}/targets_mcmc.npz"); s = json.load(open(f"{d}/stats.json")); t = z["gt_ego_plan_sft_2hz"]
assert not bool(z["smoke"]) and not s["smoke"] and len(set(z["token"].tolist())) == n and t.shape == (n, 6, 2) and np.isfinite(t).all() and s["n_run"] == s["n_valid"], (t.shape, s["n_run"], s["n_valid"])
print("정답 파일 확인: 프레임", n, "체인", s["n_run"], "수용률", round(s["mcmc"]["accept_rate"], 3), "사람 궤적과 평균 거리", round(s["mcmc"]["l2_star_gt_6pt"]["mean"], 3), "m")
EOF
    log "$(tail -n 1 $LG/gen_mcmc.log)"; finish mcmc_targets
  fi
  if need sft $WD3 $FIN3 -- $S3; then
    stopchk; wait_gpus "${GP[@]}"; I=$(iters $D/sft_mcmc_ddp4.py); train $D/sft_mcmc_ddp4.py $WD3 $I 30353; link $FIN3 $WD3 $I; for c in test sft_mcmc; do chk $D/$c.py $FIN3; done; finish sft
  fi
  upto mcmc
fi

# ---- 7) GRPO(시드 0)
if [ $GRPO = 1 ]; then
  G=(--model-config $D/sft_mcmc.py --init-ckpt $INIT)
  if need ${GX}_gate $GR/gates -- $GI cfg:$D/grpo_gate.py; then   # 기준값·기준 궤적은 감시에만 쓴다. κ 는 통일 설정의 고정값
    stopchk; mkdir -p $GR; wait_gpus $GD; reap $GR/gate_wd; log "GRPO 시작 모델 기준값 GPU $GD"
    run grpo gate $D/grpo_gate.py "${G[@]}" --work-dir $GR/gate_wd --gate-dump $GR/gates --scene-select hash_mod:20:0 --gate-max-frames 4000 --no-resume >> $LG/${GX}_gate.log 2>&1 || die "GRPO 기준값($LG/${GX}_gate.log)"
    [ -f $GR/gates/DONE ] && [ -f $GR/gates/b0_stats.json ] && [ -f $GR/gates/mu_ref.npz ] || die "GRPO 기준값 산출물이 없다($GR/gates)"; finish ${GX}_gate
  fi
  if need ${GX}_sigma $GR/sigma_wd -- $GI cfg:$GC; then
    stopchk; wait_gpus $GD; reap $GR/sigma_wd; run grpo train $GC "${G[@]}" --work-dir $GR/sigma_wd --measure-sigma-ref 10 --no-b0 --no-mu-ref --no-resume >> $LG/${GX}_sigma.log 2>&1 || die "σ_ref($LG/${GX}_sigma.log)"; finish ${GX}_sigma
  fi
  if need $GX $GR/run_s0 -- $S4; then
    SR=$($PY -c "import json; print(float(json.load(open('$GR/sigma_wd/sigma_ref.json'))['sigma_ref']))") || die "σ_ref 읽기"; W=$GR/run_s0; lt(){ stat -c %Y%s $W/latest.pth 2>/dev/null; }
    if ! { [ -f $W/DONE ] || [ -f $W/G3_STOP.json ]; } || [ ! -f $CK4 ]; then
      stopchk; wait_gpus $GD; try=0
      while :; do
        reap $W; a0=$(lt); log "GRPO 학습 GPU $GD, σ_ref $SR(시도 $try)"
        run grpo train $GC "${G[@]}" --work-dir $W --sigma-ref $SR --b0-stats $GR/gates/b0_stats.json --mu-ref $GR/gates/mu_ref.npz >> $LG/$GX.log 2>&1; rc=$?
        [ $rc = 0 ] && break
        [ $rc = 3 ] && { log "[주의] GRPO 감시 중단(정지율 또는 진행 비율이 기준보다 나빠짐) — 중단 시점 EMA 를 쓴다. 보고에 적을 것"; break; }
        [ $rc -ge 128 ] || die "GRPO 실패 rc=$rc($LG/$GX.log)"
        [ "$(lt)" != "$a0" ] && try=0; try=$((try + 1)); [ $try -ge 3 ] && die "GRPO 가 나아가지 못하고 세 번 시그널로 끝남 rc=$rc($LG/$GX.log)"
        stopchk; log "[주의] GRPO 가 시그널로 끝남 rc=$rc → 60 초 뒤 latest 에서 다시"; nap ${RETRY_S:-60}
      done
    fi
    [ -f $CK4 ] || die "$CK4 없음"; chk $D/test.py $CK4; finish $GX
  fi
  upto grpo
fi

# ---- 8) 폐쇄 루프
cl(){ ( source ${CL_ENV:-$CL/env.sh}; export PLWAM_VLM=$ROOT/$TV/merged_fold${F}_fp32 PLWAM_HEAD=$ROOT/$TV/sft_fold${F}_last/final_ema/reghead.pt PLWAM_FOLD=$F PLWAM_TAU=$ROOT/$TV/tau PLWAM_CACHE=$ROOT/$CACHE; exec "$@" ); }
CLA=($PY $CL/run_220.py --ckpt $FIN --out $CO --gpus $GPUS --wpg $WPG)
if need clverify_fold$F $R/verify_vs_cache_fold$F.json -- $VL; then
  stopchk; wait_gpus ${GP[0]}; CUDA_VISIBLE_DEVICES=${GP[0]} run cl $PY -W ignore $CL/verify_vs_cache.py --out $R/verify_vs_cache_fold$F.json > $LG/clverify.log 2>&1 || die "실시간 비전-언어 모델이 캐시와 다르다($LG/clverify.log)"; finish clverify_fold$F
fi
upto clverify
if need $CLN $CO -- $SC; then
  stopchk; mkdir -p $CO; rm -f -- "${CO:?}/STOP"; chk $D/test.py $FIN
  run cl "${CLA[@]}" --check > $LG/closedloop_check.log 2>&1 || die "폐쇄 루프 준비 안 됨: $(tail -1 $LG/closedloop_check.log | cut -c1-300)"
  wait_gpus "${GP[@]}"; reap $CO; log "폐쇄 루프 220 경로 시작: $CM, $FIN($CO/run.log)"; cl "${CLA[@]}" >> $LG/closedloop.log 2>&1 8>&- 9>&- & p=$!
  while alive $p; do [ -f $R/STOP ] && touch $CO/STOP; nap ${CLPOLL:-30}; done; wait $p; rc=$?; stopchk
  [ $rc = 0 ] && [ -f $CO/ROUTES_DONE ] || die "폐쇄 루프 rc $rc: $(tail -1 $CO/FAIL 2>/dev/null) ($CO/run.log; 고친 뒤 $CO/FAIL 도 지운다)"; finish $CLN
fi
unlock8; upto closedloop
if need score_${CM}_fold$F $CO/score -- @$CLN $CL/score.py; then
  stopchk; run cl $PY $CL/score.py $CO > $LG/score.log 2>&1 || die "집계 실패($LG/score.log)"; log "$(tail -2 $LG/score.log | head -1)"; finish score_${CM}_fold$F
fi
[ -f $GR/run_s0/G3_STOP.json ] && [ $GRPO = 1 ] && log "[주의] 이 GRPO 는 감시로 일찍 멈췄다($GR/run_s0/G3_STOP.json)"
touch $R/DONE; log "전부 끝($CM, fold $F)"
