#!/bin/bash
# 신규(2026-12-14): 주행 모델 사전 점검(preflight) — post_sft_20261215.sh 가 SFT 뒤 병합(CPU)과 함께 돌린다(GPU 는 SFT 가 끝나야 빈다).
#   가짜 캐시(make_preflight_inputs.py, train 부분집합 장면 175 번째마다)와 dry 기하 사전으로 실제 config(c2_final_v4hs2 사본)·도구를 끝까지 짧게 돌린다:
#   1 단계 ddp3 30 회(반복 시간 측정) → EMA → 2 단계 ddp2 21 회 → EMA → train 부분집합 덤프 → MCMC 정답 → MCMC 미세조정 12 회 → EMA
#   → 부분집합 추론(순차 test_seq)·devkit 평가(검출·추적·지도)·계획 평가. 결과 수치는 의미 없음(가짜 캐시) — 명령·경로·형상·평가 도구 확인 전용.
#   출력 results/nusc_pipeline/dryrun/preflight. 성공하면 DONE, 실패하면 [중단] 로그 후 종료 코드 1.
#   사용: GPUS3=0,2,3 GPUS2=0,1 GPU1=1 bash scripts/nusc_pipeline/preflight_v4hs2.sh
source /home1/irteam/data-vol1/hipad_env.sh >/dev/null 2>&1 || exit 1
cd /home1/irteam/data-vol1/github/PseudoLanguage-WAM || exit 1
export CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONPATH=. PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 HIPAD_ALLOW_GPU0=1
PYB=/home1/irteam/data-vol1/anaconda3/envs/hipad_bw/bin; PY=$PYB/python
S1CFG=${S1CFG:-stage1_train_ddp3}   # 수정(2026-12-15, 검토 1·2): 1 단계 설정 이름(4 장 전환 시 stage1_train_ddp4)
GPUS3=${GPUS3:-0,2,3}; GPUS2=${GPUS2:-0,1}; GPU1=${GPU1:-1}
O=results/nusc_pipeline/dryrun/preflight; C=$O/configs; mkdir -p $O; LOG=$O/run.log
L() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a $LOG; }
die() { L "[중단] $*"; exit 1; }
[ -f $O/DONE ] && { L "이미 끝남"; exit 0; }
L "시작 pid $$ (GPU ddp3 $GPUS3, ddp2 $GPUS2, 단일 $GPU1)"
[ -f results/nusc_pipeline/dryrun/geom/DONE ] || MODE=dry bash scripts/nusc_pipeline/geom_v4hs2.sh >> $LOG 2>&1 || die "dry 기하 사전"
[ -f $O/inputs.json ] || CUDA_VISIBLE_DEVICES="" $PY scripts/nusc_pipeline/make_preflight_inputs.py --out $O --geom_dir results/nusc_pipeline/dryrun/geom >> $LOG 2>&1 || die "입력 만들기"
SUB=$($PY -c "import json;print(json.load(open('$O/inputs.json'))['subset_pkl'])")
trn() {   # tr <cfg> <wd> <gpus> <iters> <ckpt_interval> <port>
    local cfg=$1 wd=$2 g=$3 it=$4 ci=$5 port=$6 n; n=$(echo $g | tr ',' '\n' | wc -l)
    [ -f $wd/iter_${it}_ema.pth ] && return 0
    mkdir -p $wd
    local opt=(--cfg-options runner.max_iters=$it checkpoint_config.interval=$ci log_config.interval=5)
    if [ $n = 1 ]; then CUDA_VISIBLE_DEVICES=$g $PY tools/train.py $cfg --no-validate --work-dir $wd --seed 0 "${opt[@]}" > $wd/train_stdout.log 2>&1
    else CUDA_VISIBLE_DEVICES=$g $PYB/torchrun --nproc_per_node=$n --master_port=$port tools/train.py $cfg --launcher pytorch --no-validate --work-dir $wd --seed 0 "${opt[@]}" > $wd/train_stdout.log 2>&1; fi
    [ -f $wd/iter_$it.pth ] && [ -f $wd/ema_iter_$it.pth ] || die "학습 실패 $cfg ($wd/train_stdout.log)"
    CUDA_VISIBLE_DEVICES="" $PY tools/ema_to_ckpt.py $wd $it --config $cfg >> $LOG 2>&1 || die "EMA $wd"
}
# 1) 1 단계 ddp3 30 회 → 반복 시간(10 회 이후 중앙값)
trn $C/$S1CFG.py $O/s1 $GPUS3 30 30 30351
ln -sfn s1/iter_30_ema.pth $O/stage1_final_ema.pth
S1T=$($PY - $O/s1 <<'EOF'
import glob, json, statistics, sys
r = [json.loads(l) for f in sorted(glob.glob(sys.argv[1] + "/*.log.json")) for l in open(f) if '"mode": "train"' in l]
t = [x["time"] for x in r if x.get("iter", 0) > 10]
print(f"{statistics.median(t):.3f}" if t else "NA")
EOF
)
echo "$S1T" > $O/stage1_s_per_iter.txt; L "1) 1 단계 30 회 끝 — 반복당 ${S1T} s ($S1CFG, GPU $GPUS3)"
# 2) 2 단계 ddp2 21 회(누적 3)
trn $C/stage2_train_ddp2.py $O/s2 $GPUS2 21 21 30361
ln -sfn s2/iter_21_ema.pth $O/stage2_final_ema.pth
S2T=$($PY -c "
import glob,json,statistics
r=[json.loads(l) for f in sorted(glob.glob('$O/s2/*.log.json')) for l in open(f) if '\"mode\": \"train\"' in l]
t=[x['time'] for x in r if x.get('iter',0)>5]; print(f'{statistics.median(t):.3f}' if t else 'NA')")
echo "$S2T" > $O/stage2_s_per_iter.txt; L "2) 2 단계 21 회 끝 — 반복당 ${S2T} s (ddp2)"
# 3) train 부분집합 덤프 → MCMC 정답(실제와 같은 인자)
D=$O/dump_train
if [ ! -f $O/mcmc_targets/targets_mcmc.npz ]; then
    rm -rf $D
    CUDA_VISIBLE_DEVICES=$GPU1 PLAN_SCORER_ALLOW_GPU=$GPU1 $PY tools/plan_scorer/dump_plan_feats.py $C/test_seq.py $O/stage2_final_ema.pth --split train --out $D --workers 8 \
        > $O/dump_train.log 2>&1 || die "덤프 ($O/dump_train.log)"
    INFO=$($PY -c "import json; print(json.load(open('$D/manifest.json'))['ann_file'])") || die "manifest"
    [ "$(realpath $INFO)" = "$(realpath $SUB)" ] || die "덤프 ann_file $INFO != 부분집합 $SUB"
    # 수정(2026-12-14): 검토 1 — 부분집합(장면 7 개)으로는 속도 구간 5 개마다 완비 표본 100 개를 못 채운다 → 사전 점검만 단일 Σ(--speed_bins "").
    #   실제 실행(post_sft_20261215.sh)은 기존 인자(0.5,3,6,9) 그대로.
    L "   (사전 점검 전용 차이: MCMC 정답 --speed_bins \"\" 단일 Σ — 실제 실행은 0.5,3,6,9)"
    CUDA_VISIBLE_DEVICES="" $PY tools/mcmc_sft/gen_mcmc_targets.py --dump $D --info $INFO --out $O/mcmc_targets \
        --eps 0.5 --n_steps 10 --seed 20261105 --workers 24 --proposal smooth --corr_len_s 1.0 --speed_bins "" \
        --no_reverse_m 0.05 > $O/gen_mcmc.log 2>&1 || die "MCMC 정답 ($O/gen_mcmc.log)"
fi
L "3) 덤프·MCMC 정답 끝"
# 4) MCMC 미세조정 12 회(누적 6, 단일 GPU)
trn $C/sft_mcmc.py $O/s3 $GPU1 12 12 0
L "4) MCMC 미세조정 12 회 끝"
# 5) 부분집합 순차 추론 + devkit 평가(검출·추적·지도) + 계획 평가
E=$O/eval
if [ ! -f $E/summary.json ]; then
    CUDA_VISIBLE_DEVICES=$GPU1 HIPAD_DAF_DETERMINISTIC=1 $PY tools/nusc_trainsub_eval.py infer $C/test_seq.py $O/s3/iter_12_ema.pth --out $E --scene_stride 100 \
        > $O/eval_infer.log 2>&1 || die "부분집합 추론 ($O/eval_infer.log)"
    CUDA_VISIBLE_DEVICES="" $PY tools/nusc_trainsub_eval.py eval --out $E > $O/eval_eval.log 2>&1 || die "부분집합 평가 ($O/eval_eval.log)"
fi
CUDA_VISIBLE_DEVICES="" $PY tools/eval_nusc_planning.py $E/trainsub_cfg.py $E/results.pkl --out $E/planning_nusc.json > $O/eval_planning.log 2>&1 || die "계획 평가 ($O/eval_planning.log)"
L "5) 평가 도구 끝: $(tr -d '\n ' < $E/summary.json | cut -c1-300)"
touch $O/DONE; L "끝(가짜 캐시 — 수치는 의미 없음)"
