#!/bin/bash
# 수정(2026-12-14): 새 파일 — 12-18 마감 NAVSIM 평가(사용자 결정 12-14: 기존 v2 교사 체인 최종 체크포인트로 평가, v4HS2 NAVSIM 은 12-18 뒤).
#   대상: results/grpo_navsim_safe_20261116/runs/full_s<SEED>/final_ema.pth (1단계 iter_43551 → 2단계 iter_129060 → MCMC SFT iter_25812 →
#         안전·승차감 가중 GRPO) + 추론 시점 3단계 후보 선택(안전 필터 → 승차감(EC) 일관성 → 에이전트·언어 교체 판정기 agswitch).
#   수정(2026-12-14): 최종 단계 = epdms91 agswitch(full_s<seed>_safetyfilter_ec_agswitch, 판정기 results/navsim_epdms91_20261130/held/models.pkl
#         variant pcm_ag_lang θ0, groups risk,score,len,traj,ego,ecpen,featcos,ctx,map,ag,lang — 옛 navtest 91.128/91.073/91.040, 평균 91.08;
#         navhard 35.64/37.05/35.40, 평균 36.03). epdms90 switch 는 뺐다(사용자 결정 12-14). 옛 apply_chain.1201_1259.sh 와 같은 도구·인자.
#   수정(2026-12-14): 시드는 SEED(기본 0). 시드마다 GRPO 체크포인트·안전 헤드가 달라 추론·덤프(GPU)를 시드마다 다시 한다. 교사 캐시는 공유(한 번).
#         s1·s2 의 체크포인트·안전 헤드는 비공개 HF 에만 있다 — 받기 전에는 사전 검사에서 멈춘다.
#   보고: EPDMS(navsim v2 채점기 @0a380a9) — navtest(1단계) · navhard two-stage(2단계 집계). 최종 단계(agswitch)만 보고.
#   절차(옛 서버 스크립트를 그대로 잇는다 — 바꾼 것은 경로·GPU 번호·출력 폴더뿐):
#     1) 교사 캐시 navtest(17,872 프레임, v2 NAVSIM 병합 교사 fold A/B, 교차 배정 teacher_A → val.B, teacher_B → val.A;
#        tools/vla_teacher/extract_teacher_cache_navsim.py --split_only val, 층 18, bf16, 문법 제약, 배치 16) → --verify --infos
#     2) [병렬] (a) navtest 학생 추론(tools/test.py, HIPAD_DAF_DETERMINISTIC=1, cudnn_benchmark=False) → 16 후보 덤프
#                   (tools/navsim/epdms92/dump_eval_split_agent.py = safety_scorer/dump_eval_split.py 사본 + 지도·에이전트 기록,
#                    기준 pred 와 전 token 비트 일치 단언 — 옛 epdms91 evaldump 와 같은 도구)
#               (b) navhard 교사 캐시(1단계 원본은 navtest 캐시에서 복사, 나머지 생성; tools/navsim/extract_teacher_cache_navhard.py)
#                   → navhard 학생 추론(scripts/navsim/run_navhard_infer_det_20261112.sh 와 같은 결정적 경로) → 16 후보 덤프
#     3) CPU: 교사 답 npz(tools/navsim/epdms91/teacher_answers_eval.py, 이번 캐시 색인에서) → 선택 3단계 적용(옛 run_safety_filter_apply_20261117 /
#        run_ec_apply_20261123 / epdms91 apply_chain.1201_1259.sh 와 같은 도구·인자) → 4 단계 × 2 분할 공식 채점
#        (navtest tools/navsim/run_navsim_eval_cpu8.sh, navhard scripts/navsim/run_navhard_eval_cpu8.sh)
#     4) evaluation/navsim_v2chain_20261215/epdms_v2chain_20261215_s<SEED>.json(옛 공식 값 옆에) + 표 출력(tools/navsim/summarize_v2chain_20261215.py)
#   수정(2026-12-14): 덤프 한 벌(에이전트 덤프)을 안전 필터·EC·agswitch 모두에 쓴다. 옛 체인은 안전 필터·EC 에 옛 덤프(dump_eval_split.py)를,
#        agswitch 에 에이전트 덤프를 쓰고 "에이전트 덤프의 기존 키 = 옛 덤프" 를 단언했다(옛 결과에서 성립). 같은 모델·같은 결정적 경로라
#        같은 값이므로 GPU 2.5 h 를 아끼려 한 벌만 만든다 — DUMP_CLASSIC=1 이면 옛 덤프도 만들어 옛 절차 그대로(단언 (0) 이 실제로 검사됨).
#   수정(2026-12-14): 교사 fold A 의 QA best/qa_meta.json 은 비공개 HF 에도 없다 → TEACHER_QA_META_SUBSTITUTE_A(옛 묶음의 QA 최상위 qa_meta.json)로
#        대신 출처 검사(tools/vla_teacher/extract_teacher_cache_navsim.py 머리말 참고; 병합 교사 teacher_meta.base_chain 기록과 대조, 캐시 _meta 에 기록).
#   규칙: 잠금(한 번에 하나), 실패하면 그 자리에서 멈춤(자동 재시도는 시그널 종료만 없음 — 원인 확인 뒤 다시 실행하면 끝난 단계는 건너뜀),
#         단계마다 완료 표식(.done) — 재실행 시 건너뛰기, 모든 하위 작업 로그는 $EVD/s<SEED>/logs. GPU 는 비어 있을 때까지 기다린다(남의 작업을 건드리지 않음).
#   환경 변수: GPU(기본 1), SEED(0|1|2, 기본 0), DUMP_CLASSIC(0), CACHE_SHARDS(교사당 샤드, 기본 2 → 4 프로세스), CACHE_BATCH(16), DUMP_WORKERS(6), SCORE_THREADS(8, ≤ 8),
#             SCORE_PAR(동시 채점 수, 기본 2), GPU_WAIT(empty = GPU 에 계산 프로세스가 없을 때 시작 | none = 기다리지 않음),
#             CHAIN_DRYRUN=1(검사만: 준비물·환경·엄격 적재·지표 캐시 token 확인, GPU 미사용·출력 폴더 미생성).
#   실행(사용자 승인 뒤):
#     cd /home1/irteam/data-vol1/github/PseudoLanguage-WAM
#     mkdir -p evaluation/navsim_v2chain_20261215 && cp scripts/navsim/eval_v2chain_20261215.sh evaluation/navsim_v2chain_20261215/run_copy.sh
#     GPU=1 SEED=0 setsid nohup bash evaluation/navsim_v2chain_20261215/run_copy.sh > evaluation/navsim_v2chain_20261215/run_s0_gpu1.log 2>&1 < /dev/null &
#     (실행 중 스크립트를 고치지 않도록 사본으로 띄운다 — 옛 서버 규칙)
#     건식: CHAIN_DRYRUN=1 bash scripts/navsim/eval_v2chain_20261215.sh
set -uo pipefail
REPO=/home1/irteam/data-vol1/github/PseudoLanguage-WAM
source /home1/irteam/data-vol1/hipad_env.sh || { echo "hipad_env.sh source 실패"; exit 1; }
cd "$REPO" || exit 1
source scripts/common.sh          # log·die·PY·run_eval (cd 저장소)
cd "$REPO" || exit 1

GPU=${GPU:-1}
SEED=${SEED:-0}            # 수정(2026-12-14)
DUMP_CLASSIC=${DUMP_CLASSIC:-0}
DRY=${CHAIN_DRYRUN:-0}
CACHE_SHARDS=${CACHE_SHARDS:-2}
CACHE_BATCH=${CACHE_BATCH:-16}
DUMP_WORKERS=${DUMP_WORKERS:-6}
SCORE_THREADS=${SCORE_THREADS:-8}
SCORE_PAR=${SCORE_PAR:-2}
GPU_WAIT=${GPU_WAIT:-empty}
TAG=navsim_v2chain_20261215
EVD=evaluation/$TAG
SD=$EVD/s$SEED             # 수정(2026-12-14): 시드별 산출(교사 캐시·잠금은 공유)
LOGD=$SD/logs
export CUDA_DEVICE_ORDER=PCI_BUS_ID OPENBLAS_CORETYPE=SkylakeX PYTHONPATH=. OMP_NUM_THREADS=8
unset HIPAD_DAF_DETERMINISTIC     # 추론 명령에만 켠다(옛 체인과 같음)

# ---------------------------------------------------------------- 고정 입력
case "$SEED" in 0|1|2) ;; *) echo "SEED=$SEED — 0|1|2 만"; exit 1;; esac
CK=results/grpo_navsim_safe_20261116/runs/full_s$SEED/final_ema.pth
TCFG=configs/navsim/v2_teacher/stage2/test_e3_nuim_gtfilt_vz0_b32.py
INFOS=data/infos/navsim_20261019/navsim_navtest.pkl
EGO=data/infos/navsim_20261019/navsim_ego_input_navtest.pkl
NHD=data/infos/navsim_navhard_20261105
NH_INFOS=$NHD/navsim_navhard_two_stage.pkl
CACHE=/home1/irteam/data-vol1/src/HiP-AD/data/navsim/laq_cache            # 학생 config teacher_cache_root(data/navsim/laq_cache)
NH_CACHE=/home1/irteam/data-vol1/src/HiP-AD/data/navsim/laq_cache_navhard
TEACHER=results/vla_teacher/navsim_merged_fold        # + A_qa / B_qa
XT=tools/vla_teacher/extract_teacher_cache_navsim.py
XH=tools/navsim/extract_teacher_cache_navhard.py
NAVSIM_ENV_SH=scripts/navsim/navsim_env.sh
# 선택 3단계 산출물(옛 서버 navtrain 에서만 고정한 것) — 옛 apply_chain.1201_1259.sh 의 heads_of/rule_of 와 같은 규칙
case "$SEED" in 0) SAFE_H=results/navsim_safety_scorer_safe_20261117;; 1) SAFE_H=results/navsim_safety_scorer_safe_s1_20261117;;
                2) SAFE_H=results/navsim_safety_scorer_safe_s2_20261118;; esac
RULE=$SAFE_H/rule_chosen.json; [ -f "$RULE" ] || RULE=$SAFE_H/rule_applied.json
EC_SEL=results/navsim_ec_consistency_20261123/select_s0          # EC 선택은 세 시드 공통(옛 체인과 같음)
W91=results/navsim_epdms91_20261130
MODELS=$W91/held/models.pkl                                       # 판정기 묶음(models[seed])
OLD_EV=evaluation/old_grpo_navsim_safe_20261116_ref               # 옛 공식 결과(비교 기준, 비공개 HF 묶음을 풀어 링크)
SEL_FILES=("$SAFE_H/heads_x/heads.pt" "$RULE" "$EC_SEL/chosen.json" "$EC_SEL/learned_head.pkl" "$MODELS")
QA_META=(results/vla_teacher/navsim_qa_full_foldB/best/qa_meta.json)
# 수정(2026-12-14): fold A QA qa_meta 원본 없음 → 대신 검사 파일(교사 추출기가 이 변수가 있을 때만 씀)
export TEACHER_QA_META_SUBSTITUTE_A=/home1/irteam/data-vol1/hfprivate/cloud-v2/unpacked/results/vla_teacher/navsim_qa_full_foldA/qa_meta.json
export TEACHER_QA_META_SUBSTITUTE_A_SHA256=b1fc11cf2505f74553717728f29a589c02987108db04ef75ac3caf4e8f8f2576   # 수정(2026-12-14): 독립 검토 — 대신 파일 해시 고정
CB_DIR=/home1/irteam/data-vol1/nas_mirror/nuscenes_original_junhan/phd_thesis/navsim/teacher/navsim_codebook_20261019

nav() { ( source $NAVSIM_ENV_SH && "$@" ); }       # navsim env 하위 셸(학습 셸의 PATH·CUDA 를 바꾸지 않게)
cpu() { CUDA_VISIBLE_DEVICES="" "$@"; }

# ---------------------------------------------------------------- 0) 사전 검사(CPU, 건식에서도 전부)
preflight() {
    local f miss=0
    log "=== $TAG SEED$SEED GPU$GPU DRYRUN=$DRY DUMP_CLASSIC=$DUMP_CLASSIC ==="
    case "$GPU" in 1|3) ;; *) die "GPU=$GPU — 1 또는 3 만(dump_eval_split.py 가 GPU0·2 를 거부; GPU0 은 사용자 규칙상 금지)";; esac
    for f in "$CK" "$TCFG" "$INFOS" "$EGO" "$NH_INFOS" "$NHD/teacher_map_navhard.pkl" "$NHD/navsim_ego_input_navhard.pkl" \
             "$NHD/teacher_inputs_navhard.jsonl" "${TEACHER}A_qa/teacher_meta.json" "${TEACHER}B_qa/teacher_meta.json" \
             scripts/navsim/run_navhard_infer_det_20261112.sh tools/navsim/run_navsim_eval_cpu8.sh scripts/navsim/run_navhard_eval_cpu8.sh \
             tools/navsim/safety_scorer/dump_eval_split.py tools/navsim/epdms92/dump_eval_split_agent.py tools/navsim/safety_scorer/apply_split.py \
             tools/navsim/ec_consistency/apply_ec_split.py tools/navsim/epdms91/apply_ag_split.py tools/navsim/epdms91/teacher_answers_eval.py \
             tools/navsim/summarize_v2chain_20261215.py "$TEACHER_QA_META_SUBSTITUTE_A" "$CB_DIR/navsim_action_codebook.npz" \
             "$CB_DIR/navsim_intent_thresholds.json" "$OLD_EV/full_s${SEED}_safetyfilter_ec_agswitch/apply_stats.json"; do
        [ -e "$f" ] || { log "  없음: $f"; miss=1; }
    done
    # 옛 서버 산출물(비공개 HF SelfDriving-VLA/laq-ad-cloud-v2 에만 있음 — scripts/navsim/fetch_v2chain_private_20261215.sh, 사용자 승인 필요)
    for f in "${SEL_FILES[@]}" "${QA_META[@]}"; do [ -e "$f" ] || { log "  없음(비공개 HF 에서 받아야 함): $f"; miss=1; }; done
    [ $miss = 0 ] || die "준비물 없음(위 목록)"
    # 수정(2026-12-14): 판정기 묶음이 옛 적용과 같은 설정인지(apply_ag_split.py 도 다시 단언)
    nav bash -c "\$NAVSIM_PY - $MODELS $SEED" <<'PYEOF' || die "판정기 묶음 확인 실패($MODELS)"
import pickle, sys
for d in ("epdms91", "epdms92", "epdms92_lang", "epdms90", "ec_consistency"):   # apply_ag_split.py 와 같은 경로(묶음이 이 모듈 클래스를 참조)
    sys.path.insert(0, "tools/navsim/" + d)
m = pickle.load(open(sys.argv[1], "rb"))[int(sys.argv[2])]
g = ["risk", "score", "len", "traj", "ego", "ecpen", "featcos", "ctx", "map", "ag", "lang"]
assert m["model_kind"] == "cur" and m["variant"] == "pcm_ag_lang" and str(m["theta"]) in ("0", "0.0") and list(m["groups"]) == g and m["pca"] is None, m
print("  판정기 확인:", m["variant"], m["theta"], ",".join(m["groups"]))
PYEOF
    grep -q 'split_only' $XT || die "$XT 에 --split_only 가 없다(2026-12-14 수정 미적용)"
    nav bash -c '[ -x "$NAVSIM_PY" ] && [ -d "$NAVSIM_DEVKIT_ROOT" ] && [ -d "$NUPLAN_MAPS_ROOT/us-nv-las-vegas-strip" ] &&
                 [ -d "$OPENSCENE_DATA_ROOT/navsim_logs/test" ] && [ -d "$OPENSCENE_DATA_ROOT/navhard_two_stage/synthetic_scene_pickles" ] &&
                 ls "$NAVSIM_METRIC_CACHE"/metadata/*.csv >/dev/null 2>&1 && ls "$NAVSIM_EXP_ROOT"/metric_cache_navhard_two_stage/metadata/*.csv >/dev/null 2>&1' \
        || die "NAVSIM 채점 환경 확인 실패($NAVSIM_ENV_SH: python·devkit·지도·openscene·지표 캐시 navtest/navhard)"
    # 지표 캐시 token 확인(채점 스크립트와 같은 규칙 — 재생성하지 않는다)
    nav bash -c "DRY=1 bash tools/navsim/run_navsim_eval_cpu8.sh /dev/null /tmp/$TAG.dry_navtest $INFOS" > /dev/null 2> "/tmp/$TAG.dry_navtest.err" \
        || { cat "/tmp/$TAG.dry_navtest.err" | tail -3; die "navtest 지표 캐시/채점 조립 실패"; }
    cpu $PY tools/navsim/grpo/check_load.py --config "$TCFG" --ckpt "$CK" > /tmp/$TAG.check_load.log 2>&1 \
        || die "엄격 적재 실패: $TCFG ← $CK (/tmp/$TAG.check_load.log)"
    log "  엄격 적재 통과: $TCFG ← $CK"
    for T in A B; do   # 교사 체인·출처·배정·누설 검사(모델 미적재, navhard 래퍼의 --dry — 같은 검사를 navtest 캐시도 쓴다)
        cpu $PY $XH --dry --teacher $T --model "${TEACHER}${T}_qa" --out_root "$NH_CACHE" > /tmp/$TAG.dry_$T.out 2>&1 \
            || { tail -3 /tmp/$TAG.dry_$T.out; die "교사 $T 검사 실패(/tmp/$TAG.dry_$T.out)"; }
        log "  교사 $T 검사 통과: $(grep -E '"samples"' /tmp/$TAG.dry_$T.out | tr -d ' ')"
    done
}

# ---------------------------------------------------------------- 완료 표식(입력 서명)
# 수정(2026-12-14): 독립 검토 — 완료 표식 첫 줄 = 입력 파일 서명(실경로·크기·mtime 의 sha256). 위 단계를 다시 만들면 그 산출의 mtime 이 바뀌어
#   아래 단계 표식이 자동으로 낡은 것이 되고 다시 만든다(표식만 보고 건너뛰지 않음).
sig() { local f; for f in "$@"; do if [ -e "$f" ]; then stat -L -c '%s %Y' "$f" | sed "s|^|$(readlink -f "$f") |"; else echo "MISSING $f"; fi; done | sha256sum | cut -c1-64; }
fresh() { local m=$1; shift; [ -f "$m" ] && [ "$(head -1 "$m")" = "$(sig "$@")" ]; }
mark() { local m=$1; shift; { sig "$@"; printf '  %s\n' "$@"; date '+%F %T'; } > "$m.tmp" && mv "$m.tmp" "$m" || die "표식 쓰기 실패: $m"; }

# ---------------------------------------------------------------- GPU 대기·예약·정리
# 수정(2026-12-14): 독립 검토 — GPU 에 계산 프로세스가 없고 memory.used < GPU_MEM_MAX_MB(2 GB) 인 확인이 GPU_POLL(600 초) 간격으로 2 번 연속일 때만
#   시작. MAX_WAIT_H(48 h) 넘게 못 들어가면 멈춘다. 들어가면 예약 표식 results/.gpu<GPU>_reserved_navsim 을 만들고(다른 학습 스크립트는 이 파일이
#   있으면 그 GPU 를 쓰지 않는다 — 조정자 합의), 끝날 때(정상·실패·신호) trap 이 지운다(내 PID 가 쓴 표식만).
MAX_WAIT_H=${MAX_WAIT_H:-48}
GPU_POLL=${GPU_POLL:-600}
GPU_MEM_MAX_MB=${GPU_MEM_MAX_MB:-2048}
GPU_RES=$REPO/results/.gpu${GPU}_reserved_navsim
reserve_gpu() {
    if [ -f "$GPU_RES" ]; then
        grep -qx "pid=$$" "$GPU_RES" && return 0
        local op; op=$(sed -n 's/^pid=//p' "$GPU_RES")
        [ -n "$op" ] && kill -0 "$op" 2>/dev/null && die "GPU$GPU 예약 표식이 다른 실행(PID $op)의 것: $GPU_RES"
        log "  낡은 예약 표식(PID $op 없음) 교체: $GPU_RES"
    fi
    printf 'pid=%s\ntag=%s seed=%s\nhost=%s\nsince=%s\n' "$$" "$TAG" "$SEED" "$(hostname)" "$(date '+%F %T')" > "$GPU_RES.tmp" \
        && mv "$GPU_RES.tmp" "$GPU_RES" || die "예약 표식 쓰기 실패: $GPU_RES"
    log "  GPU$GPU 예약: $GPU_RES"
}
wait_gpu_free() {
    if [ "$GPU_WAIT" = none ]; then reserve_gpu; return 0; fi
    local t0 ok=0 a mem
    t0=$(date +%s)
    while : ; do
        a=$(nvidia-smi -i "$GPU" --query-compute-apps=pid --format=csv,noheader) || die "nvidia-smi 실패(GPU$GPU)"
        mem=$(nvidia-smi -i "$GPU" --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -d ' ') || die "nvidia-smi 실패(GPU$GPU)"
        [[ "$mem" =~ ^[0-9]+$ ]] || die "GPU$GPU memory.used 읽기 실패: '$mem'"
        if [ -z "$a" ] && [ "$mem" -lt "$GPU_MEM_MAX_MB" ]; then
            ok=$((ok + 1)); log "  GPU$GPU 비어 있음(${mem} MiB) — 연속 $ok/2"
            [ $ok -ge 2 ] && break
        else
            [ $ok -gt 0 ] && log "  GPU$GPU 다시 사용 중 → 연속 확인 처음부터"
            ok=0; log "  GPU$GPU 사용 중(PID $(echo $a | tr '\n' ' '), ${mem} MiB)"
        fi
        [ $(( $(date +%s) - t0 )) -ge $((MAX_WAIT_H * 3600)) ] && die "GPU$GPU 대기 ${MAX_WAIT_H} h 초과 — 시작하지 않고 멈춤"
        sleep "$GPU_POLL"
    done
    log "[대기 통과] GPU$GPU (${GPU_POLL} 초 간격 2 번 연속 비어 있음)"
    reserve_gpu
}
descendants() { local c; for c in $(pgrep -P "$1"); do echo "$c"; descendants "$c"; done; }
kill_tree() {   # $@ PID — 자손 목록을 먼저 모은 뒤 TERM → 10 초 → KILL(중간 셸이 먼저 죽어 고아가 된 자손도 잡는다)
    local p all=""
    for p in "$@"; do all="$all $p $(descendants "$p" | tr '\n' ' ')"; done
    [ -z "${all// /}" ] && return 0
    kill -TERM $all 2>/dev/null; sleep 10; kill -KILL $all 2>/dev/null; return 0
}
cleanup() {   # 수정(2026-12-14): 독립 검토 — 끝날 때 하위 프로세스 전부 정리 + 내 예약 표식 삭제
    local rc=$?
    trap - EXIT TERM INT HUP
    kill_tree $(pgrep -P $$ | tr '\n' ' ')
    [ -f "$GPU_RES" ] && grep -qx "pid=$$" "$GPU_RES" && rm -f "$GPU_RES" && log "  GPU$GPU 예약 해제"
    exit $rc
}

# 병렬 작업 묶음: 하나라도 실패하면 나머지를 끝내고 멈춘다
run_group() {  # $1 이름, 나머지 = "이름::명령" (명령은 bash -c 로 실행, 로그는 $LOGD/<이름>.log 에 덧붙임)
    local gname=$1; shift
    declare -A P=()
    local spec n c pid rc
    for spec in "$@"; do
        n=${spec%%::*}; c=${spec#*::}
        setsid bash -c "$c" >> "$LOGD/$n.log" 2>&1 < /dev/null 7>&- &
        P[$!]=$n; log "  [$gname] $n 시작 PID $! → $LOGD/$n.log"
    done
    while [ ${#P[@]} -gt 0 ]; do
        rc=0; wait -n -p pid "${!P[@]}" || rc=$?
        n=${P[$pid]:-?}; unset "P[$pid]"
        if [ $rc -ne 0 ]; then
            for pid in "${!P[@]}"; do kill -TERM -- -"$pid" 2>/dev/null; done
            sleep 10; for pid in "${!P[@]}"; do kill -KILL -- -"$pid" 2>/dev/null; done
            die "[$gname] $n rc=$rc — 나머지 종료($LOGD/$n.log). 원인 확인 뒤 다시 실행하면 끝난 부분은 건너뛴다"
        fi
        log "  [$gname] $n 완료"
    done
}

# ---------------------------------------------------------------- 1) 교사 캐시 navtest
TMETA=("${TEACHER}A_qa/teacher_meta.json" "${TEACHER}B_qa/teacher_meta.json" "$TEACHER_QA_META_SUBSTITUTE_A")
NT_MARK=$CACHE/_DONE_navtest_v2
NH_MARK=$NH_CACHE/_DONE
cache_navtest() {
    if fresh "$NT_MARK" "${TMETA[@]}" "$INFOS"; then log "1) navtest 교사 캐시 이미 완료"; return 0; fi
    [ -f "$NT_MARK" ] && { log "1) navtest 캐시 표식이 입력과 다름 → 다시 검사·생성(끝난 표본은 추출기가 건너뜀)"; rm -f "$NT_MARK"; }
    wait_gpu_free
    local jobs=() T k
    for T in A B; do for ((k = 0; k < CACHE_SHARDS; k++)); do
        jobs+=("cache_navtest_${T}_s${k}::CUDA_VISIBLE_DEVICES=$GPU $PY $XT --teacher $T --model ${TEACHER}${T}_qa --out_root $CACHE --split_only val --batch $CACHE_BATCH --shard $k --num_shards $CACHE_SHARDS")
    done; done
    log "1) navtest 교사 캐시 생성(GPU$GPU, 교사 A·B × $CACHE_SHARDS 샤드, 배치 $CACHE_BATCH) → $CACHE"
    run_group cache_navtest "${jobs[@]}"
    cpu $PY $XT --verify --split_only val --infos --out_root "$CACHE" > "$LOGD/cache_navtest_verify.log" 2>&1 \
        || die "navtest 캐시 검사 실패($LOGD/cache_navtest_verify.log)"
    mark "$NT_MARK" "${TMETA[@]}" "$INFOS"
    log "1) navtest 교사 캐시 완료: $(grep -E '^\[verify\] (OK|FAIL)' "$LOGD/cache_navtest_verify.log" | tail -1)"
}

# ---------------------------------------------------------------- 2b) 교사 캐시 navhard
cache_navhard() {
    if fresh "$NH_MARK" "$NT_MARK" "${TMETA[@]}" "$NHD/teacher_inputs_navhard.jsonl"; then log "2b) navhard 교사 캐시 이미 완료"; return 0; fi
    rm -f "$NH_MARK"
    local jobs=() T k
    cpu $PY $XH --copy_from "$CACHE" --out_root "$NH_CACHE" >> "$LOGD/cache_navhard_copy.log" 2>&1 \
        || die "navhard 캐시 복사 실패($LOGD/cache_navhard_copy.log)"
    for T in A B; do for ((k = 0; k < CACHE_SHARDS; k++)); do
        jobs+=("cache_navhard_${T}_s${k}::CUDA_VISIBLE_DEVICES=$GPU $PY $XH --teacher $T --model ${TEACHER}${T}_qa --out_root $NH_CACHE --batch $CACHE_BATCH --shard $k --num_shards $CACHE_SHARDS")
    done; done
    log "2b) navhard 교사 캐시 생성(GPU$GPU) → $NH_CACHE"
    run_group cache_navhard "${jobs[@]}"
    cpu $PY $XH --verify --out_root "$NH_CACHE" > "$LOGD/cache_navhard_verify.log" 2>&1 || die "navhard 캐시 검사 실패($LOGD/cache_navhard_verify.log)"
    mark "$NH_MARK" "$NT_MARK" "${TMETA[@]}" "$NHD/teacher_inputs_navhard.jsonl"
    log "2b) navhard 교사 캐시 완료"
}

# ---------------------------------------------------------------- 2) 학생 추론 + 16 후보 덤프
infer_navtest() {   # top-1 = 옛 grpo_navsim_safe_20261116.sh eval_one(navtest) 과 같은 명령
    local out=$SD/navtest_top1
    mkdir -p "$out"
    if ! fresh "$out/.infer_done" "$CK" "$TCFG" "$NT_MARK" "$INFOS" "$EGO"; then
        rm -f "$out/.infer_done" "$out/navsim_pred.pkl"
        CUDA_VISIBLE_DEVICES=$GPU HIPAD_DAF_DETERMINISTIC=1 run_eval "$TCFG" "$CK" "$out" cudnn_benchmark=False || die "navtest 추론 실패"
        [ -f "$out/navsim_pred.pkl" ] || die "$out/navsim_pred.pkl 없음"
        mark "$out/.infer_done" "$CK" "$TCFG" "$NT_MARK" "$INFOS" "$EGO"
    fi
    dump_split navtest "$TCFG" "$out/navsim_pred.pkl"
}
infer_navhard() {   # = scripts/navsim/run_navhard_infer_det_20261112.sh 의 추론 부분(채점은 4) 에서 한꺼번에)
    local out=$SD/navhard_top1
    mkdir -p "$out"
    cpu $PY $XH --verify --out_root "$NH_CACHE" > /dev/null || die "navhard 교사 캐시 불완전: $NH_CACHE"
    if ! fresh "$out/.infer_done" "$CK" "$TCFG" "$NH_MARK" "$NH_INFOS" "$NHD/teacher_map_navhard.pkl" "$NHD/navsim_ego_input_navhard.pkl"; then
        rm -f "$out/.infer_done" "$out/navsim_pred.pkl"
        cpu $PY tools/navsim/make_navhard_test_cfg.py --base "$TCFG" --out "$out/navhard_test_cfg.py" --infos "$NH_INFOS" \
            --map "$NHD/teacher_map_navhard.pkl" --cache_root "$NH_CACHE" --jsonfile_prefix "$out" --ego_input "$NHD/navsim_ego_input_navhard.pkl" \
            || die "navhard config 생성 실패"
        CUDA_VISIBLE_DEVICES=$GPU HIPAD_DAF_DETERMINISTIC=1 run_eval "$out/navhard_test_cfg.py" "$CK" "$out" cudnn_benchmark=False || die "navhard 추론 실패"
        [ -f "$out/navsim_pred.pkl" ] || die "$out/navsim_pred.pkl 없음"
        mark "$out/.infer_done" "$CK" "$TCFG" "$NH_MARK" "$NH_INFOS" "$NHD/teacher_map_navhard.pkl" "$NHD/navsim_ego_input_navhard.pkl"
    fi
    dump_split navhard "$out/navhard_test_cfg.py" "$out/navsim_pred.pkl"
}
dump_split() {   # $1 분할 $2 config $3 기준 pred — 수정(2026-12-14): 옛 epdms91 evaldump(run.1201_0935.sh)와 같은 에이전트 덤프
    local sp=$1 cfg=$2 ref=$3 d=$SD/work/${1}_dump c=$SD/work/${1}_dump_classic
    mkdir -p "$SD/work"
    if ! { [ -f "$d/DONE" ] && fresh "$d/.inputs_ok" "$ref" "$CK" "$cfg"; }; then
        rm -rf "$d"
        CUDA_VISIBLE_DEVICES=$GPU HEADROOM_ALLOW_GPU=$GPU HIPAD_DAF_DETERMINISTIC=1 $PY tools/navsim/epdms92/dump_eval_split_agent.py "$cfg" "$CK" \
            --ref-pred "$ref" --out "$d" --workers "$DUMP_WORKERS" || die "$sp 에이전트 덤프 실패(비트 불일치 포함)"
        [ -f "$d/DONE" ] || die "$sp 덤프 DONE 없음"
        mark "$d/.inputs_ok" "$ref" "$CK" "$cfg"
    else log "  $sp 에이전트 덤프 이미 완료"; fi
    if [ "$DUMP_CLASSIC" = 1 ] && ! { [ -f "$c/DONE" ] && fresh "$c/.inputs_ok" "$ref" "$CK" "$cfg"; }; then   # 옛 run_safety_filter_apply_20261117.sh job() 의 덤프
        rm -rf "$c"
        CUDA_VISIBLE_DEVICES=$GPU HEADROOM_ALLOW_GPU=$GPU HIPAD_DAF_DETERMINISTIC=1 $PY tools/navsim/safety_scorer/dump_eval_split.py "$cfg" "$CK" \
            --ref-pred "$ref" --out "$c" --workers "$DUMP_WORKERS" || die "$sp 옛 덤프 실패(비트 불일치 포함)"
        [ -f "$c/DONE" ] || die "$sp 옛 덤프 DONE 없음"
        mark "$c/.inputs_ok" "$ref" "$CK" "$cfg"
    fi
}

# ---------------------------------------------------------------- 3) 선택 3단계 적용(CPU)
# 수정(2026-12-14): 독립 검토 — 교사 답 일치율 경고 기준. 재생성 답은 같은 교사·같은 입력·greedy(문법 제약) 디코딩이라 원칙적으로 옛 답과 같다.
#   다를 수 있는 것은 bf16 수치(GPU 종류·커널·라이브러리 판) 때문에 거의 동점인 토큰이 뒤집히는 경우뿐이고, 한 토큰이 뒤집히면 그 뒤 답이 통째로
#   달라질 수 있어 token 단위 '답 전체 일치'(obj·mp·lon·lat·act 모두 같음)로 본다. 이 잡음은 드문 일이어야 하므로 전체 일치 < 98 %
#   (navtest 12,146 중 243 개 초과 차이)이면 수치 잡음을 넘는 차이(교사·프롬프트·캐시 설정 차이)로 의심해 크게 경고하고, 그때 새 답 결과는 옛 결과의
#   '재현'으로 읽지 않는다(옛 답으로 돌린 *_oldlang 결과가 판정기·덤프 재현의 기준). 교사 배정(A/B)·token 집합이 다르면 설정 오류라 멈춘다.
ANS_MATCH_MIN=${ANS_MATCH_MIN:-0.98}
answer_match() {   # $1 새 답 $2 옛 답 $3 출력 json
    nav bash -c "\$NAVSIM_PY - $1 $2 $3 $ANS_MATCH_MIN" <<'PYEOF'
import json, sys, numpy as np
a, b = np.load(sys.argv[1]), np.load(sys.argv[2])
ta, tb = a["tokens"].astype(str), b["tokens"].astype(str)
if set(ta) != set(tb):
    raise SystemExit(f"token 집합 다름: 새 {len(ta)} 옛 {len(tb)} 공통 {len(set(ta) & set(tb))}")
ib = {t: i for i, t in enumerate(tb)}; j = np.array([ib[t] for t in ta])
if not (a["teacher"] == b["teacher"][j]).all():
    raise SystemExit(f"교사 배정 다름 {(a['teacher'] != b['teacher'][j]).sum()} token — 교차 배정 설정 오류")
eq = lambda k: np.array([np.array_equal(x, y, equal_nan=True) for x, y in zip(a[k], b[k][j])])
e = {k: eq(k) for k in ("obj", "mp", "lon", "lat", "act")}
full = np.logical_and.reduce(list(e.values()))
st = dict(n=len(ta), record_exact=float(full.mean()), n_diff=int((~full).sum()), **{f"{k}_exact": float(v.mean()) for k, v in e.items()},
          threshold=float(sys.argv[4]), warn=bool(full.mean() < float(sys.argv[4])), new=sys.argv[1], old=sys.argv[2])
json.dump(st, open(sys.argv[3], "w"), indent=1)
print(json.dumps(st))
PYEOF
}
agswitch() {   # $1 분할 $2 교사 답 npz $3 출력 폴더 — 옛 apply_chain.1201_1259.sh apply_job 과 같은 인자
    local sp=$1 lang=$2 sw=$3 top=$SD/${1}_top1 ad=$SD/work/${1}_dump d infos mp ec=$SD/${1}_safetyfilter_ec
    d=$ad; [ "$DUMP_CLASSIC" = 1 ] && d=$SD/work/${sp}_dump_classic
    if [ "$sp" = navtest ]; then infos=$INFOS; mp=navtest; else infos=$NH_INFOS; mp=navhard; fi
    local IN=("$ad/modes.npz" "$d/modes.npz" "$top/navsim_pred.pkl" "$ec/navsim_pred.pkl" "$ec/picks.npz" "$lang" "$MODELS" "$SAFE_H/heads_x/heads.pt" "$RULE")
    fresh "$sw/.apply_done" "${IN[@]}" && return 0
    rm -rf "$sw"
    nav bash -c "OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \$NAVSIM_PY tools/navsim/epdms91/apply_ag_split.py --modes-dir $ad --old-dump $d \
        --ref-pred $top/navsim_pred.pkl --ec-dir $ec --heads $SAFE_H/heads_x/heads.pt --rule-json $RULE \
        --ec-chosen $EC_SEL/chosen.json --ec-learned $EC_SEL/learned_head.pkl --models $MODELS --lang-ans $lang \
        --infos $infos --seed $SEED --mapping $mp --out-dir $sw" >> "$LOGD/apply_${sp}_$(basename $sw).log" 2>&1 || die "$sp agswitch 적용 실패($sw)"
    [ -f "$sw/apply_stats.json" ] || die "$sw/apply_stats.json 없음"
    mark "$sw/.apply_done" "${IN[@]}"
}
apply_sel() {   # $1 분할
    local sp=$1 top=$SD/${1}_top1 ad=$SD/work/${1}_dump d infos mp sf ec idxm ans old mj
    d=$ad; [ "$DUMP_CLASSIC" = 1 ] && d=$SD/work/${sp}_dump_classic    # 안전 필터·EC 와 agswitch --old-dump 가 읽는 덤프
    if [ "$sp" = navtest ]; then infos=$INFOS; mp=navtest; idx=$CACHE/_index; idxm=$NT_MARK; else infos=$NH_INFOS; mp=navhard; idx=$NH_CACHE/_index; idxm=$NH_MARK; fi
    sf=$SD/${sp}_safetyfilter; ec=$SD/${sp}_safetyfilter_ec; ans=$SD/work/teacher_ans_$sp.npz
    old=$W91/lang_eval/teacher_ans_$sp.npz; mj=$SD/work/teacher_ans_${sp}_match.json
    if ! fresh "$sf/.apply_done" "$d/modes.npz" "$top/navsim_pred.pkl" "$SAFE_H/heads_x/heads.pt" "$RULE"; then
        rm -rf "$sf"
        cpu $PY tools/navsim/safety_scorer/apply_split.py --modes-dir "$d" --ref-pred "$top/navsim_pred.pkl" \
            --heads "$SAFE_H/heads_x/heads.pt" --rule-json "$RULE" --out-dir "$sf" >> "$LOGD/apply_${sp}_safety.log" 2>&1 \
            || die "$sp 안전 필터 적용 실패"
        mark "$sf/.apply_done" "$d/modes.npz" "$top/navsim_pred.pkl" "$SAFE_H/heads_x/heads.pt" "$RULE"
    fi
    if ! fresh "$ec/.apply_done" "$d/modes.npz" "$top/navsim_pred.pkl" "$sf/navsim_pred.pkl" "$EC_SEL/chosen.json" "$EC_SEL/learned_head.pkl"; then
        rm -rf "$ec"
        nav bash -c "\$NAVSIM_PY tools/navsim/ec_consistency/apply_ec_split.py --modes-dir $d --ref-pred $top/navsim_pred.pkl \
            --filter-pred $sf/navsim_pred.pkl --heads $SAFE_H/heads_x/heads.pt --rule-json $RULE --chosen $EC_SEL/chosen.json \
            --learned $EC_SEL/learned_head.pkl --infos $infos --mapping $mp --out-dir $ec" >> "$LOGD/apply_${sp}_ec.log" 2>&1 || die "$sp EC 적용 실패"
        mark "$ec/.apply_done" "$d/modes.npz" "$top/navsim_pred.pkl" "$sf/navsim_pred.pkl" "$EC_SEL/chosen.json" "$EC_SEL/learned_head.pkl"
    fi
    # 수정(2026-12-14): 교사 답(이번 교사 캐시 색인의 생성 답 — 학생이 읽은 것과 같은 캐시)
    if ! fresh "$ans.done" "$ad/modes.npz" "$idxm"; then
        rm -f "$ans" "${ans%.npz}_stats.json" "$mj"
        nav bash -c "\$NAVSIM_PY tools/navsim/epdms91/teacher_answers_eval.py --tokens-from $ad/modes.npz --index $idx --out $ans" \
            >> "$LOGD/teacher_ans_${sp}.log" 2>&1 || die "$sp 교사 답 생성 실패($LOGD/teacher_ans_${sp}.log)"
        mark "$ans.done" "$ad/modes.npz" "$idxm"
    fi
    # 수정(2026-12-14): 독립 검토 — 옛 답과의 일치율(크게 표시, 기준 미만이면 경고)
    if ! fresh "$mj.done" "$ans" "$old"; then
        answer_match "$ans" "$old" "$mj" >> "$LOGD/teacher_ans_${sp}.log" 2>&1 || die "$sp 옛 답 대비 검사 실패($LOGD/teacher_ans_${sp}.log)"
        mark "$mj.done" "$ans" "$old"
    fi
    local rx; rx=$(python3 -c "import json;d=json.load(open('$mj'));print(f\"{100*d['record_exact']:.2f} % (다른 token {d['n_diff']}/{d['n']}), lon {100*d['lon_exact']:.2f} %, lat {100*d['lat_exact']:.2f} %\")") \
        || die "$mj 읽기 실패"
    log "################ $sp 교사 답 옛 답 대비 전체 일치 $rx ################"
    python3 -c "import json,sys;sys.exit(1 if json.load(open('$mj'))['warn'] else 0)" \
        || log "################ WARNING: $sp 교사 답 일치 < $ANS_MATCH_MIN — 새 답 agswitch 는 옛 결과의 재현으로 읽지 말 것(*_oldlang 이 기준) ################"
    agswitch "$sp" "$ans" "$SD/${sp}_safetyfilter_ec_agswitch"
    agswitch "$sp" "$old" "$SD/${sp}_safetyfilter_ec_agswitch_oldlang"   # 수정(2026-12-14): 독립 검토 — 재현 확인(같은 덤프 + 옛 교사 답)
    local r1 r2
    r1=$(python3 -c "import json;print(round(json.load(open('$SD/${sp}_safetyfilter_ec_agswitch/apply_stats.json'))['switch_vs_ec'],4))") || r1="?"
    r2=$(python3 -c "import json;print(round(json.load(open('$SD/${sp}_safetyfilter_ec_agswitch_oldlang/apply_stats.json'))['switch_vs_ec'],4))") || r2="?"
    log "3) $sp 선택 3단계 적용 완료 (agswitch 교체율 새 답 $r1 / 옛 답 $r2)"
}

# ---------------------------------------------------------------- 4) 공식 채점(CPU, 워커 ≤ 8)
score_jobs() {
    local sp st d jobs=()
    for sp in navtest navhard; do for st in top1 safetyfilter safetyfilter_ec safetyfilter_ec_agswitch safetyfilter_ec_agswitch_oldlang; do
        d=$SD/${sp}_$st
        fresh "$d/.epdms_done" "$d/navsim_pred.pkl" && continue
        rm -f "$d/.epdms_done"
        # 표식은 채점이 끝난 뒤 이 셸에서 같은 sig 로 쓴다(아래 mark)
        if [ $sp = navtest ]; then
            jobs+=("score_${sp}_$st::cd $REPO && rm -rf $d/epdms && source $NAVSIM_ENV_SH && THREADS=$SCORE_THREADS bash tools/navsim/run_navsim_eval_cpu8.sh $d/navsim_pred.pkl $d/epdms $INFOS")
        else
            jobs+=("score_${sp}_$st::cd $REPO && rm -rf $d/epdms && THREADS=$SCORE_THREADS bash scripts/navsim/run_navhard_eval_cpu8.sh $d/navsim_pred.pkl $d/epdms $NH_INFOS")
        fi
    done; done
    local i j n
    for ((i = 0; i < ${#jobs[@]}; i += SCORE_PAR)); do
        run_group score "${jobs[@]:i:SCORE_PAR}"
        for ((j = i; j < i + SCORE_PAR && j < ${#jobs[@]}; j++)); do
            n=${jobs[j]%%::*}; n=${n#score_}; d=$SD/${n%%_*}_${n#*_}
            mark "$d/.epdms_done" "$d/navsim_pred.pkl"
        done
    done
    log "4) 채점 완료"
}

# ================================================================ 실행
preflight
if [ "$DRY" = 1 ]; then
    log "=== DRYRUN 끝: 준비물·환경·엄격 적재·교사 검사 통과(출력 폴더·잠금 없음) ==="; exit 0
fi
mkdir -p "$LOGD"
exec 7>"$EVD/.lock"; flock -n 7 || die "이 평가가 이미 실행 중($EVD/.lock)"   # 수정(2026-12-14): 시드 공유 잠금(교사 캐시·GPU 를 함께 씀)
trap cleanup EXIT; trap 'exit 143' TERM; trap 'exit 130' INT; trap 'exit 129' HUP   # 수정(2026-12-14): 독립 검토
python3 - "$SD/run_meta.json" "$CK" "$TCFG" "$GPU" "$SEED" "$DUMP_CLASSIC" "$TEACHER_QA_META_SUBSTITUTE_A" "$TEACHER_QA_META_SUBSTITUTE_A_SHA256" <<'PYEOF' || die "run_meta.json 쓰기 실패"
import json, sys, os, time
json.dump(dict(started=time.strftime("%F %T"), ckpt=os.path.realpath(sys.argv[2]), config=sys.argv[3], gpu=sys.argv[4], seed=int(sys.argv[5]),
               dump_classic=sys.argv[6] == "1", teacher_qa_meta_substitute_A=dict(path=sys.argv[7], sha256=sys.argv[8]),
               selection="safety filter(heads_x, rule A τ0.2 δ0.1) → EC consistency(select_s0) → agswitch(epdms91 held/models.pkl, pcm_ag_lang θ0)",
               reproduction_variant="agswitch_oldlang = 같은 덤프 + 옛 교사 답 npz(results/navsim_epdms91_20261130/lang_eval)",
               scorer="navsim @0a380a9 (EPDMS)"), open(sys.argv[1], "w"), indent=1, ensure_ascii=False)
PYEOF
cache_navtest
# 수정(2026-12-14): 2) 시작 전 한 번 GPU 대기(캐시가 이미 끝난 재실행·다른 시드 실행에서도). 2) 안에서는 우리 작업끼리 같은 GPU 를 써서 다시 기다리지 않는다.
DUMPS_DONE=1
for sp in navtest navhard; do [ -f "$SD/work/${sp}_dump/.inputs_ok" ] || DUMPS_DONE=0
    [ "$DUMP_CLASSIC" = 1 ] && { [ -f "$SD/work/${sp}_dump_classic/.inputs_ok" ] || DUMPS_DONE=0; }; done
[ "$DUMPS_DONE" = 1 ] || wait_gpu_free
# 2) 병렬: (a) navtest 추론·덤프  (b) navhard 캐시 → navhard 추론·덤프 — 같은 GPU, 교사 캐시 4 프로세스 + 학생 1 프로세스
( set -uo pipefail; infer_navtest ) >> "$LOGD/stage2_navtest.log" 2>&1 &
PA=$!
( set -uo pipefail; cache_navhard && infer_navhard ) >> "$LOGD/stage2_navhard.log" 2>&1 &
PB=$!
log "2) 병렬 시작: navtest 추론·덤프 PID $PA ($LOGD/stage2_navtest.log), navhard 캐시·추론·덤프 PID $PB ($LOGD/stage2_navhard.log)"
# 수정(2026-12-14): 독립 검토 — 먼저 실패한 쪽이 나오면 다른 쪽(자손 포함)을 바로 끝내고 멈춘다
declare -A S2=([$PA]=navtest [$PB]=navhard)
while [ ${#S2[@]} -gt 0 ]; do
    rc=0; wait -n -p pid "${!S2[@]}" || rc=$?
    n=${S2[$pid]:-?}; unset "S2[$pid]"
    if [ $rc -ne 0 ]; then
        kill_tree "${!S2[@]}"
        die "2) $n 실패 rc=$rc — 다른 쪽 종료($LOGD/stage2_$n.log 의 [중단] 줄 확인)"
    fi
    log "2) $n 추론·덤프 완료"
done
log "2) 학생 추론·덤프 완료"
apply_sel navtest
apply_sel navhard
score_jobs
OUTJ=$EVD/epdms_v2chain_20261215_s$SEED.json
nav bash -c "\$NAVSIM_PY -I tools/navsim/summarize_v2chain_20261215.py --evd $SD --infos $INFOS --out $OUTJ --meta $SD/run_meta.json --seed $SEED --old-ev $OLD_EV" \
    | tee "$LOGD/summary.log"
[ "${PIPESTATUS[0]}" = 0 ] || die "결과 모음 실패"
log "=== 완료: $OUTJ ==="
