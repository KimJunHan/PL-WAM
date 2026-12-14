#!/bin/bash
# 신규(2026-12-14): v4HS2 교사 기하 사전 재구성(CPU) — scripts/nuscenes/c2_final_v4hs_geom_20261203.sh(v4HS) 사본. 방법·도구(tools/c2_final_v4h/geom/*,
#   tools/nuscenes/ggs/calib_teacher_geom_nusc.py)는 무수정, 입력·출력 경로만 v4HS2: 캐시 data/nuscenes/laq_cache_v4hs2(reghead decoded),
#   τ = results/teacher_v4hs2/tau/tau_v4HS2_{A,B}.json(보류 장면 F1 최대), 출력 results/nusc_pipeline/geom.
#   GGS 보정용 train 겹 A info(옛 results/ggs_nusc_20261201/infos 는 이 서버에 없음)는 make_folds_donor_nusc.py 와 같은 규칙(fold_split train.A 장면,
#   원 순서·metadata 그대로)으로 만든다. MODE=dry: reghead 대신 GT+잡음 가짜 decoded(--dry_gt)·고정 τ 0.2·final TGC_DRY=1(val 안 읽음) — 결과 아님, 도구 시험 전용.
#   실패는 멈춤(건너뛰기 없음). GPU 를 쓰지 않는다. 사용: MODE=real|dry [CACHE=..] [OUT=..] bash scripts/nusc_pipeline/geom_v4hs2.sh
source /home1/irteam/data-vol1/hipad_env.sh >/dev/null 2>&1 || exit 1
cd /home1/irteam/data-vol1/github/PseudoLanguage-WAM || exit 1
export PYTHONPATH=. CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1
PY=/home1/irteam/data-vol1/anaconda3/envs/hipad_bw/bin/python
MODE=${MODE:-real}; GC=tools/c2_final_v4h/geom
if [ $MODE = dry ]; then
    O=${OUT:-results/nusc_pipeline/dryrun/geom}; C=${CACHE:-results/nusc_pipeline/dryrun/geom_index/laq_cache_v4hs2}
    export TGC_DRY=1; B=(--cache_root $C --tau_const 0.2 --dry_gt)
else
    O=${OUT:-results/nusc_pipeline/geom}; C=${CACHE:-data/nuscenes/laq_cache_v4hs2}
    B=(--cache_root $C --tau_A results/teacher_v4hs2/tau/tau_v4HS2_A.json --tau_B results/teacher_v4hs2/tau/tau_v4HS2_B.json)
fi
export V4H_TGC_OUT=$O/geom_calib V4H_GEOM_IN=$O/teacher_geom_reghead.npz V4H_GEOM_OUT=$O/teacher_geom_calib_v4hs2.npz V4H_INDEX=$C/_index
GGS=$O/ggs_infos/nuscenes_infos_ggsA_train.pkl
mkdir -p $O/geom_calib $O/ggs_infos; LOG=$O/run.log
exec 8>$O/.lock; flock -n 8 || { echo "geom_v4hs2 가 $O 에서 이미 실행 중"; exit 1; }   # 수정(2026-12-14): 검토 1 — 같은 출력 폴더에 두 실행 금지
L() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a $LOG; }
die() { L "[중단] $*"; exit 1; }
[ -f $O/DONE ] && { L "이미 끝남"; exit 0; }
L "시작 MODE=$MODE pid $$ (캐시 $C)"
[ -f $C/_index/teacher_A.jsonl ] && [ -f $C/_index/teacher_B.jsonl ] || die "교사 색인 teacher_A/B.jsonl 없음($C/_index) — 캐시 검사·합치기 먼저"
[ -f $O/teacher_geom_nusc_ggs.npz ] || $PY $GC/build_geom_reghead.py "${B[@]}" --out $O >> $LOG 2>&1 || die "build_geom_reghead"
L "1) 기하 npz 끝 $(tr -d '\n' < $O/build_stats.json | cut -c1-200)"
[ -f $O/geom_calib/frames.pkl ] || $PY $GC/geom_calib/build_slots.py >> $LOG 2>&1 || die "build_slots"
L "2) 칸 표 끝"
[ -f $O/geom_calib/selection.json ] || $PY $GC/geom_calib/crossval.py >> $LOG 2>&1 || die "crossval"
L "3) train 교차 선택 끝 $(tr -d '\n ' < $O/geom_calib/selection.json | cut -c1-200)"
[ $MODE = dry ] && GO=$O/geom_calib/dry_teacher_geom_calib.npz || GO=$V4H_GEOM_OUT
[ $MODE = dry ] && VJ=$O/geom_calib/dry_val_once.json || VJ=$O/geom_calib/val_once.json
[ -f $VJ ] && [ ! -f $GO ] && die "final: $VJ 는 있는데 보정 npz 가 없음 — val 1 회 규칙상 자동 재실행 안 함(사용자 판단: 원인 고친 뒤 $VJ 를 치우고 다시)"   # 수정(2026-12-15, 검토 2)
[ -f $GO ] || $PY $GC/geom_calib/final.py >> $LOG 2>&1 || die "final"
[ -f $GO ] || die "보정 npz 없음 $GO"
L "4) 보정 npz 끝 $GO"
if [ ! -f $GGS ]; then
    $PY - $GGS >> $LOG 2>&1 <<'PYEOF' || die "train 겹 A info"
import json, os, pickle, sys   # 프로젝트 자체 info pkl(신뢰 자료)
d = pickle.load(open("data/infos/nuscenes_infos_train.pkl", "rb")); fs = json.load(open("data/vla_teacher/v2/fold_split.json"))
scA, scB = set(fs["train"]["A"]["scenes"]), set(fs["train"]["B"]["scenes"])
assert not (scA & scB) and {i["scene_token"] for i in d["infos"]} == scA | scB, "fold_split 장면 불일치"
sub = [i for i in d["infos"] if i["scene_token"] in scA]
tmp = sys.argv[1] + ".tmp"
pickle.dump(dict(infos=sub, metadata=dict(d.get("metadata", {}), ggs_fold="A", source="data/infos/nuscenes_infos_train.pkl")), open(tmp, "wb"), protocol=4)
os.replace(tmp, sys.argv[1]); print("ggsA", len(sub))
PYEOF
fi
[ -f $O/calib_teacher_geom_nusc.json ] || $PY tools/nuscenes/ggs/calib_teacher_geom_nusc.py --geom $O/teacher_geom_nusc_ggs.npz \
    --pkl $GGS --out $O/calib_teacher_geom_nusc.json >> $LOG 2>&1 || die "GGS 보정"
L "5) GGS 보정 json 끝"
# 6) 디코더 소비 검사: ggs_field.teacher_field 가 새 npz·json 을 읽고 유한한 장을 내는지(표본 64 개)
$PY - "$GO" "$O/calib_teacher_geom_nusc.json" >> $LOG 2>&1 <<'PYEOF' || die "teacher_field 검사"
import sys, numpy as np
sys.path.insert(0, "tools/nusc_ggs_rerank")
import ggs_field as GF
g = np.load(sys.argv[1]); toks = [str(t) for t in g["tokens"][:64]]
f = GF.teacher_field(toks, sys.argv[1], sys.argv[2])
for k in ("mean0", "cov0"):
    assert np.isfinite(f[k]).all(), k
print("teacher_field OK", {k: getattr(v, "shape", None) for k, v in f.items() if hasattr(v, "shape")})
PYEOF
L "6) teacher_field 검사 통과"
sha256sum $GO $O/calib_teacher_geom_nusc.json $O/teacher_geom_reghead.npz > $O/outputs.sha256
touch $O/DONE; L "끝"
