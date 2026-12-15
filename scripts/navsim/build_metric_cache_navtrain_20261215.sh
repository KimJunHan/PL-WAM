#!/bin/bash
# 신규(2026-12-15): navtrain 지표 캐시(MCMC 정답·GRPO 보상·선택 스택 재적합이 읽는 값) — devkit @0a380a9 공식 run_metric_caching.py 그대로.
#   navtest·navhard 때(exp/_logs/build_metric_cache_20261214.sh)와 같은 방식. CPU 전용, nice 15, ray 워커 ≤ 24.
#   metadata csv 가 절대경로를 담으므로 처음부터 제자리에 만들고, 103,288 token 이 다 있는지 검사를 통과해야 완료 표식(.complete.json)을 쓴다.
#   사슬은 이 표식만 본다.
#   표본 실측(12-15): 무작위 1,200 token 107 초·485 MB(워커 24) → 전체 약 2.6 시간·42 GB. 20 token 은 10-19 기준 캐시와 지도 폴더 경로 문자열 말고 모두 같음.
#   사용: setsid nohup bash scripts/navsim/build_metric_cache_navtrain_20261215.sh > <로그> 2>&1 < /dev/null &
set -uo pipefail
cd /home1/irteam/data-vol1/github/PseudoLanguage-WAM || exit 1
source scripts/navsim/navsim_env.sh
OUT=$NAVSIM_EXP_ROOT/metric_cache_navtrain; TH=${TH:-24}
[ "$TH" -le 24 ] || { echo "[중단] 워커 상한 24"; exit 1; }
if [ ! -e "$OUT" ]; then
    nice -n 15 $NAVSIM_PY $NAVSIM_DEVKIT_ROOT/navsim/planning/script/run_metric_caching.py train_test_split=navtrain metric_cache_path=$OUT \
        worker.threads_per_node=$TH
    rc=$?; echo "RC=$rc $(date)"; [ $rc = 0 ] || exit $rc
elif ! ls $OUT/metadata/*.csv >/dev/null 2>&1; then
    echo "[중단] $OUT 가 있으나 metadata csv 가 없다(중간에 끊긴 폴더) — 확인 뒤 지우고 다시"; exit 1
fi
$NAVSIM_PY - "$OUT" <<'PYEOF'
import csv, json, os, sys, time, yaml
out = sys.argv[1]
want = set(map(str, yaml.safe_load(open(os.environ["NAVSIM_DEVKIT_ROOT"] + "/navsim/planning/script/config/common/train_test_split/scene_filter/navtrain.yaml"))["tokens"]))
md = [f for f in os.listdir(out + "/metadata") if f.endswith(".csv")]
assert len(md) == 1, md
paths = [r[0] for r in csv.reader(open(f"{out}/metadata/{md[0]}"))][1:]
got = [p.split("/")[-2] for p in paths]
size = [os.path.getsize(p) for p in paths]                      # 없는 파일이면 예외
assert len(got) == len(set(got)) and set(got) == want, (len(got), len(want), len(want - set(got)))
assert min(size) > 1000, min(size)
json.dump(dict(tokens=len(got), bytes=sum(size), time=time.strftime("%F %T")), open(out + "/.complete.json", "w"))
print("[navtrain 지표 캐시] 완료", len(got), f"{sum(size) / 1e9:.1f} GB")
PYEOF
