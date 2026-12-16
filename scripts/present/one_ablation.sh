#!/usr/bin/env bash
# 신규(2026-12-16): 발표용 nuScenes 절제 추론 하나(작업 대기열이 GPU 하나를 준다). 채점은 scripts/present/post_cpu_20261216.sh 가 CPU 에서 한다.
#   one_ablation.sh <이름> <절제> <체크포인트> [ablate_nusc.py 추가 인자]
set -u
cd /home1/irteam/data-vol1/github/PseudoLanguage-WAM || exit 1
source /home1/irteam/data-vol1/hipad_env.sh >/dev/null 2>&1
export PYTHONPATH=. CUDA_DEVICE_ORDER=PCI_BUS_ID HIPAD_ALLOW_GPU0=1 HIPAD_DAF_DETERMINISTIC=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
n=$1 v=$2 ck=$3; shift 3
[ -f "$ck" ] || { echo "체크포인트 없음 $ck"; exit 1; }
[ -f "${CFG:-configs/nuscenes/dn_final/c2_final_v4hs2/test_seq.py}" ] || exit 1
exec /home1/irteam/data-vol1/anaconda3/envs/hipad_bw/bin/python tools/present/ablate_nusc.py infer --variant $v --ckpt "$ck" --out ${ABL:-results/present/abl}/$n --cfg ${CFG:-configs/nuscenes/dn_final/c2_final_v4hs2/test_seq.py} "$@"
