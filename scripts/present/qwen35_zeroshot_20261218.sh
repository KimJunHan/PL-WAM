#!/usr/bin/env bash
# 2026-12-18: Qwen3.5-397B-A17B (FP8) zero-shot geometry measurement on nuScenes val (table tab:vlm_vs_sensor), then the model folder is deleted (user decision 12-18).
#   Starts after the nuScenes evaluation (markers/eval.done) and before the presentation queue: it takes the shared GPU lock first and holds it to the end.
#   The model is deleted only when all 6,019 answers and metrics.json exist.
#   Second start (16:10): the first smoke test failed (no C compiler for Triton) and the presentation queue took the lock, so this run waits for the lock until the presentation queue ends, ahead of NAVSIM.
set -u
cd /home1/irteam/data-vol1/github/PseudoLanguage-WAM || exit 1
O=results/present/qwen35_397b_zeroshot; L=$O/run.log; M=/home1/irteam/data-vol1/src/HiP-AD/ckpts/qwen3.5-397b-a17b-fp8
mkdir -p $O; log(){ echo "[$(date '+%F %T')] $*" >> $L; }
export CC=/home1/irteam/data-vol1/anaconda3/envs/hipad_bw/bin/x86_64-conda-linux-gnu-gcc   # Triton needs a C compiler to build its launcher (smoke test 12-18 16:07 failed without it)
export CXX=/home1/irteam/data-vol1/anaconda3/envs/hipad_bw/bin/x86_64-conda-linux-gnu-g++ CUDA_HOME=/home1/irteam/data-vol1/envs/cuda13_home FLASHINFER_WORKSPACE_BASE=/home1/irteam/data-vol1/cache/flashinfer   # FlashInfer JIT needs nvcc; cuda13_home links the pip CUDA 13 toolkit of the vLLM env (smoke test 12-18 17:19 failed without it)
export PATH=$CUDA_HOME/hostcc:$CUDA_HOME/bin:/home1/irteam/data-vol1/envs/vllm/bin:$PATH
VPY=/home1/irteam/data-vol1/envs/vllm/bin/python; PY=/home1/irteam/data-vol1/anaconda3/envs/hipad_bw/bin/python
log "start pid $$ - waiting for results/nusc_pipeline/markers/eval.done"
while [ ! -f results/nusc_pipeline/markers/eval.done ]; do sleep 30; done
exec 8>results/.gpu_chain.lock; flock 8; log "GPU lock taken"
until [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | awk '$1<130000' | wc -l)" = 0 ]; do sleep 30; done
log "smoke test, 8 samples"
timeout -k 120 1h env CUDA_VISIBLE_DEVICES=0,1,2,3 VLLM_WORKER_MULTIPROC_METHOD=spawn $VPY -I tools/present/qwen_zeroshot_geom.py infer --out $O --max_samples 8 >> $O/infer.log 2>&1 || { log "FAIL smoke test, see $O/infer.log"; echo smoke > $O/FAIL; exit 1; }
log "smoke answers: $(head -c 300 $O/answers.jsonl | tr '\n' ' ')"
ok=0
for t in 1 2; do
  log "inference try $t"
  if timeout -k 120 4h env CUDA_VISIBLE_DEVICES=0,1,2,3 VLLM_WORKER_MULTIPROC_METHOD=spawn $VPY -I tools/present/qwen_zeroshot_geom.py infer --out $O >> $O/infer.log 2>&1; then ok=1; break; fi
  log "inference failed (rc $?), see $O/infer.log"; sleep 60
done
[ $ok = 1 ] || { log "FAIL inference"; echo "inference" > $O/FAIL; exit 1; }
n=$(wc -l < $O/answers.jsonl); log "answers $n"
CUDA_VISIBLE_DEVICES= PYTHONPATH=. $PY tools/present/qwen_zeroshot_geom.py eval --out $O >> $O/eval.log 2>&1 || { log "FAIL eval"; echo eval > $O/FAIL; exit 1; }
tail -1 $O/eval.log >> $L
exec 8>&-; log "GPU lock released"
if [ "$n" -ge 6019 ] && [ -s $O/metrics.json ] && [ -d "$M" ]; then rm -rf -- "$M" && log "deleted $M"; else log "model kept (answers $n)"; fi
date '+%F %T' > $O/DONE
