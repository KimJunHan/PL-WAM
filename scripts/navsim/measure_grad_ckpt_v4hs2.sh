#!/usr/bin/env bash
# 신규(2026-12-15, 준비만): NAVSIM v4HS2 SFT 첫 GPU 시험 — 같은 20 갱신을 재계산 켬(기본)/끔(--no_grad_ckpt)으로 돌려 s/step·최대 메모리를 잰다. DA 단계(targets_train.json) 뒤에만 된다.
#   사용: bash scripts/navsim/measure_grad_ckpt_v4hs2.sh 0,1     (GPU 2 장, 체인과 같은 DDP 구성)
set -eu
cd /home1/irteam/data-vol1/github/PseudoLanguage-WAM; source /home1/irteam/data-vol1/hipad_env.sh >/dev/null 2>&1
export PYTHONPATH=. OMP_NUM_THREADS=8 HIPAD_ALLOW_GPU0=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
R=results/teacher_v4hs2_navsim; O=$R/measure_$(date +%m%d_%H%M); mkdir -p $O; H=""; [ -f $R/head_foldA/best.pt ] && H="--head_init $R/head_foldA/best.pt"
for m in on off; do x=""; [ $m = off ] && x="--no_grad_ckpt"
  CUDA_VISIBLE_DEVICES=$1 python -m torch.distributed.run --nproc_per_node 2 --master_port 29731 tools/teacher_v4hs2_navsim/run_sft_v4hs2_navsim.py --fold A \
    --navsim_sft_dir data/vla_teacher/v4h_navsim/sft --base results/vla_teacher/navsim_merged_foldA_qa --max_answer_tokens 1400 --batch 1 --accum 16 --epochs 2 --adam_beta2 0.95 \
    --system data --prev on --max_steps 20 --max_holdout_samples 16 --max_vram_gb 130 --out $O/ckpt_$m $H $x > $O/ckpt_$m.log 2>&1
  python - $O/ckpt_$m/train_log.jsonl $m <<'EOF'
# step 10·20 기록의 차이로 잰다(마지막 요약에는 평가·저장 시간이 섞인다). 최대 메모리도 평가 전 값.
import json, sys
r = {d["step"]: d for d in map(json.loads, open(sys.argv[1])) if d.get("s_per_step") and d.get("step") in (10, 20) and "loss" in d}
print(f"재계산 {sys.argv[2]}: {(20 * r[20]['s_per_step'] - 10 * r[10]['s_per_step']) / 10:.1f} s/step, 최대 {r[20]['peak_gb']} GB")
EOF
done
