# 생성 파일 — tools/b2d_v4hs2/make_configs.py. 직접 고치지 않는다. GRPO(시드 0) — 값은 configs/grpo_unified/b2d_s0.py(공통 + b2d_base) 그대로: 3,000 step, 8 × 누적 4, lr 1e-5.
#   모델 config = ./sft_mcmc.py, 실행 = tools/b2d_v4hs2/grpo_entry.py train.
_base_ = ["../../grpo_unified/b2d_s0.py"]
