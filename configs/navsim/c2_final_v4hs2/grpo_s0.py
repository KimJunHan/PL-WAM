# 신규(2026-12-15): NAVSIM 현재 모델 GRPO(시드 0) — 값은 configs/grpo_unified/navsim_s0.py(공통 + navsim_base) 그대로(3,000 step, lr 1e-5,
#   보상 가중 ep 5·ttc 5·lk 2·hc 2·ec 2). 논문 본문 식의 (5, 10, 2, 2, 5) 는 옛 안전 GRPO(configs/navsim/v2_teacher/grpo_safe_20261116)의 값이다 — 코드 값을 쓴다.
#   모델 config = ./sft_mcmc.py, 실행 = tools/navsim/pipeline_v4hs2/grpo_entry.py. make_configs.py 생성.
_base_ = ["../../grpo_unified/navsim_s0.py"]
