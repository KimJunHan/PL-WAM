# 생성 파일 — tools/b2d_v4hs2/make_configs.py. 직접 고치지 않는다. GRPO 앞의 MCMC 미세조정을 끈 경우(사슬 MCMC=0)에만 쓴다.
#   MCMC 정답이 없으므로 모방 항의 목표만 사람 궤적으로 바꾼다. 나머지는 ./grpo_s0.py 와 같다.
_base_ = ["./grpo_s0.py"]
grpo = dict(bc_target="gt")
