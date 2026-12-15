# 생성 파일 — tools/b2d_v4hs2/make_configs.py. 직접 고치지 않는다. GRPO 시작 모델의 기준값(정지율·진행 비율)과 기준 궤적 덤프 전용(기울기 없음).
#   통일판 학습 루프에는 이 기능이 없어 tools/b2d/grpo/train_loop.py --gate-dump 를 쓴다. 모방 항을 계산하지 않으므로 목표는 사람 궤적으로 둔다(정답 파일 불필요).
_base_ = ["../v2_teacher/grpo/grpo_base.py"]
grpo = dict(bc_target="gt")
