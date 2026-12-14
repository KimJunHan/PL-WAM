# 신규(2026-12-15): 준비만(적용은 사용자 결정) — 1 단계 GPU 3 장 → 4 장(18 일 마감 단축안). ./stage1_train_ddp3.py(무수정) 상속.
#   바뀐 것: samples_per_gpu 16 → 12 (실효 배치 4 × 12 × 누적 1 = 48 = 3 × 16 × 1), num_gpus·batch_size 변수(기록용), 실행 이름.
#   lr 3e-4·max_iters 58,533·예열·cosine·EMA·저장 586·정밀도 조리법·workers_per_gpu 12·num_stream_groups 1 은 상속 그대로(stage1_train_ddp2.py 와 같은 방식).
#   등가가 아닌 점(ddp2 와 같은 종류): GPU 별 BN 배치 16 → 12 표본(SyncBN 아님), rank 별 증강 난수 배정, reduce_mean 을 쓰지 않는 손실의 rank 별 정규화 분할.
_base_ = ["./stage1_train_ddp3.py"]
num_gpus = 4  # 수정: 3 → 4
batch_size = 12  # 수정: 16 → 12 (실효 48 유지)
data = dict(samples_per_gpu=12)  # 수정: 16 → 12
run_name = "hipad_nusc_c2final_v4hs2_stage1_ddp4"
