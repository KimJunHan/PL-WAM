# 신규(2026-12-15): NAVSIM 2 단계 GPU 4 장 판(선택 — 사용자 결정. 기본은 stage2_train_ddp1.py). make_configs.py 생성.
#   4 × 12 × 누적 1 = 48 표본/step(1 장 판과 같음), 21,510 iter = 21,510 step(같음). 예열·저장·EMA 간격은 step 기준으로 같다.
#   스트림 = 4 × 12 × 그룹 1 = 48 개(1 장 판 8 × 그룹 6 과 같음). 다른 점: GPU 별 BN 배치 8 → 12.
_base_ = ["./stage2_train_ddp1.py"]
num_gpus, batch_size, cumulative_iters = 4, 12, 1
num_stream_groups = 1
seed_rank_offset = True
backbone_cp_non_reentrant = True
model = dict(head=dict(onedecoder_head=dict(num_stream_groups=1)))
data = dict(samples_per_gpu=12, num_stream_groups=1)
optimizer_config = dict(cumulative_iters=1)
runner = {'max_iters': 21510}
lr_config = {'warmup_iters': 500}
checkpoint_config = {'interval': 2151}
evaluation = {'interval': 2151}
custom_hooks = [{'type': 'EMASidecarHook', 'decay': 0.999592, 'ramp_steps': 980, 'update_every': 1, 'max_keep': 3, 'priority': 'ABOVE_NORMAL'}]
run_name = "hipad_navsim_c2final_v4hs2_stage2_ddp4"
