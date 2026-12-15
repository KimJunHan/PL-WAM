# 신규(2026-12-15): NAVSIM 2 단계 GPU 2 장 판(STAGE2_GPUS=2. 기본은 stage2_train_ddp4.py). make_configs.py 생성.
#   2 × 8 × 누적 3 = 48 표본/step(1 장 판과 같음), 64,530 iter = 21,510 step(같음), 예열·저장 간격·EMA 갱신 간격은 step 기준으로 같게 반으로.
#   스트림 그룹 6 → 3(GPU 마다 3, 모두 6). GRPO 는 그룹 6 을 쓰므로 sft_mcmc.py(그룹 6)로 이어진다 — 그룹 수는 저장 가중치와 무관.
_base_ = ["./stage2_train_ddp1.py"]
num_gpus, batch_size, cumulative_iters = 2, 8, 3
num_stream_groups = 3
seed_rank_offset = True
backbone_cp_non_reentrant = True
model = dict(head=dict(onedecoder_head=dict(num_stream_groups=3)))
data = dict(num_stream_groups=3)
optimizer_config = dict(cumulative_iters=3)
runner = {'max_iters': 64530}
lr_config = {'warmup_iters': 1500}
checkpoint_config = {'interval': 6453}
evaluation = {'interval': 6453}
custom_hooks = [{'type': 'EMASidecarHook', 'decay': 0.999592, 'ramp_steps': 980, 'update_every': 3, 'max_keep': 3, 'priority': 'ABOVE_NORMAL'}]
run_name = "hipad_navsim_c2final_v4hs2_stage2_ddp2"
