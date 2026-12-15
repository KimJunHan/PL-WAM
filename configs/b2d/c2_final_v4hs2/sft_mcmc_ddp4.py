# 생성 파일 — tools/b2d_v4hs2/make_configs.py. 직접 고치지 않는다. MCMC 정답 미세조정(GPU 4 장).
#   ./sft_mcmc.py 와 step 당 표본(32)·step 수(8,803)·lr·EMA 가 같다: 1 × 8 × 누적 4 → 4 × 8 × 누적 1. 1·2 단계를 4 장으로 바꾼 것과 같은 규칙.
_base_ = ["./sft_mcmc.py"]
num_gpus, batch_size, cumulative_iters = 4, 8, 1
num_stream_groups = 1
max_iters = 8803
optimizer_config = dict(cumulative_iters=1)
runner = dict(max_iters=8803)
checkpoint_config = dict(interval=2200)
evaluation = dict(interval=88030)
custom_hooks = [dict(type="EMASidecarHook", decay=0.999003, ramp_steps=401, update_every=1, max_keep=3, priority="ABOVE_NORMAL")]
seed_rank_offset = True
backbone_cp_non_reentrant = True
model = dict(head=dict(onedecoder_head=dict(num_stream_groups=1)))
data = dict(num_stream_groups=1, train=dict(pipeline=[{'type': 'LoadMultiViewImageFromFiles', 'to_float32': True},
 {'type': 'B2DLoadPointsFromFile'},
 {'type': 'StashTeacherCamB2D'},
 {'type': 'ResizeCropFlipImage'},
 {'type': 'B2DMultiScaleDepthMapGenerator', 'downsample': [4, 8, 16]},
 {'type': 'BBoxRotation'},
 {'type': 'PhotoMetricDistortionMultiViewImage'},
 {'type': 'NormalizeMultiviewImage', 'mean': [123.675, 116.28, 103.53], 'std': [58.395, 57.12, 57.375], 'to_rgb': True},
 {'type': 'CircleObjectRangeFilter', 'class_dist_thred': [55, 55, 55, 55, 55, 55, 55, 55, 55]},
 {'type': 'InstanceNameFilter', 'classes': ['car', 'van', 'truck', 'bicycle', 'traffic_sign', 'traffic_cone', 'traffic_light', 'pedestrian', 'others']},
 {'type': 'VectorizePloyLine', 'roi_size': (30, 60), 'simplify': False, 'normalize': False, 'sample_num': 20, 'permute': True},
 {'type': 'LoadTeacherCacheB2DLightARH',
  'cache_root': 'data/bench2drive/laq_cache_v4hs2',
  'folders': ['context'],
  'hidden_dim': 1536,
  'expect_lens': None,
  'meta_expect': {'context': {'prompt_mode': 'B',
                              'cache_option': 'inference_light_A',
                              'constrained_decoding': 'none_prefix_only_A',
                              'teacher_version': 'v4HS2',
                              'dataset': 'bench2drive'}},
  'keyframe_stride': 5},
 {'type': 'NuScenesSparse4DAdaptor'},
 {'type': 'Collect',
  'keys': ['img',
           'qwen_hidden',
           'qwen_mask',
           'qwen_type',
           'timestamp',
           'projection_mat',
           'image_wh',
           'gt_depth',
           'focal',
           'gt_ego_fut_cmd',
           'target_point',
           'ego_status',
           'ego_status_mask',
           'gt_bboxes_3d',
           'gt_labels_3d',
           'gt_map_labels',
           'gt_map_pts',
           'gt_agent_fut_trajs',
           'gt_agent_fut_masks',
           'gt_ego_spat_trajs_2m',
           'gt_ego_spat_masks_2m',
           'gt_ego_spat_trajs_5m',
           'gt_ego_spat_masks_5m',
           'gt_ego_fut_trajs_2hz',
           'gt_ego_fut_masks_2hz',
           'gt_ego_fut_trajs_5hz',
           'gt_ego_fut_masks_5hz',
           'ego_input',
           'gt_ego_plan_sft_2hz',
           'teacher_l2i'],
  'meta_keys': ['T_global', 'T_global_inv', 'timestamp', 'instance_id', 'scene_token', 'token', 'teacher_key']}]))
run_name = "hipad_b2d_c2final_v4hs2_stage3_sft_mcmc_ddp4"
