# 신규(2026-12-15): NAVSIM 현재 모델 1 단계(GPU 4 장, 처음부터). tools/navsim/pipeline_v4hs2/make_configs.py 생성 — 직접 고치지 말고 생성기를 고친다.
#   부모 = ../v2_teacher/stage1/train_e3_nuim_ddp2_gtfilt_vz0_b32.py (NAVSIM 1 단계 레시피: GPU 2 × 배치 32 × 누적 1 = 64 표본/step, lr 4e-4, 43,551 step, 예열 500, EMA 0.999798/1,984).
#   GPU 4 × 16 × 누적 1 = 64(같은 총 배치·같은 step 수). 다른 점: GPU 별 BN 배치 32 → 16.
#   + nuScenes 현재 모델과 같은 값: 검출 DN, C2-RE, 학습형 지도 사전, 은닉 캐시 입력(context + reghead), reghead 기하 사전.
_base_ = ["../v2_teacher/stage1/train_e3_nuim_ddp2_gtfilt_vz0_b32.py"]
custom_imports = dict(imports=["tools.navsim.pipeline_v4hs2.register"], allow_failed_imports=False)
num_gpus, batch_size, cumulative_iters = 4, 16, 1
model = dict(qwen_cache_dir="data/navsim/laq_cache_v4hs2", head=dict(onedecoder_head=dict(
    type="SparseOneDecoderDNC2RENavsim_LM",
    det_denoising=dict(enabled=True),
    det_instance_bank=dict(type="DNInstanceBank"),
    det_sampler=dict(type="SparseBox3DTargetDN", num_dn_groups=5, num_temp_dn_groups=3),
    num_stream_groups=1,
    c2r=dict(level=2, w_occ=1.0, w_mf=1.0, geom="results/navsim_pipeline_v4hs2/geom/teacher_geom_navtrain.npz", calib="results/navsim_pipeline_v4hs2/geom/calib_teacher_geom.json"),
    c2re=dict(tau_prune=1.0, tau_split=0.6931471805599453, temp=0.03),
    qwen_token_attn=dict(type="QwenTokenAttnRH", rh_dim=256, rh_len=300),
    lang_map=dict(in_dim=1536, d=256, layers=2, heads=8, k=2, w_occ=1.0, w_dir=1.0),
)))
run_name = "hipad_navsim_c2final_v4hs2_stage1_ddp4"
evaluation = dict(jsonfile_prefix="evaluation/hipad_navsim_c2final_v4hs2_stage1_ddp4")
data = dict(samples_per_gpu=16, train=dict(pipeline=[{'type': 'LoadMultiViewImageFromFiles', 'to_float32': True},
 {'type': 'LoadPointsFromPcdNavsim', 'coord_type': 'LIDAR', 'load_dim': 5, 'use_dim': 5},
 {'type': 'StashTeacherCamNavsim'},
 {'type': 'ResizeCropFlipImage'},
 {'type': 'MultiScaleDepthMapGenerator', 'downsample': [4, 8, 16]},
 {'type': 'BBoxRotation'},
 {'type': 'PhotoMetricDistortionMultiViewImage'},
 {'type': 'NormalizeMultiviewImage', 'mean': [123.675, 116.28, 103.53], 'std': [58.395, 57.12, 57.375], 'to_rgb': True},
 {'type': 'CircleObjectRangeFilter', 'class_dist_thred': [55, 55, 55, 55, 55, 55, 55]},
 {'type': 'ObjectHeightRangeFilter', 'z_range': (-5.0, 10.0)},
 {'type': 'CameraFOVObjectFilter', 'margin_frac': 0.05, 'min_depth': 0.1, 'crop_top': 0.0, 'expect_cameras': ('CAM_L0', 'CAM_F0', 'CAM_R0')},
 {'type': 'InstanceNameFilter', 'classes': ['vehicle', 'pedestrian', 'bicycle', 'traffic_cone', 'barrier', 'czone_sign', 'generic_object']},
 {'type': 'VectorizeMap', 'roi_size': (60, 30), 'simplify': False, 'normalize': False, 'sample_num': 20, 'permute': True},
 {'type': 'LoadTeacherCacheNuscLightARH',
  'cache_root': 'data/navsim/laq_cache_v4hs2',
  'folders': ['context'],
  'hidden_dim': 1536,
  'expect_lens': None,
  'meta_expect': {'context': {'prompt_mode': 'B', 'cache_option': 'inference_light_A', 'constrained_decoding': 'none_prefix_only_A', 'teacher_version': 'v4HS2'}}},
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
           'ego_status',
           'ego_status_mask',
           'gt_bboxes_3d',
           'gt_labels_3d',
           'gt_map_labels',
           'gt_map_pts',
           'gt_ego_fut_cmd',
           'gt_ego_fut_trajs_2hz',
           'gt_ego_fut_masks_2hz',
           'gt_agent_fut_trajs',
           'gt_agent_fut_masks',
           'teacher_l2i'],
  'meta_keys': ['T_global', 'T_global_inv', 'timestamp', 'instance_id', 'scene_token', 'token']}]))
