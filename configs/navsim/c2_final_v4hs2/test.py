# 신규(2026-12-15): NAVSIM 현재 모델 평가·덤프 config. make_configs.py 생성. 부모 = ../c2_final_20261205/test.py(navtest, batch 1).
#   navhard 는 사슬이 tools/navsim/pipeline_v4hs2/make_navhard_cfg.py 로 만든다(navhard info·지도·캐시).
_base_ = ["../c2_final_20261205/test.py"]
custom_imports = dict(imports=["tools.navsim.pipeline_v4hs2.register"], allow_failed_imports=False)
model = dict(qwen_cache_dir="data/navsim/laq_cache_v4hs2", head=dict(onedecoder_head=dict(
    type="SparseOneDecoderDNC2RPENavsim_LM",
    det_denoising=dict(enabled=False),
    c2rp=dict(w_mfe=1.0, lam_occ=1.0, ego_status_dim=4),
    c2rp_navsim=dict(t_fut=8, norm_offset=(32.0, -1.0), norm_scale=(34.0, 24.0)),
    plan_diffusion=dict(type="MapAlignedPlanTruncatedDiffusionE", e_floor=0.3),
    c2r=dict(level=2, w_occ=1.0, w_mf=1.0, geom=['results/navsim_pipeline_v4hs2/geom/teacher_geom_navtrain.npz', 'results/navsim_pipeline_v4hs2/geom/teacher_geom_navtest.npz'], calib="results/navsim_pipeline_v4hs2/geom/calib_teacher_geom.json"),
    c2re=dict(tau_prune=1.0, tau_split=0.6931471805599453, temp=0.03),
    qwen_token_attn=dict(type="QwenTokenAttnRH", rh_dim=256, rh_len=300),
    lang_map=dict(in_dim=1536, d=256, layers=2, heads=8, k=2, w_occ=1.0, w_dir=1.0),
)))
test_pipeline = [{'type': 'LoadMultiViewImageFromFiles', 'to_float32': True},
 {'type': 'StashTeacherCamNavsim'},
 {'type': 'ResizeCropFlipImage'},
 {'type': 'BEVObjectRangeFilter', 'point_cloud_range': [-50.0, -50.0, -5.0, 50.0, 50.0, 3.0]},
 {'type': 'InstanceNameFilter', 'classes': ['vehicle', 'pedestrian', 'bicycle', 'traffic_cone', 'barrier', 'czone_sign', 'generic_object']},
 {'type': 'NormalizeMultiviewImage', 'mean': [123.675, 116.28, 103.53], 'std': [58.395, 57.12, 57.375], 'to_rgb': True},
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
           'gt_bboxes_3d',
           'gt_labels_3d',
           'timestamp',
           'projection_mat',
           'image_wh',
           'ego_status',
           'gt_ego_fut_cmd',
           'ego_input',
           'teacher_l2i'],
  'meta_keys': ['T_global', 'T_global_inv', 'timestamp', 'scene_token', 'token']}]
data = dict(val=dict(pipeline=test_pipeline), test=dict(pipeline=test_pipeline))
