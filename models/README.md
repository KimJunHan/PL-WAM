# models/ — LaQ-AD (based on HiP-AD) model and data sources

Revision (2026-10-15): source structure cleanup. Unused code was removed (`archive/refactor_20261015/`), the model code was split into **data loader → encoder → neck →
decoder → head**, and each subfolder was then matched 1:1 to a box in the "overall architecture" figure of the presentation (2nd rearrangement).
No registry `type` name or module attribute name (= checkpoint state_dict key) was changed — existing configs and checkpoints work as they are.

## Architecture figure box → folder → main classes

| Figure box | Folder | Main classes / functions (registry type) |
|---|---|---|
| 6-cam image input and data | `loader/{nuscenes,bench2drive,navsim,pipelines,samplers,evaluation}/` | `NuScenes3DDataset` (=`NuScenesMiniDataset`), `Bench2DriveDataset`, `NavsimDataset`, pipeline transforms, `GroupInBatchSampler`, evaluators |
| ResNet-50 + FPN / multi-scale features | `encoder/image_resnet50_fpn/` (+ mmdet `ResNet` and `FPN` in the config) | `GridMask`; feature extraction is in `SparseDetector.extract_feat` |
| Qwen2-VL-2B | `encoder/vlm_qwen2vl/` | `QwenOnlineEncoder` (qwen_online.py), `QwenTrajectoryGenerator` (VLA-v0, not registered) |
| VL tokens (offline cache) | `encoder/vl_tokens_cache/` | `LoadQwenCacheNusc` (pipeline; re-exported by `loader/pipelines`), fallback path `SparseDetector._maybe_load_qwen_cache` |
| projector | `encoder/projector/` | `build_qwen_projector` (1536→512→GELU→256→LN) |
| multi-scale features auxiliary depth | `neck/multi_scale_depth/` | `DenseDepthNet` |
| Unified decoder (full wiring) | `decoder/unified_decoder.py` | `SparseOneDecoder` (`operation_order` dispatch) |
| query anchors / cmd anchors 3×16 | `decoder/query_anchors/` | `SparseBox3DEncoder` (detection and ego), `SparsePoint3DEncoder` (map and planning), `load_plan_anchors`, `load_motion_anchor`·`build_motion_anchor_encoder`, `ego_anchor` |
| noise t | `decoder/noise_t/` | `PlanTruncatedDiffusion` (truncated-diffusion corruption + timestep embedding) |
| temporal bank | `decoder/temporal_bank/` | `InstanceBank` (detection and map, tracking ids), `PlanningInstanceBank`, `EgoInstanceBank`, `topk` |
| temporal / self attention | `decoder/temporal_self_attn/` | `TemporalSeparateAttention` (temp_gnn), `SeparateAttention` (gnn), `InteractiveAttention` (inter_gnn), `MultiheadFlashAttention` |
| deformable aggregation | `decoder/deformable_aggregation/` | `DeformableFeatureAggregation`, `SparseBox3DKeyPointsGenerator`, `SparsePoint3DKeyPointsGenerator`, `AsymmetricFFN` |
| language fusion (gated cross-attn) | `decoder/language_fusion/` | `QwenTokenAttn` |
| split / refine | `decoder/split_refine/` | `SparseBox3DRefinementModule`, `SparsePoint3DRefinementModule`, `SparseMotionRefinementModule`, `SparsePlanAlignRefinementModule`, `EgoStatusRefinementModule`, `CustomOperation` |
| (output dispatch) | `head/sparse_head.py` | `SparseHead` |
| detection / tracking | `head/detection_tracking/` | `SparseBox3DDecoder` (outputs instance_ids), `SparseBox3DTarget`, `SparseBox3DLoss` |
| online map | `head/online_map/` | `SparsePoint3DDecoder`, `SparsePoint3DTarget`, `HungarianLinesAssigner`, `LinesL1Cost`, `MapQueriesCost`, `LinesL1Loss`, `SparseLineLoss` |
| motion / planning | `head/motion_planning/` | `SparseMotionDecoder`, `SparseMotionTarget`, `SparsePlanDecoder`, `SparsePlanTarget`, `AlignPlanTarget` |
| (overall connection) | `detector.py` | `SparseDetector` |
| (shared, not in the figure) | `common/` | Box index constants, `box3d_to_corners*`, `linear_relu_ln`, `gen_sineembed_for_position`, synchronization-removal helpers, `BaseTargetWithDenoising` (shared base of the detection and map targets) |
| (separate research track) | `residual_rl/` | Residual RL safety control (loaded by path from `tools/residual_rl/`) |

### Parts that do not match the figure 1:1 (code constraints)

- **ResNet-50 / FPN** are mmdet modules, so their code is not in this repository (config `img_backbone`/`img_neck`). The folder contains only GridMask.
- **projector**: only the `build_qwen_projector()` function is here; the module object is owned by language_fusion as `QwenTokenAttn.qwen_token_proj`.
  Wrapping it in a separate nn.Module would change the state_dict keys (`...qwen_token_attn.qwen_token_proj.0.weight` etc.).
- **VL tokens cache**: `LoadQwenCacheNusc` is implemented in `encoder/vl_tokens_cache/` and re-exported by `loader/pipelines/__init__.py`
  (registered in the registry once — the module is loaded only once).
- **query anchors**: the functions that load anchor values are here, but the anchor parameters themselves are owned by the respective banks and decoder under the same attributes as before (`plan_instance_bank.anchor`,
  `ego_instance_bank.anchor`, `motion_anchor`, `motion_anchor_encoder`) (keys unchanged).
  The ego anchor embedding shares the detection anchor encoder (`ego_anchor_encoder is det_anchor_encoder`).
- **detection / tracking**: tracking IDs are created by `get_instance_id` in `decoder/temporal_bank/instance_bank.py` and output by the detection decoder.

## Import rules (important)

```
HiP-AD/
├── models/                     ← actual code (edit here)
├── mmdet3d_plugin/
│   ├── models -> ../models     ← symbolic link. The package path is projects.mmdet3d_plugin.models.*
│   ├── datasets/__init__.py    ← thin layer that re-exports models.loader (backward compatibility)
│   ├── ops/                    ← deformable_aggregation CUDA op (.so)
│   └── apis/  core/            ← training loop and evaluation hooks
└── projects/mmdet3d_plugin -> ../mmdet3d_plugin   (plugin_dir in the config)
```

- Inside `models/`, use **relative imports only** (absolute imports are loaded twice under the two names `projects.mmdet3d_plugin.*`/`mmdet3d_plugin.*` → double registration in the registry).
- `models/` cannot be imported as a standalone package (`from ....ops import` refers to `mmdet3d_plugin.ops` in the parent).

## Data flow (one frame)

```
loader (images and GT, encoder/vl_tokens_cache: VL tokens) → SparseDetector.extract_feat (ResNet-50→FPN [→ neck: DenseDepthNet auxiliary loss])
 → SparseOneDecoder: temporal_bank.get → query_anchors encoding (+ noise_t) → concat → temporal_self_attn (temp_gnn/gnn/inter_gnn)
   → split → deformable_aggregation → concat → ffn → norm → language_fusion (QwenTokenAttn, projector) → split → split_refine × 6 layers
 → SparseHead.loss (head/*/target·loss) or post_process (head/*/decoder)
```

## Relocation table (before cleanup → after cleanup)

| Before | After |
|---|---|
| `models/sparse_detector.py` | `models/detector.py` |
| `models/sparse_onedecoder.py` | `models/decoder/unified_decoder.py` |
| `models/sparse_head.py` | `models/head/sparse_head.py` |
| `models/grid_mask.py` | `models/encoder/image_resnet50_fpn/grid_mask.py` |
| `models/qwen_online.py`, `models/qwen_traj_generator.py` | `models/encoder/vlm_qwen2vl/` |
| `LoadQwenCacheNusc` in `datasets/pipelines/transform.py` | `models/encoder/vl_tokens_cache/loading.py` |
| `models/qwen_token_attn.py` (projection MLP construction) | `models/encoder/projector/qwen_projector.py` (function) |
| `models/qwen_token_attn.py` | `models/decoder/language_fusion/qwen_token_attn.py` |
| `models/blocks.py` `DenseDepthNet` | `models/neck/multi_scale_depth/depth.py` |
| `models/blocks.py` `DeformableFeatureAggregation`·`AsymmetricFFN` | `models/decoder/deformable_aggregation/aggregation.py` |
| `models/blocks.py` `CustomOperation` | `models/decoder/split_refine/ops.py` |
| `models/blocks.py` `linear_relu_ln`, `models/attention.py` `gen_sineembed_for_position` | `models/common/layers.py` |
| `models/attention.py` | `models/decoder/temporal_self_attn/flash_attention.py` |
| `models/separate_attn.py` | `models/decoder/temporal_self_attn/separate_attn.py` |
| `models/instance_bank.py` | `models/decoder/temporal_bank/instance_bank.py` |
| `models/plan/instance_bank.py` | `models/decoder/temporal_bank/plan_bank.py` (anchor loading → `decoder/query_anchors/plan_anchor.py`) |
| `models/ego/instance_bank.py` | `models/decoder/temporal_bank/ego_bank.py` (anchor values → `decoder/query_anchors/ego_anchor.py`) |
| `topk`, defined 3 times | `models/decoder/temporal_bank/topk.py` |
| `models/det/blocks.py` `SparseBox3DEncoder` | `models/decoder/query_anchors/box3d_encoder.py` |
| `models/map/blocks.py` `SparsePoint3DEncoder` | `models/decoder/query_anchors/point3d_encoder.py` |
| Keypoint generators in `models/det/blocks.py`·`models/map/blocks.py` | `models/decoder/deformable_aggregation/aggregation.py` |
| Motion anchor and encoder construction in `models/sparse_onedecoder.py` | `models/decoder/query_anchors/motion_anchor.py` (function) |
| `models/plan/diffusion.py` | `models/decoder/noise_t/diffusion.py` |
| Refine modules in `models/{det,map,motion,plan,ego}/blocks.py` | `models/decoder/split_refine/{det,map,motion,plan,ego}_refine.py` |
| `models/det/{decoder,target,losses}.py` | `models/head/detection_tracking/` |
| `models/map/{decoder,target,loss,match_cost}.py` | `models/head/online_map/` |
| `models/motion/{decoder,target}.py` | `models/head/motion_planning/motion_{decoder,target}.py` |
| `models/plan/{decoder,target}.py` | `models/head/motion_planning/plan_{decoder,target}.py` |
| `models/base_target.py` | `models/common/base_target.py` |
| `models/sync_free.py`, `core/box3d.py`, `datasets/utils.py` (corners) | `models/common/{sync_free,box3d,box_ops}.py` (`core/box3d.py` is a re-export) |
| `mmdet3d_plugin/datasets/{builder,pipelines,samplers,evaluation}` | `models/loader/{builder.py,pipelines,samplers,evaluation}` |
| `datasets/nuscenes_mini_dataset.py`, `track_relink.py`, `map_utils/` | `models/loader/nuscenes/{dataset.py,track_relink.py,map_utils/}` |
| `datasets/bench2drive_dataset.py`, `bench2drive_eval_utils.py` | `models/loader/bench2drive/{dataset.py,eval_utils.py}` |
| `datasets/navsim_dataset.py` | `models/loader/navsim/dataset.py` |

## What was removed in the 2026-10-15 cleanup (summary)

Unused files (`optimizer_dedup.py`, `det/det_head.py` (Sparse4DHead), `plan/loss.py`, `utils.py`, `core/hook/nan_diag_hook.py`,
`pipelines/qa_loading.py`, A800-only op), unused classes (`SparseEgoRefinementModule`, `KeyPoint3DEncoder`, `MotionTarget`,
`SparseBox3DMotionDecoder`, `HierarchicalPlanningDecoder`, `SparsePlanRefinementModule`, `PlanningTarget`, `Grid`),
and branches that no config enabled (scenes tokens, attention mask, point-level map and planning queries, external-trajectory and planning-only Qwen attention, top-k planning mode,
DN noise queries, auxiliary Qwen cache mixing, single-layer projection, single-segment gate, etc.). Enabling a removed feature in a config **fails immediately instead of being silently ignored**.
The originals are in `archive/refactor_20261015/` (deleted files + a full snapshot taken just before the cleanup).

## 2026-10-15 additions for experiment B fusion (camera+LiDAR / camera+Radar, no language)

Revision (2026-10-15): B fusion. Mostly new files; shared files act only when enabled in the config (with the defaults, state_dict and forward pass are the same as before — signatures and initial-value hashes of the 18 existing configs were confirmed unchanged).

| Box | Location | Contents |
|---|---|---|
| LiDAR encoder | `encoder/lidar_pointpillars/pillar_bev.py` | `PillarBEVEncoder`: dynamic pillars (no truncation) + PFN + 2D backbone (k2s2 downsampling) + FPN-style output |
| Radar encoder | `encoder/radar_pillars/` | `RadarPillarBEVEncoder` (same structure, 7-column input, 0.8 m pillars) |
| Point loading | `loader/pipelines/loading_points.py` | `LoadPointsFromMultiSweepsFusion`, `LoadRadarPointsMultiSweeps`, `PointsRangeFilterFusion`, `FusionPointsToTensor` |
| Dataset | `loader/nuscenes/fusion_dataset.py` | `NuScenes3DFusionDataset` (passes on sweeps/radars from the info) |
| BEV sampling | `decoder/deformable_aggregation/aggregation.py` | Only when `bev_num_levels>0`: keypoint (x,y) → BEV bilinear, joint softmax with the cameras |
| Wiring | `detector.py` | Creates `data['fusion_bev_feats']` only when the `bev_encoders` cfg is present |
| Info generation | `tools/data_converter/nuscenes_fusion_infos.py` | `data/infos/nuscenes_fusion_infos_{train,val}.pkl` |
| configs/scripts | `configs/nuscenes/fusion_{lidar,radar}/stage{1,2}/`, `scripts/nuscenes/run_cam_{lidar,radar}.sh` | |
