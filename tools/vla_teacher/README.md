# Revision (2026-10-15): teacher VLM ① automatic target generation

Supervision targets for the LaQ-AD teacher VLM (nuScenes) are built deterministically from the infos. The teacher is independent of the student.

- **Input (prompt)**: 6 cameras (Qwen order F, FL, FR, BL, B, BR) + driving command (nuScenes standard) + current ego state (CAN ego_status). No student predictions and no future information (except the command).
- **Output (answer)**: 4 lines — perception → decision → action.
  1. `Perception:` ego speed + up to 12 nearest objects within 55 m (old spatial caption grammar + `(<lat>m left|right, <lon>m ahead|behind)`)
  2. `Map:` crosswalks within 20 m (distance and bearing) / number of divider and boundary polylines (map_annos, ROI x±15 m·y±30 m)
  3. `Intent: <longitudinal>, <lateral>.`
  4. `Action:` 6 codebook tokens (K=2041, 0.5 s/token) = 3 s of ego future. Samples with an incomplete future get `Intent: unavailable.` / `Action: unavailable.`

## Files

| File | Role |
|---|---|
| `common.py` | Constants and thresholds (justified in comments), object/map/intent/codebook tokenization, prompt, target assembly, strict parser `parse_answer` |
| `gen_teacher_gt.py` | Generation (`data/vla_teacher/teacher_gt_{train,val}.jsonl`, `instruction.txt`, `stats.json`). `--explore` = statistics supporting the thresholds (train only) |
| `check_teacher_gt.py` | Validation: parser round trip, leakage, projection contact sheets (`check_{0..4}.png`), scene separation, counts, image existence → `check_report.json` |

Reused (unmodified): `tools/qwen3d_nusc/spatial_common.py` (camera order, `parse_caption`, `smooth_reward`), `tools/qwen3d_nusc/nusc_action_codebook.py` (`heading_series`; the same formulas of the tokenization algorithm were carried over to `common.ActionCodebook`), `data/qwen3d/nusc_action_codebook_k2048.npz`.

## Running (CPU only, cwd = repository root)

```bash
export CUDA_VISIBLE_DEVICES="" PYTHONPATH=.
PY=/opt/anaconda3/envs/hipad_bw/bin/python
$PY tools/vla_teacher/gen_teacher_gt.py --explore   # basis for the thresholds
$PY tools/vla_teacher/gen_teacher_gt.py             # generate (aborts if outputs exist; --force overwrites only inside data/vla_teacher)
$PY tools/vla_teacher/check_teacher_gt.py           # validate (~15 min on NFS because of the image existence check)
```

## Summary of rules (details and justification in the `common.py` comments)

- Objects: `num_lidar_pts>0` & 10 detection classes & lidar xy distance ≤ 55 m (same as the v2 recipe), sorted by raw distance, top 12. Speed ≥ 0.5 m/s means moving. NaN speed → 0 (same as the old captions; the count is recorded in stats).
- Ego speed: CAN `|vel_xy|`. For scenes with missing CAN (ego_status all 0, train 597 samples/15 scenes), the prompt says `Ego state: unavailable.` and the target speed is the backward difference of poses (forward difference for the first frame of a scene) — the source is recorded in `targets.ego_speed_src`.
- Longitudinal: `v_end=|p6−p4|/1s`; `v_end<0.5` stop, `v_end−v0 ≥ +1.0` accelerate, `≤ −1.0` decelerate, otherwise keep speed.
- Lateral: path < 2 m → go straight; heading at the end of 3 s of ±12.5° or more → turn; otherwise, if the future path crosses a map divider, lane change (in the crossing direction); otherwise go straight.
- Samples with an incomplete future (`gt_ego_fut_masks` incomplete, last 6 frames of a scene) are not discarded; they are kept in the JSONL with intent and action explicitly marked `unavailable` (excluded from intent and action supervision in training/evaluation by the same rule as the planning evaluator).

---

# Revision (2026-10-15): teacher VLM ① targets v2 (4 improvements approved by the user)

The v1 code and outputs are unchanged (reproducible). v2 consists of new modules + `data/vla_teacher/v2/`.

| File | Role |
|---|---|
| `common_v2.py` | Special tokens, v2 grammar, strict parser (`parse_answer`/`format_parsed` round trip), `answer_spans`, importance-based object selection, ego state from past poses, copy-baseline, separable prompt (`prompt_parts`·`join_prompt`) |
| `lane_v2.py` | 3 lane-change signals (map topology / divider crossing / lane-relative kinematics) + 2-of-3 decision |
| `gen_teacher_gt_v2.py` | Generation → `v2/teacher_gt_{train,val}.jsonl`, `stats.json`, `instruction.txt`, `grammar.txt`, `special_tokens.txt` |
| `check_teacher_gt_v2.py` | Validation → `v2/check_report.json`, `v2/check_{0..4}.png` |
| `audit_lc_v2.py` | Lane-change audit contact sheets → `v2/audit_lc_{lc,straight,uncertain}_NN.png`, `audit_lc_index.json` |

```bash
export CUDA_VISIBLE_DEVICES="" OPENBLAS_CORETYPE=SkylakeX PYTHONPATH=.
PY=/opt/anaconda3/envs/hipad_bw/bin/python
$PY tools/vla_teacher/gen_teacher_gt_v2.py --force [--ego_in_prompt current|past_pose|none] [--object_speed numeric|dir_only] [--out_dir ...]   # ~8 min
$PY tools/vla_teacher/check_teacher_gt_v2.py      # reads only the images for 5 contact sheets
$PY tools/vla_teacher/audit_lc_v2.py              # reads only 3 front cameras × 175 samples
```
`--map-root` defaults to `data/nuscenes` (maps/expansion/*.json, read 1 time per city). To reduce the NAS load, copy the 4 json files (48 MB) to local storage and pass that root.

## Changes
1. **Lane change = 2-of-3 signals** (in the same direction): (a) topology — t5 and t6 are assigned to a lane outside the reachable set of the t0 lane L0 (L0, incoming, outgoing BFS of 4 levels: including intersection connectors and branches), and the lateral offset relative to the chain is 2–6 m (adjacent); (b) v1 divider crossing; (c) lateral displacement relative to the chain ≥1.6 m + heading tilted ≥3° toward that side + current yaw rate not >0.1 rad/s in the opposite direction (if there is no map lane, replaced by the v1 arc residual ≥1.0 m). 1 signal (or conflicting directions) → `uncertain`: the target is `go straight`, `targets.intent.uncertain=true`, `targets.intent_weight=0.3` (complete 1.0, incomplete future 0.0). The turn and longitudinal rules are the same as in v1.
2. **Shortcut mitigation**: ego speed removed from the target. `prompt_parts` (instruction / command / ego / *_dropped) — SFT dropout uses `join_prompt(parts, drop_command=, drop_ego=)`, and the cache prompt without the ego state uses `join_prompt(parts, drop_ego=True, ego_mode="omit")`. `copy_baseline` = intent from the command only (lateral = command, longitudinal = keep speed/stop) + CTRV 3 s trajectory, action tokens and ADE from the current ego state.
3. **Missing CAN**: speed, longitudinal acceleration and yaw rate from past poses only (samples t−1, t−2) (`ego_status.src='pose_past'`, `n_past`); first frame of a scene → `unavailable`. `ego_drop_ok`.
4. **Short targets**: `grammar.txt` grammar (special tokens, unitless numbers with 1 decimal, signed lateral/longitudinal offsets), up to 8 objects = selected by importance (path corridor ±2 m → approaching moving objects with TTC≤6 s → VRUs within 20 m → nearest), then sorted by distance. The path corridor uses the **GT future trajectory because this is a label** (if the future is incomplete, a straight path of max(3 s·v0, 10 m)); the input is not affected.
5. (From the review) **Input**: 6 cameras of the previous keyframe (t−0.5 s) `cams_prev` + 6 current cameras (the first sample of a scene duplicates the current one, `prev_available=false`). Flags `--ego_in_prompt` (default current), `--object_speed` (default numeric) — recorded in `stats.json.modes` and in `modes` of each record. **Loss masking**: `answer_spans` (character spans per line, spans of object speed digits), `loss_mask_spans` (incomplete future → Intent and Action lines; no previous frame → object speed digits), `loss_mask_token_spans` (based on tokenizing the answer alone).

## Revision (2026-10-15): target format `v2-sensor` (merged into v2 — fixed length, sensor-substitute information)

Following the user's instruction ("merge with v2"), the v2 targets were extended instead of creating a separate v3. **The prompt (instruction, command, option B fixed-width ego state line, `EGO_DROPPED` 42 tokens, `EGO_LINE_TOKENS=41`, cache L 1,200) is unchanged**, and only the target (answer) changes. The previous (variable-length) v2 outputs and code are in `/tmp/claude-0/-workspace-src/868c57e8-6d51-4ca5-b2e3-25a0b7e11891/scratchpad/v2_preIntegrate_backup/` (session-temporary — move to the NAS if needed). They are distinguished by `modes.answer_format = "v2-sensor"` in the records and `stats.json`.

Goal: have the teacher state LiDAR/radar information (position, size, heading, speed, future displacement, collision risk, lateral distance to lanes/boundaries, free distance) from RGB alone, and cache those **generated tokens** to feed the student queries. The cache length must be the same for every sample (variable → padding → flash varlen backward pass, which fails on sm_120), so **the number of target tokens is made the same across all samples** — measured at **547 tokens** (ckpts/qwen2-vl-2b + `special_tokens.txt`, excluding `<|im_end|>`; exhaustive over train 28,130 + val 6,019). Appended after the prompt cache (1,200), this gives 1,747.

- Full grammar: `data/vla_teacher/v2/grammar.txt`. Numbers are fixed-width (signed `SDD.D` 5 tokens, unsigned `DD.D` 4, integer `DD` 2 — Qwen2 splits numbers digit by digit). Substitute forms = head token + `<_>` padding (same token count): `<none>…`/`<pc_on>…`/`<pc_none>…` = structurally absent (supervised), `<na>…` = GT unknown (excluded from the loss through `loss_mask_spans`). Out-of-range values are not clipped; generation fails (measured train maxima: length 34.4 m, speed 25.7 m/s, 3 s displacement 68.3 m, map count 16).
- **Objects** (always 8 slots, 57 tokens/slot): selection = existing v2 importance rule → sorted by distance. `CLS SEC lateral_x longitudinal_y length width heading motion future_1s future_2s future_3s risk`.
  - Heading `<hF>…<hFL>` = box yaw in 8 ego-relative directions (convention confirmed by the yaw↔velocity direction p50 of 0.76°). traffic_cone is `<na>` (direction undefined).
  - Motion = `<static>` or movement direction sector + speed `DD.D` (static also has the actual speed, < 0.5). NaN GT velocity → `<na>`.
  - Future = values at 1/2/3 s of the accumulated `gt_agent_fut_trajs` (**increments at 0.5 s intervals** in the lidar frame — converter `fut_traj_scene[1:]-fut_traj_scene[:-1]`, confirmed by a p50 difference of 0.25 m/s between first increment/0.5 and gt_velocity). Mask incomplete up to a given time → only that time is `<na>`.
  - Risk `<ttc_lt2|2_4|4_6|safe>`: the first time t ∈ {0,…,6 s} at which the gap between the ego box (4.084×1.85, 0.5 m forward offset, evaluator `get_yaw` convention; 3–6 s is constant-velocity extrapolation of the last 0.5 s) and the object box (GT future; if the mask ends, constant velocity from the last increment; if there is no increment, gt_velocity) is ≤ `TTC_GAP`. `TTC_GAP=1.4 m` = p5 of the minimum gap over 0–3 s of the selected train objects (`--explore_ttc`, val not used; pure overlap at 0 m degenerates to 99.6% safe). Incomplete ego future → `<na>`.
- **Map** (68 tokens): existing v2 crosswalks and divider/boundary counts (2 digits) + |x| to the left/right divider and left/right boundary at cross-sections 0/10/20 m ahead (`<at0>` …) (`<none>` if absent) + `<free>` = y to the first boundary/object box met in the ego-width corridor (|x|≤0.925 m) (upper limit **30 m** = forward limit of the map_annos ROI; changed from the 50 m in the specification example — boundaries beyond 30 m are not in the GT). The corridor is a straight line along the current heading axis (not the lane centerline).
- **Intent/Action**: same values as v2. With an incomplete future, `Intent: <na><_>`, `Action: <na><_>×5` (changed from the previous single `<na>`, 1 token, to a fixed length) — the whole line is still excluded from the loss.
- `answer_spans` = {lines, object_speed(=speed), speed, na}, `loss_mask_spans` = na ∪ (incomplete future → Intent and Action lines) ∪ (no previous frame → speed digits), sorted and merged. `sft_common.tokenize_answer` was minimally modified to respect `loss_mask_spans` as is (v1 records lack the field and are unaffected). Default `max_answer_tokens`/`max_new_tokens` 512 → 768.
- The teacher SFT instruction (`build_instruction`) was replaced so that it explains the v2-sensor grammar (field order of the 8 slots, fixed-width numbers, `<none>/<na>/<_>` padding, heading, 1/2/3 s displacement, TTC, cross-sections at 0/10/20 m, `<free>`, Intent/Action `<na><_>`) (decision 1, 2026-10-15). The instruction has 706 tokens. Teacher SFT prompt length (system=qwen_default, fixed regardless of command and ego values/missing data): **12 cameras 2,955 / 6 cameras 1,863**, + target 547 = **3,502 / 2,410** (+`<|im_end|>` 1). With `--system data`, +76 each. The student cache instruction (`tools/qwen_cache.py` INSTRUCTION), command, ego line and cache L 1,200 are unchanged.

```bash
$PY tools/vla_teacher/gen_teacher_gt_v2.py --explore_ttc     # basis for TTC_GAP (train, a few minutes, 8 processes)
$PY tools/vla_teacher/gen_teacher_gt_v2.py --force           # regenerate ~13 min (train ~11 + val ~2.2)
$PY tools/vla_teacher/check_teacher_gt_v2.py                  # + exhaustive fixed-length check, numerical consistency, TTC/map distributions
```

## Revision (2026-10-16): 2-fold scene split — cross-fitting of the teacher SFT

Purpose: if the teacher targets given to the student come from **a teacher trained on that scene**, they include memorized answers (more accurate than in reality), so the quality of the student's training data differs from that of the data at evaluation. Therefore the TRAIN scenes are split into two disjoint halves A and B, two teachers are trained, and each teacher produces targets only for **the half it was not trained on**.

| Teacher | SFT training | Checkpoint selection | Target generation |
|---|---|---|---|
| teacher_A (`--fold A`) | train.A − holdout.A (325 scenes / 13,055 samples) | holdout.A (25 scenes within train.A / 1,007) | train.B + val.B |
| teacher_B (`--fold B`) | train.B − holdout.B (325 scenes / 13,064 samples) | holdout.B (25 scenes within train.B / 1,004) | train.A + val.A |

- The split is by scene (all frames of a scene are on one side only) and deterministic (seed 0, sort scene tokens → shuffle with the seed → descending sample count → assign to the side with fewer samples). train A 350 scenes/14,062 samples, B 350/14,068 (difference 6); val A 75/3,010, B 75/3,009 (difference 1).
- Neither teacher was trained on val, but each generates half of it so that the composition is 'half from each teacher', as in student training (teacher_A → val.B, teacher_B → val.A).
- The holdout.A/B scenes are excluded from the training of the respective teacher, but their targets are produced by the other teacher (every train and val scene is assigned to exactly one teacher — check `generation_covers_all_once`).
- Split file `data/vla_teacher/v2/fold_split.json`: scene lists, sample counts, sha256 per list, sha256 of the source jsonl, assignment, overall sha256. An existing file is not overwritten without `--force`. `train_sft.py --fold A|B` proceeds only if the file hash and the scene and sample counts of the current data match exactly.
- `--fold none` (default) = previous behavior unchanged (all of train − 50 fixed scenes, output `sft_default`; `check_fold_split.py` confirms that the sample list and order are identical).

```bash
export CUDA_VISIBLE_DEVICES="" OPENBLAS_CORETYPE=SkylakeX PYTHONPATH=.
PY=/opt/anaconda3/envs/hipad_bw/bin/python
$PY tools/vla_teacher/make_fold_split.py              # create the split (refuses if it exists; --force overwrites)
$PY tools/vla_teacher/check_fold_split.py             # 24 checks → results/vla_teacher/check_fold_split.json
$PY tools/vla_teacher/train_sft.py --fold A --dry_run # prints only the data composition and step count (creates no model or output folder)

# Actual training (GPU1 only, after user approval) — default output results/vla_teacher/sft_fold{A,B}
CUDA_VISIBLE_DEVICES=1 $PY tools/vla_teacher/train_sft.py --fold A
CUDA_VISIBLE_DEVICES=1 $PY tools/vla_teacher/train_sft.py --fold B
```
With batch 8 × accum 2 and 2 epochs, fold A takes 1,632 steps / fold B 1,634 steps (half of the 3,266 steps for training on all of train).

## Revision (2026-10-16): diagnosis of the SFT divergence — fp32 attention kernel fixed to math

**Cause**: in fp32 training, `scaled_dot_product_attention` (SDPA) falls to the *memory-efficient* kernel because flash and cuDNN do not support fp32. On this GPU (RTX PRO 6000, sm_120) with torch 2.7.1+cu128, that kernel does not have fp32 accuracy (relative to float64: relative output error ~3e-3 even with small logits; with logits in the hundreds, output error O(1) and backward gradient error 1e5~1e14). In layer 0 of Qwen2-VL-2B, the k_proj bias is as large as 432 (norm 1,112; 27 in layer 1), so |q||k|/√d ≈ 29,190 (168 in layer 1) and the logits are very large → the backward pass of layer 0 attention produces wrong gradients (layer 0 q/v LoRA and the input embedding rows of the new tokens), which grow as training gradually changes the values and eventually become non-finite. The forward pass of the same kernel was also wrong: **even the loss of the model before training was 3.80 (wrong kernel) vs 2.31 (accurate kernel)**.

**Fix**: `sft_common.exact_fp32_attention()` — with fp32 on CUDA, SDPA is fixed to the math kernel (process-wide, including gradient checkpointing recomputation) + a self-check against float64 at startup (synthetic input with large logits, relative error 8.6e-5; the wrong kernel gives 2.65e3, which fails and aborts immediately). `train_sft.py --sdpa math` (default) / `default` (for reproduction and diagnosis). `eval_teacher.py` applies the same setting for sdpa+fp32 (no change for bf16). Other settings such as learning rate, LoRA, token initialization and loss are unchanged (they were not the cause).

**Verification (fold A, original config, learning-rate schedule unchanged and based on the full 1,632 steps, 110 steps)**: pre-clip gradient norm step 1 14.6 → step 30 1.48 → steps 41–110 0.6~1.5 (maximum 1.46), loss 2.31 → 0.79 (30) → 0.61 (50) → 0.57 (mean over 91–100). In the original run (wrong kernel), the gradient norm over the same range repeatedly reached 200~800, then from step 32 went 4e3 → 1e14 → non-finite at step 50 (64 in the original run). Cost: peak VRAM 22.3 → 32.5 GB, speed 39 s/step (wrong kernel 33~45 s/step; within the range of variation because GPU1 was shared).

Diagnostic tools (logging only, training computation unchanged):
- `train_sft.py --diag` — at every step: pre-clip gradient norms per group of LoRA A/B and new token rows, the largest LoRA tensor and token row, maximum |logit| at target positions (existing/new tokens), final hidden-state norm, norms of new/existing rows and their displacement from the initial values, maximum LoRA ΔW, CE per target segment (object tokens/digits, map tokens/digits, intent, action, end). `--stop_at_step N` = stop at step N without changing the schedule.
- `diag_grad_probe.py` — from a saved state, passes the batch of a given step sample by sample with different kernels (default/math) and compares gradients per layer and position, the upper bound of layer 0 logits, and finite differences.

```bash
cd /workspace/src/HiP-AD_refactor
export OPENBLAS_CORETYPE=SkylakeX PYTHONPATH=. CUDA_VISIBLE_DEVICES=1
PY=/opt/anaconda3/envs/hipad_bw/bin/python
$PY tools/vla_teacher/train_sft.py --fold A     # output results/vla_teacher/sft_foldA (--sdpa math is the default)
$PY tools/vla_teacher/train_sft.py --fold B
# the log must contain the line '[attn] sdpa=math(fp32 exact), self-check rel_err=…'
```
Note: `results/vla_teacher/sft_foldA/` still contains the `train_log.jsonl` of the first run that diverged (64 steps), and the log is written in append mode, so before running again, either rename that folder for the record (the user's decision) or specify a new folder with `--out`. `run_sft_2fold.sh` can be used as is (the fix is the default).
