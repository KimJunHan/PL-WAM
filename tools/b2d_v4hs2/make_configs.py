# 신규(2026-12-15): configs/b2d/c2_final_v4hs2/*.py 생성 + 검사(CPU). 에폭 수는 ./schedule.json 한 곳에서만 읽는다.
#   부모 = configs/b2d/c2_final_20261206(B2D C2 최종: 검출 DN, C2-RE/RPE, C3-E, E2 자차 입력, 10 묶음 계획). B2D 고유 레시피(lr·wd·배치 합·해상도·앵커)는 그대로 두고,
#   nuScenes 현재 모델(configs/nuscenes/dn_final/c2_final_v4hs2)과 공유하는 입력·사전만 바꾼다:
#     (1) 교사 로더 → LoadTeacherCacheB2DLightARH(context + reghead)  (2) 영상·점 적재 바로 뒤 StashTeacherCamB2D  (3) Collect 에 teacher_l2i
#     (4) qwen_token_attn RH(300×256)  (5) 학습형 지도 사전(B2D 4 류)  (6) 기하 사전 = reghead 에서 만든 npz
#   반복 수 규칙(부모 config 머리말과 같은 식): step/에폭 = 234,769 // (GPU 4 × 배치), EMA 창 5,000·ramp 2,000 을 총 step / 43,900 으로 늘림, 예열 500 step.
#   MCMC 정답 미세조정·GRPO: 부모의 8,803 step(= 원래 2 단계 6 에폭 44,016 step 의 0.2. 2 단계 에폭을 바꿔도 따라 바뀌지 않는다) 레시피 그대로. 학습은 4 × 8 × 누적 1, GRPO 의 모델 config 는 부모처럼 스트림 그룹 4.
#   실행: PYTHONPATH=. python tools/b2d_v4hs2/make_configs.py [--check]
import argparse
import copy
import json
import os
import pprint
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = os.path.join(ROOT, "configs/b2d/c2_final_v4hs2")
SCHED = os.path.join(os.path.dirname(os.path.abspath(__file__)), "schedule.json")
CACHE = "data/bench2drive/laq_cache_v4hs2"
GEOM = "results/b2d_pipeline_v4hs2/geom"
EGO = "data/infos/b2d_v4hs2_20261215"
MCMC = "results/b2d_pipeline_v4hs2/mcmc/targets_mcmc.npz"
NGPU, N_TRAIN = 4, 234769
SFT_STEPS = 8803                     # 부모 config 의 optimizer step 수(35,212 // 누적 4). files() 가 부모와 대조
LOADER = dict(type="LoadTeacherCacheB2DLightARH", cache_root=CACHE, folders=["context"], hidden_dim=1536, expect_lens=None,
              meta_expect=dict(context=dict(prompt_mode="B", cache_option="inference_light_A", constrained_decoding="none_prefix_only_A",
                                            teacher_version="v4HS2", dataset="bench2drive")), keyframe_stride=5)
IMPORTS = 'custom_imports = dict(imports=["tools.b2d_v4hs2.register"], allow_failed_imports=False)\n'
SHARED = f'''    c2r=dict(level=2, w_occ=1.0, w_mf=1.0, geom="{GEOM}/teacher_geom_b2d.npz", calib="{GEOM}/calib_teacher_geom_b2d.json"),
    qwen_token_attn=dict(type="QwenTokenAttnRH", rh_dim=256, rh_len=300),
    lang_map=dict(in_dim=1536, d=256, layers=2, heads=8, k=2, w_occ=1.0, w_dir=1.0),
'''


def conv(pipe, drop_group=False):
    """부모 pipeline → 현재 모델 pipeline."""
    out, n = [], 0
    last_load = max(i for i, s in enumerate(pipe) if s["type"].startswith("LoadMultiViewImage") or "LoadPoints" in s["type"])
    for i, s in enumerate(pipe):
        s = copy.deepcopy(s)
        if s["type"] == "LoadTeacherCacheB2D":
            s = copy.deepcopy(LOADER); n += 1
        if s["type"] == "Collect":
            s["keys"] = list(s["keys"]) + ["teacher_l2i"]; n += 10
            if "teacher_key" not in s["meta_keys"]:
                raise SystemExit("Collect meta_keys 에 teacher_key 가 없다")
            if drop_group:                                  # 스트림 그룹 1 이면 샘플러가 이 키를 만들지 않는다
                s["meta_keys"] = [k for k in s["meta_keys"] if k != "stream_group"]
        out.append(s)
        if i == last_load:
            out.append(dict(type="StashTeacherCamB2D"))
    if n != 11:
        raise SystemExit(f"pipeline 에 교사 로더·Collect 가 하나씩이 아니다({n})")
    return out


def plain(x):
    if isinstance(x, dict):
        return {k: plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return type(x)(plain(v) for v in x) if type(x) in (list, tuple) else [plain(v) for v in x]
    return x


def pf(x):
    return pprint.pformat(plain(x), width=170, sort_dicts=False)


def parent(rel):
    from mmcv import Config
    return Config.fromfile(os.path.join(ROOT, "configs/b2d/c2_final_20261206", rel), import_custom_modules=False)


def schedule(epochs, bs):
    """→ (반복/에폭, 총 반복, EMA decay, EMA ramp). 누적 1 이므로 반복 = optimizer step."""
    if not (isinstance(epochs, int) and epochs >= 1):
        raise SystemExit(f"에폭 수 {epochs!r} — 1 이상 정수")
    per = N_TRAIN // (NGPU * bs); total = per * epochs
    return per, total, round(1.0 - 43900.0 / (5000.0 * total), 6), round(2000 * total / 43900)


def sched_text(epochs, bs):
    per, total, decay, ramp = schedule(epochs, bs)
    if per % 4:
        raise SystemExit(f"에폭당 반복 {per} 가 4 로 나누어지지 않는다(저장 간격)")
    return f'''num_gpus, batch_size, cumulative_iters, num_epochs = {NGPU}, {bs}, 1, {epochs}
num_stream_groups = 1
num_iters_per_epoch = {per}
optimizer_config = dict(cumulative_iters=1)
lr_config = dict(warmup_iters=500)
runner = dict(max_iters={total})
checkpoint_config = dict(interval={per // 4})
evaluation = dict(interval={total * 2})
custom_hooks = [dict(type="EMASidecarHook", decay={decay}, ramp_steps={ramp}, update_every=1, max_keep=3, priority="ABOVE_NORMAL")]
seed_rank_offset = True
backbone_cp_non_reentrant = True
'''


def files():
    s = json.load(open(SCHED)); e1, e2 = s["stage1_epochs"], s["stage2_epochs"]
    F = {}
    p = parent("stage1_train_ddp1.py"); pl = conv(p.data.train.pipeline, True); pt = conv(p.data.test.pipeline)
    F["stage1_train_ddp4.py"] = f'''# 생성 파일 — tools/b2d_v4hs2/make_configs.py (에폭 수는 tools/b2d_v4hs2/schedule.json). 직접 고치지 않는다.
#   B2D 주행 모델 1 단계(처음부터, GPU 4 장). 부모 = ../c2_final_20261206/stage1_train_ddp1.py(1 × 16 × 누적 4 = 64 표본/step, lr 2e-4, wd 1e-3).
#   4 × 16 × 누적 1 = 64 표본/step — step 당 표본·독립 시퀀스 수가 같고 GPU 별 BN 배치(16)도 같다. 1 장 판과 다른 점: rank 별 증강 난수, BN 이동 통계는 rank 0.
_base_ = ["../c2_final_20261206/stage1_train_ddp1.py"]
{IMPORTS}{sched_text(e1, 16)}model = dict(qwen_cache_dir="{CACHE}", head=dict(onedecoder_head=dict(
    type="SparseOneDecoderDNC2REB2D_LM",
    num_stream_groups=1,
{SHARED})))
run_name = "hipad_b2d_c2final_v4hs2_stage1_ddp4"
data = dict(samples_per_gpu=16, num_stream_groups=1,
    train=dict(pipeline={pf(pl)}),
    val=dict(pipeline={pf(pt)}),
    test=dict(pipeline={pf(pt)}))
'''
    p = parent("stage2_train_ddp1.py"); pl = conv(p.data.train.pipeline, True); pt = conv(p.data.test.pipeline)
    F["stage2_train_ddp4.py"] = f'''# 생성 파일 — tools/b2d_v4hs2/make_configs.py (에폭 수는 tools/b2d_v4hs2/schedule.json). 직접 고치지 않는다.
#   B2D 주행 모델 2 단계(GPU 4 장). 부모 = ../c2_final_20261206/stage2_train_ddp1.py(1 × 8 × 누적 4 = 32 표본/step, lr 2e-4, wd 0.01). 4 × 8 × 누적 1 = 32 표본/step.
#   시작 = 이 사슬 1 단계 최종 EMA. 자차 입력 표 = 새 비전-언어 모델의 프롬프트 자차 줄에서 다시 만든 것(prep_data.py).
_base_ = ["../c2_final_20261206/stage2_train_ddp1.py"]
{IMPORTS}{sched_text(e2, 8)}model = dict(qwen_cache_dir="{CACHE}", head=dict(onedecoder_head=dict(
    type="SparseOneDecoderDNC2RPEB2D_LM",
    num_stream_groups=1,
{SHARED})))
load_from = "./results/hipad_b2d_c2final_v4hs2_stage1_final_ema.pth"
run_name = "hipad_b2d_c2final_v4hs2_stage2_ddp4"
data = dict(samples_per_gpu=8, num_stream_groups=1,
    train=dict(ego_input_file="{EGO}/b2d_ego_input_train.pkl", pipeline={pf(pl)}),
    val=dict(ego_input_file="{EGO}/b2d_ego_input_val.pkl", pipeline={pf(pt)}),
    test=dict(ego_input_file="{EGO}/b2d_ego_input_val.pkl", pipeline={pf(pt)}))
'''
    F["test.py"] = f'''# 생성 파일 — tools/b2d_v4hs2/make_configs.py. 직접 고치지 않는다. 개방 루프 평가(val)·폐쇄 루프 에이전트 공용 모델 config.
#   부모 = ../c2_final_20261206/test.py(계획만 평가). 폐쇄 루프는 inference_only_pipeline 만 쓰고 비전-언어 모델 출력·기하 사전은 에이전트가 넣는다.
_base_ = ["../c2_final_20261206/test.py"]
{IMPORTS}model = dict(qwen_cache_dir="{CACHE}", head=dict(onedecoder_head=dict(
    type="SparseOneDecoderDNC2RPEB2D_LM",
    num_stream_groups=1,
{SHARED})))
data = dict(num_stream_groups=1,
    train=dict(ego_input_file="{EGO}/b2d_ego_input_train.pkl"),        # train 분할 덤프(MCMC 정답)가 이 값을 읽는다
    val=dict(ego_input_file="{EGO}/b2d_ego_input_val.pkl", pipeline={pf(pt)}),
    test=dict(ego_input_file="{EGO}/b2d_ego_input_val.pkl", pipeline={pf(pt)}))
'''
    p = parent("sft_mcmc.py"); tr = p.data.train.pipeline; pt = conv(parent("test.py").data.test.pipeline); acc = p.optimizer_config.cumulative_iters
    ema = dict(decay=round(1.0 - 43900.0 / (5000.0 * SFT_STEPS), 6), ramp_steps=round(2000 * SFT_STEPS / 43900)); h = p.custom_hooks[0]
    if (p.runner.max_iters, acc, p.data.samples_per_gpu, p.data.num_stream_groups) != (SFT_STEPS * 4, 4, 8, 4) or (h.decay, h.ramp_steps) != (ema["decay"], ema["ramp_steps"]):
        raise SystemExit("부모 sft_mcmc.py 의 반복 수·배치·EMA 가 바뀌었다")
    F["sft_mcmc.py"] = f'''# 생성 파일 — tools/b2d_v4hs2/make_configs.py. 직접 고치지 않는다. MCMC 정답 미세조정의 모델·자료 config(GRPO 의 --model-config 로도 쓴다).
#   부모 = ../c2_final_20261206/sft_mcmc.py(GPU 1 장, 8 × 누적 4 = 스트림 그룹 4, lr 2e-5 고정, 35,212 회 = 8,803 step). 실제 미세조정은 ./sft_mcmc_ddp4.py 로 한다.
#   목표 = 이 사슬 2 단계 EMA 의 train 덤프에서 만든 MCMC 정답.
_base_ = ["../c2_final_20261206/sft_mcmc.py"]
{IMPORTS}model = dict(qwen_cache_dir="{CACHE}", head=dict(onedecoder_head=dict(
    type="SparseOneDecoderDNC2RPEB2D_LM",
{SHARED})))
load_from = "./results/hipad_b2d_c2final_v4hs2_stage2_final_ema.pth"
run_name = "hipad_b2d_c2final_v4hs2_stage3_sft_mcmc"
evaluation = dict(jsonfile_prefix="evaluation/hipad_b2d_c2final_v4hs2_stage3_sft_mcmc")
data = dict(
    train=dict(ego_input_file="{EGO}/b2d_ego_input_train.pkl", plan_sft_target_file="{MCMC}", pipeline={pf(conv(tr))}),
    val=dict(ego_input_file="{EGO}/b2d_ego_input_val.pkl", pipeline={pf(pt)}),
    test=dict(ego_input_file="{EGO}/b2d_ego_input_val.pkl", pipeline={pf(pt)}))
'''
    F["sft_mcmc_ddp4.py"] = f'''# 생성 파일 — tools/b2d_v4hs2/make_configs.py. 직접 고치지 않는다. MCMC 정답 미세조정(GPU 4 장).
#   ./sft_mcmc.py 와 step 당 표본(32)·step 수(8,803)·lr·EMA 가 같다: 1 × 8 × 누적 4 → 4 × 8 × 누적 1. 1·2 단계를 4 장으로 바꾼 것과 같은 규칙.
_base_ = ["./sft_mcmc.py"]
num_gpus, batch_size, cumulative_iters = {NGPU}, 8, 1
num_stream_groups = 1
max_iters = {SFT_STEPS}
optimizer_config = dict(cumulative_iters=1)
runner = dict(max_iters={SFT_STEPS})
checkpoint_config = dict(interval=2200)
evaluation = dict(interval={SFT_STEPS * 10})
custom_hooks = [dict(type="EMASidecarHook", decay={ema["decay"]}, ramp_steps={ema["ramp_steps"]}, update_every=1, max_keep=3, priority="ABOVE_NORMAL")]
seed_rank_offset = True
backbone_cp_non_reentrant = True
model = dict(head=dict(onedecoder_head=dict(num_stream_groups=1)))
data = dict(num_stream_groups=1, train=dict(pipeline={pf(conv(tr, True))}))
run_name = "hipad_b2d_c2final_v4hs2_stage3_sft_mcmc_ddp4"
'''
    head = "# 생성 파일 — tools/b2d_v4hs2/make_configs.py. 직접 고치지 않는다. "
    F["grpo_s0.py"] = head + '''GRPO(시드 0) — 값은 configs/grpo_unified/b2d_s0.py(공통 + b2d_base) 그대로: 3,000 step, 8 × 누적 4, lr 1e-5.
#   모델 config = ./sft_mcmc.py, 실행 = tools/b2d_v4hs2/grpo_entry.py train.
_base_ = ["../../grpo_unified/b2d_s0.py"]
'''
    F["grpo_s0_gt.py"] = head + '''GRPO 앞의 MCMC 미세조정을 끈 경우(사슬 MCMC=0)에만 쓴다.
#   MCMC 정답이 없으므로 모방 항의 목표만 사람 궤적으로 바꾼다. 나머지는 ./grpo_s0.py 와 같다.
_base_ = ["./grpo_s0.py"]
grpo = dict(bc_target="gt")
'''
    F["grpo_gate.py"] = head + '''GRPO 시작 모델의 기준값(정지율·진행 비율)과 기준 궤적 덤프 전용(기울기 없음).
#   통일판 학습 루프에는 이 기능이 없어 tools/b2d/grpo/train_loop.py --gate-dump 를 쓴다. 모방 항을 계산하지 않으므로 목표는 사람 궤적으로 둔다(정답 파일 불필요).
_base_ = ["../v2_teacher/grpo/grpo_base.py"]
grpo = dict(bc_target="gt")
'''
    return F


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--check", action="store_true"); a = ap.parse_args()
    bad = []
    os.makedirs(OUT, exist_ok=True)
    for n, s in files().items():
        q = os.path.join(OUT, n)
        if os.path.exists(q) and open(q).read() == s:
            continue
        if a.check:
            bad.append(n)
        else:
            open(q + ".tmp", "w").write(s); os.replace(q + ".tmp", q); print("쓴 파일", q)
    if bad:
        sys.exit(f"[불일치] {bad} — make_configs.py 를 다시 실행")
    print("CONFIGS_OK")


if __name__ == "__main__":
    main()
