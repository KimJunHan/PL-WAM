# 신규(2026-12-15): configs/navsim/c2_final_v4hs2/*.py 생성 + 검사(CPU). pipeline 리스트는 config 상속으로 병합되지 않으므로, 부모 config 를 해석한
#   pipeline 에 nuScenes 현재 모델(configs/nuscenes/dn_final/c2_final_v4hs2)과 같은 세 가지만 바꿔 그대로 적는다.
#     (1) 교사 로더 → LoadTeacherCacheNuscLightARH(context + reghead 300, v4HS2 선택 A 표식)  (2) 영상·점 적재 바로 뒤 StashTeacherCamNavsim
#     (3) Collect 에 teacher_l2i
#   실행: PYTHONPATH=. python tools/navsim/pipeline_v4hs2/make_configs.py [--check]   (--check: 파일을 쓰지 않고 지금 파일과 같은지만 본다)
#   부모 config 에서 물려받는 옛 경로(옛 은닉 캐시·옛 기하 사전·옛 load_from)는 rest() 가 모두 지금 경로로 덮어쓰고, 해석한 config 에 남아 있으면 멈춘다.
import argparse
import copy
import os
import pprint
import re
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
OUT = os.path.join(ROOT, "configs/navsim/c2_final_v4hs2")
CACHE, CACHE_NH = "data/navsim/laq_cache_v4hs2", "data/navsim/laq_cache_v4hs2_navhard"
GEOM = "results/navsim_pipeline_v4hs2/geom"
LOADER = dict(type="LoadTeacherCacheNuscLightARH", cache_root=CACHE, folders=["context"], hidden_dim=1536, expect_lens=None,
              meta_expect=dict(context=dict(prompt_mode="B", cache_option="inference_light_A", constrained_decoding="none_prefix_only_A", teacher_version="v4HS2")))
IMPORTS = 'custom_imports = dict(imports=["tools.navsim.pipeline_v4hs2.register"], allow_failed_imports=False)\n'
C2 = '''    c2r=dict(level=2, w_occ=1.0, w_mf=1.0, geom=%s, calib="%s/calib_teacher_geom.json"),
    c2re=dict(tau_prune=1.0, tau_split=0.6931471805599453, temp=0.03),
    qwen_token_attn=dict(type="QwenTokenAttnRH", rh_dim=256, rh_len=300),
    lang_map=dict(in_dim=1536, d=256, layers=2, heads=8, k=2, w_occ=1.0, w_dir=1.0),
'''
RPE = '''    type="SparseOneDecoderDNC2RPENavsim_LM",
    det_denoising=dict(enabled=False),
    c2rp=dict(w_mfe=1.0, lam_occ=1.0, ego_status_dim=4),
    c2rp_navsim=dict(t_fut=8, norm_offset=(32.0, -1.0), norm_scale=(34.0, 24.0)),
    plan_diffusion=dict(type="MapAlignedPlanTruncatedDiffusionE", e_floor=0.3),
'''
RE = '''    type="SparseOneDecoderDNC2RENavsim_LM",
    det_denoising=dict(enabled=True),
    det_instance_bank=dict(type="DNInstanceBank"),
    det_sampler=dict(type="SparseBox3DTargetDN", num_dn_groups=5, num_temp_dn_groups=3),
    num_stream_groups=1,
'''


def conv(pipe, extra_keys=()):
    """부모 pipeline → 현재 모델 pipeline."""
    out, n = [], 0
    last_load = max(i for i, s in enumerate(pipe) if s["type"].startswith(("LoadMultiViewImage", "LoadPoints")))
    for i, s in enumerate(pipe):
        s = copy.deepcopy(s)
        if s["type"] == "LoadTeacherCacheNusc":
            s = copy.deepcopy(LOADER); n += 1
        if s["type"] == "Collect":
            s["keys"] = list(s["keys"]) + [k for k in (*extra_keys, "teacher_l2i") if k not in s["keys"]]; n += 10
        out.append(s)
        if i == last_load:
            out.append(dict(type="StashTeacherCamNavsim"))
    if n != 11:
        raise SystemExit(f"pipeline 에 교사 로더·Collect 가 하나씩이 아니다({n})")
    return out


def plain(x):
    if isinstance(x, dict):
        return {k: plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return type(x)(plain(v) for v in x) if type(x) in (list, tuple) else [plain(v) for v in x]
    return x


OLD = re.compile(r"laq_cache(?!_v4hs2)|ggs_2026|c2_final_navsim_2026|laq_v2_teacher|data/infos/navsim_navtest\.pkl")
EVAL_INFO = "data/infos/navsim_20261019/navsim_navtest.pkl"


def old_paths(x, p=""):
    """해석한 config 에 남은 옛 경로(키, 값)."""
    if isinstance(x, dict):
        return [r for k, v in x.items() for r in old_paths(v, f"{p}.{k}")]
    if isinstance(x, (list, tuple)):
        return [r for i, v in enumerate(x) for r in old_paths(v, f"{p}[{i}]")]
    return [(p, x)] if isinstance(x, str) and OLD.search(x) else []


def no_input(x, p=""):
    """사슬이 만들지 않는 입력 파일(앵커·사전학습 가중치·info·지도 정답·자차 입력) 가운데 없는 것(키, 값)."""
    if isinstance(x, dict):
        return [r for k, v in x.items() for r in no_input(v, f"{p}.{k}")]
    if isinstance(x, (list, tuple)):
        return [r for i, v in enumerate(x) for r in no_input(v, f"{p}[{i}]")]
    made = ("results/", "./results/", "evaluation/", CACHE)
    return [(p, x)] if isinstance(x, str) and x.endswith((".pkl", ".npy", ".npz", ".pth", ".json")) and not x.startswith(made) and not os.path.exists(os.path.join(ROOT, x)) else []


def rest(p, train=False, geom=None):
    """학습(평가)에 쓰이지 않지만 부모에서 물려받는 나머지 경로를 지금 것으로 맞춘다. train=True: 시험 쪽 pipeline, False: 학습 쪽 pipeline 을 바꾼다."""
    o = [f'teacher_cache_root = qwen_cache_dir = "{CACHE}"', f"teacher_loader = {pf(dict(LOADER, _delete_=True))}", f'eval_config = dict(ann_file="{EVAL_INFO}")']
    if "c2_geom" in p:
        o.append(f'c2_geom, c2_calib = {geom}, "{GEOM}/calib_teacher_geom.json"')
    if train:
        o += ["train_pipeline = data[\"train\"][\"pipeline\"]", f"test_pipeline = {pf(conv(p.data.test.pipeline))}", "data.update(val=dict(pipeline=test_pipeline), test=dict(pipeline=test_pipeline))"]
    else:
        o += [f"train_pipeline = {pf(conv(p.data.train.pipeline))}", "data.update(train=dict(pipeline=train_pipeline))"]
    return "# 아래는 이 config 로 쓰지 않는 항목이 옛 경로를 물려받지 않게 덮어쓴 것\n" + "\n".join(o) + "\n"


def pf(x):
    return pprint.pformat(plain(x), width=170, sort_dicts=False)


def parent(rel):
    from mmcv import Config
    return Config.fromfile(os.path.join(ROOT, "configs/navsim", rel), import_custom_modules=False)


def files():
    tr, allg = f'"{GEOM}/teacher_geom_navtrain.npz"', str([f"{GEOM}/teacher_geom_{s}.npz" for s in ("navtrain", "navtest")])   # navhard 는 navtest 와 token 1,066 개가 겹쳐 한 config 에 같이 넣지 않는다(make_navhard_cfg.py 가 바꿔 넣음)
    F = {}
    b = "v2_teacher/stage1/train_e3_nuim_ddp2_gtfilt_vz0_b32.py"; p = parent(b)
    pl = conv(p.data.train.pipeline, ("gt_agent_fut_trajs", "gt_agent_fut_masks"))
    F["stage1_train_ddp4.py"] = f'''# 신규(2026-12-15): NAVSIM 현재 모델 1 단계(GPU 4 장, 처음부터). tools/navsim/pipeline_v4hs2/make_configs.py 생성 — 직접 고치지 말고 생성기를 고친다.
#   부모 = ../{b} (NAVSIM 1 단계 레시피: GPU 2 × 배치 32 × 누적 1 = 64 표본/step, lr 4e-4, 43,551 step, 예열 500, EMA 0.999798/1,984).
#   GPU 4 × 16 × 누적 1 = 64(같은 총 배치·같은 step 수). 다른 점: GPU 별 BN 배치 32 → 16.
#   + nuScenes 현재 모델과 같은 값: 검출 DN, C2-RE, 학습형 지도 사전, 은닉 캐시 입력(context + reghead), reghead 기하 사전.
_base_ = ["../{b}"]
{IMPORTS}num_gpus, batch_size, cumulative_iters = 4, 16, 1
model = dict(qwen_cache_dir="{CACHE}", head=dict(onedecoder_head=dict(
{RE}{C2 % (tr, GEOM)})))
run_name = "hipad_navsim_c2final_v4hs2_stage1_ddp4"
evaluation = dict(jsonfile_prefix="evaluation/hipad_navsim_c2final_v4hs2_stage1_ddp4")
data = dict(samples_per_gpu=16, train=dict(pipeline={pf(pl)}))
{rest(p, True, tr)}'''
    b = "c2_final_20261205/stage2_train_ddp1.py"; p = parent(b); pl = conv(p.data.train.pipeline)
    F["stage2_train_ddp1.py"] = f'''# 신규(2026-12-15): NAVSIM 현재 모델 2 단계(GPU 1 장, STAGE2_GPUS=1) + 2·4 장 판의 부모. make_configs.py 생성.
#   부모 = ../{b} (배치 8 × 누적 6 = 48 표본/step, 129,060 iter = 21,510 step, lr 2e-5, EMA 0.999592/980) — 반복 수·학습률 그대로.
#   바뀐 것 = 1 단계 config 머리말의 현재 모델 입력·지도 사전·기하 사전. 시작 = 이 사슬 1 단계 최종 EMA.
_base_ = ["../{b}"]
{IMPORTS}model = dict(qwen_cache_dir="{CACHE}", head=dict(onedecoder_head=dict(
{RPE}{C2 % (tr, GEOM)})))
load_from = "./results/hipad_navsim_c2final_v4hs2_stage1_final_ema.pth"
run_name = "hipad_navsim_c2final_v4hs2_stage2_ddp1"
evaluation = dict(jsonfile_prefix="evaluation/hipad_navsim_c2final_v4hs2_stage2_ddp1")
data = dict(train=dict(pipeline={pf(pl)}))
{rest(p, True, tr)}'''
    F["stage2_train_ddp2.py"] = '''# 신규(2026-12-15): NAVSIM 2 단계 GPU 2 장 판(STAGE2_GPUS=2. 기본은 stage2_train_ddp4.py). make_configs.py 생성.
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
%s
run_name = "hipad_navsim_c2final_v4hs2_stage2_ddp2"
'''
    hooks = plain(p.custom_hooks); half = {}
    for h in hooks:
        if h["type"] == "EMASidecarHook":
            assert h["update_every"] == 6; h["update_every"] = 3
    for k, v in (("runner", dict(max_iters=p.runner.max_iters // 2)), ("lr_config", dict(warmup_iters=p.lr_config.warmup_iters // 2)),
                 ("checkpoint_config", dict(interval=p.checkpoint_config.interval // 2)), ("evaluation", dict(interval=p.evaluation.interval // 2))):
        half[k] = v
    assert p.runner.max_iters == 129060
    F["stage2_train_ddp2.py"] %= "\n".join(f"{k} = {v!r}" for k, v in half.items()) + f"\ncustom_hooks = {pf(hooks)}"
    quad = plain(p.custom_hooks)
    for h in quad:
        if h["type"] == "EMASidecarHook":
            h["update_every"] = 1
    F["stage2_train_ddp4.py"] = '''# 신규(2026-12-15): NAVSIM 2 단계 GPU 4 장 판(사슬의 기본, STAGE2_GPUS=4). make_configs.py 생성.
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
''' + "\n".join(f"{k} = {v!r}" for k, v in (("runner", dict(max_iters=p.runner.max_iters // 6)), ("lr_config", dict(warmup_iters=p.lr_config.warmup_iters // 6)),
        ("checkpoint_config", dict(interval=p.checkpoint_config.interval // 6)), ("evaluation", dict(interval=p.evaluation.interval // 6)))) + '''
custom_hooks = %s
run_name = "hipad_navsim_c2final_v4hs2_stage2_ddp4"
''' % pf(quad)
    b = "c2_final_20261205/sft_mcmc.py"; p = parent(b); pl = conv(p.data.train.pipeline)
    F["sft_mcmc.py"] = f'''# 신규(2026-12-15): NAVSIM 현재 모델 MCMC 목표 미세조정(GPU 1 장) + GRPO 의 모델 config. make_configs.py 생성.
#   부모 = ../{b} (25,812 iter, lr 2e-6, EMA 0.997959/196) 그대로. 목표 = 이 사슬 2 단계 EMA 의 navtrain 덤프로 만든다.
_base_ = ["../{b}"]
{IMPORTS}model = dict(qwen_cache_dir="{CACHE}", head=dict(onedecoder_head=dict(
{RPE}{C2 % (tr, GEOM)})))
load_from = "./results/hipad_navsim_c2final_v4hs2_stage2_final_ema.pth"
run_name = "hipad_navsim_c2final_v4hs2_stage3_sft_mcmc"
evaluation = dict(jsonfile_prefix="evaluation/hipad_navsim_c2final_v4hs2_stage3_sft_mcmc")
data = dict(train=dict(plan_sft_target_file="results/navsim_pipeline_v4hs2/mcmc/targets_mcmc.npz", pipeline={pf(pl)}))
{rest(p, True, tr)}'''
    b = "c2_final_20261205/test.py"; p = parent(b); pl = conv(p.data.test.pipeline)
    F["test.py"] = f'''# 신규(2026-12-15): NAVSIM 현재 모델 평가·덤프 config. make_configs.py 생성. 부모 = ../{b}(navtest, batch 1).
#   navhard 는 사슬이 tools/navsim/pipeline_v4hs2/make_navhard_cfg.py 로 만든다(navhard info·지도·캐시).
_base_ = ["../{b}"]
{IMPORTS}model = dict(qwen_cache_dir="{CACHE}", head=dict(onedecoder_head=dict(
{RPE}{C2 % (allg, GEOM)})))
test_pipeline = {pf(pl)}
data = dict(val=dict(pipeline=test_pipeline), test=dict(pipeline=test_pipeline))
load_from = None   # 평가·덤프 도구는 체크포인트를 인자로 받는다
run_name = "hipad_navsim_c2final_v4hs2_test"
evaluation = dict(jsonfile_prefix="evaluation/hipad_navsim_c2final_v4hs2_test")
{rest(p, False, allg)}'''
    F["test_navtrain.py"] = f'''# 신규(2026-12-15): navtrain 덤프(MCMC 목표·선택 스택) 전용 — ./test.py 와 같고 교사 기하는 navtrain npz 만. make_configs.py 생성.
_base_ = ["./test.py"]
model = dict(head=dict(onedecoder_head=dict(c2r=dict(geom={tr}))))
c2_geom = {tr}
'''
    F["grpo_s0.py"] = '''# 신규(2026-12-15): NAVSIM 현재 모델 GRPO(시드 0) — 값은 configs/grpo_unified/navsim_s0.py(공통 + navsim_base) 그대로(3,000 step, lr 1e-5,
#   보상 가중 ep 5·ttc 5·lk 2·hc 2·ec 2). 논문 본문 식의 (5, 10, 2, 2, 5) 는 옛 안전 GRPO(configs/navsim/v2_teacher/grpo_safe_20261116)의 값이다 — 코드 값을 쓴다.
#   모델 config = ./sft_mcmc.py, 실행 = tools/navsim/pipeline_v4hs2/grpo_entry.py. make_configs.py 생성.
_base_ = ["../../grpo_unified/navsim_s0.py"]
'''
    return F


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--check", action="store_true"); a = ap.parse_args()
    bad = []
    os.makedirs(OUT, exist_ok=True)
    for n, s in files().items():
        q = os.path.join(OUT, n)
        if a.check:
            if not os.path.exists(q) or open(q).read() != s:
                bad.append(n)
        else:
            open(q, "w").write(s); print("쓴 파일", q)
    if bad:
        sys.exit(f"[불일치] {bad}")
    from mmcv import Config
    for n in files():
        cfg = Config.fromfile(os.path.join(OUT, n), import_custom_modules=False)._cfg_dict.to_dict()
        old = old_paths(cfg)
        if old:
            sys.exit(f"[옛 경로 남음] {n}: {old}")
        miss = no_input(cfg)
        if miss:
            sys.exit(f"[입력 없음] {n}: {miss}")
    print("CONFIGS_OK")


if __name__ == "__main__":
    main()
