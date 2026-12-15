# 신규(2026-12-15): MCMC 정답 미세조정·GRPO 단계의 CPU 시험(GPU 없음). 실제 train 프레임 + 가짜 교사 캐시(make_fake_cache.py --clips 1) + 학습하지 않은 가중치.
#   사슬과 같은 도구를 차례로 돌린다: 작은 학습 자료 → 덤프(나눠서) → 덤프 검사 → MCMC 정답 → 미세조정 손실·역전파 → GRPO 기준값 → σ_ref → 1 step → 이어 1 step → 최종 EMA 적재.
#   CUDA 전용 연산은 기존 시험의 torch 기준 구현으로 바꾸고, GRPO 학습 루프는 장치 이름 "cuda:0" 만 "cpu" 로 바꿔 읽는다(배치 1 × 누적 4).
#   사용: CUDA_VISIBLE_DEVICES="" PYTHONPATH=. python tools/b2d_v4hs2/test_mcmc_grpo_cpu.py --fake <캐시> --geom <npz> --calib <json> --ckpt <2 단계 모양 체크포인트> --work <새 폴더> [--frames 50]
import argparse
import copy
import importlib.util
import json
import random
import os
import subprocess
import sys
import time

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["C2B2D_ALLOW_GPU"] = ""              # 덤프 도구의 GPU 번호 확인: 빈 값끼리 같다
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
FAIL = []


def check(n, ok, d=""):
    print(f"  [{'OK' if ok else 'FAIL'}] {n}{' — ' + str(d) if d != '' else ''}", flush=True)
    if not ok:
        FAIL.append(n)


def load(path, name, sub=()):
    """도구를 모듈로 읽는다(원문의 일부만 바꿔서)."""
    s = open(path).read()
    for a, b in sub:
        if a not in s:
            raise SystemExit(f"{path} 에 {a!r} 가 없다")
        s = s.replace(a, b)
    spec = importlib.util.spec_from_loader(name, loader=None); m = importlib.util.module_from_spec(spec); m.__file__ = os.path.join(ROOT, path)
    sys.modules[name] = m; exec(compile(s, m.__file__, "exec"), m.__dict__)
    return m


def call(m, argv):
    """도구의 main() 을 부르고 종료 코드를 돌려준다."""
    t = time.time(); old = sys.argv; sys.argv = [m.__file__] + [str(x) for x in argv]
    try:
        m.main(); rc = 0
    except SystemExit as e:
        rc = e.code or 0
    finally:
        sys.argv = old
    print(f"     {os.path.basename(m.__file__)} rc {rc}, {time.time() - t:.0f} s", flush=True)
    return rc


def main():
    ap = argparse.ArgumentParser()
    for k in ("fake", "geom", "calib", "ckpt", "work"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--frames", type=int, default=60); ap.add_argument("--grpo_only", action="store_true", help="--work 의 덤프·정답을 다시 쓴다")
    a = ap.parse_args(); t0 = time.time(); W = os.path.abspath(a.work); os.chdir(ROOT); os.makedirs(W, exist_ok=True)
    import numpy as np
    import torch
    import tools.verify_v2.test_sensor_tokens_cpu as sens
    from mmcv import Config
    torch.manual_seed(0); np.random.seed(0); torch.Tensor.pin_memory = lambda self, *x, **k: self
    py = [sys.executable, "-W", "ignore"]

    print("(1) 작은 학습 자료", flush=True)
    sp = json.load(open("data/vla_teacher/b2d/fold_split_b2d_kf2hz.json")); tr = set(sp["train"]["A"]["scenes"]) | set(sp["train"]["B"]["scenes"])
    clips = sorted(c for c in os.listdir(f"{a.fake}/context") if c in tr)
    if not a.grpo_only:
        subprocess.run(py + ["tools/b2d_v4hs2/make_preflight.py", "--out", W, "--only", ",".join(clips), "--frames", str(a.frames)], check=True)
    over = f'''
fp16 = None
model = dict(qwen_cache_dir="{a.fake}", head=dict(onedecoder_head=dict(c2r=dict(geom="{os.path.abspath(a.geom)}", calib="{os.path.abspath(a.calib)}"))))
'''
    for n in ("test", "sft_mcmc", "sft_mcmc_ddp4"):           # 시험 전용: 가짜 캐시·기하 사전, 혼합 정밀도 끔(CPU)
        c = Config.fromfile(f"{W}/pf_{n}.py", import_custom_modules=False); d = {}
        for s in ("train", "test"):
            d[s] = [dict(p, cache_root=a.fake) if p["type"] == "LoadTeacherCacheB2DLightARH" else dict(p) for p in c.data[s].to_dict()["pipeline"]]
        open(f"{W}/cpu_{n}.py", "w").write(f'_base_ = ["./pf_{n}.py"]{over}data = dict(train=dict(pipeline={d["train"]!r}), test=dict(pipeline={d["test"]!r}))\n')
    full = Config.fromfile("configs/b2d/c2_final_v4hs2/test.py", import_custom_modules=False)
    check("덤프가 읽는 train 자차 표 = 새 표", full.data.train.ego_input_file == "data/infos/b2d_v4hs2_20261215/b2d_ego_input_train.pkl", full.data.train.ego_input_file)

    D, M = f"{W}/dump", f"{W}/mcmc"
    if not a.grpo_only:
        print("(2) 덤프 → 검사 → MCMC 정답", flush=True)
        dp = load("tools/mcmc_sft/dump_plan_modes_b2d_c2.py", "dump_b2d_c2")
        call(dp, [f"{W}/cpu_test.py", a.ckpt, "--split", "train", "--out", D, "--workers", 2, "--runs_per_shard", 5, "--parallel", "--warmup_frames", 10])
        r = subprocess.run(py + ["tools/mcmc_sft/verify_parallel_dump_b2d.py", "--dump", D, "--out", f"{W}/verify.json", "--tol_mean", "100", "--tol_sel", "1", "--tol_gross", "1000"], capture_output=True, text=True)
        v = json.load(open(f"{W}/verify.json")); check("덤프 완전·검사 통과", r.returncode == 0, (v["n"], v["warm"].get("tail_all"), v["warm"]["fail"]))
        # 학습하지 않은 모델은 후보 점수가 거의 같아 선택이 쉽게 뒤바뀐다 → 본 실행의 허용 차(예열 500 프레임) 대신 후보 궤적의 차가 예열하며 줄어드는지 본다
        sq, wm = np.load(f"{D}/shard_0000.npz"), np.load(f"{D}/shard_0001.warm.npz"); dm = np.abs(sq["modes"][wm["idx"]] - wm["modes"]).mean((1, 2, 3))
        check("나눠 덤프의 예열이 순차 덤프에 가까워진다", dm[-3:].mean() < 0.2 * dm[0], "후보 궤적 평균 차(m) " + " ".join(f"{x:.3f}" for x in dm))
        r = subprocess.run(py + ["tools/mcmc_sft/gen_mcmc_targets_b2d.py", "--dump", D, "--out", M, "--workers", "8", "--min_bin", "2", "--speed_bins", ""], capture_output=True, text=True)
        check("MCMC 정답 생성", r.returncode == 0, r.stderr[-300:] if r.returncode else "")
    st = json.load(open(f"{M}/stats.json")); z = np.load(f"{M}/targets_mcmc.npz")
    check("정답 파일이 본 실행용(스모크 아님), 유효 프레임 수", not bool(z["smoke"]) and st["n_run"] == st["n_valid"] > 0, {k: st[k] for k in ("n_total", "n_valid", "smoke")})
    print(f"     수용률 {st['mcmc']['accept_rate']:.3f}, 사람 궤적과 평균 거리 {st['mcmc']['l2_star_gt_6pt']['mean']:.3f} m(학습하지 않은 모델의 값)", flush=True)

    from mmcv.parallel import collate, scatter
    from mmdet.datasets import build_dataset
    if not a.grpo_only:
        print("(3) 미세조정 손실·역전파", flush=True)
        from tools.b2d_v4hs2.check_stage_load import model_of
        c = Config.fromfile(f"{W}/cpu_sft_mcmc_ddp4.py"); ds = build_dataset(c.data.train); det = model_of(f"{W}/cpu_sft_mcmc_ddp4.py")
        det.load_state_dict(torch.load(a.ckpt, map_location="cpu")["state_dict"]); det.train(); det.use_grid_mask = False
        moved = {str(t) for t, n in zip(z["token"], z["n_accept"]) if n > 0}
        i = next(i for i in range(len(ds)) if ds.data_infos[i]["folder"] + "_" + str(ds.data_infos[i]["frame_idx"]) in moved); t1 = time.time()
        d = sens.unwrap(collate([ds[dict(idx=i, aug_config=ds.get_augmentation(), stream_group=0)]], samples_per_gpu=1)); img = d.pop("img"); loss = []
        mc = d["gt_ego_plan_sft_2hz"]; gt = d["gt_ego_fut_trajs_2hz"].clone().reshape(mc.shape)
        for sft in (mc, mc, gt):                              # 매번 새 복사본: 시간 기억·통계가 남으면 같은 목표로도 손실이 달라진다. 두 번째는 그 확인용
            m = copy.deepcopy(det); torch.manual_seed(0); np.random.seed(0); random.seed(0); L = m.forward_train(img.clone(), **copy.deepcopy(dict(d, gt_ego_plan_sft_2hz=sft)))
            if not loss:
                sum(x for k, x in L.items() if "loss" in k and torch.is_tensor(x)).backward(); grad = any(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in m.parameters())
            loss.append({k: float(x) for k, x in L.items() if torch.is_tensor(x)}); del m, L
        bad = [k for k, x in loss[0].items() if not np.isfinite(x)]; df, d0 = ({k: round(loss[0][k] - x[k], 6) for k in loss[0] if abs(loss[0][k] - x[k]) > 1e-6} for x in (loss[2], loss[1]))
        check("손실 유한·역전파", not bad and grad, f"손실 {len(loss[0])} 개, 합 {sum(loss[0].values()):.2f}, {time.time() - t1:.0f} s")
        check("같은 목표로 두 번 = 같은 손실", not d0, d0)
        check("MCMC 정답이 계획 손실에만 닿는다", bool(df) and all(k.startswith("plan_loss") for k in df), df)
        del ds, det

    print("(4) GRPO", flush=True)
    from tools.b2d_v4hs2 import grpo_entry as GE
    RO = GE.patch(); build0 = RO.build_rl_model
    RO.to_device = lambda b, dev: scatter(b, [-1])[0]; RO.build_rl_model = lambda cfg, ck, dev="cpu": build0(cfg, ck, "cpu")
    for k in ("reset_peak_memory_stats", "set_rng_state_all"):
        setattr(torch.cuda, k, lambda *x, **y: None)
    torch.cuda.max_memory_allocated = lambda *x, **y: 0; torch.cuda.get_rng_state_all = lambda: []
    gate = load(GE.TARGET["gate"], "grpo_gate_cpu", [('self.dev = "cuda:0"', 'self.dev = "cpu"')]); loop = load(GE.TARGET["train"], "grpo_train_cpu", [('self.dev = "cuda:0"', 'self.dev = "cpu"')])
    gate.check_gpu = loop.check_gpu = lambda x: "cpu"
    C = "configs/b2d/c2_final_v4hs2"; com = ["--model-config", f"{W}/cpu_sft_mcmc.py", "--init-ckpt", a.ckpt, "--smoke", "--score-workers", 4]; SET = ["--set", "micro_batch=1", "workers=2"]
    call(gate, [f"{C}/grpo_gate.py", *com, "--work-dir", f"{W}/gate_wd", "--gate-dump", f"{W}/gate", "--gate-max-frames", 4, "--gate-max-mb", 60, "--no-resume", *SET])
    b0 = json.load(open(f"{W}/gate/b0_stats.json")); mu = np.load(f"{W}/gate/mu_ref.npz"); check("기준값·기준 궤적", b0["n_frames"] == 4 and mu["mu48"].shape == (4, 48, 6, 2), b0)
    # 학습하지 않은 모델의 표본은 모두 차로를 벗어나 보상이 0 이다 → 이점과 강화학습 기울기도 0. 정책 표본의 보상을 1 과 0.5 로 번갈아 바꿔 넣어 기울기가 이어지는지 본다
    cls = next(c for c in vars(loop).values() if isinstance(c, type) and hasattr(c, "measure_sigma")); collect0 = cls.collect; spread = []

    def collect(pm):
        res = collect0(pm)
        for o in res.values():
            v = np.array(o["r"], np.float64); spread.append(float(np.ptp(v[48:]))); v[48::2] = 1.0; v[49::2] = 0.5; o["r"] = v; jf = np.array(o["jf"]); jf[48:] = -1; o["jf"] = jf
        return res
    cls.collect = staticmethod(collect)
    rc = call(loop, [f"{C}/grpo_s0.py", *com, "--work-dir", f"{W}/sigma", "--measure-sigma-ref", 2, "--sigma-warmup", 2, "--no-b0", "--no-mu-ref", "--no-resume", *SET])
    sr = json.load(open(f"{W}/sigma/sigma_ref.json")); check("σ_ref", rc == 0 and sr["sigma_ref"] > 0, {k: sr[k] for k in ("gammas", "sigma_ref", "rule")}); print(f"     실제 보상에 차이가 있던 프레임 {sum(x > 0 for x in spread)}/{len(spread)}(학습 전 모델, 기울기 확인은 인공 보상으로)", flush=True)
    # 구간의 첫 두 키프레임에는 보상을 정의할 수 없어(과거·미래 궤적 필요) RL 프레임이 3 번째 step 부터 나온다 → 3 step, 이어서 1 step
    tr_ = [f"{C}/grpo_s0.py", *com, "--work-dir", f"{W}/run", "--sigma-ref", sr["sigma_ref"], "--b0-stats", f"{W}/gate/b0_stats.json", "--mu-ref", f"{W}/gate/mu_ref.npz", *SET]
    rc = [call(loop, tr_ + ["--max-steps", n]) for n in (3, 4)]; lg = [json.loads(x) for x in open(f"{W}/run/log.jsonl")]
    check("학습 3 step → 이어서 1 step, 보상 쓰는 프레임 있음", rc == [0, 0] and [x["step"] for x in lg] == [0, 1, 2, 3] and lg[2]["n_rl"] > 0 and lg[3]["n_rl"] > 0 and abs(lg[2]["loss_rl"]) + abs(lg[3]["loss_rl"]) > 0 and all(np.isfinite(x["grad_norm"]) and x["grad_norm"] > 0 for x in lg),
          [{k: x[k] for k in ("step", "n_rl", "loss_rl", "loss_bc", "loss_cls", "grad_norm", "t_step")} for x in lg])
    A, B = (torch.load(p, map_location="cpu")["state_dict"] for p in (a.ckpt, f"{W}/run/final.pth")); pat = RO.NRO.re.compile("|".join(RO.TRAINABLE))
    ch = [k for k in A if not torch.equal(A[k], B[k])]; check("바뀐 가중치는 계획 경로뿐", bool(ch) and all(pat.search(k) for k in ch), f"{len(ch)} 개")
    r = subprocess.run(py + ["tools/navsim/grpo/check_load.py", "--config", f"{C}/test.py", "--ckpt", f"{W}/run/final_ema.pth"], capture_output=True, text=True)
    check("최종 EMA → 평가 config 엄격 적재", r.returncode == 0, r.stdout[-200:] if r.returncode else "")
    rc = call(loop, [f"{C}/grpo_s0_gt.py", *com[:-2], "--score-workers", 2, "--work-dir", f"{W}/run_gt", "--sigma-ref", 1.0, "--no-b0", "--no-mu-ref", "--no-resume", "--max-steps", 1, *SET])
    check("MCMC 를 끈 경우의 설정(모방 목표 = 사람 궤적)", rc == 0 and os.path.exists(f"{W}/run_gt/final_ema.pth"))
    try:
        RO.load_model_cfg("configs/b2d/c2_final_20261206/sft_mcmc.py"); ok = False
    except RuntimeError as e:
        ok = "디코더" in str(e)
    check("다른 모델 config 는 거부", ok)
    print(f"{'ALL PASS' if not FAIL else 'FAILED ' + str(FAIL)} ({time.time() - t0:.0f} s)"); sys.exit(bool(FAIL))


if __name__ == "__main__":
    main()
