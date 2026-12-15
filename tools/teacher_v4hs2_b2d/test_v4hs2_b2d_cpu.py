# 신규(2026-12-15): v4HS2 B2D CPU 시험. 실제 정답·실제 영상, fold 당 20 표본(학습 10·보류 10), 은닉 상태만 합성값. GPU 를 쓰지 않는다.
"""사용: CUDA_VISIBLE_DEVICES="" python tools/teacher_v4hs2_b2d/test_v4hs2_b2d_cpu.py --work <새 시험 폴더> [--model]
--model = 실제 출발 모델(fp32)로 표본 1 개를 20 층까지 순전파해 캐시 추출기 입력 길이·토큰 위치까지 확인(extract_cache_b2d.py --device cpu --test_base)."""
import argparse
import json
import os
import random
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def ck(n, c, m=""):
    print(("PASS " if c else "FAIL ") + n, m, flush=True)
    if not c:
        sys.exit(1)


def main(d, model):
    import torch
    import run_sft_v4hs2_b2d as R
    R.install()
    import targets_v4hs2_b2d as TB
    B2, TS = R.B2, R.TS
    M, L2, LB, S2, S = B2.M, B2.L2, B2.LB, B2.S2, B2.S
    import sft_v4hs2b as S2B
    import train_head_v4hs2 as TH
    import train_head_v4hs2_b2d as THB
    torch.set_num_threads(16); torch.manual_seed(0); random.seed(1); os.makedirs(d, exist_ok=True)

    # 1) fold·분할
    part = {}
    for f in "AB":
        part[f, "train"], part[f, "holdout"] = B2.fold_records(f)
    sc = {k: {r["scene_token"] for r in v} for k, v in part.items()}; ks = list(sc)
    ck("fold clip 서로소", all(not (sc[a] & sc[b]) for i, a in enumerate(ks) for b in ks[i + 1:]), {a + b[0]: (len(part[a, b]), len(sc[a, b])) for a, b in ks})
    vs = {r["scene_token"] for r in B2.records("val")}; ck("val clip 서로소", not any(vs & v for v in sc.values()), len(vs))
    gt = B2.SH4.head_gt("train"); rec = {r["token"]: r for v in part.values() for r in v}
    ck("머리 정답 표본 = 글 정답 표본", set(gt) == set(rec), len(gt))

    # 2) w̄·분모 = B2D 값
    w = L2.set_dyn_weight(True, 2.0, 2.0)
    v = np.concatenate([np.hypot(*np.asarray(g["vel"], float).reshape(-1, 2).T) if "vel" in g else np.zeros(0) for g in gt.values()])
    ck("w̄ 는 B2D 정답에서", L2.mean_dyn_weight.keywords["head_gt_path"] == B2.HEAD_GT, (w, f"속력 값 {len(v)}"))
    for f in "AB":
        dn = LB.load_denoms(f); mean = np.mean([len(gt[r["token"]]["cls"]) for r in part[f, "train"]]); ck(f"분모 fold {f}", abs(dn["gt"] - mean) < 1e-6 and dn["R"] > 0, dn)
    try:
        LB.load_denoms("A", "/nonexistent"); ck("분모 파일 없으면 멈춤", False)
    except FileNotFoundError:
        ck("분모 파일 없으면 멈춤", True)

    # 3) 데이터셋 항목
    sp = S.load_special_tokens(None, B2.B2D_DIR)[0]; items, pick = {}, {}
    for f in "AB":
        proc = TS.make_processor(os.path.join(B2.ROOT, f"results/vla_teacher/b2d/b2d_merged_fold{f}_qa"), B2.SV.PIXELS); TS.add_special_tokens(proc.tokenizer, sp)
        tr = part[f, "train"]; early = [r for r in tr if r["past_source"] != "dt1.0"] if "past_source" in tr[0] else []
        rs = random.sample(tr, 8) + random.sample(early or tr, 2) + random.sample(part[f, "holdout"], 10); pick[f] = rs
        ds = TS.TeacherSFTDataset(rs, proc, "data", 0.0, 0.0, 0, max_answer_tokens=1400, use_prev=True, frame_order="prev_first")
        its = [ds[i] for i in range(len(ds))]; items[f] = (its, proc); img = proc.tokenizer.convert_tokens_to_ids("<|image_pad|>")
        ck(f"항목 fold {f}", all(int((x["input_ids"] == img).sum()) == 6144 for x in its),
           f"{len(its)} 개, 전체 토큰 {sorted({len(x['input_ids']) for x in its})}, 입력 {sorted({x['n_prompt'] for x in its})}, GT {min(len(x['head_gt']['cls']) for x in its)}–{max(len(x['head_gt']['cls']) for x in its)}, "
           f"dt {sorted({round(float(x['dt_prev']), 2) for x in its})}")
        hit, tot, dep = 0, 0, []
        for x in its:                     # 정답 상자 중심을 P 로 투영 → 그 칸 LiDAR 깊이가 상자 안
            b = np.asarray(x["head_gt"]["box"], float).reshape(-1, 7) if len(x["head_gt"]["cls"]) else np.zeros((0, 7))
            q = np.einsum("cij,nj->cni", x["P"].numpy(), np.c_[b[:, :3], np.ones(len(b))])
            for c in range(6):
                z = q[c, :, 2]; u, v_ = q[c, :, 0] / np.maximum(z, 1e-3), q[c, :, 1] / np.maximum(z, 1e-3)
                for j in np.nonzero((z > 1) & (z < 50) & (u >= 0) & (u < 32) & (v_ >= 0) & (v_ < 16))[0]:
                    m = float(x["tok_tgt"]["dmed"][c * 512 + int(v_[j]) * 32 + int(u[j])])
                    if np.isfinite(m):
                        tot += 1; dep.append(m - z[j]); hit += abs(m - z[j]) < 0.5 * np.hypot(*b[j, 3:5]) + 1.5
        ck(f"투영 = 센서 칸 깊이 fold {f}", tot > 50 and hit / tot > 0.5, f"상자 중심 칸 LiDAR 깊이가 상자 안 {hit}/{tot}, 차이 중앙값 {np.median(dep):.2f} m")
        src = np.concatenate([x[k]["src"].numpy() for x in its for k in ("tok_tgt", "tok_tgt_prev")])
        ck(f"센서 정답 fold {f}", {0, 1, 2, 3} >= set(np.unique(src)) and (src & 2).any() and any(np.isfinite(x["tok_tgt"]["vr"].numpy()).any() for x in its),
           f"LiDAR 칸 {((src & 1) > 0).mean():.3f}, 심 깊이 칸 {((src & 2) > 0).mean():.3f}")

    # 4) 머리 입력 투영(P, P_prev) = 센서 정답 투영(서로 다른 코드): 그 프레임 LiDAR 를 P 로 투영한 칸별 최소 깊이 == 저장된 dmin
    row, mm, meta = S2.targets()["row"], S2.targets()["mm"], S2.frame_meta("train")[0]
    for prev in (False, True):
        e, n_, miss, mv = [], 0, 0, []
        for r in pick["A"] + pick["B"]:
            g = B2.geometry(r, "train"); t = r["token"]; s = g["prev_token"] if prev else t; clip, fr = s.split("/")
            X = TB.lidar_points(os.path.join(B2.ROOT, "data/bench2drive/v1", clip), fr)[0]
            if prev:                       # 이전 라이다 → 세계 → 현재 라이다
                (Ra, ta), (Rb, tb) = meta[s]["l2g"], meta[t]["l2g"]; X = (X @ np.asarray(Ra).T + ta - tb) @ np.asarray(Rb); mv.append(float(np.linalg.norm(np.asarray(ta) - tb)))
            ref = np.array(mm["dmin"][row[s]], np.float64)
            for c in range(6):
                q = np.c_[X, np.ones(len(X))] @ (g["P_prev"] if prev else g["P"])[c].astype(np.float64).T; z = q[:, 2]
                o = z > 0.5; u, v_ = q[o, 0] / z[o], q[o, 1] / z[o]; i = (u >= 0) & (u < 32) & (v_ >= 0) & (v_ < 16)
                m = np.full(512, np.inf); np.minimum.at(m, v_[i].astype(int) * 32 + u[i].astype(int), z[o][i]);
                r0 = ref[c * 512:(c + 1) * 512]; both = np.isfinite(m) & np.isfinite(r0)
                miss += int((np.isfinite(m) != np.isfinite(r0)).sum()); n_ += int(both.sum()); e.append(np.abs(m - r0)[both] / r0[both])
        e = np.concatenate(e)
        ck("투영 일치 " + ("이전 P_prev" if prev else "현재 P"), (e < 0.01).mean() > 0.98 and miss < 0.001 * n_, f"{n_} 칸, 상대 차 1 % 미만 {(e < 0.01).mean():.4f}, 한쪽에만 점이 있는 칸 {miss}" + (f", 자차 이동 최대 {max(mv):.1f} m" if prev else ""))

    # 5) collate
    its, proc = items["A"]; pad = proc.tokenizer.pad_token_id
    shp = {k: tuple(v.shape) for k, v in S2.collate_v4hs2(its[:2], pad).items() if torch.is_tensor(v)}
    ck("collate", shp["P"] == (2, 6, 3, 4) and shp["P_prev"] == (2, 6, 3, 4) and shp["rays_prev"][:2] == (2, 3072) and shp["pixel_values"][0] == 2 * 12 * 2048, shp)

    # 6) 공동 손실·역전파: 실제 joint_loss_v4hs2b, 언어 모델 은닉만 합성
    cfg = type("C", (), {"image_token_id": proc.tokenizer.convert_tokens_to_ids("<|image_pad|>")})

    class LM(torch.nn.Module):
        def __init__(self):
            super().__init__(); self.config = cfg; self.p = torch.nn.Linear(1536, 1536); self.lm_head = torch.nn.Linear(1536, len(proc.tokenizer), bias=False)
    lm = LM(); old = S.lm_forward, S.base_of

    def fwd(m, bt, rope="mrope", output_hidden_states=False):
        h = m.p(torch.randn(*bt["input_ids"].shape, 1536, generator=torch.Generator().manual_seed(0)))
        return type("O", (), dict(last_hidden_state=h, hidden_states=[h] * 29))
    S.lm_forward, S.base_of = fwd, lambda m: m
    head, dense = M.RegHead3D2(seed=0).float(), M.DenseHead().float()
    with torch.no_grad():
        for Lr in head.layers:
            Lr.g_prev.fill_(0.1)
    ck("머리 B2D 판", type(head).__name__ == "RegHead3D2B2D" and np.allclose(head.layers[0].ps.hz.tolist(), M.HEIGHTS), f"클래스 {len(B2.CLASSES)}, {M.n_params(head) / 1e6:.2f}M")
    for f in "AB":
        for q in [*head.parameters(), *dense.parameters(), *lm.parameters()]:
            q.grad = None
        x = max(items[f][0], key=lambda y: len(y["head_gt"]["cls"]))
        loss, n, st = S2B.joint_loss_v4hs2b(lm, head, dense, S2.collate_v4hs2([x], pad), LB.load_denoms(f), "mrope", beta=1.0); loss.backward()
        gp = [q.grad for q in [*head.parameters(), *dense.parameters()]]; nog = [k for k, q in head.named_parameters() if q.grad is None or not q.grad.abs().sum() > 0]
        ck(f"공동 손실·역전파 fold {f}", bool(torch.isfinite(loss)) and all(g is None or bool(torch.isfinite(g).all()) for g in gp) and float(lm.p.weight.grad.abs().sum()) > 0,
           f"loss {float(loss):.3f} CE {st['ce']:.3f} 머리 {st['head']:.3f} 센서 {st['sens']:.3f} n_tok {n}; 레이더 항 {({k: round(float(v), 4) for k, v in st.items() if 'vr' in k})}; 기울기 0 인 머리 변수 {nog}")
    S.lm_forward, S.base_of = old

    # 7) 머리 사전 학습 main(장치만 cpu 로 바꾼 사본), 합성 특징 20 개
    c = os.path.join(d, "featA/context")
    for r in pick["A"]:
        os.makedirs(os.path.join(c, r["scene_token"]), exist_ok=True); torch.save({"hidden": torch.randn(3072, 1536).to(torch.bfloat16)}, os.path.join(c, f"{r['token']}.pt"))
    json.dump(dict(layer=20, teacher_version="start_for_v4HS2", fold="A", model="b2d_merged_foldA_qa"), open(os.path.join(c, "_meta.json"), "w"))
    src = open(TH.__file__).read(); n = src.count('torch.device("cuda")')
    th = type(sys)("th_cpu"); th.__file__ = TH.__file__; exec(compile(src.replace('torch.device("cuda")', 'torch.device("cpu")'), TH.__file__, "exec"), th.__dict__)
    THB.install(th)
    try:
        THB.cache_index(os.path.join(d, "featA")); ck("특징 누락이면 멈춤", False)
    except SystemExit as ex:
        ck("특징 누락이면 멈춤", "누락" in str(ex), ex)
    os.environ["B2D_ALLOW_PARTIAL_FEATS"] = "1"
    sys.argv = ["x", "--fold", "A", "--cache", os.path.join(d, "featA"), "--out", os.path.join(d, "headA"), "--steps", "2", "--batch", "4", "--eval_every", "1", "--workers", "0", "--warmup", "1"]
    th.main(); sd = torch.load(os.path.join(d, "headA/best.pt"), weights_only=True)
    ck("머리 사전 학습 main 2 갱신", n == 1 and not M.RegHead3D2().load_state_dict(sd).missing_keys)

    # 8) τ 채점(정답 = 예측 → F1 1)
    import tau_b2d as TA
    dec = {}
    for r in pick["A"]:
        g = gt[r["token"]]; a = np.zeros((300, 23), np.float32); m = len(g["cls"])
        if m:
            a[:m, 0], a[:m, 1], a[:m, 2:5] = 0.9, g["cls"], np.asarray(g["box"])[:, :3]
        dec[r["token"]] = a
    best = max(TA.grid(dec, gt, 4), key=lambda r: r["F1"]); ck("τ 채점(정답 = 예측)", best["F1"] > 0.999, best)

    # 9) 출발 모델 검사, 캐시 배정 수
    for f in "AB":
        ck(f"출발 모델 fold {f}", bool(B2.check_start_model(os.path.join(B2.ROOT, f"results/vla_teacher/b2d/b2d_merged_fold{f}_qa"), f)))
    import extract_cache_b2d as EC
    from pathlib import Path
    n = {T: len(EC.X.assigned_records(Path(B2.B2D_DIR), B2.FOLD_FILE, T)[0]) for T in "AB"}; ck("캐시 배정 합", sum(n.values()) == len(gt) + len(B2.records("val")), n)

    # 10) 실제 출발 모델로 캐시 추출기 그대로(표본 1 개, CPU)
    if model:
        o = os.path.join(d, "dryrun/laq_cache_v4hs2"); hp = os.path.join(d, "reghead0.pt"); torch.save(M.RegHead3D2(seed=0).state_dict(), hp)
        subprocess.run([sys.executable, "-W", "ignore", os.path.join(HERE, "extract_cache_b2d.py"), "--teacher", "A", "--model_fp32", "results/vla_teacher/b2d/b2d_merged_foldA_qa", "--head", hp,
                        "--out_root", o, "--max_samples", "1", "--device", "cpu", "--test_base"], check=True, cwd=B2.ROOT)
        e = json.loads(open(os.path.join(o, "_index/teacher_A.jsonl")).readline()); fs = {k: os.path.getsize(os.path.join(o, k, e["token"] + ".pt")) for k in ("context", "reghead")}
        ck("실제 모델 캐시 표본", e["layout_ok"], (e["token"], "context_len", e["context_len"], "파일 바이트", fs))
        subprocess.run([sys.executable, "-W", "ignore", os.path.join(HERE, "check_cache_b2d.py"), "--root", o, "--out", os.path.join(d, "check.json"), "--partial", "--jobs", "2"], check=True, cwd=B2.ROOT)
    print("ALL PASS", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--work", required=True); ap.add_argument("--model", action="store_true"); a = ap.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise SystemExit("CUDA_VISIBLE_DEVICES='' 로만")
    main(a.work, a.model)
