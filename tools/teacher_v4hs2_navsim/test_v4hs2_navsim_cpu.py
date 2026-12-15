# 신규(2026-12-15): v4HS2 NAVSIM CPU 시험. 실제 표본 fold 당 20 개(학습 10·보류 10), 은닉 상태는 합성값. GPU 를 쓰지 않는다.
"""준비(한 번): --prep <폴더>  표본 고르기 → LiDAR 정답 → DA(CPU) → --da, 나머지 파일은 실제 정답 폴더로 링크
시험: V4HS2_NAV_TGT_DIR=<폴더> python tools/teacher_v4hs2_navsim/test_v4hs2_navsim_cpu.py --run <폴더>"""
import argparse
import json
import os
import random
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def prep(d):
    import sft_v4hs2_navsim as SN2
    os.makedirs(d, exist_ok=True); random.seed(1); toks = []
    for f in ("A", "B"):
        for p in ("train", "holdout"):
            toks += [r["token"] for r in random.sample(SN2.read_fold(f, p), 10)]
    json.dump(toks, open(os.path.join(d, "toks.json"), "w"))
    real = os.path.join(SN2.ROOT, "data/vla_teacher/v4hs2_navsim")
    for n in ("frame_meta_train.pkl", "frame_meta_navtest.pkl", "frame_meta_navhard.pkl", "denoms_foldA.json", "denoms_foldB.json", "nusc_layout", "cache_inputs"):
        if not os.path.lexists(os.path.join(d, n)):
            os.symlink(os.path.join(real, n), os.path.join(d, n))
    py = [sys.executable]
    for c in (["targets_v4hs2_navsim.py", "--lidar", "--tokens", os.path.join(d, "toks.json"), "--out", d], ["da_navsim.py", "--tgt_dir", d, "--device", "cpu", "--batch", "8", "--workers", "4"],
              ["targets_v4hs2_navsim.py", "--da", "--out", d]):
        subprocess.run(py + [os.path.join(HERE, c[0])] + c[1:], check=True)


def run(d):
    import torch
    import run_sft_v4hs2_navsim as R
    import common_run as CR
    R.install()
    SN2, TS, MN = R.SN2, R.TS, R.SN2.MN
    import head_v4hs2 as M, loss_v4hs2 as L2, loss_v4hs2b as LB, sft_v4hs2 as S2, train_head_v4hs2 as TH
    torch.set_num_threads(16); torch.manual_seed(0)
    assert os.path.abspath(S2.TGT_DIR) == os.path.abspath(d), S2.TGT_DIR
    toks = set(json.load(open(os.path.join(d, "toks.json"))))
    ck = lambda n, c, m="": (print(("PASS " if c else "FAIL ") + n, m, flush=True), c or sys.exit(1))   # noqa: E731

    # 1) fold·분할
    part = {(f, p): SN2.read_fold(f, p) for f in "AB" for p in ("train", "holdout")}
    logs = {k: {r["scene_token"] for r in v} for k, v in part.items()}
    ks = list(logs)
    ck("fold 로그 서로소", all(not (logs[a] & logs[b]) for i, a in enumerate(ks) for b in ks[i + 1:]), {f"{a}{b[0]}": (len(part[a, b]), len(logs[a, b])) for a, b in ks})
    gt = SN2.SHN.head_gt()
    recs = [dict(token=t, scene_token=g["scene"]) for t, g in gt.items()]
    for f in "AB":
        tr, ho, *_ = SN2.fold_select_nav(recs, f)
        ck(f"머리 사전 학습 fold {f} = SFT 표본", {r["token"] for r in tr} == {r["token"] for r in part[f, "train"]} and {r["token"] for r in ho} == {r["token"] for r in part[f, "holdout"]}, (len(tr), len(ho)))

    # 2) w̄·분모는 NAVSIM 값
    w = L2.set_dyn_weight(True, 2.0, 2.0); ck("w̄ NAVSIM", abs(w["wbar"] - 1.25966) < 1e-3 if "wbar" in w else False, w)
    for f in "AB":
        dn = LB.load_denoms(f); mean = np.mean([len(gt[r["token"]]["cls"]) for r in part[f, "train"]])
        ck(f"분모 fold {f}", abs(dn["gt"] - mean) < 1e-6 and dn["R"] == 1.0, dn)
    try:
        LB.load_denoms("A", "/nonexistent"); ck("분모 파일 없으면 멈춤", False)
    except FileNotFoundError:
        ck("분모 파일 없으면 멈춤", True)

    # 3) 데이터셋 항목(fold 당 20)
    toks_sp = SN2.S.load_special_tokens(None, SN2.SFT_DIR)[0]
    items = {}
    for f in "AB":
        proc = TS.make_processor(os.path.join(SN2.ROOT, f"results/vla_teacher/navsim_merged_fold{f}_qa"), SN2.SHN.SV.PIXELS); TS.add_special_tokens(proc.tokenizer, toks_sp)
        rs = [r for p in ("train", "holdout") for r in part[f, p] if r["token"] in toks]
        ds = TS.TeacherSFTDataset(rs, proc, "data", 0.0, 0.0, 0, max_answer_tokens=1400, use_prev=True, frame_order="prev_first", n_cams=3)
        its = [ds[i] for i in range(len(ds))]; items[f] = (its, proc)
        img = proc.tokenizer.convert_tokens_to_ids("<|image_pad|>")
        ck(f"항목 fold {f}", len(its) == 20 and all(int((x["input_ids"] == img).sum()) == 3072 for x in its),
           f"{len(its)} 개, 길이 {sorted({len(x['input_ids']) for x in its})}, GT {min(len(x['head_gt']['cls']) for x in its)}–{max(len(x['head_gt']['cls']) for x in its)}, dt {sorted({round(float(x['dt_prev']), 2) for x in its})}")
        hit, tot, dep = 0, 0, []
        for x in its:                     # 정답 상자 중심을 P 로 투영 → 시야 안이면 그 칸 LiDAR 최소 깊이 ≤ 중심 깊이 + 크기
            b = np.asarray(x["head_gt"]["box"], float)
            q = np.einsum("cij,nj->cni", x["P"].numpy(), np.concatenate([b[:, :3], np.ones((len(b), 1))], 1)) if len(b) else np.zeros((3, 0, 3))
            for c in range(3):
                z = q[c, :, 2]; u, v = q[c, :, 0] / np.maximum(z, 1e-3), q[c, :, 1] / np.maximum(z, 1e-3)
                o = (z > 1) & (z < 50) & (u >= 0) & (u < 32) & (v >= 0) & (v < 16)
                for j in np.nonzero(o)[0]:
                    k = c * 512 + int(v[j]) * 32 + int(u[j]); m = float(x["tok_tgt"]["dmed"][k])
                    if np.isfinite(m):
                        tot += 1; dep.append(m - z[j]); hit += abs(m - z[j]) < 0.5 * np.hypot(*b[j, 3:5]) + 1.5
        ck(f"투영 = 센서 칸 깊이 fold {f}", tot > 50 and hit / tot > 0.5, f"상자 중심 칸 LiDAR 깊이가 상자 안: {hit}/{tot}, 차이 중앙값 {np.median(dep):.2f} m")
        src = np.concatenate([x[k]["src"].numpy() for x in its for k in ("tok_tgt", "tok_tgt_prev")])
        ck(f"센서 정답 fold {f}", {0, 1, 2, 3} >= set(np.unique(src)) and (src & 2).any() and all(np.isnan(x["tok_tgt"]["vr"].numpy()).all() for x in its),
           f"LiDAR 칸 {((src & 1) > 0).mean():.3f}, DA 칸 {((src & 2) > 0).mean():.3f}, 레이더 칸 0")

    # 3b) 머리 입력 투영(P, P_prev) = 센서 정답 투영: 교사 프레임 LiDAR 점을 P 로 투영한 칸별 최소 깊이 == 저장된 dmin(서로 다른 코드)
    import targets_v4hs2_navsim as TN
    by = TN.load_infos(TN.CN.NAVTRAIN_PKL); Rz = TN.CN.ROT3(); row = S2.targets()["row"]; mm = S2.targets()["mm"]; rec = {r["token"]: r for v in part.values() for r in v}
    for name in ("현재 P", "이전 P_prev"):
        e, n_, miss = [], 0, 0
        for t in sorted(toks):
            g = SN2.geometry(rec[t], "train"); prev = name != "현재 P"; src_t = g["prev_token"] if prev else t
            X = TN.CN.load_pcd_xyz(by[src_t]["lidar_path"]); SNv = TN.SN
            X = X[~((np.abs(X[:, 0] - SNv.EGO_C) < SNv.EGO_HL + SNv.EGO_PAD) & (np.abs(X[:, 1]) < SNv.EGO_HW + SNv.EGO_PAD))].astype(np.float64)
            if prev:                       # 이전 라이다 → 전역 → 현재 라이다
                T = np.linalg.inv(TN.CN.l2g(by[t])) @ TN.CN.l2g(by[src_t]); X = X @ T[:3, :3].T + T[:3, 3]
            X = X @ Rz.T; ref = np.array(mm["dmin"][row[src_t]], np.float64)
            for c in range(3):
                q = np.c_[X, np.ones(len(X))] @ (g["P_prev"] if prev else g["P"])[c].astype(np.float64).T; z = q[:, 2]
                o = z > 0.5; u, v = q[o, 0] / z[o], q[o, 1] / z[o]; i = (u >= 0) & (u < 32) & (v >= 0) & (v < 16)
                m = np.full(512, np.inf); np.minimum.at(m, v[i].astype(int) * 32 + u[i].astype(int), z[o][i]); r0 = ref[c * 512:(c + 1) * 512]
                both = np.isfinite(m) & np.isfinite(r0); miss += int((np.isfinite(m) != np.isfinite(r0)).sum()); n_ += int(both.sum()); e.append(np.abs(m - r0)[both] / r0[both])
        e = np.concatenate(e); ck(f"투영 일치 {name}", (e < 0.01).mean() > 0.98 and miss < 0.01 * n_, f"{n_} 칸, 최소 깊이 상대 차 1 % 미만 {(e < 0.01).mean():.4f}, 한쪽에만 점이 있는 칸 {miss}")

    # 4) collate 모양
    its, proc = items["A"]; pad = proc.tokenizer.pad_token_id
    b = S2.collate_v4hs2(its[:2], pad)
    shp = {k: tuple(v.shape) for k, v in b.items() if torch.is_tensor(v)}
    ck("collate", shp["P"] == (2, 3, 3, 4) and shp["P_prev"] == (2, 3, 3, 4) and shp["rays_prev"][:2] == (2, 1536) and shp["pixel_values"][0] == 2 * 6 * 2048, shp)

    # 5) 공동 손실: 실제 joint_loss_v4hs2b, 언어 모델 은닉만 합성(기울기 흐름 확인용 선형층)
    import sft_v4hs2b as S2B
    cfg = type("C", (), {"image_token_id": proc.tokenizer.convert_tokens_to_ids("<|image_pad|>")})

    class LM(torch.nn.Module):
        def __init__(self):
            super().__init__(); self.config = cfg; self.p = torch.nn.Linear(1536, 1536); self.lm_head = torch.nn.Linear(1536, len(proc.tokenizer), bias=False)
    lm = LM(); S = SN2.S; old = S.lm_forward, S.base_of

    def fwd(m, bt, rope="mrope", output_hidden_states=False):
        h = m.p(torch.randn(*bt["input_ids"].shape, 1536, generator=torch.Generator().manual_seed(0)))
        return type("O", (), dict(last_hidden_state=h, hidden_states=[h] * 29))
    S.lm_forward, S.base_of = fwd, lambda m: m
    head, dense = M.RegHead3D2(seed=0).float(), M.DenseHead().float()
    with torch.no_grad():
        for Lr in head.layers:
            Lr.g_prev.fill_(0.1)
    hz = head.layers[0].ps.hz.tolist()
    ck("머리 NAVSIM 판", type(head).__name__ == "RegHead3D2Nav" and np.allclose(hz, MN.HEIGHTS) and head.cam.weight.shape[0] == 3, f"높이 {np.round(hz, 3)}, {M.n_params(head) / 1e6:.2f}M")
    for f in "AB":
        for p in list(head.parameters()) + list(dense.parameters()) + list(lm.parameters()):
            p.grad = None
        bt = S2.collate_v4hs2(items[f][0][8:9], pad)
        loss, n, st = S2B.joint_loss_v4hs2b(lm, head, dense, bt, LB.load_denoms(f), "mrope", beta=1.0); loss.backward()
        gp = [q.grad for q in list(head.parameters()) + list(dense.parameters())]; nog = [k for k, q in head.named_parameters() if q.grad is None or not q.grad.abs().sum() > 0]
        ck(f"공동 손실·역전파 fold {f}", bool(torch.isfinite(loss)) and all(g is None or bool(torch.isfinite(g).all()) for g in gp) and float(lm.p.weight.grad.abs().sum()) > 0,
           f"loss {float(loss):.3f} CE {st['ce']:.3f} 머리 {st['head']:.3f} 센서 {st['sens']:.3f} n_tok {n}; 기울기 0 인 머리 변수 {nog}")
        ck(f"레이더 항 0 fold {f}", all(abs(v) < 1e-12 for k, v in st.items() if k in ("hs_t_vr_tok", "hs_p_vr_tok", "hs_vr_obj")), {k: v for k, v in st.items() if "vr" in k})
    S.lm_forward, S.base_of = old

    # 6) 표본 0 개 GT 도 유한
    P = torch.stack([x["P"] for x in its[:2]]); e = {k: torch.as_tensor(v[:0]) for k, v in its[0]["head_gt"].items()}
    l0, _, _ = LB.set_loss_pretrain(head(torch.randn(2, 1536, 1536), P), [M.H.gt_to_device(e, "cpu")] * 2, [dict(r_L_near=torch.zeros(0), vr_radar=torch.zeros(0))] * 2, LB.load_denoms("A"), beta=1.0)
    ck("GT 0 개 손실 유한", bool(torch.isfinite(l0)), float(l0))

    # 7) 머리 사전 학습 main 그대로(장치만 cpu 로 바꾼 사본), 합성 특징 12 개
    import train_head_v4hs2_navsim as THN
    for f in "AB":
        c = os.path.join(d, f"feat{f}"); os.makedirs(os.path.join(c, "context"), exist_ok=True)
        for x in [r["token"] for p in ("train", "holdout") for r in part[f, p] if r["token"] in toks]:
            torch.save({"hidden": torch.randn(1536, 1536).to(torch.bfloat16)}, os.path.join(c, "context", f"{x}.pt"))
        json.dump(dict(layer=20, teacher_version="start_for_v4HS2", fold=f, dataset="navsim"), open(os.path.join(c, "context/_meta.json"), "w"))
    src = open(TH.__file__).read(); n = src.count('torch.device("cuda")')
    th = type(sys)("th_cpu"); th.__file__ = TH.__file__; exec(compile(src.replace('torch.device("cuda")', 'torch.device("cpu")'), TH.__file__, "exec"), th.__dict__)
    THN.install(th); THN.check_cache(["--cache", os.path.join(d, "featA")])
    fs0 = SN2.fold_select_nav
    sys.argv = ["x", "--fold", "A", "--cache", os.path.join(d, "featA"), "--out", os.path.join(d, "headA"), "--steps", "2", "--batch", "4", "--eval_every", "1", "--workers", "0", "--warmup", "1"]
    th.main()
    sd = torch.load(os.path.join(d, "headA/best.pt"), weights_only=True); ck("머리 사전 학습 main 2 갱신", n == 1 and fs0 is S.fold_select and not M.RegHead3D2().load_state_dict(sd).missing_keys)

    # 8) τ: 정답을 예측으로 넣으면 F1 = 1
    import tau_navsim as TA
    dec = {}
    for x in list(toks)[:12]:
        g = gt[x]; a = np.zeros((300, 23), np.float32); m = len(g["cls"]); a[:m, 0] = 0.9; a[:m, 1] = g["cls"]; a[:m, 2:5] = g["box"][:, :3]; dec[x] = a
    rows = TA.grid(dec, gt, 4); bst = max(rows, key=lambda r: r["F1"]); ck("τ 채점(정답 = 예측)", bst["F1"] > 0.999, bst)
    print("ALL PASS", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--prep"); ap.add_argument("--run"); a = ap.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise SystemExit("CUDA_VISIBLE_DEVICES='' 로만")
    prep(a.prep) if a.prep else run(a.run)
