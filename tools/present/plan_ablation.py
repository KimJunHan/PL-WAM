# 신규(2026-12-16): ablate_nusc.py 의 record.pt 로 후보 선택 절제(B1·B5·B6)를 계산한다. CPU, 추론 없음. 고르는 값 없음.
"""PYTHONPATH=. python tools/present/plan_ablation.py --dir results/present/abl/ref [--check planning_nusc.json]  → <dir>/plan_ablation.json
  none   재채점 없음: 모드 분류 점수 argmax        occ    미래 점유 재채점만
  box    splat 을 상자 재채점(0/1 억제)으로 바꿈    splat  PL-WAM(최종 설정: 미래 점유 + splat, 설정 파일의 σ_v·λ)
  oracle 16 후보 중 표의 L2 평균(1·2·3 s 누적 평균의 평균)이 최소인 후보(L2 기준 최선, 진단; 충돌률의 하한은 아님). 지표 계산은 tools/eval_nusc_planning.py 와 같은 함수."""
import argparse
import json
import multiprocessing as mp
import os
import sys

import numpy as np

sys.path.insert(0, ".")


def _cell(x):
    import torch
    from tools.eval_nusc_planning import single_coll
    torch.set_num_threads(1)
    reg, gt, fut = torch.as_tensor(x[0]), torch.as_tensor(x[1]), x[2]
    gc = single_coll(gt, fut)
    return (torch.sqrt(((reg - gt[None]) ** 2).sum(-1)).numpy(), np.stack([(single_coll(reg[k].clone(), fut) & ~gc).float().numpy() for k in range(len(reg))]))


def cum(v):
    c = [float(v[:j + 1].mean()) for j in range(6)]
    return {"1s": c[1], "2s": c[3], "3s": c[5], "avg": (c[1] + c[3] + c[5]) / 3}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dir", required=True); ap.add_argument("--check", default=""); ap.add_argument("--jobs", type=int, default=24)
    a = ap.parse_args()
    import torch
    from tools.select_splat_rescore import _setup
    from tools.val_splat_record import _pd_from_cfg
    torch.set_num_threads(8)
    d = torch.load(os.path.join(a.dir, "record.pt"), map_location="cpu", weights_only=False)   # 이 도구가 만든 파일
    cfg = _setup(d["config"])
    from mmdet.datasets import build_dataset
    ds = build_dataset(cfg.data.test); infos = ds.data_infos; pdc = cfg.model.head.onedecoder_head.plan_decoder
    keep = [i for i in range(len(d["samples"])) if (np.asarray(infos[i]["gt_ego_fut_masks"], np.float32) == 1).all()]
    R = [d["samples"][i] for i in keep]
    assert all(infos[i]["token"] == r["token"] for i, r in zip(keep, R)), "표본 순서"
    jobs = [(r["reg"][:, :6].numpy(), np.asarray(infos[i]["gt_ego_fut_trajs"], np.float32).cumsum(0)[:6, :2].copy(), ds._get_fut_boxes(i, infos[i])) for i, r in zip(keep, R)]
    with mp.get_context("fork").Pool(a.jobs) as p:
        o = p.map(_cell, jobs, chunksize=16)
    L2, COL = np.stack([x[0] for x in o]), np.stack([x[1] for x in o])          # (N, 16, 6)
    pd = _pd_from_cfg(cfg)

    def choose(key, fn=None):
        s = []
        for r in R:
            if fn is None or r["conf"].numel() == 0:
                s.append(int(r[key].argmax())); continue
            c, _ = fn(r[key][None].clone(), r["reg"][None], r["mcls"][None], r["mreg"][None], r["anchors"][None], r["conf"][None]); s.append(int(c[0].argmax()))
        return np.array(s)
    sv, lam = float(pdc.splat_sigma_v), float(pdc.splat_penalty)
    with torch.no_grad():
        sel = dict(none=choose("raw"), occ=choose("cls"), box=choose("cls", lambda *x: pd.rescore(*x, ego_fut_mode=x[1].shape[1])),
                   splat=choose("cls", lambda *x: pd.rescore_splat(*x, sigma_v=sv, penalty=lam)), oracle=((L2[..., :2].mean(-1) + L2[..., :4].mean(-1) + L2.mean(-1)) / 3).argmin(1))
    bad = sum(float((r["reg"][k] - r["plan"]).abs().max()) > 1e-4 for r, k in zip(R, sel["splat"]))
    print(f"최종 선택 재계산: 모델 출력과 다른 표본 {bad}/{len(R)}")
    if bad > 0.001 * len(R):                       # CPU·GPU 반올림으로 점수가 사실상 같은 후보가 바뀌는 정도만 허용
        raise RuntimeError(f"다시 계산한 최종 선택이 모델 출력과 {bad} 표본에서 다르다")
    n = np.arange(len(R)); out = dict(variant=d["variant"], checkpoint=d["checkpoint"], n_eval=len(R), n_mismatch=bad, splat=dict(sigma_v=sv, penalty=lam), rows={})
    for k, s in sel.items():
        out["rows"][k] = dict(L2=cum(L2[n, s].mean(0)), collision=cum(COL[n, s].mean(0)), changed_vs_final=float((s != sel["splat"]).mean()))
        r = out["rows"][k]; print(f"{k:7s} L2 {r['L2']['avg']:.4f}  충돌 {100 * r['collision']['avg']:.4f} %  최종과 다른 선택 {100 * r['changed_vs_final']:.1f} %")
    if a.check:                                    # 최종 선택의 지표 = 공식 계획 평가
        c = json.load(open(a.check)); e = (abs(c["L2"]["avg"] - out["rows"]["splat"]["L2"]["avg"]), abs(c["obj_box_col"]["avg"] - out["rows"]["splat"]["collision"]["avg"]))
        out["check"] = dict(file=a.check, absdiff=e, PASS=bool(e[0] < 1e-3 and e[1] < 1e-4)); print("공식 평가와 대조", out["check"])
    np.savez_compressed(os.path.join(a.dir, "plan_persample.npz"), idx=np.array(keep), L2=L2.astype(np.float32), col=COL.astype(np.uint8), **{f"sel_{k}": v for k, v in sel.items()})
    json.dump(out, open(os.path.join(a.dir, "plan_ablation.json"), "w"), indent=1, ensure_ascii=False)
    if a.check and not out["check"]["PASS"]:
        raise SystemExit("공식 계획 평가와 다르다 — 이 결과를 쓰지 않는다")


if __name__ == "__main__":
    main()
