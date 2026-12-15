# 신규(2026-12-15): v4HS2 NAVSIM τ(CPU) — nuScenes 와 같은 규칙(보류 로그, 격자 0.05..0.95 에서 F1@2 m 최대). 짝짓기·세기 = score_v4hs._gt_only, 해독 = tau_v4hs2.to_dict.
"""GT = head_gt_navtrain(7 클래스, LiDAR 점 ≥ 1, 전방 3 캠 시야, 거리 ≤ 50 m).
사용: python tools/teacher_v4hs2_navsim/tau_navsim.py --root <laq_cache_v4hs2_holdout> --fold A --out <dir>"""
import argparse
import glob
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sft_v4hs2_navsim as SN2  # noqa: E402
import tau_v4hs2 as T2  # noqa: E402
import score_v4hs as SC  # noqa: E402


def pseudo_info(t, g):
    """score_v4hs._gt_only 가 읽는 키만 가진 사전."""
    return dict(token=t, scene_token=g["scene"], gt_boxes=np.asarray(g["box"], float).reshape(-1, 7),
                gt_names=np.array([SN2.MN.CLASSES[int(c)] for c in g["cls"]], dtype=object), num_lidar_pts=np.asarray(g["n_lidar"]),
                num_radar_pts=np.zeros(len(g["cls"]), int))


def grid(dec, gt, jobs):
    """{token: (300, 23)} → τ 격자 표."""
    SC.CLASSES = list(SN2.MN.CLASSES); SC.T.DET = list(SN2.MN.CLASSES)
    SC.G["items"] = [(pseudo_info(t, gt[t]), {f"{x:.2f}": SC.head_objs(T2.to_dict(dec[t]), x) for x in SC.TAU_GRID}) for t in sorted(dec)]
    with Pool(jobs) as p:
        R = [r for _, r in p.imap_unordered(SC._gt_only, range(len(dec)), chunksize=8)]
    rows = []
    for x in SC.TAU_GRID:
        a = np.array([r[f"{x:.2f}"] for r in R]).sum(0); P, Rc = a[1] / max(a[0], 1), a[1] / max(a[2], 1)
        rows.append(dict(tau=x, P=float(P), R=float(Rc), F1=float(2 * P * Rc / max(P + Rc, 1e-9)), per_frame=float(a[0] / len(R))))
    return rows


def main():
    import torch
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--fold", choices=["A", "B"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=16)
    a = ap.parse_args()
    toks = [json.loads(x)["token"] for f in glob.glob(os.path.join(a.root, "_index", f"teacher_{a.fold}.holdout.shard*.jsonl")) for x in open(f)]
    want = {r["token"] for r in SN2.read_fold(a.fold, "holdout")}
    if len(toks) != len(want) or set(toks) != want:
        raise SystemExit(f"보류 표본 불일치: 색인 {len(toks)} / 보류 {len(want)}")
    dec = {t: torch.load(os.path.join(a.root, "reghead", f"{t}.pt"), map_location="cpu", weights_only=True)["decoded"].numpy() for t in toks}
    rows = grid(dec, SN2.SHN.head_gt(), a.jobs); best = max(rows, key=lambda r: r["F1"])
    os.makedirs(a.out, exist_ok=True)
    json.dump(dict(tag=f"v4HS2_navsim_{a.fold}", rule="F1@2m 최대(보류 로그)", tau=best["tau"], best=best, grid=rows, n_frames=len(toks)),
              open(os.path.join(a.out, f"tau_v4HS2_{a.fold}.json"), "w"), indent=1, ensure_ascii=False)
    print(f"DONE τ_{a.fold} = {best}", flush=True)


if __name__ == "__main__":
    main()
