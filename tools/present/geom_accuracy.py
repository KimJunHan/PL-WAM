# 신규(2026-12-16): 논문 표 tab:vlm_vs_sensor·슬라이드 27(a) 의 두 열(기하정보 비전-언어 모델, 카메라 장면 모듈). CPU, 추론 없음.
"""PYTHONPATH=. python tools/present/geom_accuracy.py --cache data/nuscenes/laq_cache_v4hs2 --tau_dir results/teacher_v4hs2/tau --results <results.pkl> --out x.json
규칙(논문 표 설명 그대로): 정답 = 10 클래스·점 1 개 이상·50 m 이내, 같은 클래스 조감도 중심 2 m 탐욕 짝. 거리·속도 오차는 두 모델이 모두 맞춘 물체(공통 짝)에서 정답 대비.
문턱: 비전-언어 모델 = 학습 쪽 보류 장면에서 고른 폴드별 τ(파이프라인 값), 장면 모듈 = 프레임당 검출 수가 비전-언어 모델과 같아지는 점수(정답을 쓰지 않고 정함).
  참고로 장면 모듈 0.35 고정 문턱의 값도 scene_035 로 함께 낸다. 거리 = 예측 중심의 hypot(x, y)(두 모델 같은 정의), 비전-언어 모델의 거리 헤드 값은 dist_head."""
import argparse
import glob
import json
import os
import pickle
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, "."); sys.path.insert(0, "tools/present"); sys.path.insert(0, "tools/ablation_teacher_2fold"); sys.path.insert(0, "tools/teacher_geometry_sensors")
CL = ["car", "truck", "construction_vehicle", "bus", "trailer", "barrier", "motorcycle", "bicycle", "pedestrian", "traffic_cone"]
BINS = [(0, 10), (10, 20), (20, 30), (30, 50.001)]
G = {}


def vlm(tok):
    import torch
    torch.set_num_threads(1)
    d = torch.load(os.path.join(G["cache"], "reghead", tok + ".pt"), map_location="cpu", weights_only=True)["decoded"].numpy()
    return d[(d[:, 0] >= G["tau"][G["teacher"][tok]]) & (np.hypot(d[:, 2], d[:, 3]) <= 54)]


def nvlm(k):
    return len(vlm(G["infos"][k]["token"]))


def one(k):
    from exist_geom import greedy_cls
    x = G["infos"][k]; tok = x["token"]; p, nm, vel, sc = G["sm"][k]; q = sc >= G["thr"]; sm = (p[q], [c for c, z in zip(nm, q) if z], vel[q])
    d = vlm(tok)
    src = dict(vlm=(d[:, 2:4], [CL[int(c)] for c in d[:, 1]], d[:, 12:14]), scene=sm); head = d[:, 9]
    b, n, v = np.asarray(x["gt_boxes"], float), np.asarray(x["gt_names"]), np.asarray(x["gt_velocity"], float)
    r = np.hypot(b[:, 0], b[:, 1]) if len(b) else np.zeros(0)
    c = np.where(np.isin(n, CL) & ((np.asarray(x["num_lidar_pts"]) + np.asarray(x["num_radar_pts"])) >= 1) & (r <= 50))[0] if len(b) else np.zeros(0, int)
    P = {s: {j: i for i, j in greedy_cls(np.asarray(p, float).reshape(-1, 2), nm, b[c, :2] if len(c) else np.zeros((0, 2)), n[c] if len(c) else n[:0], 2.0).items()} for s, (p, nm, _) in src.items()}
    rows = []
    for j in set(P["vlm"]) & set(P["scene"]):
        g = c[j]; e = []
        for s in ("vlm", "scene"):
            p, _, vel = src[s]; i = P[s][j]
            e += [abs(np.hypot(*p[i]) - r[g]), np.linalg.norm(vel[i] - v[g]) if np.isfinite(v[g]).all() else np.nan]
        e.append(abs(head[P["vlm"][j]] - r[g]))
        rows.append([r[g], np.hypot(*v[g]) if np.isfinite(v[g]).all() else np.nan] + e)
    return x["scene_token"], len(c), {s: (len(src[s][1]), len(P[s])) for s in src}, np.asarray(rows, float).reshape(-1, 7)


def main():
    ap = argparse.ArgumentParser()
    for k in ("cache", "tau_dir", "results", "out"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--infos", default="data/infos/nuscenes_infos_val.pkl"); ap.add_argument("--jobs", type=int, default=32); a = ap.parse_args()
    from render_nusc_plwam import load
    infos = pickle.load(open(a.infos, "rb"))["infos"]; R = load(a.results); assert len(R) == len(infos)
    sm = []
    for r in R:
        o = r["img_bbox"]; z = np.asarray(o["scores_3d"], float); b = np.asarray(o["boxes_3d"], float); q = np.hypot(b[:, 0], b[:, 1]) <= 54
        sm.append((b[q, :2], [CL[int(c)] for c in np.asarray(o["labels_3d"])[q]], b[q, 7:9], z[q]))
    te = {}
    for f in sorted(glob.glob(os.path.join(a.cache, "_index", "teacher_*.jsonl"))):
        for ln in open(f):
            if ln.strip():
                e = json.loads(ln); te[e["token"]] = e["teacher"]
    tau = {f: float(json.load(open(os.path.join(a.tau_dir, f"tau_v4HS2_{f}.json")))["tau"]) for f in "AB"}
    G.update(infos=infos, sm=sm, cache=a.cache, teacher=te, tau=tau)
    with Pool(a.jobs) as p:
        nv = sum(p.map(nvlm, range(len(infos)), chunksize=16))
    allz = np.sort(np.concatenate([x[3] for x in sm]))[::-1]; same = float(allz[min(nv, len(allz)) - 1])
    out = dict(tau=tau, n_frames=len(infos), thr_same_count=same, models={})
    for tag, th in (("scene", same), ("scene_035", 0.35)):
        G["thr"] = th
        with Pool(a.jobs) as p:
            o = p.map(one, range(len(infos)), chunksize=16)
        E = np.concatenate([x[3] for x in o]); ng = sum(x[1] for x in o); mv = E[:, 1] >= 0.5; st = E[:, 1] < 0.5; f = lambda q: float(np.nanmean(q)) if len(q) else None
        for s, c, name in (("vlm", 2, "vlm" if tag == "scene" else "vlm_pair035"), ("scene", 4, tag)):
            np_, tp = sum(x[2][s][0] for x in o), sum(x[2][s][1] for x in o)
            out["models"][name] = dict(thr=tau if s == "vlm" else th, n_gt=ng, n_common=len(E), recall=tp / ng, precision=tp / max(np_, 1), per_frame=np_ / len(o), dist_all=f(E[:, c]),
                                       dist_bins={f"{l}-{int(h)}": f(E[(E[:, 0] >= l) & (E[:, 0] < h), c]) for l, h in BINS}, vel_all=f(E[:, c + 1]), vel_moving=f(E[mv, c + 1]), vel_static=f(E[st, c + 1]),
                                       dist_head=f(E[:, 6]) if s == "vlm" else None)
            print(name, json.dumps(out["models"][name]))
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
