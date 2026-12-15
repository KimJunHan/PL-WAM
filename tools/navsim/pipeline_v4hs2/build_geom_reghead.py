# 신규(2026-12-15): NAVSIM 교사 기하 npz — reghead decoded 에서(CPU). tools/c2_final_v4h/geom/build_geom_reghead.py(nuScenes)와 같은 규칙:
#   그 fold 교사의 보류 τ 이상인 쿼리 중 점수 상위 8 개, 1/2/3 s 변위 = 머리 속도 × t(등속), 이동 = 속력 ≥ 0.5 m/s, TTC 미상(4), 지도 없음(mp[0] = 0 —
#   지도 사전은 디코더의 학습형 지도 사전이 맡는다). 교차 적합(교사 A ↔ part *.B) 위반·누락·비유한은 멈춤.
#   좌표: decoded 는 NAVSIM 교사 프레임(x 오른쪽, y 전방) → 학생(= ego, x 전방, y 왼쪽): x = y_t, y = −x_t, yaw = yaw_t − 90°, 속도·변위도 같은 회전.
#   출력 npz(디코더 navsim_teacher_field 형식): tokens, teacher, part, obj (n, 8, 16), mp (n, 17), obj_score, meta.
#   사용: PYTHONPATH=. python tools/navsim/pipeline_v4hs2/build_geom_reghead.py --cache_root data/navsim/laq_cache_v4hs2 --split navtrain \
#           --pkl data/infos/navsim_20261019/navsim_navtrain.pkl --tau_dir results/teacher_v4hs2_navsim/tau --out <dir>/teacher_geom_navtrain.npz
import argparse
import glob
import json
import math
import os
import pickle
import time
from multiprocessing import Pool

import numpy as np

COLS = ["score", "cls", "x", "y", "z", "l", "w", "h", "yaw", "r_c", "r_near", "r_c_scale", "vx", "vy", "speed",
        "v_rad", "v_scale", "d1x", "d1y", "d2x", "d2y", "d3x", "d3y"]      # = reghead/_meta.json decoded_cols(검사)
CLASSES = ["car", "pedestrian", "bicycle", "traffic_cone", "barrier", "czone_sign", "generic_object"]
CI = {c: i for i, c in enumerate(COLS)}
MOVE_TH = 0.5
_G = {}


def rows(dec, tau):
    """decoded (300, 23) 교사 프레임 → obj (8, 16) ego, score (8,)."""
    if dec.shape != (300, 23) or not np.isfinite(dec).all():
        raise RuntimeError(f"decoded 이상 {dec.shape}")
    s = dec[:, 0]; idx = np.where(s >= tau)[0]
    idx = idx[np.argsort(-s[idx], kind="stable")][:8]
    o = np.zeros((8, 16), np.float32); o[:, 6] = np.nan; o[:, 8:15] = np.nan; o[:, 15] = 4
    sc = np.zeros(8, np.float32)
    for k, q in enumerate(idx):
        d = dec[q]; c = int(round(float(d[1])))
        if not 0 <= c < 7:
            raise RuntimeError(f"클래스 {c}")
        vx, vy = float(d[CI["vy"]]), -float(d[CI["vx"]]); sp = math.hypot(vx, vy)
        yaw = float(d[CI["yaw"]]) - math.pi / 2; yaw = math.atan2(math.sin(yaw), math.cos(yaw))
        o[k] = [1, c, d[CI["y"]], -d[CI["x"]], d[CI["l"]], d[CI["w"]], yaw, float(sp >= MOVE_TH), sp, vx, vy, 2 * vx, 2 * vy, 3 * vx, 3 * vy, 4]
        sc[k] = s[q]
    return o, sc


def _job(x):
    import torch
    t, tau = x
    p = os.path.join(_G["root"], "reghead", t + ".pt")
    try:
        return rows(torch.load(p, map_location="cpu", weights_only=True)["decoded"].float().numpy(), tau)
    except Exception as e:
        raise RuntimeError(f"{p}: {e}")


def _init(root):
    import torch
    torch.set_num_threads(1); _G["root"] = root


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache_root", required=True); ap.add_argument("--split", required=True, choices=["navtrain", "navtest", "navhard"])
    ap.add_argument("--pkl", required=True); ap.add_argument("--tau_dir", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=24); ap.add_argument("--only_index", action="store_true", help="시험 전용: 색인에 있는 token 만")
    a = ap.parse_args(); t0 = time.time()
    m = json.load(open(os.path.join(a.cache_root, "reghead/_meta.json")))
    if m["decoded_cols"] != COLS or m["head_classes"] != CLASSES or m["teacher_version"] != "v4HS2":
        raise SystemExit(f"reghead _meta 불일치 {m.get('decoded_cols')} {m.get('head_classes')} {m.get('teacher_version')}")
    tau = {T: float(json.load(open(os.path.join(a.tau_dir, f"tau_v4HS2_{T}.json")))["tau"]) for T in "AB"}
    want = {i["token"] for i in pickle.load(open(a.pkl, "rb"))["infos"]}     # 프로젝트 자체 info pkl(신뢰 자료)
    rec = {}
    for T in "AB":
        p = os.path.join(a.cache_root, "_index", f"teacher_{T}.jsonl")
        for ln in open(p):
            e = json.loads(ln)
            if e["split"] != a.split:
                continue
            if e["token"] in rec or e["teacher"] != T or (T == "A") != e["part"].endswith(".B"):
                raise SystemExit(f"색인 중복·교차 적합 위반 {e['token']} {T} {e['part']}")
            rec[e["token"]] = (T, e["part"])
    if a.only_index:
        want &= set(rec)
    miss = want - set(rec)
    if miss or not want:
        raise SystemExit(f"{a.split}: 캐시 색인에 없는 token {len(miss)} / {len(want)}, 예 {sorted(miss)[:3]}")
    toks = sorted(want); n = len(toks)
    OBJ = np.zeros((n, 8, 16), np.float32); SC = np.zeros((n, 8), np.float32); MP = np.full((n, 17), np.nan, np.float32); MP[:, 0] = 0.0
    with Pool(a.jobs, initializer=_init, initargs=(a.cache_root,)) as P:
        for i, (o, s) in enumerate(P.imap(_job, [(t, tau[rec[t][0]]) for t in toks], chunksize=64)):
            OBJ[i], SC[i] = o, s
            if i % 20000 == 0:
                print(f"{i}/{n} ({time.time() - t0:.0f}s)", flush=True)
    v = OBJ[..., 0] > 0.5
    st = dict(split=a.split, n=n, tau=tau, n_obj_mean=float(v.sum(1).mean()), n_obj0=int((v.sum(1) == 0).sum()),
              cls_hist=np.bincount(OBJ[v][:, 1].astype(int), minlength=7).tolist(), seconds=time.time() - t0)
    meta = dict(source=f"{a.cache_root}/reghead decoded", map="없음(학습형 지도 사전)", frame="ego x 전방 y 왼쪽", rule="τ 이상 상위 8, 등속 변위", **st)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    np.savez_compressed(a.out + ".tmp.npz", tokens=np.array(toks), teacher=np.array([rec[t][0] for t in toks]), part=np.array([rec[t][1] for t in toks]),
                        obj=OBJ, mp=MP, obj_score=SC, meta=json.dumps(meta, ensure_ascii=False))
    os.replace(a.out + ".tmp.npz", a.out); json.dump(st, open(a.out[:-4] + "_stats.json", "w"), indent=1, ensure_ascii=False)
    print(json.dumps(st, ensure_ascii=False), "\nGEOM_DONE", flush=True)


if __name__ == "__main__":
    main()
