# 신규(2026-12-15): B2D 교사 기하 npz — reghead decoded 에서(CPU). 규칙 = nuScenes·NAVSIM 현재 모델과 같다:
#   그 fold 교사의 보류 τ 이상인 쿼리 중 점수 상위 8 개, 1/2/3 s 변위 = 머리 속도 × t(등속), 이동 = 속력 ≥ 0.5 m/s, TTC 미상(4), 지도 없음(mp[0] = 0, 학습형 지도 사전이 맡음).
#   좌표: decoded = B2D 라이다(x 오른쪽, y 전방) → ego_flu(x 전방, y 왼쪽): x_e = y, y_e = −x, yaw_e = yaw − 90°. 클래스 9 → 7 칸 = tools/b2d/ggs 와 같은 표.
#   출력 = 디코더 _B2DTeacherMixin 형식: tokens, teacher, part, obj (n,8,16), mp (n,17), cls_b2d (n,8), obj_score, kf_lidar2world (n,4,4), meta.
#   사용: PYTHONPATH=. python tools/b2d_v4hs2/build_geom.py --cache_root data/bench2drive/laq_cache_v4hs2 --tau_dir results/teacher_v4hs2_b2d/tau --out <dir>/teacher_geom_b2d.npz
import argparse
import glob
import json
import math
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "tools/b2d/ggs"))
COLS = ["score", "cls", "x", "y", "z", "l", "w", "h", "yaw", "r_c", "r_near", "r_c_scale", "vx", "vy", "speed",
        "v_rad", "v_scale", "d1x", "d1y", "d2x", "d2y", "d3x", "d3y"]
CLASSES = ["car", "van", "truck", "bicycle", "traffic_sign", "traffic_cone", "traffic_light", "pedestrian", "others"]
TO7 = [0, 0, 0, 2, 5, 3, 4, 1, 6]                  # = build_teacher_geom_b2d.B2D_TO_7(main·시험이 대조)
CI = {c: i for i, c in enumerate(COLS)}
MOVE_TH, TOPK = 0.5, 8
_G = {}


def rows(dec, tau):
    """decoded (300, 23) 라이다 프레임 → obj (8, 16) ego_flu, score (8,), cls9 (8,). 폐쇄루프 에이전트도 이 함수를 쓴다."""
    dec = np.asarray(dec, np.float32)
    if dec.shape != (300, 23) or not np.isfinite(dec).all():
        raise RuntimeError(f"decoded 이상 {dec.shape}")
    s = dec[:, 0]; idx = np.where(s >= tau)[0]
    idx = idx[np.argsort(-s[idx], kind="stable")][:TOPK]
    o = np.zeros((TOPK, 16), np.float32); o[:, 6] = np.nan; o[:, 8:15] = np.nan; o[:, 15] = 4
    sc = np.zeros(TOPK, np.float32); c9 = np.full(TOPK, -1, np.int8)
    for k, q in enumerate(idx):
        d = dec[q]; c = int(round(float(d[1])))
        if not 0 <= c < len(CLASSES):
            raise RuntimeError(f"클래스 {c}")
        vx, vy = float(d[CI["vy"]]), -float(d[CI["vx"]]); sp = math.hypot(vx, vy)
        yaw = float(d[CI["yaw"]]) - math.pi / 2; yaw = math.atan2(math.sin(yaw), math.cos(yaw))
        o[k] = [1, TO7[c], d[CI["y"]], -d[CI["x"]], d[CI["l"]], d[CI["w"]], yaw, float(sp >= MOVE_TH), sp, vx, vy, 2 * vx, 2 * vy, 3 * vx, 3 * vy, 4]
        sc[k] = s[q]; c9[k] = c
    return o, sc, c9


def empty_map():
    m = np.full(17, np.nan, np.float32); m[0] = 0.0
    return m


def load_tau(tau_dir):
    out = {}
    for T in "AB":
        d = json.load(open(os.path.join(tau_dir, f"tau_v4HS2_{T}.json")))
        if d["tag"] != f"v4HS2_b2d_{T}":
            raise SystemExit(f"τ 파일이 B2D fold {T} 것이 아니다: {d['tag']}")
        out[T] = float(d["tau"])
    return out


def check_meta(m):
    if m["decoded_cols"] != COLS or m["head_classes"] != CLASSES or m["teacher_version"] != "v4HS2" or m["dataset"] != "bench2drive":
        raise SystemExit(f"reghead _meta 불일치 {m.get('decoded_cols')} {m.get('head_classes')} {m.get('teacher_version')} {m.get('dataset')}")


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
    ap.add_argument("--cache_root", required=True); ap.add_argument("--tau_dir", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=24); ap.add_argument("--only_index", action="store_true", help="시험 전용: 모든 프레임을 덮는지 검사하지 않음")
    a = ap.parse_args(); t0 = time.time()
    import build_teacher_geom_b2d as G
    from tools.b2d_v4hs2 import plugin_base
    if [G.B2D_TO_7[c] for c in CLASSES] != TO7 or list(G.B.DET_CLASSES) != CLASSES:
        raise SystemExit("클래스 표가 tools/b2d/ggs 와 다르다")
    check_meta(json.load(open(os.path.join(a.cache_root, "reghead/_meta.json"))))
    tau = load_tau(a.tau_dir)
    rec = {}
    for p in sorted(glob.glob(os.path.join(a.cache_root, "_index", "teacher_[AB].jsonl"))):
        T = os.path.basename(p)[8]
        for ln in open(p):
            e = json.loads(ln)
            if e["token"] in rec or e["teacher"] != T or (T == "A") != e["part"].endswith(".B"):
                raise SystemExit(f"색인 중복·교차 적합 위반 {e['token']} {T} {e['part']}")
            rec[e["token"]] = (T, e["part"])
    if not rec:
        raise SystemExit("색인이 비었다")
    infos, key = G.load_infos()
    toks = sorted(rec); n = len(toks)
    L2W = np.zeros((n, 4, 4), np.float64); kfs = {}
    for i, t in enumerate(toks):
        clip, kf = t.rsplit("/", 1)
        if (clip, int(kf)) not in key:
            raise SystemExit(f"info 에 없는 token {t}")
        sp, j = key[(clip, int(kf))]
        if sp != rec[t][1].split(".")[0]:
            raise SystemExit(f"{t}: 분할 {sp} != 색인 {rec[t][1]}")
        L2W[i] = np.linalg.inv(infos[sp][j]["sensors"]["LIDAR_TOP"]["world2lidar"])
        kfs.setdefault(clip, []).append(int(kf))
    kfs = {c: sorted(v) for c, v in kfs.items()}
    kff = plugin_base("models.encoder.vl_tokens_cache.loading_b2d").b2d_keyframe_for
    miss = [k for k in key if kff(kfs.get(k[0], []), k[1]) is None]
    if miss and not a.only_index:
        raise SystemExit(f"키프레임이 없는 학생 프레임 {len(miss)} / {len(key)}, 예 {miss[:3]}")
    OBJ = np.zeros((n, TOPK, 16), np.float32); SC = np.zeros((n, TOPK), np.float32); C9 = np.zeros((n, TOPK), np.int8)
    MP = np.tile(empty_map(), (n, 1))
    del infos
    with Pool(a.jobs, initializer=_init, initargs=(a.cache_root,)) as P:
        for i, r in enumerate(P.imap(_job, [(t, tau[rec[t][0]]) for t in toks], chunksize=64)):
            OBJ[i], SC[i], C9[i] = r
    v = OBJ[..., 0] > 0.5
    st = dict(n=n, frames=len(key), frames_without_keyframe=len(miss), tau=tau, n_obj_mean=float(v.sum(1).mean()), n_obj0=int((v.sum(1) == 0).sum()),
              cls9_hist=np.bincount(C9[v].astype(int), minlength=9).tolist(), seconds=round(time.time() - t0, 1))
    meta = dict(source=f"{a.cache_root}/reghead decoded", map="없음(학습형 지도 사전)", frame="ego_flu, 원점 = 라이다", rule="τ 이상 상위 8, 등속 변위", **st)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    np.savez_compressed(a.out + ".tmp.npz", tokens=np.array(toks), teacher=np.array([rec[t][0] for t in toks]), part=np.array([rec[t][1] for t in toks]),
                        obj=OBJ, mp=MP, cls_b2d=C9, obj_score=SC, kf_lidar2world=L2W, meta=json.dumps(meta, ensure_ascii=False))
    os.replace(a.out + ".tmp.npz", a.out); json.dump(st, open(a.out[:-4] + "_stats.json", "w"), indent=1, ensure_ascii=False)
    print(json.dumps(st, ensure_ascii=False), "\nGEOM_DONE", flush=True)


if __name__ == "__main__":
    main()
