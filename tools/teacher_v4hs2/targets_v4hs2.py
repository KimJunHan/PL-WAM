# 수정(2026-12-14): 교사 v4HS2 복구 — 새 파일(원본 미백업). 논문 "센서 감독(학습 전용)" (i)–(iv) 와 설계 결함 4·5 의 수정 기준으로 재작성.
#   측정·투영·레이더 색인 함수는 v4HS 생성기(tools/teacher_v4hs/sensor_targets_v4hs.py)를 무수정 import 해서 쓴다.
"""v4HS2 센서 정답(CPU). 센서는 교사 SFT 감독 정답으로만 쓰고 어떤 모델의 입력도 아니다.

v4HS 대비 바뀐 점
  * Depth Anything V2 정답을 LiDAR 점이 없는 칸에만 두던 규칙(정답 닿은 토큰 0.027) → 하늘이 아닌 모든 칸. LiDAR 칸에서는 LiDAR 가 주(가중 1),
    DA 는 보조(가중 0.3)로 둘 다 둔다. 하늘 아님 = 같은 열에서 LiDAR 가 닿은 가장 위 칸보다 아래 ∧ 척도 전 DA 칸 중앙값 < 60 m ∧ 척도 뒤 ≤ 60 m.
    논문 보고 비율: 정답 닿은 토큰 0.737, LiDAR 정답 토큰 0.721(학습 분할 28,130 표본).
  * 그래서 LiDAR 와 DA 를 따로 저장: tok_train_{hist,dmin,dmed}(LiDAR), tok_train_{da_dmin,da_dmed}, tok_train_src(비트 0 = LiDAR, 비트 1 = DA), tok_train_vr(레이더).
  * 이전 프레임(t−1.0 s)도 감독한다(결함 5). nuScenes 키프레임은 2 Hz 이므로 t−1.0 s 프레임은 같은 장면 두 키프레임 앞 표본이고 그 표본도
    학습 분할 행이다 → 따로 만들지 않고 행 색인으로 찾는다(frame_meta 의 front_path; sft_v4hs2 가 레코드 cams_past 경로로 행을 찾는다).
  * frame_meta_{train,val}.pkl: {token: dict(front_path, l2g=(R,t), calib, scene, ts)} — 회귀 머리 투영 표집 보정값과 이전 프레임의 자차 운동 보정(prev_calib).
  * --denoms: fold 학습 표본(sft_common.fold_select)당 평균 정답 수 N̄·N̄_L·N̄_R → denoms_fold{A,B}.json(loss_v4hs2b.load_denoms).
레이더 토큰 정답과 물체 정답 규칙은 v4HS 와 같다(키프레임 + 0.25 s 과거 스윕, 0.25/0.75/1.25 m 기둥; r^L = 상자 안 비지면 LiDAR 점 ≥ 3 의
조감도 거리 5 백분위, v^R = 상자(여유 0.5 m) 안 레이더 시선 속도 중앙값).
사용:
  python tools/teacher_v4hs2/targets_v4hs2.py --meta                 # frame_meta_{train,val}.pkl
  python tools/teacher_v4hs2/targets_v4hs2.py [--limit n] [--jobs 64]  # 토큰·물체 정답(DA 는 tools/teacher_v4hs/da_depth_v4hs.py 산출 재사용)
  python tools/teacher_v4hs2/targets_v4hs2.py --denoms"""
import argparse
import json
import os
import pickle
import sys
import time
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
for p in ("tools/teacher_geometry_sensors", "tools/teacher_v4h", "tools/teacher_v4hs", "tools/vla_teacher"):
    sys.path.insert(0, os.path.join(ROOT, p))
import sensor_targets_v4hs as ST  # noqa: E402
import tg_common as T  # noqa: E402

OUT = os.path.join(ROOT, "data/vla_teacher/v4hs2")
V4HS_DIR = os.path.join(ROOT, "data/vla_teacher/v4hs")
CAMS, GH, GW, NB, NTOK = ST.CAMS, ST.GH, ST.GW, ST.NB, ST.NTOK
SRC_LIDAR, SRC_DA = 1, 2
G = {}


def _init(state):
    G.update(state)
    ST.G.update(state)
    os.environ.setdefault("OMP_NUM_THREADS", "1")


def da_cells(d, z, u, v, has):
    """한 영상의 DA 정답. d (112, 224) 척도 전 DA, (z, u, v) = 그 영상의 LiDAR 투영, has (512,) LiDAR 칸.
    반환 (dmin, dmed, use, scale) — 척도는 2–60 m LiDAR 점 ≥ 100 개일 때만(아니면 use 전부 False)."""
    r_ = np.floor(v * ST.DA_H / ST.SRC_H).astype(int).clip(0, ST.DA_H - 1)
    c_ = np.floor(u * ST.DA_W / ST.SRC_W).astype(int).clip(0, ST.DA_W - 1)
    m = (z >= 2) & (z <= 60)
    n = GH * GW
    if m.sum() < 100:
        return np.full(n, np.nan), np.full(n, np.nan), np.zeros(n, bool), None
    s = float(np.median(z[m] / np.maximum(d[r_[m], c_[m]], 1e-3)))
    blk = (d * s).reshape(GH, 7, GW, 7).transpose(0, 2, 1, 3).reshape(n, 49)
    _, mn, md, _ = ST.hist_rows(np.repeat(np.arange(n), 49), blk.reshape(-1), n)
    hg = has.reshape(GH, GW)
    top = np.where(hg.any(0), hg.argmax(0), GH)
    below = (np.arange(GH)[:, None] >= top[None, :]).reshape(-1)
    use = below & (md / s < ST.DA_SKY) & (md <= ST.D_HI)          # 수정(2026-12-14): v4HS2 — LiDAR 칸에도 둔다(~has 조건 제거)
    return mn, md, use, s


def _sample(i):
    info = G["infos"][i]; tok = info["token"]
    kp, pts = ST.load_lidar(info, 0)                                # 키프레임 LIDAR_TOP 만(논문 (i))
    body = (np.abs(pts[:, 0]) < ST.EGO_BOX[0]) & (np.abs(pts[:, 1]) < ST.EGO_BOX[1])
    pts_c = pts[~body]
    rr = np.hypot(kp[:, 0], kp[:, 1])
    gsel = (rr > 3) & (rr < 20) & (kp[:, 2] < -1.0)
    zg = float(np.median(kp[gsel, 2])) if gsel.sum() > 50 else -1.84
    hist = np.zeros((NTOK, NB), np.float32); dmin = np.full(NTOK, np.nan, np.float32); dmed = np.full(NTOK, np.nan, np.float32)
    da_min = np.full(NTOK, np.nan, np.float32); da_med = np.full(NTOK, np.nan, np.float32)
    src = np.zeros(NTOK, np.uint8); vr_t = np.full(NTOK, np.nan, np.float32)
    st = dict(da_used=0, lidar_tok=0, da_tok=0, any_tok=0, radar_tok=0)
    da = G["da"][G["da_row"][tok]] if G["da"] is not None else None
    rp, rv, ro = ST.radar_points(G["radar"][tok], key_only=False)
    for ci, cam in enumerate(CAMS):
        sl = slice(ci * GH * GW, (ci + 1) * GH * GW)
        idx, u, v, z = ST.project(info, cam, pts_c)
        Hh, mn, md, cnt = ST.hist_rows(ST.tok_of(u, v), z, GH * GW)
        has = cnt >= 1
        hist[sl][has] = Hh[has]; dmin[sl][has] = mn[has]; dmed[sl][has] = md[has]; src[sl][has] |= SRC_LIDAR
        if da is not None:
            mn2, md2, use, s = da_cells(da[ci].astype(np.float64), z, u, v, has)
            if s is not None:
                st["da_used"] += 1
                da_min[sl][use] = mn2[use]; da_med[sl][use] = md2[use]; src[sl][use] |= SRC_DA
        if len(rp):
            pil = np.concatenate([np.concatenate([rp, np.full((len(rp), 1), zg + h)], 1) for h in ST.PILLAR], 0)
            pid = np.tile(np.arange(len(rp)), len(ST.PILLAR))
            idx2, u2, v2, z2 = ST.project(info, cam, pil)
            if len(idx2):
                tk2 = ST.tok_of(u2, v2)
                o = np.lexsort((z2, tk2))
                first = np.ones(len(o), bool); first[1:] = tk2[o][1:] != tk2[o][:-1]
                sel = o[first]
                j = pid[idx2[sel]]
                dd = rp[j] - ro[j]; uu = dd / np.maximum(np.linalg.norm(dd, axis=1, keepdims=True), 1e-6)
                vr_t[sl][tk2[sel]] = (rv[j] * uu).sum(1)
                st["radar_tok"] += int(len(sel))
    st["lidar_tok"] = int((src & SRC_LIDAR).astype(bool).sum()); st["da_tok"] = int((src & SRC_DA).astype(bool).sum())
    st["any_tok"] = int((src > 0).sum())
    # 물체 정답(v4HS 와 같은 규칙, 키프레임 스윕만)
    g = G["head_gt"][tok]
    ng = kp[kp[:, 2] > zg + 0.3]
    kp_r, kv_r, ko_r = ST.radar_points(G["radar"][tok], key_only=True)
    n = len(g["cls"])
    rL = np.full(n, np.nan, np.float32); vR = np.full(n, np.nan, np.float32)
    for j in range(n):
        b = np.asarray(g["box"][j], np.float64)
        m = T.inbox_mask(ng, b, pad=0.0, use_z=True)
        if m.sum() >= 3:
            q = ng[m, :2]; rL[j] = np.percentile(np.hypot(q[:, 0], q[:, 1]), 5)
        if len(kp_r):
            mr = T.inbox_mask(np.concatenate([kp_r, np.zeros((len(kp_r), 1))], 1), b, pad=T.RADAR_PAD, use_z=False)
            if mr.sum():
                dd = kp_r[mr] - ko_r[mr]; uu = dd / np.linalg.norm(dd, axis=1, keepdims=True)
                vR[j] = float(np.median((kv_r[mr] * uu).sum(1)))
    M = G["mm"]
    M["hist"][i] = hist.astype(np.float16); M["dmin"][i] = dmin.astype(np.float16); M["dmed"][i] = dmed.astype(np.float16)
    M["da_dmin"][i] = da_min.astype(np.float16); M["da_dmed"][i] = da_med.astype(np.float16)
    M["src"][i] = src; M["vr"][i] = vr_t.astype(np.float16)
    return i, tok, dict(r_L_near=rL, vr_radar=vR), st


def frame_meta(split):
    """{token: dict(front_path, l2g=(R, t), calib)}: 투영 표집 보정값과 이전 프레임 자차 운동 보정용."""
    infos = pickle.load(open(os.path.join(ROOT, f"data/infos/nuscenes_infos_{split}.pkl"), "rb"))["infos"]   # 프로젝트 자체 생성(신뢰 출처)
    out = {}
    for info in infos:
        R, t = T.lidar2global(info)
        calib = {c: (np.asarray(info["cams"][c]["sensor2lidar_rotation"], np.float32),
                     np.asarray(info["cams"][c]["sensor2lidar_translation"], np.float32),
                     np.asarray(info["cams"][c]["cam_intrinsic"], np.float32)) for c in CAMS}
        out[info["token"]] = dict(front_path=info["cams"]["CAM_FRONT"]["data_path"], l2g=(R.astype(np.float64), t.astype(np.float64)),
                                  calib=calib, scene=info["scene_token"], ts=int(info["timestamp"]))  # 수정(2026-12-14): 실제 과거 간격 dt 용 시각(µs)
    return out


def prev_calib(meta_prev, meta_cur):
    """이전 프레임 카메라 보정값을 현재 라이다 좌표로: p_cur = R_cᵀ (R_p (R_s2l p_cam + t_s2l) + t_p − t_c)."""
    Rc, tc = meta_cur["l2g"]; Rp, tp = meta_prev["l2g"]
    out = {}
    for c, (R, t, K) in meta_prev["calib"].items():
        R = np.asarray(R, np.float64); t = np.asarray(t, np.float64)
        out[c] = ((Rc.T @ Rp @ R).astype(np.float32), (Rc.T @ (Rp @ t + tp - tc)).astype(np.float32), np.asarray(K, np.float32))
    return out


def compute_denoms(tgt_dir):
    import sft_common as S
    head_gt = pickle.load(open(os.path.join(ROOT, "data/vla_teacher/v4h/head_gt_train.pkl"), "rb"))    # 프로젝트 자체 생성(신뢰 출처)
    obj = pickle.load(open(os.path.join(tgt_dir, "obj_train.pkl"), "rb"))                               # 이 스크립트 산출(신뢰 출처)
    recs = [dict(token=t, scene_token=g["scene"]) for t, g in head_gt.items()]
    for f in ("A", "B"):
        tr = S.fold_select(recs, f, os.path.join(ROOT, S.FOLD_FILE))[0]
        toks = [r["token"] for r in tr]
        d = dict(fold=f, n_samples=len(toks), gt=float(np.mean([len(head_gt[t]["cls"]) for t in toks])),
                 L=float(np.mean([np.isfinite(obj[t]["r_L_near"]).sum() for t in toks])),
                 R=float(np.mean([np.isfinite(obj[t]["vr_radar"]).sum() for t in toks])))
        json.dump(d, open(os.path.join(tgt_dir, f"denoms_fold{f}.json"), "w"), indent=1)
        print(json.dumps(d), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=64)
    ap.add_argument("--da", default=os.path.join(V4HS_DIR, "da_train_f16.npy"), help="tools/teacher_v4hs/da_depth_v4hs.py 산출")
    ap.add_argument("--no_da", action="store_true")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--meta", action="store_true", help="frame_meta_{train,val}.pkl 만")
    ap.add_argument("--denoms", action="store_true", help="denoms_fold{A,B}.json 만(obj_train.pkl 필요)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.meta:
        for sp in ("train", "val"):
            pickle.dump(frame_meta(sp), open(os.path.join(a.out, f"frame_meta_{sp}.pkl"), "wb"), protocol=4)
            print("frame_meta", sp, flush=True)
        return
    if a.denoms:
        compute_denoms(a.out)
        return
    t0 = time.time()
    infos = pickle.load(open(os.path.join(ROOT, "data/infos/nuscenes_infos_train.pkl"), "rb"))["infos"]   # 프로젝트 자체 생성(신뢰 출처)
    head_gt = pickle.load(open(os.path.join(ROOT, "data/vla_teacher/v4h/head_gt_train.pkl"), "rb"))      # 프로젝트 자체 생성(신뢰 출처)
    if a.limit:
        infos = infos[:a.limit]
    N = len(infos)
    radar = ST.build_radar_index(infos)
    print(f"레이더 색인 {N} 표본 {time.time() - t0:.0f}s", flush=True)
    da, da_row = None, {}
    if not a.no_da:
        da = np.load(a.da, mmap_mode="r")
        meta = json.load(open(a.da.replace(".npy", ".done.json")))
        da_row = {t: k for k, t in enumerate(meta["tokens"])}
        miss = [i["token"] for i in infos if i["token"] not in da_row]
        if miss:
            raise SystemExit(f"DA 행 없음 {len(miss)} 표본(예 {miss[0]}) — da_depth_v4hs.py 를 같은 infos 로 다시 실행")
    sfx = f"_lim{a.limit}" if a.limit else ""
    spec = dict(hist=((N, NTOK, NB), np.float16), dmin=((N, NTOK), np.float16), dmed=((N, NTOK), np.float16),
                da_dmin=((N, NTOK), np.float16), da_dmed=((N, NTOK), np.float16), src=((N, NTOK), np.uint8), vr=((N, NTOK), np.float16))
    for k, (shp, dt) in spec.items():
        np.lib.format.open_memmap(os.path.join(a.out, f"tok_train_{k}{sfx}.npy.tmp"), mode="w+", dtype=dt, shape=shp).flush()
    mm = {k: np.load(os.path.join(a.out, f"tok_train_{k}{sfx}.npy.tmp"), mmap_mode="r+") for k in spec}
    state = dict(infos=infos, head_gt=head_gt, radar=radar, da=da, da_row=da_row, mm=mm)
    obj, S_ = {}, []
    with Pool(a.jobs, initializer=_init, initargs=(state,)) as p:
        for n, (i, tok, o, st) in enumerate(p.imap_unordered(_sample, range(N), chunksize=4)):
            obj[tok] = o; S_.append(st)
            if n % 2000 == 0:
                print(n, f"{time.time() - t0:.0f}s", flush=True)
    tot = N * NTOK
    stats = dict(n_samples=N, frac_tok_lidar=sum(s["lidar_tok"] for s in S_) / tot, frac_tok_da=sum(s["da_tok"] for s in S_) / tot,
                 frac_tok_any_depth=sum(s["any_tok"] for s in S_) / tot, frac_tok_radar=sum(s["radar_tok"] for s in S_) / tot,
                 paper_ref=dict(frac_tok_any_depth=0.737, frac_tok_lidar=0.721, n_samples=28130),
                 da_images_scaled=int(sum(s["da_used"] for s in S_)), src_bits=dict(lidar=SRC_LIDAR, da=SRC_DA),
                 bins=dict(n=NB, lo=ST.D_LO, hi=ST.D_HI, spacing="log"), w_da=0.3,
                 tokens=[i["token"] for i in infos], front_paths=[i["cams"]["CAM_FRONT"]["data_path"] for i in infos])
    print(json.dumps({k: v for k, v in stats.items() if k not in ("tokens", "front_paths")}), flush=True)
    for k in mm:
        mm[k].flush()
    del mm
    for k in spec:
        os.replace(os.path.join(a.out, f"tok_train_{k}{sfx}.npy.tmp"), os.path.join(a.out, f"tok_train_{k}{sfx}.npy"))
    pickle.dump(obj, open(os.path.join(a.out, f"obj_train{sfx}.pkl"), "wb"), protocol=4)
    json.dump(stats, open(os.path.join(a.out, f"targets_train{sfx}.json"), "w"), indent=1)
    print("DONE", f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
