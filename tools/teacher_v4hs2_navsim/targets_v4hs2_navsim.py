# 신규(2026-12-15): v4HS2 NAVSIM 판 센서 정답(CPU). 투영·LiDAR 히스토그램 = sensor_targets_v4hs_navsim, DA 칸 규칙 = targets_v4hs2.da_cells(둘 다 무수정 import).
"""nuScenes targets_v4hs2 와 같은 파일 형식을 data/vla_teacher/v4hs2_navsim 에 만든다(sft_v4hs2.targets 가 그대로 읽는다).
다른 점
  * 행 = SFT 표본 102,364 + 그 표본들의 t−1.0 s 프레임 중 SFT 표본이 아닌 것. nuScenes 는 이전 프레임도 학습 분할 표본이라 행이 이미 있지만,
    NAVSIM SFT 는 장면 프레임만 쓰므로 이전 프레임 정답을 더 만들어야 이전 프레임 감독(L_sens 의 f = t−1)이 된다.
    앞 102,364 행은 오늘 만든 data/vla_teacher/v4hs_navsim 배열을 그대로 옮긴다.
  * 레이더 없음: vr 전부 NaN, 분모 R = 1(항이 0 이라 값에 영향 없음; 0 으로 나누지 않으려고).
  * DA 는 GPU 산출(da_navsim.py)이 있어야 한다 → --lidar 는 tok_train_src_lidar.npy 까지만 만들고, --da 가 da_dmin·da_dmed·src 를 만든 뒤
    targets_train.json 을 쓴다. targets_train.json 이 없으면 학습 데이터셋이 열리지 않는다(DA 없는 정답으로 조용히 학습하지 않게).
  주의: da_fill_v4hs_navsim.py(v4HS 판)는 LiDAR 배열을 제자리에서 바꾸므로 v4HS2 에는 쓰지 않는다(--lidar 가 src ∈ {0, 1} 을 검사).
사용(순서): --meta, --lidar, --denoms, (GPU) da_navsim.py, --da.   시험: --tokens <json 목록> --out <폴더>(작은 부분집합을 처음부터 계산)"""
import argparse
import glob
import json
import os
import pickle
import sys
import time
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sft_v4hs2_navsim as SN2  # noqa: E402  (sys.path 설정 포함)
import sensor_targets_v4hs_navsim as SN  # noqa: E402
import targets_v4hs2 as TG  # noqa: E402

ROOT, CN, ST, S, NS = SN2.ROOT, SN.CN, TG.ST, SN2.S, SN2.NS
BASE = SN.OUT                                     # 오늘 만든 LiDAR 정답(102,364 행)
NAVTEST_PKL = os.path.join(ROOT, "data/infos/navsim_20261016/navsim_navtest.pkl")
NAVHARD_PKL = os.path.join(ROOT, "data/infos/navsim_navhard_20261105/navsim_navhard_two_stage.pkl")
PARTS = ("foldA_train", "foldA_holdout", "foldB_train", "foldB_holdout")
NTOK, NB = SN.NTOK, SN.NB
DA_CHUNK = 2000
G = {}


def load_infos(p):
    """프로젝트 자체 생성 infos(신뢰 경로) → {token: info}(첫 등장, gen_teacher_gt_v4_navsim 과 같은 규칙)."""
    by = {}
    for i in pickle.load(open(p, "rb"))["infos"]:
        by.setdefault(i["token"], i)
    return by


def meta_of(by):
    Rz = CN.ROT3()
    out = {}
    for t, i in by.items():
        T = CN.l2g(i)
        out[t] = dict(front_path=i["cams"]["CAM_F0"]["data_path"], l2g=(T[:3, :3] @ Rz.T, T[:3, 3]),   # 교사 프레임 → 전역
                      calib=CN.teacher_calib(i), scene=i["log_name"], ts=int(i["timestamp"]))
    return out


def past_map():
    """SFT 4 파일 → {token: past_token}."""
    return {r["token"]: r["past_token"] for p in PARTS for r in map(json.loads, open(os.path.join(SN2.SFT_DIR, f"{p}.jsonl")))}


def save(a, name, obj):
    p = os.path.join(a.out, name)
    if name.endswith(".json"):
        json.dump(obj, open(p + ".tmp", "w"), indent=1, ensure_ascii=False)
    else:
        pickle.dump(obj, open(p + ".tmp", "wb"), protocol=4)
    os.replace(p + ".tmp", p)


def do_meta(a):
    tr = meta_of(load_infos(CN.NAVTRAIN_PKL)); save(a, "frame_meta_train.pkl", tr)
    te = meta_of(load_infos(NAVTEST_PKL)); save(a, "frame_meta_navtest.pkl", te)
    hd = {**meta_of(load_infos(NAVHARD_PKL)), **te}; save(a, "frame_meta_navhard.pkl", hd)   # 원본 프레임의 과거는 navtest 프레임일 수 있다
    # train_head_v4hs2.main 이 읽는 nuScenes 이름(data/vla_teacher/v4h/head_gt_train.pkl)으로 NAVSIM 머리 정답을 보이게 하는 링크 폴더
    d = os.path.join(a.out, "nusc_layout/data/vla_teacher/v4h"); os.makedirs(d, exist_ok=True)
    ln = os.path.join(d, "head_gt_train.pkl")
    if not os.path.islink(ln):
        os.symlink(SN2.SHN.GT_PATH, ln)
    print("frame_meta", dict(train=len(tr), navtest=len(te), navhard=len(hd)), flush=True)


def new_mm(a, spec):
    return {k: np.lib.format.open_memmap(os.path.join(a.out, f"tok_train_{k}.npy.tmp"), mode="w+", dtype=dt, shape=shp) for k, (shp, dt) in spec.items()}


def close_mm(a, mm):
    for k in list(mm):
        mm[k].flush(); del mm[k]
        os.replace(os.path.join(a.out, f"tok_train_{k}.npy.tmp"), os.path.join(a.out, f"tok_train_{k}.npy"))


def do_lidar(a):
    t0 = time.time()
    past = past_map()
    gt = SN2.SHN.head_gt()
    obj0 = pickle.load(open(os.path.join(BASE, "obj_navtrain.pkl"), "rb"))     # sensor_targets_v4hs_navsim 산출(신뢰 경로)
    base = json.load(open(os.path.join(BASE, "targets_navtrain.json")))["tokens"]
    if a.tokens:
        toks = json.load(open(a.tokens)); n0 = 0
        rows = toks + sorted({past[t] for t in toks} - set(toks))
    else:
        if set(base) != set(past):
            raise SystemExit(f"{BASE}: 행 {len(base)} 이 SFT 표본 {len(past)} 과 다르다")
        toks, n0 = base, len(base)
        rows = base + sorted(set(past.values()) - set(base))
    N = len(rows); f2 = np.float16
    by = load_infos(CN.NAVTRAIN_PKL)
    mm = new_mm(a, dict(hist=((N, NTOK, NB), f2), dmin=((N, NTOK), f2), dmed=((N, NTOK), f2), src_lidar=((N, NTOK), np.uint8), vr=((N, NTOK), f2)))
    mm["vr"][:] = np.nan
    if n0:
        for k, k0 in (("hist", "hist"), ("dmin", "dmin"), ("dmed", "dmed"), ("src_lidar", "src")):
            x = np.load(os.path.join(BASE, f"tok_navtrain_{k0}.npy"), mmap_mode="r")
            if k0 == "src" and int(x.max()) > 1:
                raise SystemExit(f"{BASE}: src 에 DA 칸(2)이 섞였다 — sensor_targets_v4hs_navsim.py 로 LiDAR 정답을 다시 만들 것")
            for i in range(0, n0, 4096):
                mm[k][i:i + 4096][:min(4096, n0 - i)] = x[i:i + 4096]
    print(f"행 {N} = SFT {len(toks)} + 이전 프레임만 {N - len(toks)}, 새로 계산 {N - n0} ({time.time() - t0:.0f}s)", flush=True)
    empty = dict(box_index=np.zeros(0, np.int64))
    SN._G.update(by=by, toks=rows, gt={t: gt.get(t, empty) for t in rows})   # 이전 프레임만인 행은 머리 GT 가 없다 → 물체 정답 없음
    mism = 0
    with Pool(a.jobs) as pool:
        for c, (i, tok, arr, o, _) in enumerate(pool.imap_unordered(SN._sample, range(n0, N), chunksize=8)):
            mm["hist"][i], mm["dmin"][i], mm["dmed"][i], mm["src_lidar"][i] = arr
            if tok in obj0 and not np.array_equal(o["r_L_near"], obj0[tok]["r_L_near"], equal_nan=True):
                mism += 1
            if (c + 1) % 5000 == 0:
                print(f"  {c + 1}/{N - n0} {time.time() - t0:.0f}s", flush=True)
    if mism:
        raise SystemExit(f"물체 LiDAR 정답 재계산이 기존과 {mism} 표본 다르다")
    frac = float((np.asarray(mm["src_lidar"][n0 if n0 < N else 0:]) == 1).mean())
    close_mm(a, mm)
    save(a, "obj_train.pkl", {t: obj0[t] for t in toks})
    st = dict(tokens=rows, n_samples=len(toks), n_prev_only=N - len(toks), ntok=NTOK, nb=NB, frac_tok_lidar_new_rows=frac, copied_rows=n0,
              seconds=round(time.time() - t0, 1))
    save(a, "targets_lidar.json", st)
    print(json.dumps({k: v for k, v in st.items() if k != "tokens"}, ensure_ascii=False), flush=True)


def _da(i):
    info = G["by"][G["rows"][i]]
    P = CN.load_pcd_xyz(info["lidar_path"])
    body = (np.abs(P[:, 0] - SN.EGO_C) < SN.EGO_HL + SN.EGO_PAD) & (np.abs(P[:, 1]) < SN.EGO_HW + SN.EGO_PAD)
    P = P[~body]
    da = np.asarray(np.load(G["chunks"][i // DA_CHUNK], mmap_mode="r")[i % DA_CHUNK]).astype(np.float64)
    n = SN.GH * SN.GW
    mn = np.full(NTOK, np.nan, np.float32); md = np.full(NTOK, np.nan, np.float32); src = np.zeros(NTOK, np.uint8); sc = []
    for ci, cam in enumerate(CN.CAMS):
        sl = slice(ci * n, (ci + 1) * n)
        u, v, z = SN.project(info["cams"][cam], P)
        tk = np.floor(v / SN.CH).astype(int).clip(0, SN.GH - 1) * SN.GW + np.floor(u / SN.CW).astype(int).clip(0, SN.GW - 1)
        has = np.bincount(tk, minlength=n) >= 1
        src[sl][has] = TG.SRC_LIDAR
        # da_cells 는 원본 1600×900 화소를 받는다 → NAVSIM 화소를 같은 비율로 옮겨 그대로 쓴다
        a_, b_, use, s = TG.da_cells(da[ci], z, u * ST.SRC_W / CN.SRC_W, v * ST.SRC_H / CN.SRC_H, has)
        if s is not None:
            sc.append(s); mn[sl][use] = a_[use]; md[sl][use] = b_[use]; src[sl][use] |= TG.SRC_DA
    return i, mn, md, src, sc


def do_da(a):
    t0 = time.time()
    L = json.load(open(os.path.join(a.out, "targets_lidar.json"))); rows = L["tokens"]; N = len(rows)
    chunks = [os.path.join(a.out, "da", f"chunk_{k:04d}.npy") for k in range(-(-N // DA_CHUNK))]
    dm = json.load(open(os.path.join(a.out, "da/_meta.json")))
    miss = [c for c in chunks if not os.path.exists(c)]
    if miss or dm["rows_sha256"] != rows_sha(rows):
        raise SystemExit(f"DA 조각 누락 {len(miss)}/{len(chunks)} 또는 행 순서 불일치 — da_navsim.py 를 먼저(끝까지) 실행")
    G.update(by=load_infos(CN.NAVTRAIN_PKL), rows=rows, chunks=chunks)
    mm = new_mm(a, dict(da_dmin=((N, NTOK), np.float16), da_dmed=((N, NTOK), np.float16), src=((N, NTOK), np.uint8)))
    sl = np.load(os.path.join(a.out, "tok_train_src_lidar.npy"), mmap_mode="r")
    sc, bad, cnt = [], 0, np.zeros(3)
    with Pool(a.jobs) as pool:
        for c, (i, mn, md, src, s) in enumerate(pool.imap_unordered(_da, range(N), chunksize=8)):
            bad += int(((src & 1) != sl[i]).sum())
            mm["da_dmin"][i], mm["da_dmed"][i], mm["src"][i] = mn.astype(np.float16), md.astype(np.float16), src
            cnt += [(src & 1).sum(), (src & 2).sum() / 2, (src > 0).sum()]; sc += s
            if (c + 1) % 10000 == 0:
                print(f"  {c + 1}/{N} {time.time() - t0:.0f}s", flush=True)
    if bad:
        raise SystemExit(f"LiDAR 칸 재계산이 --lidar 결과와 {bad} 칸 다르다 — 원인 진단 필요")
    close_mm(a, mm)
    f = cnt / (N * NTOK)
    st = dict(L, frac_tok_lidar=f[0], frac_tok_da=f[1], frac_tok_any_depth=f[2], da_images_total=3 * N, da_images_scaled=len(sc),
              da_scale_q=[float(x) for x in np.percentile(sc, [5, 25, 50, 75, 95])], da=dm["model"], da_sha256=dm["sha256"],
              w_da=0.3, radar="없음(NAVSIM)", seconds_da=round(time.time() - t0, 1))
    save(a, "targets_train.json", st)
    print(json.dumps({k: v for k, v in st.items() if k != "tokens"}, ensure_ascii=False), flush=True)


def rows_sha(rows):
    import hashlib
    return hashlib.sha256("\n".join(rows).encode()).hexdigest()


def do_denoms(a):
    gt = SN2.SHN.head_gt(); obj = pickle.load(open(os.path.join(BASE, "obj_navtrain.pkl"), "rb"))
    recs = [dict(token=t, scene_token=g["scene"]) for t, g in gt.items()]
    for f in ("A", "B"):
        tr = [r["token"] for r in SN2.fold_select_nav(recs, f)[0]]
        d = dict(dataset="navsim", fold=f, n_samples=len(tr), gt=float(np.mean([len(gt[t]["cls"]) for t in tr])),
                 L=float(np.mean([np.isfinite(obj[t]["r_L_near"]).sum() for t in tr])), R=1.0, R_note="레이더 없음 — 항이 항상 0, 0 나눗셈만 피함",
                 n_radar=int(sum(np.isfinite(obj[t]["vr_radar"]).sum() for t in tr)))
        if d["n_radar"]:
            raise SystemExit(f"fold {f}: 레이더 정답 {d['n_radar']} 개 — NAVSIM 에는 없어야 한다")
        save(a, f"denoms_fold{f}.json", d); print(json.dumps(d, ensure_ascii=False), flush=True)


def main():
    ap = argparse.ArgumentParser()
    for k in ("meta", "lidar", "denoms", "da"):
        ap.add_argument(f"--{k}", action="store_true")
    ap.add_argument("--out", default=SN2.TGT_DIR)
    ap.add_argument("--jobs", type=int, default=16)
    ap.add_argument("--tokens", default=None, help="시험 전용: SFT token 목록(json) — 그 표본과 이전 프레임만 처음부터 계산. --out 필수")
    a = ap.parse_args()
    if a.tokens and os.path.abspath(a.out) == os.path.abspath(SN2.TGT_DIR):
        raise SystemExit("--tokens 는 별도 --out 에서만")
    os.makedirs(a.out, exist_ok=True)
    for k, f in (("meta", do_meta), ("lidar", do_lidar), ("denoms", do_denoms), ("da", do_da)):
        if getattr(a, k):
            f(a)


if __name__ == "__main__":
    main()
