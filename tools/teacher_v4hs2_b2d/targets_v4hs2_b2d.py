# 신규(2026-12-15): v4HS2 B2D 판 센서 정답(CPU). 투영·LiDAR·심 깊이·레이더 부품 = tools/teacher_v4hs_b2d(무수정 import), 칸 규칙·파일 형식 = targets_v4hs2.
"""nuScenes targets_v4hs2 와 같은 파일을 data/vla_teacher/v4hs2_b2d 에 만든다(sft_v4hs2.targets 가 그대로 읽는다).
v4HS B2D 판과 다른 점(= v4HS → v4HS2 의 바뀐 점을 B2D 에 옮김)
  * 깊이 보충(nuScenes 의 Depth Anything 자리 = B2D 심 깊이 카메라)을 LiDAR 없는 칸만이 아니라 하늘이 아닌 모든 칸에 둔다: 같은 열에서 LiDAR 가
    닿은 가장 위 칸보다 아래 ∧ 칸 중앙값 < 60 m. LiDAR 와 따로 저장(da_dmin·da_dmed, src 비트 0 = LiDAR, 비트 1 = 심 깊이), 손실 가중 0.3 그대로.
    심 깊이는 실제 거리라 LiDAR 척도 맞춤이 없다(→ LiDAR 점 100 개 조건도 없음). 8 비트 저장이라 1 m 단위로 반올림된 값이다.
  * 이전 프레임(t−1.0 s)도 감독하므로 이전 프레임인데 학습 표본이 아닌 프레임의 행을 더한다(물체 정답은 없음).
레이더 토큰·물체 정답 규칙은 v4HS B2D 판과 같다.
사용(순서): --meta, --radar, --tok, --denoms.   시험: --tokens <json 목록> --out <폴더>(그 표본과 이전 프레임만)"""
import argparse
import gzip
import json
import os
import pickle
import sys
import time
from multiprocessing import Pool

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.append("/home1/irteam/data-vol1/pydeps_b2d")    # h5py(레이더 .h5) — hipad_bw 환경에 없어 따로 설치한 폴더. 다른 패키지를 가리지 않게 맨 뒤
import sft_v4hs2_b2d as B2  # noqa: E402
import sensor_targets_v4hs_b2d as SB  # noqa: E402
import radar_prepass_v4hs_b2d as RP  # noqa: E402

TG, ROOT = B2.TG, B2.ROOT
HS, T, CAMS, GH, GW, NB, NTOK = SB.HS, SB.T, SB.CAMS, SB.GH, SB.GW, SB.NB, SB.NTOK
SPEC = dict(hist=((NTOK, NB), np.float16), dmin=((NTOK,), np.float16), dmed=((NTOK,), np.float16), da_dmin=((NTOK,), np.float16),
            da_dmed=((NTOK,), np.float16), src=((NTOK,), np.uint8), vr=((NTOK,), np.float16))
MAX_JOBS = 24
G = {}


def save(a, name, obj):
    p = os.path.join(a.out, name)
    if name.endswith(".json"):
        json.dump(obj, open(p + ".tmp", "w"), indent=1, ensure_ascii=False)
    else:
        pickle.dump(obj, open(p + ".tmp", "wb"), protocol=4)
    os.replace(p + ".tmp", p)


def rows_of(a):
    """학습 표본(파일 순서) + 이전 프레임만인 행(정렬) → (행, 학습 표본 수)."""
    past = {r["token"]: B2.past_token(r) for r in B2.records("train")}
    toks = json.load(open(a.tokens)) if a.tokens else list(past)
    return toks + sorted({past[t] for t in toks} - set(toks)), len(toks)


def meta_one(info):
    """gen_teacher_gt_v4h_b2d.sample 과 같은 보정값 식. l2g = 라이다 → 세계."""
    w2l = np.asarray(info["sensors"]["LIDAR_TOP"]["world2lidar"], np.float64)
    if np.abs(w2l[:3, :3] @ w2l[:3, :3].T - np.eye(3)).max() > 1e-5:
        raise ValueError(f"{info['folder']}/{info['frame_idx']}: world2lidar 회전이 직교가 아니다")
    l2w = np.linalg.inv(w2l); l2e = np.asarray(info["sensors"]["LIDAR_TOP"]["lidar2ego"], np.float64); calib = {}
    for c in CAMS:
        ci = info["sensors"][c]
        c2l = np.linalg.inv(l2e) @ np.asarray(ci["cam2ego"], np.float64)
        calib[c] = (c2l[:3, :3].astype(np.float32), c2l[:3, 3].astype(np.float32), np.asarray(ci["intrinsic"], np.float32)[:3, :3])
    return dict(front_path=os.path.join("data/bench2drive", info["sensors"]["CAM_FRONT"]["data_path"]), l2g=(l2w[:3, :3], l2w[:3, 3]), calib=calib,
                scene=info["folder"].split("/")[-1], ts=int(info["frame_idx"]) * 100000, lidar2ego_xz=(float(l2e[0, 3]), float(l2e[2, 3])))


def do_meta(a):
    for s in ("train", "val"):
        recs = B2.records(s)
        need = {r["token"] for r in recs} | {B2.past_token(r) for r in recs}
        out = {}
        for i in pickle.load(open(os.path.join(ROOT, f"data/infos/b2d_infos_{s}.pkl"), "rb")):       # 프로젝트 자체 생성(신뢰 경로)
            t = f"{i['folder'].split('/')[-1]}/{int(i['frame_idx']):05d}"
            if t in need:
                out[t] = meta_one(i)
        if set(out) != need:
            raise SystemExit(f"{s}: infos 에 없는 프레임 {len(need - set(out))}")
        save(a, f"frame_meta_{s}.pkl", out)
        print(json.dumps(dict(split=s, samples=len(recs), frames=len(out), lidar2ego_xz=sorted({m["lidar2ego_xz"] for m in out.values()})[:5])), flush=True)
    # train_head_v4hs2.main 이 읽는 nuScenes 이름(data/vla_teacher/v4h/head_gt_train.pkl)으로 B2D 머리 정답을 보이게 하는 링크 폴더
    d = os.path.join(a.out, "nusc_layout/data/vla_teacher/v4h"); os.makedirs(d, exist_ok=True)
    if not os.path.islink(os.path.join(d, "head_gt_train.pkl")):
        os.symlink(B2.HEAD_GT, os.path.join(d, "head_gt_train.pkl"))


def do_radar(a):
    t0 = time.time(); rows, n = rows_of(a)
    RP._G["toks"] = rows; res, S = {}, []
    with Pool(a.jobs) as pool:
        for c, (_, tok, o, st) in enumerate(pool.imap_unordered(RP._sample, range(len(rows)), chunksize=8)):
            if not (np.isfinite(o["vr"]).all() and np.isfinite(o["p"]).all()):
                raise SystemExit(f"{tok}: 비유한 레이더 값 — 원인 진단 필요(건너뛰지 않음)")
            res[tok] = o; S.append(st)
            if (c + 1) % 5000 == 0:
                print(f"  radar {c + 1}/{len(rows)} {time.time() - t0:.0f}s", flush=True)
    save(a, "radar_rows.pkl", res)
    st = dict(rows=len(rows), n_samples=n, key_points=int(sum(s["n_key"] for s in S)), past_points=int(sum(s["n_past"] for s in S)),
              yaw_rate_source={h: sum(s["yaw"] == h for s in S) for h in ("central", "onesided", "angvel", "")}, seconds=round(time.time() - t0, 1))
    save(a, "radar_rows.json", st); print(json.dumps(st), flush=True)


def lidar_points(base, fr):
    """현재 프레임 LIDAR_TOP, 자차 몸체 제외, 라이다 좌표 → (점, lidar2ego x, z). sensor_targets_v4hs_b2d._sample 과 같은 식."""
    import laspy
    an = json.load(gzip.open(os.path.join(base, "anno", f"{fr}.json.gz")))
    l2e = np.asarray(an["sensors"]["LIDAR_TOP"]["lidar2ego"], np.float64)
    if np.abs(l2e[:3, :3] - np.eye(3)).max() > 1e-6:
        raise ValueError(f"{base}/{fr}: lidar2ego 회전이 단위가 아니다")
    lx, lz = l2e[0, 3], l2e[2, 3]
    L = laspy.read(os.path.join(base, "lidar", f"{fr}.laz"))
    P = np.stack([np.asarray(L.x), np.asarray(L.y), np.asarray(L.z)], 1)
    ego = next(b for b in an["bounding_boxes"] if b.get("class") == "ego_vehicle")
    body = (np.abs(P[:, 0] - ego["bbx_loc"][0]) < ego["extent"][0] + SB.EGO_PAD) & (np.abs(P[:, 1] - ego["bbx_loc"][1]) < ego["extent"][1] + SB.EGO_PAD)
    P = P[~body]
    return np.stack([P[:, 1], P[:, 0] - lx, P[:, 2] - lz], 1), lx, lz


def sim_depth_cells(D, has):
    """심 깊이 영상 (900, 1600) m → 칸별 (최솟값, 중앙값, 사용). 규칙 = targets_v4hs2.da_cells(척도 1), 0 m(0.5 m 미만) 화소 제외."""
    n = GH * GW
    blk = D[SB._SV][:, SB._SU].astype(np.float64).reshape(GH, SB.SUB, GW, SB.SUB).transpose(0, 2, 1, 3).reshape(n, SB.SUB ** 2)
    ti = np.repeat(np.arange(n), SB.SUB ** 2); dv = blk.reshape(-1); ok = dv >= 1.0
    _, mn, md, cnt = HS.hist_rows(ti[ok], dv[ok], n)
    hg = has.reshape(GH, GW); top = np.where(hg.any(0), hg.argmax(0), GH)
    below = (np.arange(GH)[:, None] >= top[None, :]).reshape(-1)
    return mn, md, below & (cnt >= 1) & (md < HS.DA_SKY) & (md <= HS.D_HI)


def _tok(k):
    from PIL import Image
    tok = G["rows"][k]; clip, fr = tok.split("/"); base = os.path.join(ROOT, "data/bench2drive/v1", clip)
    P, lx, lz = lidar_points(base, fr)
    rr = np.hypot(P[:, 0], P[:, 1]); ring = (rr > 3) & (rr < 20)
    zg = float(np.percentile(P[ring, 2], 10)) if ring.sum() > 50 else -lz
    calib = G["meta"][tok]["calib"]; rd = G["radar"][tok]
    rp, ro = (np.stack([rd[c][:, 1], rd[c][:, 0] - lx, rd[c][:, 2] - lz], 1).astype(np.float64) for c in ("p", "o")); rv = rd["vr"].astype(np.float64)
    o = {c: np.full((NTOK,), np.nan, np.float32) for c in ("dmin", "dmed", "da_dmin", "da_dmed", "vr")}
    o["hist"] = np.zeros((NTOK, NB), np.float32); o["src"] = np.zeros(NTOK, np.uint8); dep = []
    for ci, cam in enumerate(CAMS):
        sl = slice(ci * GH * GW, (ci + 1) * GH * GW)
        _, u, v, z = SB.project(calib[cam], P)
        h, mn, md, cnt = HS.hist_rows(SB.tok_of(u, v), z, GH * GW); has = cnt >= 1
        o["hist"][sl][has] = h[has]; o["dmin"][sl][has] = mn[has]; o["dmed"][sl][has] = md[has]; o["src"][sl][has] = TG.SRC_LIDAR
        D = np.asarray(Image.open(os.path.join(base, "camera", SB.DEPTH_DIR[cam], f"{fr}.png")))
        if D.shape != (int(SB.SRC_H), int(SB.SRC_W)):
            raise ValueError(f"{tok} {cam}: 깊이 영상 형식 {D.shape}")
        mn2, md2, use = sim_depth_cells(D, has)
        o["da_dmin"][sl][use] = mn2[use]; o["da_dmed"][sl][use] = md2[use]; o["src"][sl][use] |= TG.SRC_DA
        m = (z >= 2) & (z <= 60)
        if m.any():
            dep.append(float(np.median(D[v[m].astype(int), u[m].astype(int)] - z[m])))
        if len(rp):
            j2, u2, v2, z2 = SB.project(calib[cam], rp)
            if len(j2):
                tk = SB.tok_of(u2, v2); q = np.lexsort((z2, tk)); first = np.ones(len(q), bool); first[1:] = tk[q][1:] != tk[q][:-1]
                o["vr"][sl][tk[q[first]]] = rv[j2[q[first]]]
    for c, x in o.items():
        G["mm"][c][k] = x.astype(SPEC[c][1])
    st = dict(zg=zg, dep=dep, lidar=int((o["src"] & 1).sum()), da=int((o["src"] & 2).sum() // 2), any=int((o["src"] > 0).sum()), radar=int(np.isfinite(o["vr"]).sum()))
    if k >= G["n"]:
        return k, None, st
    g = G["gt"][tok]; n = len(g["cls"]); rL = np.full(n, np.nan, np.float32); vR = np.full(n, np.nan, np.float32)
    ng = P[P[:, 2] > zg + 0.3]; kr, kv = rp[rd["key"]], rv[rd["key"]]
    for j in range(n):
        b = np.asarray(g["box"][j], np.float64); m = T.inbox_mask(ng, b, pad=0.0, use_z=True)
        if m.sum() >= 3:
            rL[j] = np.percentile(np.hypot(ng[m, 0], ng[m, 1]), 5)
        if len(kr):
            m = T.inbox_mask(kr, b, pad=T.RADAR_PAD, use_z=False)
            if m.sum():
                vR[j] = float(np.median(kv[m]))
    return k, dict(r_L_near=rL, vr_radar=vR), st


def do_tok(a):
    t0 = time.time(); rows, n = rows_of(a); N = len(rows)
    G.update(rows=rows, n=n, meta=pickle.load(open(os.path.join(a.out, "frame_meta_train.pkl"), "rb")),          # 이 스크립트 산출(신뢰 경로)
             radar=pickle.load(open(os.path.join(a.out, "radar_rows.pkl"), "rb")), gt=pickle.load(open(B2.HEAD_GT, "rb")))
    miss = [t for t in rows if t not in G["radar"] or t not in G["meta"]]
    if miss:
        raise SystemExit(f"레이더·보정값 없는 행 {len(miss)}(예 {miss[:2]})")
    tmp = {c: os.path.join(a.out, f"tok_train_{c}.npy") for c in SPEC}
    G["mm"] = {c: np.lib.format.open_memmap(tmp[c] + ".tmp", mode="w+", dtype=dt, shape=(N, *sh)) for c, (sh, dt) in SPEC.items()}
    obj, S = {}, []
    with Pool(a.jobs) as pool:
        for c, (k, o, st) in enumerate(pool.imap_unordered(_tok, range(N), chunksize=4)):
            S.append(st)
            if o is not None:
                obj[rows[k]] = o
            if (c + 1) % 2000 == 0:
                print(f"  tok {c + 1}/{N} {time.time() - t0:.0f}s", flush=True)
    for c in SPEC:
        G["mm"][c].flush(); os.replace(tmp[c] + ".tmp", tmp[c])
    save(a, "obj_train.pkl", {t: obj[t] for t in rows[:n]})
    f = {c: sum(s[c] for s in S) / (N * NTOK) for c in ("lidar", "da", "any", "radar")}; dep = np.array([x for s in S for x in s["dep"]])
    no = sum(len(o["r_L_near"]) for o in obj.values())
    st = dict(dataset="bench2drive", n_samples=n, n_prev_only=N - n, frac_tok_lidar=f["lidar"], frac_tok_da=f["da"], frac_tok_any_depth=f["any"], frac_tok_radar=f["radar"],
              n_obj=no, frac_obj_lidar=sum(int(np.isfinite(o["r_L_near"]).sum()) for o in obj.values()) / max(no, 1),
              frac_obj_radar=sum(int(np.isfinite(o["vr_radar"]).sum()) for o in obj.values()) / max(no, 1),
              simdepth_minus_lidar_median_q=[float(x) for x in np.percentile(dep, [5, 50, 95])], ground_z_q=[float(x) for x in np.percentile([s["zg"] for s in S], [5, 50, 95])],
              src_bits=dict(lidar=TG.SRC_LIDAR, da=TG.SRC_DA), w_da=0.3, da="B2D 심 깊이 카메라(반올림 m, 척도 맞춤 없음)", jobs=a.jobs, seconds=round(time.time() - t0, 1), tokens=rows)
    save(a, "targets_train.json", st)
    print(json.dumps({c: v for c, v in st.items() if c != "tokens"}, ensure_ascii=False), flush=True)


def do_denoms(a):
    gt = pickle.load(open(B2.HEAD_GT, "rb")); obj = pickle.load(open(os.path.join(a.out, "obj_train.pkl"), "rb"))    # 프로젝트 자체 생성(신뢰 경로)
    recs = [dict(token=t, scene_token=g["scene"]) for t, g in gt.items()]
    for f in ("A", "B"):
        tr = [r["token"] for r in B2.S.fold_select(recs, f, B2.FOLD_FILE)[0]]
        d = dict(dataset="bench2drive", fold=f, n_samples=len(tr), gt=float(np.mean([len(gt[t]["cls"]) for t in tr])),
                 L=float(np.mean([np.isfinite(obj[t]["r_L_near"]).sum() for t in tr])), R=float(np.mean([np.isfinite(obj[t]["vr_radar"]).sum() for t in tr])))
        save(a, f"denoms_fold{f}.json", d); print(json.dumps(d), flush=True)


def main():
    ap = argparse.ArgumentParser()
    for k in ("meta", "radar", "tok", "denoms"):
        ap.add_argument(f"--{k}", action="store_true")
    ap.add_argument("--out", default=B2.TGT_DIR)
    ap.add_argument("--jobs", type=int, default=MAX_JOBS)
    ap.add_argument("--tokens", default=None, help="시험 전용: 학습 token 목록(json). --out 필수")
    a = ap.parse_args()
    if a.jobs > MAX_JOBS or (a.tokens and os.path.abspath(a.out) == os.path.abspath(B2.TGT_DIR)):
        raise SystemExit(f"작업자 ≤ {MAX_JOBS}, --tokens 는 별도 --out 에서만")
    os.makedirs(a.out, exist_ok=True)
    for k, f in (("meta", do_meta), ("radar", do_radar), ("tok", do_tok), ("denoms", do_denoms)):
        if getattr(a, k):
            f(a)


if __name__ == "__main__":
    main()
