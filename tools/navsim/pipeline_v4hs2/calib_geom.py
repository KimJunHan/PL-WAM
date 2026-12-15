# 신규(2026-12-15): reghead 교사 기하 보정표(CPU) — tools/navsim/ggs/calib_teacher_geom.py 의 물체 부분 사본(식·격자·문 4 m/2 m 같음). 지도 부분만 뺐다.
#   표본 = navtrain 에서 선택 스택 token(chains_ext) 을 뺀 것, stride 4. 원본을 import 하지 않는 이유: 지도 보정이 교사 텍스트 답을 필요로 한다.
#   사용: PYTHONPATH=. python tools/navsim/pipeline_v4hs2/calib_geom.py --geom <teacher_geom_navtrain.npz> --chains <chains_ext.npz> --out <calib_teacher_geom.json>
import argparse
import json
import math
import os
import pickle
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
GT_NAMES = ["vehicle", "pedestrian", "bicycle", "traffic_cone", "barrier", "czone_sign", "generic_object"]   # 교사 클래스 순서(car ↔ vehicle)
EDGES = [0.0, 10.0, 20.0, 30.0, 1000.0]
INC_TOL = 0.1   # 앞 두 증분의 길이 합 / 속력(1 초 이동이면 1). 실측 0.998


def robust_std(x):
    x = np.asarray(x)
    return float(1.4826 * np.median(np.abs(x - np.median(x)))) if len(x) else float("nan")


def fit_ab(rc, sd, n):
    ok = np.isfinite(sd) & (n >= 30)
    A = np.stack([np.ones(ok.sum()), rc[ok]], 1); w = np.sqrt(n[ok])
    ab = np.linalg.lstsq(A * w[:, None], sd[ok] * w, rcond=None)[0]
    return [max(float(ab[0]), 0.1), max(float(ab[1]), 0.0)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--geom", required=True)
    ap.add_argument("--pkl", default=os.path.join(ROOT, "data/infos/navsim_20261019/navsim_navtrain.pkl"))
    ap.add_argument("--chains", required=True, help="선택 스택 적합·보류 token(chains_ext.npz) — 제외")
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t0 = time.time()
    _z = np.load(a.geom)
    gz = {k: _z[k] for k in ("tokens", "obj", "mp")}   # npz 는 접근마다 압축을 푼다 — 한 번만 읽어 둔다
    gidx = {t: i for i, t in enumerate(gz["tokens"].astype(str))}
    excl = set(np.load(a.chains)["tokens"].astype(str))
    infos = pickle.load(open(a.pkl, "rb"))["infos"]          # 프로젝트 자체 info pkl(신뢰 자료)
    sel = [inf for k, inf in enumerate(infos) if inf["token"] not in excl and k % a.stride == 0]
    print(f"보정 표본 {len(sel)} (제외 관문 token {len(excl)}, stride {a.stride})", flush=True)
    # 짝 수집
    rec = []      # (cls, r_T, d, res_r, res_t)
    fut = {k: [] for k in range(4)}
    zc = {c: [] for c in range(7)}; hh = {c: [] for c in range(7)}
    vel_chk = []
    for inf in sel:
        o = gz["obj"][gidx[inf["token"]]]
        # 물체 0 개 프레임은 배열이 (0,) 모양으로 저장돼 있다 — 모양을 맞춘다(표본을 버리지 않음)
        gb, gn = np.asarray(inf["gt_boxes"]).reshape(-1, 7), np.asarray(inf["gt_names"]).reshape(-1).astype(str)
        gf = np.asarray(inf["gt_agent_fut_trajs"], dtype=float).reshape(len(gb), 12, 2)
        gm = np.asarray(inf["gt_agent_fut_masks"]).reshape(len(gb), 12)
        for c, nm in enumerate(GT_NAMES):
            m = gn == nm
            zc[c] += gb[m, 2].tolist(); hh[c] += gb[m, 5].tolist()
        if len(gb) and "gt_velocity" in inf:
            sp = np.linalg.norm(np.asarray(inf["gt_velocity"]).reshape(-1, 2), axis=1)
            mv = (sp > 3) & gm[:, :2].all(1)
            if mv.any():
                vel_chk += (np.linalg.norm(gf[mv, :2].sum(1), axis=1) / sp[mv]).tolist()   # 증분 2 개 합 / 속력 ≈ 1 s 면 증분 0.5 s
        for k in range(8):
            if o[k, 0] < 0.5:
                continue
            c = int(o[k, 1]); p = o[k, 2:4]
            m = np.where(gn == GT_NAMES[c])[0]
            r = float(np.linalg.norm(p))
            if len(m) == 0:
                rec.append((c, r, np.inf, np.nan, np.nan)); continue
            dd = np.linalg.norm(gb[m, :2] - p, axis=1)
            j = m[int(dd.argmin())]; d = float(dd.min())
            u = p / max(r, 1e-3); v = np.array([-u[1], u[0]])
            res = gb[j, :2] - p
            rec.append((c, r, d, float(res @ u), float(res @ v)))
            if d < 2.0 and o[k, 7] == 1:
                fut[0].append(float(np.linalg.norm(res)))
                cum = np.cumsum(gf[j], 0)
                for s in (1, 2, 3):
                    f = o[k, 9 + 2 * (s - 1): 11 + 2 * (s - 1)]
                    if np.isfinite(f).all() and gm[j, :2 * s].all():
                        fut[s].append(float(np.linalg.norm(gb[j, :2] + cum[2 * s - 1] - (p + f))))
    R = np.array(rec, dtype=float)
    cls, r, d = R[:, 0].astype(int), R[:, 1], R[:, 2]
    rb = np.clip(np.searchsorted(EDGES[1:-1], r, side="right"), 0, len(EDGES) - 2)
    logit = np.zeros((7, len(EDGES) - 1)); cnt = np.zeros_like(logit)
    for c in range(7):
        for b in range(len(EDGES) - 1):
            m = (cls == c) & (rb == b)
            k = int((d[m] < 2.0).sum()); n = int(m.sum())
            p = (k + 1) / (n + 2)
            logit[c, b] = math.log(p / (1 - p)); cnt[c, b] = n
    g4 = d < 4.0
    rc = np.array([5.0, 15.0, 25.0, 40.0]); sdr = np.full(4, np.nan); sdt = np.full(4, np.nan); nb = np.zeros(4)
    for b in range(4):
        m = g4 & (rb == b)
        nb[b] = m.sum(); sdr[b] = robust_std(R[m, 3]); sdt[b] = robust_std(R[m, 4])
    sig_r, sig_t = fit_ab(rc, sdr, nb), fit_ab(rc, sdt, nb)
    rms = [math.sqrt(np.mean(np.square(fut[k]))) if fut[k] else float("nan") for k in range(4)]
    cs = [max(0.0, (rms[k] ** 2 - rms[0] ** 2)) / k ** 2 for k in (1, 2, 3) if np.isfinite(rms[k])]
    sig_fut = math.sqrt(np.mean(cs) / 2.0) if cs else 0.5     # 축당
    # 지도: 이 교사는 텍스트 지도 답이 없다(기하 npz mp[0] = 0 → 디코더 지도 칸 불투명도 0). 형식이 요구하는 상수만 유한하게 채운다(쓰이지 않음).
    map_sig, map_lg = [1.0, 1.0], [0.0, 0.0]
    calib = dict(sig_r=sig_r, sig_t=sig_t, sig_fut=float(sig_fut),
                 z_center=[float(np.median(zc[c])) if zc[c] else 0.5 for c in range(7)],
                 height=[float(np.median(hh[c])) if hh[c] else 1.0 for c in range(7)],
                 range_edges=EDGES, obj_logit0=logit.tolist(), map_sig_lat=map_sig, map_sig_long=10.0 / math.sqrt(12.0), map_logit0=map_lg)
    diag = dict(n_tokens=len(sel), n_teacher_obj=len(R), prec2m=float((d < 2).mean()), prec4m=float((d < 4).mean()),
                bin_n=nb.tolist(), bin_sd_r=sdr.tolist(), bin_sd_t=sdt.tolist(), fut_rms=rms, fut_n=[len(fut[k]) for k in range(4)],
                obj_cnt=cnt.tolist(), n_chain_excluded=len(excl),
                gt_fut_increment_check_median=float(np.median(vel_chk)) if vel_chk else None, seconds=time.time() - t0)
    if not (np.isfinite(sig_r + sig_t).all() and np.isfinite(sig_fut) and np.isfinite(logit).all()):
        raise SystemExit(f"보정값 비유한 {calib}")
    m = diag["gt_fut_increment_check_median"]
    if m is None or not abs(m - 1.0) <= INC_TOL:             # 정답 미래가 0.5 초 증분이 아니면 sig_fut 가 틀린다
        raise SystemExit(f"미래 증분 검사 실패: 중앙값 {m}, 기대 1 ± {INC_TOL}")
    json.dump(dict(calib=calib, diag=diag, note="navtrain, 관문 token 제외, LiDAR 미사용"), open(a.out, "w"), indent=1, ensure_ascii=False)
    print(json.dumps(dict(calib=calib, diag=diag), ensure_ascii=False, indent=1), "\nCALIB_DONE", flush=True)


if __name__ == "__main__":
    main()
