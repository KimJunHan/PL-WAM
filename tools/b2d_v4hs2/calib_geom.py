# 신규(2026-12-15): reghead 교사 기하 보정표(CPU) — tools/b2d/ggs/calib_teacher_geom_b2d.py 의 물체 부분과 같은 식(문 2 m/4 m, 거리 구간 같음).
#   지도 부분은 뺐다: 이 교사는 답(텍스트 지도)을 만들지 않아 mp[0] = 0 이고 지도 칸은 쓰이지 않는다. 형식이 요구하는 상수만 유한하게 채운다.
#   표본 = train.A 만(교사 B 의 출력, 교차 적합). LiDAR 점은 쓰지 않는다(GT 상자만).
#   사용: PYTHONPATH=. python tools/b2d_v4hs2/calib_geom.py --geom <teacher_geom_b2d.npz> --out <calib_teacher_geom_b2d.json>
import argparse
import json
import math
import os
import sys
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "tools/b2d/ggs"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--geom", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--stride", type=int, default=1); ap.add_argument("--part", default="train.A")
    a = ap.parse_args(); t0 = time.time()
    import calib_teacher_geom_b2d as C
    G, EDGES = C.G, C.EDGES
    z = np.load(a.geom); toks, part, obj = z["tokens"].astype(str), z["part"].astype(str), z["obj"]
    if not a.part.startswith("train."):
        raise SystemExit("보정은 train 부분만")
    sel = np.where(part == a.part)[0][:: a.stride]
    infos, key = G.load_infos(("train",)); tr = infos["train"]
    rec, fut, miss_f = [], {k: [] for k in range(4)}, 0
    zc = {c: [] for c in range(7)}; hh = {c: [] for c in range(7)}
    for i in sel:
        clip, kf = toks[i].rsplit("/", 1); inf = tr[key[(clip, int(kf))][1]]
        gxy, gc, gz, gh, gid = C.gt_flu(inf)
        for c in range(7):
            zc[c] += gz[gc == c].tolist(); hh[c] += gh[gc == c].tolist()
        for o in obj[i]:
            if o[0] < 0.5:
                continue
            c = int(o[1]); p = o[2:4].astype(np.float64); r = float(np.linalg.norm(p)); m = np.where(gc == c)[0]
            if len(m) == 0:
                rec.append((c, r, np.inf, np.nan, np.nan)); continue
            dd = np.linalg.norm(gxy[m] - p, axis=1); jj = m[int(dd.argmin())]; d = float(dd.min())
            u = p / max(r, 1e-3); v = np.array([-u[1], u[0]]); res = gxy[jj] - p
            rec.append((c, r, d, float(res @ u), float(res @ v)))
            if d < 2.0 and o[7] == 1:
                fut[0].append(float(np.linalg.norm(res))); p0 = C.npc_xy_in(inf, inf, gid[jj])
                for s in (1, 2, 3):
                    kk = (clip, int(kf) + 10 * s)
                    if kk not in key:
                        miss_f += 1; continue
                    pf = C.npc_xy_in(inf, tr[key[kk][1]], gid[jj])
                    if pf is not None and p0 is not None:
                        fut[s].append(float(np.linalg.norm(gxy[jj] + C.l2f(pf - p0) - (p + o[9 + 2 * (s - 1): 11 + 2 * (s - 1)]))))
    if not rec:
        raise SystemExit("보정 물체 0 개")
    R = np.array(rec, float); cls, r, d = R[:, 0].astype(int), R[:, 1], R[:, 2]
    nb_ = len(EDGES) - 1; rb = np.clip(np.searchsorted(EDGES[1:-1], r, side="right"), 0, nb_ - 1)
    logit = np.zeros((7, nb_)); cnt = np.zeros((7, nb_))
    for c in range(7):
        for b in range(nb_):
            m = (cls == c) & (rb == b); k, n = int((d[m] < 2.0).sum()), int(m.sum()); q = (k + 1) / (n + 2)
            logit[c, b] = math.log(q / (1 - q)); cnt[c, b] = n
    sdr, sdt, nb = np.full(4, np.nan), np.full(4, np.nan), np.zeros(4)
    for b in range(4):
        m = (d < 4.0) & (rb == b); nb[b] = m.sum(); sdr[b], sdt[b] = C.robust_std(R[m, 3]), C.robust_std(R[m, 4])
    rc = np.array([5.0, 15.0, 25.0, 40.0]); sig_r, sig_t = C.fit_ab(rc, sdr, nb), C.fit_ab(rc, sdt, nb)
    if any(len(fut[k]) == 0 for k in range(4)):
        raise SystemExit(f"움직이는 물체 짝이 없어 미래 오차를 잴 수 없다 {[len(fut[k]) for k in range(4)]}")
    rms = [math.sqrt(np.mean(np.square(fut[k]))) for k in range(4)]
    sig_fut = math.sqrt(np.mean([max(0.0, rms[k] ** 2 - rms[0] ** 2) / k ** 2 for k in (1, 2, 3)]) / 2.0)
    calib = dict(sig_r=sig_r, sig_t=sig_t, sig_fut=float(sig_fut), z_center=[float(np.median(zc[c])) if zc[c] else 0.5 for c in range(7)],
                 height=[float(np.median(hh[c])) if hh[c] else 1.0 for c in range(7)], range_edges=EDGES, obj_logit0=logit.tolist(),
                 map_sig_lat=[1.0, 1.0], map_sig_long=10.0 / math.sqrt(12.0), map_logit0=[0.0, 0.0])
    sys.path.insert(0, ROOT)
    from projects.mmdet3d_plugin.models.decoder.noise_t.ggs_teacher import validate_calib
    validate_calib(calib)
    diag = dict(n_tokens=len(sel), n_teacher_obj=len(R), prec2m=float((d < 2).mean()), prec4m=float((d < 4).mean()), bin_n=nb.tolist(),
                bin_sd_r=sdr.tolist(), bin_sd_t=sdt.tolist(), fut_rms=rms, fut_n=[len(fut[k]) for k in range(4)], n_fut_missing_frame=miss_f,
                obj_cnt=cnt.tolist(), seconds=round(time.time() - t0, 1))
    json.dump(dict(calib=calib, diag=diag, used_parts=[a.part], stride=a.stride, geom=a.geom, note="물체 부분만. map_* 는 쓰이지 않는 자리 채움"),
              open(a.out + ".tmp", "w"), indent=1, ensure_ascii=False)
    os.replace(a.out + ".tmp", a.out)
    print(json.dumps(dict(calib=calib, diag=diag), ensure_ascii=False), "\nCALIB_DONE", flush=True)


if __name__ == "__main__":
    main()
