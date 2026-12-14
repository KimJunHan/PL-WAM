# 신규(2026-12-14): 사용자 지시 "Bench2Drive NAVSIM 에서도 재현율 정밀도 … 하자" — CPU 전용, 기존 소스 무수정(import 만).
"""이전 v2 기하정보 언어 모델(교차 적합 A/B)의 NAVSIM navtest·navhard 답(teacher_ans_*.npz)을 GT 상자와 짝지어
재현율·정밀도·거리 오차·속도 오차를 계산한다. 짝 규칙은 nuScenes C1 표(tab:teacher_vs_sensor)의 규칙
(tools/teacher_geometry_sensors/tg_common.greedy_class: 같은 클래스, BEV 중심 거리 오름차순 탐욕 1:1, 문 2 m; 민감도 4 m)을 그대로 쓴다.

GT 후보: NAVSIM 7 교사 클래스(vehicle→car, pedestrian, bicycle, traffic_cone, barrier, czone_sign, generic_object), BEV ≤ 57 m
  (nuScenes CAND_R 와 같음; NAVSIM 은 num_lidar_pts 가 없어 LiDAR 점 ≥ 1 조건은 적용 불가).
재현율 분모 3 종(답 문법이 물체를 8 개로 자르므로):
  all   : 후보 GT 전부
  near8 : 후보 중 가까운 8 개(≤ 55 m, 라벨 범위)
  label8: 학습 정답 라벨이 고른 8 개(navsim_teacher_common.select_objects — 경로 근접·TTC·VRU·거리 우선순위)
정밀도: 답 물체(유효 칸) 중 짝이 된 비율.
거리 오차: 2 m 짝에서 |r_T − r_GT| (r = BEV 원점 거리), GT 거리 구간별. 참고로 BEV 위치 오차 ‖p_T − p_GT‖.
속도 오차: 2 m 짝, barrier·traffic_cone·czone_sign 제외(nuScenes AVE 제외 클래스 대응), GT 속도 유한.
  벡터 오차 ‖v_T − v_GT‖: 답 static → (0,0); moving → speed × 방향. 답 npz 에 속도 방위(vel_sector)가 저장되지 않아
  방향은 답의 1 s 누적 미래 변위(fut1) 방향으로 대신하고, fut1 이 없거나 0.05 m 미만이면 상자 heading 방향.
  속력 오차 |s_T − s_GT| (방향 무관). 구간: 전체 / 이동(GT ≥ 0.5 m/s) / 정지 / 빠름(GT ≥ 2 m/s). motion=na 답은 제외.
구간: 로그(log_name) 단위 부트스트랩 95 %(1000 회, seed 20261201).
사용: python -I tools/geom_metrics_20261214/navsim_geom_metrics.py --out-dir evaluation/geom_metrics_20261214
"""
import argparse
import json
import os
import pickle
import sys
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "tools/teacher_geometry_sensors"))
sys.path.insert(0, os.path.join(ROOT, "tools/vla_teacher"))
import tg_common as T  # noqa: E402
import navsim_teacher_common as N  # noqa: E402

ANS = "/home1/irteam/data-vol1/hfprivate/cloud-v2/results/navsim_epdms91_20261130/lang_eval/teacher_ans_{}.npz"
INFOS = {"navtest": os.path.join(ROOT, "data/infos/navsim_20261019/navsim_navtest.pkl"),
         "navhard": os.path.join(ROOT, "data/infos/navsim_navhard_20261105/navsim_navhard_two_stage.pkl")}
CLS = ["car", "pedestrian", "bicycle", "traffic_cone", "barrier", "czone_sign", "generic_object"]  # teacher_answers_eval.CLS
NO_VEL = ("barrier", "traffic_cone", "czone_sign")
FAST_TH = 2.0
DIST_BINS = T.DIST_BINS


def ci(values, groups, n=1000, seed=20261201):
    m, lo, hi, k = T.bootstrap_ci(values, groups, n=n, seed=seed)
    return dict(mean=m, lo=lo, hi=hi, n=k)


def teacher_vel(o):
    """o = obj 행(16). 반환 (vx, vy) 또는 None."""
    mot, spd = int(o[7]), o[8]
    if mot == 2:
        return None
    if mot == 0:
        return (0.0, 0.0)
    if not np.isfinite(spd):
        return None
    d = o[9:11]
    if np.all(np.isfinite(d)) and np.hypot(*d) >= 0.05:
        u = d / np.hypot(*d)
    elif np.isfinite(o[6]):
        u = np.array([np.cos(o[6]), np.sin(o[6])])
    else:
        return None
    return (float(spd * u[0]), float(spd * u[1]))


def run_split(split):
    A = np.load(ANS.format(split))
    toks = A["tokens"].astype(str); OBJ = A["obj"]; TE = A["teacher"].astype(str); PA = A["part"].astype(str)
    assert all(pa.startswith("val.") and ((te == "A") == pa.endswith(".B")) for te, pa in zip(TE, PA)), "교차 적합 위반"
    inf = pickle.load(open(INFOS[split], "rb"))["infos"]
    by = {}
    for i in inf:
        if i["is_eval_frame"]:
            assert i["token"] not in by
            by[i["token"]] = i
    miss = [t for t in toks if t not in by]
    assert not miss, f"{split}: info 에 없는 token {len(miss)}"
    RT, RG = [], []   # 답 물체 행, GT 후보 행
    for k, t in enumerate(toks):
        info = by[t]; lg = info["log_name"]
        gb = np.asarray(info["gt_boxes"], np.float64).reshape(-1, 7)
        gn = np.asarray([N.NAV_CLS_MAP.get(str(n), "__other__") for n in info["gt_names"]])
        gv = np.asarray(info["gt_velocity"], np.float64).reshape(-1, 2)
        rG = np.hypot(gb[:, 0], gb[:, 1]) if len(gb) else np.zeros(0)
        cand = np.nonzero(np.isin(gn, CLS) & (rG <= T.CAND_R))[0] if len(gb) else np.zeros(0, int)
        # 라벨 8 칸(학습 정답 선택 규칙), 가까운 8 칸
        v = N.teacher_view(info, {})
        v0 = float(np.hypot(*np.asarray(info["ego_status"], np.float64)[:2]))
        sel, _, _ = N.select_objects(v, v0)
        lab8 = {int(r["box_index"]) for r in sel}
        inr = cand[rG[cand] <= N.C1.OBJ_RANGE]
        near8 = set(inr[np.argsort(rG[inr], kind="stable")[:8]].tolist())
        ob = OBJ[k][OBJ[k][:, 0] == 1]
        tp = ob[:, 2:4] if len(ob) else np.zeros((0, 2))
        tn = [CLS[int(c)] for c in ob[:, 1]]
        gp = gb[cand, :2] if len(cand) else np.zeros((0, 2))
        p2 = T.greedy_class(tp, tn, gp, gn[cand], T.GATE)
        p4 = T.greedy_class(tp, tn, gp, gn[cand], T.GATE2)
        inv2 = {cand[j]: i for i, j in p2.items()}; inv4 = {cand[j]: i for i, j in p4.items()}
        for i in range(len(ob)):
            RT.append((lg, tn[i], i in p2, i in p4))
        for j in cand:
            row = dict(log=lg, cls=str(gn[j]), rG=float(rG[j]), lab8=j in lab8, near8=j in near8,
                       ok2=j in inv2, ok4=j in inv4, gvx=gv[j, 0], gvy=gv[j, 1])
            if j in inv2:
                o = ob[inv2[j]]
                row["dr"] = abs(float(np.hypot(o[2], o[3])) - row["rG"])
                row["dpos"] = float(np.hypot(o[2] - gb[j, 0], o[3] - gb[j, 1]))
                tv = teacher_vel(o)
                row["tvx"], row["tvy"] = (np.nan, np.nan) if tv is None else tv
            RG.append(row)
    return summarize(split, toks, TE, RT, RG)


def summarize(split, toks, TE, RT, RG):
    lg_t = np.array([r[0] for r in RT]); m2 = np.array([r[2] for r in RT], float); m4 = np.array([r[3] for r in RT], float)
    lg = np.array([r["log"] for r in RG])
    ok2 = np.array([r["ok2"] for r in RG], float); ok4 = np.array([r["ok4"] for r in RG], float)
    lab8 = np.array([r["lab8"] for r in RG]); near8 = np.array([r["near8"] for r in RG])
    rG = np.array([r["rG"] for r in RG]); cls = np.array([r["cls"] for r in RG])
    out = dict(split=split, n_samples=int(len(toks)), teacher_counts={k: int((TE == k).sum()) for k in ("A", "B")},
               n_logs=int(len(set(lg.tolist()))), n_teacher_obj=int(len(RT)), n_cand_gt=int(len(RG)),
               teacher_obj_per_sample=float(len(RT) / len(toks)), cand_gt_per_sample=float(len(RG) / len(toks)),
               n_label8_gt=int(lab8.sum()), n_near8_gt=int(near8.sum()))
    out["precision_2m"] = ci(m2, lg_t); out["precision_4m"] = ci(m4, lg_t)
    out["recall_all_2m"] = ci(ok2, lg); out["recall_all_4m"] = ci(ok4, lg)
    out["recall_near8_2m"] = ci(ok2[near8], lg[near8]); out["recall_label8_2m"] = ci(ok2[lab8], lg[lab8])
    out["recall_label8_4m"] = ci(ok4[lab8], lg[lab8])
    out["recall_all_2m_by_dist"] = {f"{a}-{b}": ci(ok2[(rG >= a) & (rG < b)], lg[(rG >= a) & (rG < b)]) for a, b in DIST_BINS}
    out["recall_all_2m_by_class"] = {c: ci(ok2[cls == c], lg[cls == c]) for c in sorted(set(cls.tolist()))}
    tcls = np.array([r[1] for r in RT])
    out["precision_2m_by_class"] = {c: ci(m2[tcls == c], lg_t[tcls == c]) for c in sorted(set(tcls.tolist()))}
    M = [r for r in RG if r["ok2"]]
    mlg = np.array([r["log"] for r in M]); dr = np.array([r["dr"] for r in M]); dpos = np.array([r["dpos"] for r in M])
    mr = np.array([r["rG"] for r in M]); mcls = np.array([r["cls"] for r in M])
    out["dist_err_abs_range_all"] = ci(dr, mlg); out["dist_err_median"] = float(np.median(dr))
    out["bev_pos_err_all"] = ci(dpos, mlg)
    out["dist_err_by_dist"] = {f"{a}-{b}": ci(dr[(mr >= a) & (mr < b)], mlg[(mr >= a) & (mr < b)]) for a, b in DIST_BINS}
    gvx = np.array([r["gvx"] for r in M]); gvy = np.array([r["gvy"] for r in M])
    tvx = np.array([r["tvx"] for r in M]); tvy = np.array([r["tvy"] for r in M])
    gs = np.hypot(gvx, gvy); ts = np.hypot(tvx, tvy)
    ok = ~np.isin(mcls, NO_VEL) & np.isfinite(gs) & np.isfinite(ts)
    vecerr = np.hypot(tvx - gvx, tvy - gvy); spderr = np.abs(ts - gs)
    groups = dict(all=ok, moving=ok & (gs >= T.MOVE_TH), static=ok & (gs < T.MOVE_TH), fast=ok & (gs >= FAST_TH))
    out["vel_err_vec"] = {g: ci(vecerr[m], mlg[m]) for g, m in groups.items()}
    out["speed_err"] = {g: ci(spderr[m], mlg[m]) for g, m in groups.items()}
    out["n_vel_excluded_motion_na_or_noncls"] = int((~ok).sum())
    # 이동 판정(답 moving ↔ GT ≥ 0.5 m/s), 속도 가능 짝
    tmov = ts >= T.MOVE_TH; gmov = gs >= T.MOVE_TH
    out["moving_cls"] = dict(recall=float((tmov & gmov)[ok].sum() / max((gmov[ok]).sum(), 1)),
                             precision=float((tmov & gmov)[ok].sum() / max((tmov[ok]).sum(), 1)),
                             n_gt_moving=int(gmov[ok].sum()), n_t_moving=int(tmov[ok].sum()))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--splits", nargs="+", default=["navtest", "navhard"])
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    res = {}
    for s in a.splits:
        t0 = time.time()
        res[s] = run_split(s)
        res[s]["seconds"] = time.time() - t0
        print(s, json.dumps({k: res[s][k] for k in ("n_samples", "precision_2m", "recall_all_2m", "recall_label8_2m", "dist_err_abs_range_all")}), flush=True)
    res["_defs"] = __doc__
    json.dump(res, open(os.path.join(a.out_dir, "navsim_geom_metrics.json"), "w"), indent=1, ensure_ascii=False, default=float)
    print("NAVSIM_GEOM_DONE", flush=True)


if __name__ == "__main__":
    main()
