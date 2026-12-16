# 신규(2026-12-16): 발표용 절제 결과를 슬라이드 27(b)·29·31(a) 와 논문 절제 표의 칸으로 모은다(값 복사·평균만, 판정 없음). 없는 값은 [TBD].
import json
import os
import sys

import numpy as np

A = sys.argv[1] if len(sys.argv) > 1 else "results/present/abl"; OUT = sys.argv[2] if len(sys.argv) > 2 else "results/present/summary"
J = lambda *p: json.load(open(os.path.join(A, *p))) if os.path.exists(os.path.join(A, *p)) else None
f = lambda x, n=3: "[TBD]" if x is None else f"{x:.{n}f}"
V, T = ("ref", "off", "shuffle", "off_det", "off_map", "off_plan", "k_off", "no_future", "no_prior", "off_all"), {}
for v in V:
    s, d, p = J(v, "summary.json"), J(v, "metrics_summary.json"), J(v, "plan_ablation.json")
    m = s["metrics"] if s else {}
    T[v] = dict(mAP=m.get("mAP"), NDS=m.get("NDS"), map=m.get("mAP_normal"), AMOTA=m.get("tracking/amota"), mAVE=d["tp_errors"]["vel_err"] if d else None,
                L2=m["planning"]["L2"]["avg"] if s else None, col=100 * m["planning"]["collision"]["avg"] if s else None, plan=p["rows"] if p else None, n=p["n_eval"] if p else None)
L = ["# 발표용 nuScenes 절제 결과(같은 체크포인트, 결정적 연산; 검출·지도·추적은 검증 6,019 표본, 계획 L2·충돌과 후보 선택은 미래 3 s 정답이 모두 있는 표본 "+str(next((T[v]["n"] for v in V if T[v]["n"]), "[TBD]"))+" 개)", "", "| 구성 | mAP | NDS | 지도 mAP | AMOTA | mAVE | L2 평균 (m) | 충돌 (%) |", "|---|---|---|---|---|---|---|---|"]
K = dict(ref="PL-WAM", off="A1 비전-언어 모델 융합 끔(기하 사전은 유지)", shuffle="A2 섞기", off_det="A4 검출 융합 끔", off_map="A4 지도 융합 끔", off_plan="A4 계획 융합 끔", k_off="장면 키 끔", no_future="장면 키에서 미래 점유 제거", no_prior="기하 사전 제거", off_all="비전-언어 모델 정보 전부 끔(융합·기하 사전)")
for v in V:
    t = T[v]; L.append(f"| {K[v]} | {f(t['mAP'])} | {f(t['NDS'])} | {f(t['map'])} | {f(t['AMOTA'])} | {f(t['mAVE'])} | {f(t['L2'])} | {f(t['col'])} |")
L += ["", "| 후보 선택 | L2 평균 (m) | 충돌 (%) |", "|---|---|---|"]
R = T["ref"]["plan"]
for k, n in (("none", "재채점 없음"), ("occ", "미래 점유 재채점만"), ("box", "미래 점유 + 상자 재채점"), ("splat", "미래 점유 + splat 재채점(PL-WAM)"), ("oracle", "L2 기준 최선 후보(진단)")):
    L.append(f"| {n} | {f(R[k]['L2']['avg']) if R else '[TBD]'} | {f(100 * R[k]['collision']['avg']) if R else '[TBD]'} |")
for v, n in (("off", "융합 끔"), ("off_all", "정보 전부 끔"), ("shuffle", "섞기")):
    o = T[v]["plan"]
    for k, kn in (("splat", "선택"), ("oracle", "L2 기준 최선 후보")):
        L.append(f"| 기하정보 비전-언어 모델 {n}: {kn} | {f(o[k]['L2']['avg']) if o else '[TBD]'} | {f(100 * o[k]['collision']['avg']) if o else '[TBD]'} |")
L += ["", "| 0.5 s 미래 점유 soft IoU 오차 | 직전 장면 복사 | 현재 장면 | MeanFlow 예측 | 표본 |", "|---|---|---|---|---|"]
FL = {}
for v, n in (("flog_stage1", "1단계"), ("flog_stage2", "2단계"), ("ref", "최종")):
    p = os.path.join(A, v, "flog.jsonl")
    if not os.path.exists(os.path.join(A, v, "INFER_DONE")):
        L.append(f"| {n} | [TBD] | [TBD] | [TBD] | |"); continue
    r = [json.loads(x) for x in open(p)]; r = [x for x in r if x["valid"] > 0]          # 직전 프레임이 없는 장면 첫 표본은 뺀다
    FL[v] = dict(copy=float(np.mean([x["e_copy_prev"] for x in r])), cur=float(np.mean([x["e_cur"] for x in r])), mf=float(np.mean([x["e_mf"] for x in r])), n=len(r))
    L.append(f"| {n} | {FL[v]['copy']:.3f} | {FL[v]['cur']:.3f} | {FL[v]['mf']:.3f} | {len(r)} |")
g = J("..", "geom_accuracy.json")
if g:
    L += ["", "| 기하 정확도 | 점수 문턱 | 공통 짝 | 재현율 | 정밀도 | 거리 오차 (m) | 0–10 / 10–20 / 20–30 / 30–50 m | 속도 오차 전체/이동/정지 (m/s) |", "|---|---|---|---|---|---|---|---|"]
    for s, n in (("vlm", "기하정보 비전-언어 모델"), ("scene", "카메라 장면 모듈(검출 수를 맞춤)"), ("vlm_pair035", "기하정보 비전-언어 모델(참고)"), ("scene_035", "카메라 장면 모듈(문턱 0.35, 참고)")):
        m = g["models"][s]; th = m["thr"] if not isinstance(m["thr"], dict) else "/".join(f"{x:g}" for x in m["thr"].values())
        L.append(f"| {n} | {th if isinstance(th, str) else f(th)} | {m['n_common']} | {f(m['recall'])} | {f(m['precision'])} | {f(m['dist_all'])} | {' / '.join(f(x) for x in m['dist_bins'].values())} | {f(m['vel_all'])} / {f(m['vel_moving'])} / {f(m['vel_static'])} |")
P = "results/nusc_pipeline/summary_final.json"
if os.path.exists(P) and T["ref"]["mAP"] is not None:                                  # 같은 설정인데 연산 순서만 다르다 → 차이는 반올림 수준이어야 한다
    c = json.load(open(P))["metrics"]; d = {k: abs(c[k] - T["ref"][q]) for k, q in (("mAP", "mAP"), ("NDS", "NDS"), ("mAP_normal", "map"))}; d["L2"] = abs(c["planning"]["L2"]["avg"] - T["ref"]["L2"])
    L += ["", f"공식 평가와 기준 실행의 차이: {d} → {'일치(0.002 이내)' if max(d.values()) <= 0.002 else '[주의] 0.002 초과 — 원인 확인 전에는 쓰지 않는다'}"]
json.dump(dict(variants=T, flog=FL, geom=g), open(OUT + ".json", "w"), indent=1, ensure_ascii=False); open(OUT + ".md", "w").write("\n".join(L) + "\n"); print("\n".join(L))
