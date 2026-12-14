# 신규(2026-12-14): v4HS2 판 nuScenes 최종 단계(MCMC 정답 미세조정 EMA) val 1 회 요약 — tools/c2_final_v4h/summary_final_v4hs.py 와 같은 읽기 규칙
#   (tools/test.py 표준 출력의 지표 dict 줄 + eval_nusc_planning.py 의 planning_nusc.json), 경로를 인자로 받는다. 판정 규칙 없음(값 비교 보고).
"""사용: python tools/teacher_v4hs2/summary_nusc_v4hs2.py --eval_dir <dir> --out <json>
보고 지표(논문 표와 같은 규약: 순차 평가 test_seq, 계획은 SparseDrive/HiP-AD 평가기):
  검출 mAP·NDS, 지도 mAP(mAP_normal), 추적 AMOTA(tracking/amota, 재연결 후), 모션 minADE(car·pedestrian), 계획 L2(1/2/3 s·평균)·충돌률(obj_box_col)."""
import argparse
import ast
import glob
import json
import os
import re

PAPER = {"mAP": .424, "NDS": .535, "mAP_normal": .571, "tracking/amota": .406, "L2_avg": .56, "col_avg": .0007}     # HiP-AD 논문 Table 3·4


def last_metrics(d):
    logs = sorted(glob.glob(os.path.join(d, "eval_*.log")))
    if not logs:
        raise SystemExit(f"평가 로그 없음 {d}/eval_*.log")
    for line in reversed(open(logs[-1]).read().splitlines()):
        if line.startswith("{'mAP'"):
            return {k: (float(v) if isinstance(v, str) else v) for k, v in ast.literal_eval(re.sub(r"\b(nan|inf)\b", r"'\1'", line)).items()}
    raise SystemExit(f"지표 줄 없음 {logs[-1]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval_dir", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    m = last_metrics(a.eval_dir)
    p = json.load(open(os.path.join(a.eval_dir, "planning_nusc.json")))
    det = json.load(open(os.path.join(a.eval_dir, "metrics_summary.json")))
    if abs(det["mean_ap"] - m["mAP"]) > 1e-6 or abs(det["nd_score"] - m["NDS"]) > 1e-6:
        raise SystemExit("metrics_summary.json 과 표준 출력 지표가 다르다 — 다른 실행의 로그?")
    m["L2_avg"] = p["L2"]["avg"]; m["col_avg"] = p["obj_box_col"]["avg"]
    rep = {k: m.get(k) for k in ("mAP", "NDS", "mAP_normal", "ped_crossing", "divider", "boundary", "tracking/amota", "tracking/amotp",
                                 "car_min_ade_err", "car_min_fde_err", "car_miss_rate_err", "car_EPA",
                                 "pedestrian_min_ade_err", "pedestrian_min_fde_err", "pedestrian_miss_rate_err", "pedestrian_EPA")}
    rep["planning"] = dict(L2=p["L2"], collision=p["obj_box_col"], obj_col=p["obj_col"], n_eval=p["n_eval"])
    cmp_ = {}
    lines = [f"nuScenes val 1 회(순차 규약 test_seq, 결정적 커널) — {a.eval_dir}"]
    for k in ("mAP", "NDS", "mAP_normal", "tracking/amota", "L2_avg", "col_avg"):
        v = float(m[k]); low = k in ("L2_avg", "col_avg")
        cmp_[k] = dict(value=v, hipad_paper=PAPER[k], better_than_paper=bool(v < PAPER[k] if low else v > PAPER[k]))
        lines.append(f"{k:16s} {v:.4f} | HiP-AD 논문 {PAPER[k]}")
    lines.append(f"minADE car {m.get('car_min_ade_err')} ped {m.get('pedestrian_min_ade_err')} | L2 1/2/3 s {p['L2']['1s']:.3f}/{p['L2']['2s']:.3f}/{p['L2']['3s']:.3f}")
    out = dict(metrics=rep, compare=cmp_, all_metrics=m)
    json.dump(out, open(a.out + ".tmp", "w"), indent=1, ensure_ascii=False); os.replace(a.out + ".tmp", a.out)
    open(os.path.splitext(a.out)[0] + ".txt", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
