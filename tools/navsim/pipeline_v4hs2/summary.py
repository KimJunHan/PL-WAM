# 신규(2026-12-15): NAVSIM 최종 요약 — 공식 채점 로그(navsim_check_pdm_csv.py, navhard_pred_tools.py csv 출력)에서 EPDMS 를 읽는다. 검사 OK 줄이 없으면 멈춘다.
#   사용: python tools/navsim/pipeline_v4hs2/summary.py --eval <eval 폴더> --held <held_eval.json> --grpo <run_s0> --out <json>
import argparse
import json
import os
import re

PAT = dict(navtest=(r"^OK: navtest 12146 scenes, all valid", r"^EPDMS \(score\) = ([0-9.]+)"),
           navhard=(r"^OK: navhard 5912 token.*모두 valid", r"^EPDMS navhard two-stage \(combined\) = ([0-9.]+)"))


def main():
    ap = argparse.ArgumentParser()
    for k in ("eval", "held", "grpo", "out"):
        ap.add_argument("--" + k, required=True)
    a = ap.parse_args(); r = dict(epdms={})
    for sp, (ok, val) in PAT.items():
        for d in ("top1", "sf_ec_ag"):
            p = os.path.join(a.eval, sp, d, "score.log"); t = open(p, errors="replace").read()
            m = re.findall(val, t, re.M)
            if not re.search(ok, t, re.M) or len(m) != 1 or f"SCORES_OK {sp} " not in t:
                raise SystemExit(f"{p}: 검사 OK 줄(공용·check_scores.py) 또는 EPDMS 줄이 없다(또는 둘 이상)")
            r["epdms"].setdefault(sp, {})[d] = float(m[0]) * 100
    g3 = os.path.join(a.grpo, "G3_STOP.json")
    r.update(held_navtrain=json.load(open(a.held))["metrics"], grpo_stopped_early=json.load(open(g3)) if os.path.exists(g3) else None, seeds=1)
    json.dump(r, open(a.out, "w"), ensure_ascii=False, indent=1)
    for sp, v in r["epdms"].items():
        print(f"{sp}: EPDMS 선택 전(top-1) {v['top1']:.2f} → 선택 스택(안전 필터·EC·교체 판정) {v['sf_ec_ag']:.2f}")
    print("GRPO 감시 중단:", "있음(보고에 적을 것)" if r["grpo_stopped_early"] else "없음")


if __name__ == "__main__":
    main()
