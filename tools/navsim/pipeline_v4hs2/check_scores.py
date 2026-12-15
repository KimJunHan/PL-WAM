# 신규(2026-12-15): 공식 채점 CSV 검사(CPU) — 공용 검사기(navsim_check_pdm_csv.py, navhard_pred_tools.py)가 보지 않는 중복 행·비유한 값·행 수를 본다.
#   통과 조건: token 행 수 = 기대 수(navtest 12,146, navhard 5,912), 중복·누락·남는 token 0, 모두 valid, 점수와 부분 점수 유한·0–1,
#   집계 행이 하나씩 있고 유한, navtest 는 행 평균 = devkit 집계 = 채점 로그의 EPDMS. EC(two_frame_extended_comfort)는 직전 프레임이 없으면 비어 있을 수 있다.
#   사용: python check_scores.py --split navtest|navhard --csv-dir <epdms 폴더> --log <score.log> --infos <info pkl>
import argparse
import glob
import os
import pickle
import re

import numpy as np
import pandas as pd

N = dict(navtest=12146, navhard=5912)
AGG = dict(navtest=["average_all_frames"], navhard=["extended_pdm_score_stage_one", "extended_pdm_score_stage_two", "extended_pdm_score_combined"])
VAL = dict(navtest=r"^EPDMS \(score\) = ([0-9.]+)", navhard=r"^EPDMS navhard two-stage \(combined\) = ([0-9.]+)")


def check(split, df, exp, stage1, shown):
    bad = []
    agg = df[df["token"].isin(AGG[split])]; rows = df[~df["token"].isin(AGG[split])]
    dup = int(rows["token"].duplicated().sum()); t = set(rows["token"])
    if len(exp) != N[split] or len(rows) != N[split] or dup or t != exp:
        bad.append(f"행 {len(rows)}, 기대 {N[split]}(info {len(exp)}), 중복 {dup}, 누락 {len(exp - t)}, 남음 {len(t - exp)}")
    if sorted(agg["token"]) != sorted(AGG[split]):
        bad.append(f"집계 행 {agg['token'].tolist()}")
    v = ~df["valid"].astype(str).str.lower().eq("true")
    if v.any():
        bad.append(f"valid 아님 {int(v.sum())} 행 {df['token'][v].tolist()[:3]}")
    sub = [c for c in df.columns if c not in ("token", "valid", "score") and "two_frame_extended_comfort" not in c]
    parts = [(rows, sub)] if split == "navtest" else [
        (rows[rows["token"].isin(stage1)], [c for c in sub if c.endswith("_stage_one")]), (rows[~rows["token"].isin(stage1)], [c for c in sub if c.endswith("_stage_two")])]
    for r, cols in parts + [(agg, [])]:
        x = r[cols + ["score"]].apply(pd.to_numeric, errors="coerce").to_numpy(float)
        k = ~(np.isfinite(x) & (x >= 0) & (x <= 1 + 1e-9)).all(1)
        if k.any():
            bad.append(f"비유한 또는 0–1 밖 값 {int(k.sum())} 행 {r['token'][k].tolist()[:3]}")
    if not bad:
        s = dict(zip(agg["token"], agg["score"].astype(float)))
        val = s[AGG[split][-1]]
        if split == "navtest" and abs(rows["score"].astype(float).mean() - val) > 1e-6:
            bad.append(f"행 평균 {rows['score'].mean()} ≠ 집계 {val}")
        if abs(val - shown) > 1e-4:
            bad.append(f"로그의 EPDMS {shown} ≠ CSV {val}")
    return bad


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--split", choices=list(N), required=True)
    for k in ("csv-dir", "log", "infos"):
        ap.add_argument("--" + k, required=True)
    a = ap.parse_args()
    f = glob.glob(os.path.join(a.csv_dir, "*.csv")); m = re.findall(VAL[a.split], open(a.log, errors="replace").read(), re.M)
    if len(f) != 1 or len(m) != 1:
        raise SystemExit(f"[채점 검사 실패] CSV {len(f)} 개, EPDMS 줄 {len(m)} 개(하나씩이어야 함)")
    meta = pickle.load(open(a.infos, "rb"))["metadata"]          # 프로젝트 자체 info pkl(신뢰 자료)
    bad = check(a.split, pd.read_csv(f[0], index_col=0), set(map(str, meta["eval_tokens"])), set(map(str, meta["navhard"]["stage1_tokens"])) if a.split == "navhard" else set(), float(m[0]))
    if bad:
        raise SystemExit("[채점 검사 실패] " + f[0] + "\n" + "\n".join(bad))
    print(f"SCORES_OK {a.split} {N[a.split]} 행, 중복 0, 모두 유한, EPDMS {m[0]}")


if __name__ == "__main__":
    main()
