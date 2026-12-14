# 수정(2026-12-14): 새 파일 — v2 교사 체인(GRPO full_s0) NAVSIM 평가 결과 모음. scripts/navsim/eval_v2chain_20261215.sh 마지막 단계.
"""각 선택 단계(top-1 → 안전 필터 → 승차감 일관성 → 교체 판정기)의 공식 채점 CSV 에서 EPDMS 를 읽어 하나의 json 으로 쓴다.
  navtest: CSV 의 navtest token 행 전부 valid 여야 하고(tools/navsim/navsim_check_pdm_csv.py 와 같은 규칙), EPDMS = score 열 평균,
           세부 지표 = 같은 행들의 열 평균.
  navhard: CSV 의 extended_pdm_score_combined 행(2단계 집계, scripts/navsim/run_navhard_eval_cpu8.sh 가 navhard_pred_tools.py 로 검사)
           — 단순 평균은 navhard EPDMS 가 아니다. 세부 지표도 그 행 값.
보고 규칙(사용자): 최종 단계(교체 판정기까지 적용) 값만 보고. 앞 단계 값은 표 tab:navsimabl 용으로 함께 기록만 한다.
사용(navsim env): python -I tools/navsim/summarize_v2chain_20261215.py --evd evaluation/navsim_v2chain_20261215 --out <json>
"""
import argparse
import glob
import json
import os
import pickle

import pandas as pd

# 수정(2026-12-14): 최종 단계 = epdms91 에이전트·언어 교체 판정기(agswitch, pcm_ag_lang θ0). epdms90 switch 는 뺐다(사용자 결정 12-14).
STAGES = [("top1", "GRPO top-1"), ("safetyfilter", "+ Safety filter"), ("safetyfilter_ec", "+ Ride-comfort consistency"),
          ("safetyfilter_ec_agswitch", "+ Agent/language switch judge (final)")]
# 수정(2026-12-14): 비교 기준 = 옛 서버 공식 결과(사용자 결정 12-14). 값은 옛 CSV 에서 이 파일의 같은 함수로 다시 읽어 확인한다(--old-ev).
OLD_STATED = dict(navtest={0: 91.128, 1: 91.073, 2: 91.040}, navhard={0: 35.64, 1: 37.05, 2: 35.40})
OLD_STAGES = ("safetyfilter_ec", "safetyfilter_ec_agswitch")


def old_reference(old_ev, infos):
    ref = dict(source="옛 서버 공식 채점 CSV(evaluation/grpo_navsim_safe_20261116/full_s<seed>[_navhard]_<stage>/epdms)",
               old_ev=old_ev, stated_final_x100=OLD_STATED, per_seed={})
    for sd in (0, 1, 2):
        e = {}
        for st in OLD_STAGES:
            a = latest_csv(os.path.join(old_ev, f"full_s{sd}_{st}", "epdms"))
            b = latest_csv(os.path.join(old_ev, f"full_s{sd}_navhard_{st}", "epdms"))
            e[st] = dict(navtest_epdms=navtest(a, infos)["epdms"] if a else None, navhard_epdms=navhard(b)["epdms"] if b else None)
        fin = e["safetyfilter_ec_agswitch"]
        for sp in ("navtest", "navhard"):   # 기록된 값(소수 2~3 자리)과 CSV 재계산이 맞는지
            v = fin[f"{sp}_epdms"]
            if v is not None and abs(100 * v - OLD_STATED[sp][sd]) > 0.006:
                raise SystemExit(f"옛 기준 s{sd} {sp}: CSV {100 * v:.3f} != 기록 {OLD_STATED[sp][sd]}")
        ref["per_seed"][sd] = e
    for sp in ("navtest", "navhard"):
        vs = [ref["per_seed"][sd]["safetyfilter_ec_agswitch"][f"{sp}_epdms"] for sd in (0, 1, 2)]
        ref[f"final_{sp}_mean3"] = None if None in vs else sum(vs) / 3
    return ref


def is_true(col):
    return col.astype(str).str.lower().eq("true")


def latest_csv(d):
    fs = sorted(glob.glob(os.path.join(d, "*.csv")), key=os.path.getmtime)
    return fs[-1] if fs else None


def navtest(csv, infos):
    exp = set(pickle.load(open(infos, "rb"))["metadata"]["eval_tokens"])
    df = pd.read_csv(csv, index_col=0)
    rows = df[df["token"].isin(exp)]
    bad = int((~is_true(rows["valid"])).sum())
    miss = len(exp - set(rows["token"]))
    if bad or miss:
        raise SystemExit(f"{csv}: invalid {bad}, missing {miss} — 보고하지 않는다")
    cols = [c for c in rows.columns if c not in ("token", "valid")]
    m = rows[cols].apply(pd.to_numeric, errors="coerce").mean()
    return dict(epdms=float(m["score"]), n=len(rows), csv=csv, sub={k: float(m[k]) for k in cols if k in m.index})


def navhard(csv):
    df = pd.read_csv(csv, index_col=0)
    agg = df.set_index("token").reindex(["extended_pdm_score_stage_one", "extended_pdm_score_stage_two",
                                         "extended_pdm_score_combined"])
    if not (is_true(agg["valid"]).all() and agg["score"].notna().all()):
        raise SystemExit(f"{csv}: 2단계 집계 행 없음/invalid")
    r = agg.loc["extended_pdm_score_combined"]
    cols = [c for c in agg.columns if c not in ("valid",)]
    return dict(epdms=float(r["score"]), stage_one=float(agg.loc["extended_pdm_score_stage_one", "score"]),
                stage_two=float(agg.loc["extended_pdm_score_stage_two", "score"]), csv=csv,
                sub={k: float(pd.to_numeric(r[k], errors="coerce")) for k in cols})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--evd", required=True)
    ap.add_argument("--infos", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--meta", default=None, help="체크포인트·캐시 등 기록용 json(선택)")
    ap.add_argument("--seed", type=int, default=0)   # 수정(2026-12-14)
    ap.add_argument("--old-ev", default=None, help="옛 공식 결과 폴더(비교 기준)")   # 수정(2026-12-14)
    a = ap.parse_args()
    res = dict(metric="EPDMS (navsim v2 scorer @0a380a9)", report_rule="최종 단계(+ agswitch)만 보고", seed=a.seed, stages={})
    for key, name in STAGES:
        e = {"name": name}
        for split in ("navtest", "navhard"):
            d = os.path.join(a.evd, f"{split}_{key}", "epdms")
            csv = latest_csv(d) if os.path.isdir(d) else None
            if csv is None:
                e[split] = None
                continue
            e[split] = navtest(csv, a.infos) if split == "navtest" else navhard(csv)
        res["stages"][key] = e
    fin = res["stages"]["safetyfilter_ec_agswitch"]
    res["final"] = dict(navtest_epdms=(fin["navtest"] or {}).get("epdms"), navhard_epdms=(fin["navhard"] or {}).get("epdms"))
    if a.old_ev:   # 수정(2026-12-14): 옛 공식 값(같은 시드·3 시드)을 새 값 옆에
        ref = old_reference(a.old_ev, a.infos)
        res["old_official"] = ref
        o = ref["per_seed"][a.seed]["safetyfilter_ec_agswitch"]
        res["final_vs_old"] = {sp: dict(new=res["final"][f"{sp}_epdms"], old_same_seed=o[f"{sp}_epdms"], old_mean3=ref[f"final_{sp}_mean3"],
                                        delta_same_seed=None if res["final"][f"{sp}_epdms"] is None or o[f"{sp}_epdms"] is None
                                        else res["final"][f"{sp}_epdms"] - o[f"{sp}_epdms"]) for sp in ("navtest", "navhard")}
    if a.meta and os.path.exists(a.meta):
        res["meta"] = json.load(open(a.meta))
    tmp = a.out + ".tmp"
    json.dump(res, open(tmp, "w"), indent=1, ensure_ascii=False)
    os.replace(tmp, a.out)
    print(f"{'단계':<30} {'navtest EPDMS':>14} {'navhard EPDMS':>14}")
    for key, name in STAGES:
        e = res["stages"][key]
        f = lambda s: "-" if e[s] is None else f"{100 * e[s]['epdms']:.2f}"
        print(f"{name:<30} {f('navtest'):>14} {f('navhard'):>14}")
    if "old_official" in res:   # 수정(2026-12-14)
        for sp in ("navtest", "navhard"):
            c = res["final_vs_old"][sp]
            g = lambda v: "-" if v is None else f"{100 * v:.2f}"
            print(f"[옛 공식 대비] {sp}: 새 s{a.seed} {g(c['new'])} | 옛 s{a.seed} {g(c['old_same_seed'])} | 옛 3 시드 평균 {g(c['old_mean3'])}")
    print(f"[최종] navtest {res['final']['navtest_epdms']}  navhard {res['final']['navhard_epdms']} → {a.out}")


if __name__ == "__main__":
    main()
