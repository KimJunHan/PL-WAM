# 신규(2026-12-15): 선택 스택의 교체 판정기(pcm_ag, 시드 하나) 재적합 + 보류 1 회 확인(CPU, navsim env). navtrain 만 읽는다.
#   tools/navsim/epdms91/{tune_ag,held_ag}.py 의 pcm_ag 변형과 같은 특징 묶음·GBDT 값(잎 63, 반복 400, lr 0.05, 묶음 5)·같은 함수(switch_lib·lang_lib·
#   fastsw). 다른 점: 언어 특징 없음, 시드 하나(3 시드 행 묶기 없음), 덤프 폴더를 인자로 받음. EC 벌점 모델·λ 는 고정(재적합 안 함).
#   fit : tune 사슬 창(36,205)로 judge.pkl 학습.   held : 보류 사슬 창(9,005)에서 단계별 EPDMS 를 한 번 잰다(결과 파일이 있으면 거부).
#   사용(navsim env): $NAVSIM_PY tools/navsim/pipeline_v4hs2/select_fit.py fit|held --dirs <dump>.. --chains <chains_ext.npz> --ego <ego.npz> \
#           --heads <heads.pt> --ec-chosen <chosen.json> --ec-learned <learned_head.pkl> --out <dir>
import argparse
import json
import os
import pickle
import sys
import time

import numpy as np

NAV = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
for s in ("ec_consistency", "epdms90", "epdms92_lang", "epdms92", "epdms91"):
    sys.path.insert(0, os.path.join(NAV, s))
import switch_lib as SL  # noqa: E402
from switch_lib import E  # noqa: E402
import fastsw as FS  # noqa: E402
import lang_lib as LL  # noqa: E402
import mapfeat92 as MF  # noqa: E402
import agfeat as AG  # noqa: E402

LL.LANG_KEYS["ag"] = "af"                       # tune_ag.py 와 같은 등록(열 순서)
GROUPS = ("risk", "score", "len", "traj", "ego", "ecpen", "featcos", "ctx", "map", "ag")   # = tune_ag.VARIANTS["pcm_ag"]["groups"]
H = dict(max_iter=400, lr=0.05, leaves=63)      # = tune_ag.H
RULE = {"rule": "A", "params": {"tau": 0.2, "delta": 0.1}}
BAG, THETA = 5, 0.0


def load(a, split):
    """덤프 → d(+mf, af), EC, risk, p, 벌점 표, λ."""
    d = SL.load_multi(a.dirs, a.chains, split, a.ego)
    tok, mf, af = [], [], []
    for dd in a.dirs:
        t = np.load(os.path.join(dd, "modes.npz"))["tokens"]
        z = np.load(MF.run_dir(dd)); assert np.array_equal(z["tokens"], t)
        q = os.path.join(dd, "agfeat.npz")
        x = np.load(q)["af"] if os.path.exists(q) else AG.compute_dir(dd)
        tok.append(t.astype(str)); mf.append(z["mf"]); af.append(x)
    ix = {t: i for i, t in enumerate(np.concatenate(tok))}; j = np.array([ix[t] for t in d["tokens"]])
    d["mf"], d["af"] = (np.concatenate(v)[j].astype(np.float64) for v in (mf, af))
    if not (np.isfinite(d["mf"]).all() and np.isfinite(d["af"]).all()):
        raise RuntimeError("비유한 지도·에이전트 특징")
    ch = json.load(open(a.ec_chosen)); lh = pickle.load(open(a.ec_learned, "rb"))   # 이 프로젝트가 만든 신뢰 파일
    if ch["mode"] != "A_then_pen" or ch["pen"] != "learned" or lh["features"] != E.KIN_NAMES:
        raise SystemExit("EC 벌점 설정이 다르다")
    os.makedirs(a.out, exist_ok=True)
    EC = SL.ec_tables(d, os.path.join(a.out, f"ec_{split}.npz"))
    risk, p = E.safety_risk(d, a.heads)
    return d, EC, risk, p, SL.ec_pen_table(lh["model"], SL.kin_all(d)), ch["lam"]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("what", choices=["fit", "held"]); ap.add_argument("--dirs", nargs="+", required=True)
    for k in ("chains", "ego", "heads", "ec-chosen", "ec-learned", "out"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(); t0 = time.time()
    J, HJ = os.path.join(a.out, "judge.pkl"), os.path.join(a.out, "held_eval.json")
    if a.what == "held" and os.path.exists(HJ):
        raise SystemExit(f"{HJ} 있음 — 보류는 한 번만 읽는다")
    d, EC, risk, p, pen, lam = load(a, "tune" if a.what == "fit" else "held")
    P = FS.prep(d, p, None)
    base = LL.sequential3(d, risk, p, None, RULE, pen, lam)
    print(f"[{a.what}] token {len(base)} 적재 {time.time() - t0:.0f}s", flush=True)
    if a.what == "fit":
        X, y, g = LL.train_rows3(d, p, P, base, pen, EC, np.arange(len(base)), GROUPS)
        m = SL.fit_bag(X, y, d["log"][g], B=BAG, **H)
        rec = dict(model=m, variant="pcm_ag", theta=THETA, groups=list(GROUPS), heads=os.path.abspath(a.heads), ec_learned=os.path.abspath(a.ec_learned),
                   trained_on=f"navtrain tune {len(base)} token", rows=len(y), dirs=[os.path.abspath(x) for x in a.dirs], bag=BAG, **H)
        with open(J + ".tmp", "wb") as f:
            pickle.dump({a.seed: rec}, f)
        os.replace(J + ".tmp", J)
        print(f"FIT_DONE 행 {len(y)} 열 {X.shape[1]} {time.time() - t0:.0f}s", flush=True); return
    mm = pickle.load(open(J, "rb"))[a.seed]
    if mm["heads"] != os.path.abspath(a.heads) or tuple(mm["groups"]) != GROUPS:
        raise SystemExit("판정기와 안전 헤드·특징이 맞지 않는다")
    new = LL.sequential3(d, risk, p, P, RULE, pen, lam, mm["model"], THETA, GROUPS, "riskcap")
    nopen = np.full_like(pen, np.nan)
    picks = dict(top1=d["sel"], safetyfilter=LL.sequential3(d, risk, p, None, RULE, nopen, lam), safetyfilter_ec=base, safetyfilter_ec_agswitch=new)
    ev = {k: E.evaluate(d, v, EC) for k, v in picks.items()}
    rep = dict(n=len(new), note="navtrain 보류 사슬 창, 한 번만 평가, EC 포함 token EPDMS", metrics={k: v[0] for k, v in ev.items()},
               delta_vs_top1={k: E.cluster_boot(ev["top1"][1], v[1], d["log"]) for k, v in ev.items() if k != "top1"},
               switch_rate=float((new != base).mean()), seconds=time.time() - t0)
    json.dump(rep, open(HJ + ".tmp", "w"), indent=1, ensure_ascii=False); os.replace(HJ + ".tmp", HJ)
    print("HELD_DONE", json.dumps({k: round(v["epdms"], 3) for k, v in rep["metrics"].items()}), flush=True)


if __name__ == "__main__":
    main()
