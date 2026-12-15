# 신규(2026-12-15): 교체 판정기(언어 특징 없음, pcm_ag)의 navtest·navhard 적용 — tools/navsim/epdms91/apply_ag_split.py 사본(원본 무수정).
#   바뀐 것: 교사 답(lang) 입력·특징 제거(현재 교사는 답을 생성하지 않는다), 허용 변형 pcm_ag, 판정기 파일 = select_fit.py 산출(시드 하나), 옛 덤프 대조 제거.
#   선택 절차·단언 (1)–(3)·산출 형식은 원본과 같다. 선택·튜닝 없음.
"""입력: 에이전트 덤프 modes.npz(dump_eval_split_agent.py — 기준 navsim_pred.pkl 과 비트 일치 검증 끝; 지도·에이전트 키 포함),
  그 시드의 안전 헤드(heads_x)·규칙 A(τ0.2 δ0.1), EC 선택 chosen.json·learned_head.pkl, 기존 EC 선택 적용 결과(picks.npz·pred),
  판정기 judge.pkl(tools/navsim/pipeline_v4hs2/select_fit.py, variant pcm_ag, theta 0).
특징: tune 과 같은 함수 — 지도 mapfeat92.features_chunk(run_dir), 에이전트 agfeat.compute_dir,
  판정기 열 = lang_lib.feats3(groups = models.pkl 의 groups). 순차 선택 = lang_lib.sequential3(tune·held 와 같은 함수).
단언: (1) 판정기를 끈 순차 선택 = switch_lib.run_sequential = 기존 EC 선택 적용 결과(picks.npz new), token 마다.
      (2) 새 선택 = 기존 EC 선택인 token 은 EC pred 와 비트 동일, = 원 선택이면 기준 pred 와 비트 동일.
      (3) 교체 대상은 거부 후보가 아니고 위험 ≤ max(위험_c, τ).
산출(--out-dir, 새 폴더): navsim_pred.pkl, picks.npz, apply_stats.json.
"""
import argparse
import json
import os
import pickle
import sys
import time

import numpy as np

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "epdms91")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "epdms92"))
sys.path.insert(0, os.path.join(HERE, "..", "epdms92_lang"))
sys.path.insert(0, os.path.join(HERE, "..", "epdms90"))
sys.path.insert(0, os.path.join(HERE, "..", "ec_consistency"))
import apply_ec_split as AE  # noqa: E402
import switch_lib as SL  # noqa: E402
from switch_lib import C, E  # noqa: E402
import fastsw as FS  # noqa: E402
import lang_lib as LL  # noqa: E402
import mapfeat92 as MF  # noqa: E402
import agfeat as AG  # noqa: E402
import atomic_feats as AF  # noqa: E402

LL.LANG_KEYS["ag"] = "af"   # tune_ag.py 와 같은 등록
assert list(LL.LANG_KEYS) == ["lang", "langS", "ag"], LL.LANG_KEYS   # 검토 A: 열 순서가 학습 때와 같아야 함(폭만으로는 못 잡음)


def main():
    ap = argparse.ArgumentParser()
    for k in ("modes-dir", "ref-pred", "ec-dir", "heads", "rule-json", "ec-chosen", "ec-learned", "models", "infos", "out-dir"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--mapping", choices=["navtest", "navhard"], required=True)
    a = ap.parse_args()
    t0 = time.time()
    if os.path.exists(a.out_dir) and os.listdir(a.out_dir):
        raise SystemExit(f"{a.out_dir} 가 비어 있지 않다")
    ver = json.load(open(os.path.join(a.modes_dir, "verify.json")))
    if not ver["all_bit_identical"] or not ver["token_set_equal_ref"] or os.path.abspath(a.ref_pred) != ver["ref_pred"]:
        raise SystemExit("덤프 검증 실패 또는 --ref-pred 불일치")
    zn = np.load(os.path.join(a.modes_dir, "modes.npz"))
    # 아래 pkl 은 모두 이 프로젝트 체인이 만든 신뢰 출처 파일(공식 pred 사전, sklearn 모델)이다.
    ref = pickle.load(open(a.ref_pred, "rb"))
    ecp = pickle.load(open(os.path.join(a.ec_dir, "navsim_pred.pkl"), "rb"))
    ecpk = np.load(os.path.join(a.ec_dir, "picks.npz"))
    models = pickle.load(open(a.models, "rb"))
    mm = models[a.seed]
    if os.path.abspath(a.heads) != mm["heads"] or os.path.abspath(a.ec_learned) != mm["ec_learned"]:
        raise SystemExit("판정기를 학습할 때 쓴 안전 헤드·EC 벌점 모델과 다르다")
    if mm["variant"] != "pcm_ag" or float(mm["theta"]) != 0.0 or mm["model"] is None:
        raise SystemExit(f"허용 안 되는 판정기 설정 {mm['variant']} {mm['theta']}")
    groups = tuple(mm["groups"]); theta = 0.0
    d = C.load_modes_only(a.modes_dir)
    d["cmd"] = zn["cmd"]
    toks = [str(t) for t in d["tokens"]]
    if set(toks) != set(ref) or set(toks) != set(ecp):
        raise SystemExit("token 집합이 기준/EC pred 와 다르다")
    # 지도·에이전트 특징(덤프 순서) — tune 과 같은 함수
    mf, af = AF.feats(a.modes_dir, MF, AG)
    d["mf"], d["af"] = mf.astype(np.float64), af.astype(np.float64)
    rec = AE.infos_table(a.infos)
    prev = AE.prev_navtest(toks, rec) if a.mapping == "navtest" else AE.prev_navhard(toks)
    order = AE.topo(toks, prev)
    D = {k: v[order] for k, v in d.items()}
    D["tokens"] = np.array(toks)[order]
    D["poses"] = D["poses16"].astype(np.float64)
    D["ego"] = np.stack([rec[t][0] for t in D["tokens"]])
    pos = {t: i for i, t in enumerate(D["tokens"])}
    D["prev"] = np.array([pos[prev[t]] if t in prev else -1 for t in D["tokens"]])
    assert all(p < i for i, p in enumerate(D["prev"]))
    for k in ("mf", "af"):
        if not np.isfinite(D[k]).all():
            raise RuntimeError(f"비유한 특징 {k}")
    risk, p = E.safety_risk(D, a.heads)
    rule = json.load(open(a.rule_json))
    if rule.get("rule", "A") != "A" or rule["params"]["tau"] != 0.2 or rule["params"]["delta"] != 0.1:
        raise SystemExit("규칙이 tune 과 다르다")
    ch = json.load(open(a.ec_chosen))
    if ch["mode"] != "A_then_pen" or ch["pen"] != "learned":
        raise SystemExit("허용 안 되는 EC 설정")
    lh = pickle.load(open(a.ec_learned, "rb"))
    if lh["features"] != E.KIN_NAMES:
        raise RuntimeError("EC 벌점 특징 이름 불일치")
    pen = SL.ec_pen_table(lh["model"], SL.kin_all(D))
    lam = ch["lam"]
    # (1) 판정기 끈 순차 선택 = switch_lib = 기존 EC 선택
    pos_ = FS.positions(D)
    base = LL.sequential3(D, risk, p, None, rule, pen, lam, pos=pos_)
    if not np.array_equal(base, SL.run_sequential(D, risk, p, rule, pen, lam)):
        raise RuntimeError("벡터 순차 선택 ≠ switch_lib.run_sequential")
    epos = {t: i for i, t in enumerate(ecpk["tokens"].astype(str))}
    ref_ec = np.array([ecpk["new"][epos[t]] for t in D["tokens"]])
    if not np.array_equal(base, ref_ec):
        raise RuntimeError(f"판정기 없는 순차 선택이 기존 EC 선택과 {(base != ref_ec).sum()} token 다르다")
    P = FS.prep(D, p, None)
    new = LL.sequential3(D, risk, p, P, rule, pen, lam, mm["model"], theta, groups, "riskcap", pos=pos_)
    tau = rule["params"]["tau"]
    # (3) 위험 상한: 교체가 일어난 token 은 새 선택 위험 ≤ max(위험_c, τ) — c 는 같은 순차 과정의 EC 선택(직전이 새 선택이라 base 와 다를 수 있어 재계산)
    cc = np.zeros(len(new), int)
    for k in range(pos_.max() + 1):
        idx = np.where(pos_ == k)[0]
        pn = np.full((len(idx), 16), np.nan) if k == 0 else pen[idx, new[D["prev"][idx]]]
        cc[idx] = FS.ec_select_vec(D, idx, risk, tau, rule["params"]["delta"], pn, lam)
    for i in np.where(new != cc)[0]:
        if D["veto"][i][new[i]]:
            raise RuntimeError(f"{D['tokens'][i]}: 거부 후보로 교체")
        if risk[i][new[i]] > max(risk[i][cc[i]], tau) + 1e-12:
            raise RuntimeError(f"{D['tokens'][i]}: 위험 상한 위반")
    out = {}
    for i, t in enumerate(D["tokens"]):
        v = np.asarray(D["poses16"][i, new[i]], np.float32)
        if new[i] == ref_ec[i] and not np.array_equal(v, np.asarray(ecp[t])):
            raise RuntimeError(f"{t}: EC 선택과 같은 후보인데 EC pred 와 다르다")
        if new[i] == D["sel"][i] and not np.array_equal(v, np.asarray(ref[t])):
            raise RuntimeError(f"{t}: 원 선택인데 기준 pred 와 다르다")
        out[str(t)] = v
    os.makedirs(a.out_dir, exist_ok=True)
    with open(os.path.join(a.out_dir, "navsim_pred.pkl.tmp"), "wb") as f:
        pickle.dump(out, f)
    os.replace(os.path.join(a.out_dir, "navsim_pred.pkl.tmp"), os.path.join(a.out_dir, "navsim_pred.pkl"))
    sf = np.array([ecpk["safetyfilter"][epos[t]] for t in D["tokens"]])
    np.savez(os.path.join(a.out_dir, "picks.npz"), tokens=D["tokens"].astype("U64"), new=new, ec=ref_ec, c=cc, safetyfilter=sf, sel=D["sel"],
             prev=np.array([D["tokens"][q] if q >= 0 else "" for q in D["prev"]], "U64"))
    st = dict(n=len(new), n_with_prev=int((D["prev"] >= 0).sum()), switch_vs_ec=float((new != ref_ec).mean()), switch_vs_c=float((new != cc).mean()),
              override_vs_original=float((new != D["sel"]).mean()), variant=mm["variant"], theta=theta, groups=list(groups),
              models=os.path.abspath(a.models), trained_on=mm.get("trained_on"), seed=a.seed, ec_chosen=dict(pen=ch["pen"], mode=ch["mode"], lam=lam),
              rule=rule, heads=os.path.abspath(a.heads), mapping=a.mapping, modes_dir=os.path.abspath(a.modes_dir),
              ref_pred=os.path.abspath(a.ref_pred), ec_dir=os.path.abspath(a.ec_dir),
              tool="tools/navsim/pipeline_v4hs2/apply_judge_split.py", seconds=time.time() - t0, finished=time.strftime("%F %T"))
    json.dump(st, open(os.path.join(a.out_dir, "apply_stats.json.tmp"), "w"), indent=1, ensure_ascii=False)
    os.replace(os.path.join(a.out_dir, "apply_stats.json.tmp"), os.path.join(a.out_dir, "apply_stats.json"))
    print(json.dumps({k: v for k, v in st.items() if k != "rule"}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
