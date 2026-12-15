# 신규(2026-12-15): v4HS2 NAVSIM 캐시 입력 레코드(CPU). 지시문·system 문장 바꾸기와 t−1.0 s 규칙 = gen_teacher_gt_v4_navsim.py / common_v4_navsim.past_frames(무수정 import).
"""SFT 자료는 장면 프레임만 있으므로, 캐시가 필요한 모든 프레임에 SFT 와 같은 형식의 입력(정답 없음)을 만든다.
  navtrain = teacher_gt_navtrain.jsonl, navtest = teacher_gt_navtest.jsonl, navhard = teacher_inputs_navhard.jsonl 의 전 행.
  이전 프레임: navtrain·navtest = 같은 로그. navhard 는 navtest 에 있는 원본 프레임이면 navtest 레코드 그대로, 나머지 원본은 navtest + navhard 원본 로그,
  합성 프레임은 같은 합성 궤적 안에서만(원본 영상으로 대신하지 않는다. 궤적 첫 프레임은 현재 프레임을 반복, dt 0).
  교사 배정 = 분할 파일(교사 A → train.B + val.B, B → train.A + val.A). 배정 로그가 그 교사의 학습 로그에 있으면 멈춘다.
검사: SFT 표본(102,364)과 겹치는 행은 system·user·영상·past_token 이 SFT 레코드와 같아야 한다.
출력: <tgt>/cache_inputs/{navtrain,navtest,navhard}.jsonl, stats.json"""
import collections
import json
import os
import pickle
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import targets_v4hs2_navsim as TN  # noqa: E402
import gen_teacher_gt_v4_navsim as GG  # noqa: E402

SN2, CN, S, NS = TN.SN2, TN.CN, TN.S, TN.NS
OUT = os.path.join(SN2.TGT_DIR, "cache_inputs")
NAVHARD_INPUTS = os.path.join(SN2.ROOT, "data/infos/navsim_navhard_20261105/teacher_inputs_navhard.jsonl")


def owners():
    """로그 → (교사, part). 교사별 배정 로그 ∩ 그 교사 학습 로그 = ∅ 검사."""
    d, _ = S.load_fold_split(NS.NAVSIM_FOLD_FILE)
    own = {}
    for T in ("A", "B"):
        for part in d["assignment"][f"teacher_{T}"]["generate"]:
            sp, f = part.split(".")
            for log in d[sp][f]["scenes"]:
                if log in own or log in set(d["train"][T]["scenes"]):
                    raise SystemExit(f"[거부] 로그 {log}: 배정 중복 또는 교사 {T} 학습 로그")
                own[log] = (T, part)
    return own


def v4_prompt(r):
    """v2 입력 프롬프트 → v4 프롬프트(gen_teacher_gt_v4_navsim.build 의 문장 부분과 같은 식)."""
    pp = dict(r["prompt_parts"])
    if not pp["instruction"].startswith(GG.OLD_INPUTS) or GG.OLD_SYS not in r["prompt"]["system"]:
        raise RuntimeError(f"{r['token']}: v2 NAVSIM 프롬프트 형식 아님")
    pp["instruction"] = GG.NEW_INPUTS + pp["instruction"][len(GG.OLD_INPUTS):] + GG.G4.instruction_v4(GG.K, CN.DT_TARGET)
    pp["system"] = r["prompt"]["system"].replace(GG.OLD_SYS, GG.NEW_SYS)
    return pp, dict(system=pp["system"], user="\n".join(x for x in [pp["instruction"], pp.get("command"), pp.get("ego")] if x))


def record(r, info, past, own):
    _, pimg, src, dt = past
    cur = GG.cam_paths(info)
    if [os.path.basename(p) for p in cur] != [os.path.basename(p) for p in r["cams"]]:
        raise RuntimeError(f"{r['token']}: infos 와 입력 행의 영상이 다르다")
    T, part = own[r["log_name"]]
    pp, pr = v4_prompt(r)
    return dict(token=r["token"], scene_token=r["log_name"], log_name=r["log_name"], teacher=T, part=part, cams=cur, cams_past=[GG.cam_paths(pimg)],
                past_token=pimg["token"], past_source=src, past_dt_s=round(dt, 4), prompt_parts=pp, prompt=pr,
                command_drop_ok=r.get("command_drop_ok"), ego_drop_ok=r.get("ego_drop_ok"), synthetic=bool(info.get("synthetic", False)))


def navhard_index(infos, navtest_by):
    """원본: navtest ∪ navhard 원본 프레임의 로그 순서. 합성: frames[k−1] → frames[k] 사슬."""
    seq, by = collections.OrderedDict(), {}
    for i in infos:
        seq.setdefault(i["scene_token"], []).append(i); by.setdefault(i["token"], i)
    pred = {}
    for L in seq.values():
        for a, b in zip(L, L[1:]):
            if b["synthetic"] and pred.setdefault(b["token"], a["token"]) != a["token"]:
                raise SystemExit(f"합성 직전 프레임 충돌 {b['token']}")
    idx = CN.log_index(list({**{t: i for t, i in by.items() if not i["synthetic"]}, **navtest_by}.values()))
    for t, i in by.items():
        if i["synthetic"]:
            ch = [t]
            while ch[-1] in pred:
                ch.append(pred[ch[-1]])
            ch = [by[x] for x in ch[::-1]]
            idx[t] = (ch, len(ch) - 1)
    return by, idx


def main():
    os.makedirs(OUT, exist_ok=True)
    own, stats = owners(), {}
    sft = {r["token"]: r for f in ("A", "B") for p in ("train", "holdout") for r in SN2.read_fold(f, p)}
    nt_by, nt_rec = TN.load_infos(TN.NAVTEST_PKL), {}
    for name in ("navtrain", "navtest", "navhard"):
        if name == "navhard":
            src = NAVHARD_INPUTS
            by, idx = navhard_index(pickle.load(open(TN.NAVHARD_PKL, "rb"))["infos"], nt_by)   # 프로젝트 자체 생성 infos(신뢰 경로)
        else:
            src = os.path.join(NS.NAVSIM_GT_DIR, f"teacher_gt_{name}.jsonl")
            by = nt_by if name == "navtest" else TN.load_infos(CN.NAVTRAIN_PKL)
            idx = CN.log_index(list(by.values()))
        c, seen, n_sft = collections.Counter(), set(), 0
        p = os.path.join(OUT, f"{name}.jsonl")
        with open(src) as fh, open(p + ".tmp", "w") as fo:
            for ln in fh:
                r = json.loads(ln); t = r["token"]
                rec = record(r, by[t], CN.past_frames(idx, t), own)
                if name == "navtest":
                    nt_rec[t] = rec
                if name == "navhard" and t in nt_rec:
                    if rec["prompt"] != nt_rec[t]["prompt"]:
                        raise RuntimeError(f"{t}: navhard 와 navtest 프롬프트가 다르다")
                    c["past_differs_from_navtest"] += rec["past_token"] != nt_rec[t]["past_token"]; c["from_navtest"] += 1
                    rec = nt_rec[t]
                if t in seen:
                    raise RuntimeError(f"token 중복 {t}")
                seen.add(t)
                q = sft.get(t)
                if q is not None:
                    n_sft += 1
                    a, b = SN2.localize(json.loads(json.dumps(rec))), q
                    bad = [k for k in ("cams", "cams_past", "past_token", "past_source") if a[k] != b[k]]
                    if bad or S.system_text(a, "data") != S.system_text(b, "data") or S.build_user_text(a) != S.build_user_text(b):
                        raise RuntimeError(f"{t}: SFT 레코드와 입력이 다르다 {bad}")
                c[f"teacher_{rec['teacher']}"] += 1; c[f"past_{rec['past_source']}"] += 1; c["synthetic"] += rec["synthetic"]
                fo.write(json.dumps(rec, ensure_ascii=False) + "\n")
        if name == "navtrain" and n_sft != len(sft):
            raise RuntimeError(f"SFT 표본 {len(sft)} 중 {n_sft} 만 navtrain 입력에 있다")
        if seen != set(by):
            raise RuntimeError(f"{name}: 입력 행 {len(seen)} != infos 고유 프레임 {len(by)}")
        os.replace(p + ".tmp", p)
        stats[name] = dict(rows=len(seen), equal_to_sft=n_sft, **c); print(name, json.dumps(stats[name]), flush=True)
    json.dump(stats, open(os.path.join(OUT, "stats.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
