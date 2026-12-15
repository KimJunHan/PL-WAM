# 신규(2026-12-15): v4HS2 NAVSIM 캐시 검사(CPU) + 교사별 색인 합치기. 파일 검사 = tools/teacher_v4hs2/check_cache_v4hs2.check_one(모양·dtype·유한성, 전부 열어 봄).
"""검사: 배정(make_cache_inputs) 표본이 정확히 한 번씩, 교사·part·표식 일치, 교사마다 병합본·머리 하나, 파일 모양.
통과하면 구간 색인을 _index/teacher_<T>.jsonl 로 합치고(학생 로더 이름) 구간 파일은 _index/shards/ 로 옮긴다. 이미 합친 색인이 있으면 그것과 새 구간 파일을 함께 검사해 다시 합친다(구간을 나눠 만들 때).
사용: python tools/teacher_v4hs2_navsim/check_cache_navsim.py --root data/navsim/laq_cache_v4hs2 --splits navtrain navtest --out <json>"""
import argparse
import glob
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import extract_cache_navsim as EX  # noqa: E402
import check_cache_v4hs2 as CK  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--splits", nargs="+", required=True, choices=["navtrain", "navtest", "navhard"])
    ap.add_argument("--jobs", type=int, default=16)
    ap.add_argument("--out", required=True)
    ap.add_argument("--partial", action="store_true", help="시험 전용: 누락 허용, 색인 합치지 않음")
    a = ap.parse_args()
    root = Path(a.root).resolve(); bad = []
    m = json.load(open(root / "context/_meta.json")); L = m["L"]
    CK.SPEC = {"context": (L, 1536), "reghead": (300, 256)}
    for f in CK.SPEC:
        mm = json.load(open(root / f / "_meta.json"))
        if (mm["L"], mm["hidden_dim"]) != CK.SPEC[f] or mm["teacher_version"] != "v4HS2" or mm["dataset"] != "navsim" or mm["layer"] != EX.MN.LAYER:
            bad.append(f"{f}/_meta 불일치")
    toks, lines, per = [], {}, {}
    for T in ("A", "B"):
        known = ["navhard"] if a.splits == ["navhard"] else sorted(set(a.splits) | {"navtrain", "navtest"})  # 같은 폴더에 먼저 만든 구간도 배정을 확인한다
        exp_all = {r["token"]: (r["part"], s) for s in known for r in EX.records(s, T)[0]}
        exp = {t for t, (_, s) in exp_all.items() if s in a.splits}
        fs = [p for p in [str(root / "_index" / f"teacher_{T}.jsonl")] if os.path.exists(p)]
        fs += sorted(glob.glob(str(root / "_index" / f"teacher_{T}.*.shard*.jsonl")))
        got = {}
        for e in (json.loads(x) for f in fs for x in open(f)):
            t = e["token"]
            if got.get(t) == e:  # 합친 뒤 구간 파일을 옮기기 전에 끊긴 경우: 같은 줄
                continue
            if t in got or exp_all.get(t) != (e["part"], e["split"]) or e["teacher"] != T or e["context_len"] != L or e["layout_ok"] is not True \
                    or e["cache_option"] != EX.C2.OPTION or e["constrained_decoding"] != EX.C2.CONSTRAINT:
                bad.append(f"색인 {T} {t}: 중복·배정 밖·표식 불량")
            got[t] = e
        if len({(e["checkpoint_sha"], e["head_sha256"]) for e in got.values()}) != 1 and not (a.partial and not got):
            bad.append(f"{T}: 병합본·머리가 하나가 아니다")
        miss = exp - set(got)
        if miss and not a.partial:
            bad.append(f"{T}: 누락 {len(miss)} / {len(exp)}")
        per[T] = dict(assigned=len(exp), indexed=len(got)); lines[T] = got; toks += list(got)
    if len(set(toks)) != len(toks):
        bad.append("두 교사에 같은 token")
    with Pool(a.jobs, initializer=CK.RootG.update, initargs=({"root": root},)) as pool:
        for r in pool.imap_unordered(CK.check_one, toks, chunksize=64):
            bad += r
    json.dump(dict(root=str(root), L=L, per_teacher=per, ok=not bad, n_problems=len(bad), problems=bad[:50]), open(a.out + ".tmp", "w"), indent=1, ensure_ascii=False)
    os.replace(a.out + ".tmp", a.out)
    if bad:
        print(f"[check navsim] FAIL {len(bad)}: {bad[:10]}", flush=True); sys.exit(1)
    if not a.partial:
        (root / "_index/shards").mkdir(exist_ok=True)
        for T, got in lines.items():
            p = root / "_index" / f"teacher_{T}.jsonl"
            sh = glob.glob(str(root / "_index" / f"teacher_{T}.*.shard*.jsonl"))
            if sh or not p.exists():
                with open(str(p) + ".tmp", "w") as fo:
                    fo.writelines(json.dumps(e, ensure_ascii=False) + "\n" for e in got.values())
                os.replace(str(p) + ".tmp", p)
            for f in sh:
                os.replace(f, root / "_index/shards" / os.path.basename(f))
    print(f"[check navsim] OK {len(toks)} 표본 L={L} {per}", flush=True)


if __name__ == "__main__":
    main()
