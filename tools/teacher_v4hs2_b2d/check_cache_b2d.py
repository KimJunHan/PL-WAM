# 신규(2026-12-15): v4HS2 B2D 캐시 검사(CPU) + 교사별 색인 합치기. 파일 검사 = tools/teacher_v4hs2/check_cache_v4hs2.check_one(전부 열어 모양·dtype·유한성).
"""검사: 배정(2-fold 교차) 표본이 정확히 한 번씩, 교사·part·표식 일치, 교사마다 병합본·머리 하나, 파일 모양,
      모든 10 Hz 프레임(b2d_infos_{train,val})이 0.4 s 안의 키프레임에 이어지는가.
통과하면 구간 색인을 _index/teacher_<T>.jsonl 로 합치고(학생 로더 이름) 구간 파일은 _index/shards/ 로 옮긴다.
사용: python tools/teacher_v4hs2_b2d/check_cache_b2d.py --root data/bench2drive/laq_cache_v4hs2 --out <json>"""
import argparse
import bisect
import glob
import json
import os
import pickle
import sys
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sft_v4hs2_b2d as B2  # noqa: E402
import check_cache_v4hs2 as CK  # noqa: E402
import extract_cache_v4hs2 as C2  # noqa: E402

X = C2.X


def uncovered(toks):
    kf = {}
    for t in toks:
        c, f = t.rsplit("/", 1); kf.setdefault(c, []).append(int(f))
    kf = {c: sorted(v) for c, v in kf.items()}; bad, n = [], 0
    for s in ("train", "val"):
        for i in pickle.load(open(os.path.join(B2.ROOT, f"data/infos/b2d_infos_{s}.pkl"), "rb")):      # 프로젝트 자체 생성(신뢰 경로)
            c, f = i["folder"].split("/")[-1], int(i["frame_idx"]); v = kf.get(c, []); j = bisect.bisect_right(v, f) - 1; n += 1
            if j < 0 or f - v[j] > 4:
                bad.append(f"{c}/{f:05d}")
    return bad, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--jobs", type=int, default=16)
    ap.add_argument("--out", required=True)
    ap.add_argument("--partial", action="store_true", help="시험 전용: 누락 허용, 색인 합치지 않음")
    a = ap.parse_args()
    root = Path(a.root).resolve(); bad = []
    L = json.load(open(root / "context/_meta.json"))["L"]
    CK.SPEC = {"context": (L, 1536), "reghead": (300, 256)}
    for f in CK.SPEC:
        m = json.load(open(root / f / "_meta.json"))
        if (m["L"], m["hidden_dim"]) != CK.SPEC[f] or m["teacher_version"] != "v4HS2" or m["dataset"] != "bench2drive" or m["layer"] != B2.M.LAYER:
            bad.append(f"{f}/_meta 불일치")
    toks, per, lines = [], {}, {}
    for T in ("A", "B"):
        exp = {r["token"]: p for p, r in X.assigned_records(Path(B2.B2D_DIR), B2.FOLD_FILE, T)[0]}
        fs = [root / "_index" / f"teacher_{T}.jsonl"]
        if not fs[0].exists():
            fs = sorted(glob.glob(str(root / "_index" / f"teacher_{T}.shard*.jsonl")))
        got = {}
        for e in (json.loads(x) for f in fs for x in open(f)):
            t = e["token"]
            if t in got or exp.get(t) != e["part"] or e["teacher"] != T or e["context_len"] != L or e["layout_ok"] is not True \
                    or e["cache_option"] != C2.OPTION or e["constrained_decoding"] != C2.CONSTRAINT:
                bad.append(f"색인 {T} {t}: 중복·배정 밖·표식 불량")
            got[t] = e
        if len({(e["checkpoint_sha"], e["head_sha256"]) for e in got.values()}) != 1 and not (a.partial and not got):
            bad.append(f"{T}: 병합본·머리가 하나가 아니다")
        miss = set(exp) - set(got)
        if miss and not a.partial:
            bad.append(f"{T}: 누락 {len(miss)} / {len(exp)}")
        per[T] = dict(assigned=len(exp), indexed=len(got)); lines[T] = got; toks += list(got)
    if len(set(toks)) != len(toks):
        bad.append("두 교사에 같은 token")
    with Pool(a.jobs, initializer=CK.RootG.update, initargs=({"root": root},)) as pool:
        for r in pool.imap_unordered(CK.check_one, toks, chunksize=64):
            bad += r
    n10 = None
    if not a.partial:
        u, n10 = uncovered(toks); bad += [f"키프레임 없는 10 Hz 프레임 {x}" for x in u]
    json.dump(dict(root=str(root), L=L, per_teacher=per, frames_10hz=n10, ok=not bad, n_problems=len(bad), problems=bad[:50]),
              open(a.out + ".tmp", "w"), indent=1, ensure_ascii=False)
    os.replace(a.out + ".tmp", a.out)
    if bad:
        print(f"[check b2d] FAIL {len(bad)}: {bad[:10]}", flush=True); sys.exit(1)
    if not a.partial:
        (root / "_index/shards").mkdir(exist_ok=True)
        for T, got in lines.items():
            p = root / "_index" / f"teacher_{T}.jsonl"
            if not p.exists():
                with open(str(p) + ".tmp", "w") as fo:
                    fo.writelines(json.dumps(e, ensure_ascii=False) + "\n" for e in got.values())
                os.replace(str(p) + ".tmp", p)
            for f in glob.glob(str(root / "_index" / f"teacher_{T}.shard*.jsonl")):
                os.replace(f, root / "_index/shards" / os.path.basename(f))
    print(f"[check b2d] OK {len(toks)} 표본 L={L} {per} 10 Hz 프레임 {n10}", flush=True)


if __name__ == "__main__":
    main()
