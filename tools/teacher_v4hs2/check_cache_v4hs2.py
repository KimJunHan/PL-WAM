# 신규(2026-12-14): v4HS2 학생 캐시 무결성 검사(CPU, 병렬) — 개수·모양·dtype·유한성·교차 배정·meta 를 전부 연다(표본 건너뛰기 없음).
"""검사(하나라도 어긋나면 종료 코드 1, 아무것도 고치지 않음):
  - 교사별 분할 색인 _index/teacher_<T>.shard<k>of<N>.jsonl N 개가 모두 있고, token 서로소, 합 = 2-fold 교차 배정(교사 A → train.B + val.B, B → train.A + val.A)과 정확히 같음.
  - 두 교사 합 = --total(기본 train 28,130 + val 6,019 = 34,149), 교사 사이 중복 없음, 색인 줄마다 teacher_version v4HS2·layout_ok·선택 A 표식.
  - context/_meta.json·reghead/_meta.json: teacher_version v4HS2, layer 20, L = 3999 / 300, hidden_dim 1536 / 256, 두 교사 모두 기록.
  - 모든 표본 파일을 열어: context hidden (3999, 1536) bf16·attn_mask (3999,), reghead hidden (300, 256) bf16·attn_mask (300,)·decoded (300, 23) float32, 모두 유한.
통과하면 <out_json> 에 요약을 쓴다.
사용: python tools/teacher_v4hs2/check_cache_v4hs2.py --root data/nuscenes/laq_cache_v4hs2 --shards 8 --out results/nusc_pipeline/cache_check.json"""
import argparse
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "tools/vla_teacher"))
import extract_teacher_cache_v2 as X  # noqa: E402
import sft_common as S  # noqa: E402

V4_DIR = Path(ROOT) / "data/vla_teacher/v4"
SPEC = {"context": (3999, 1536), "reghead": (300, 256)}
RootG = {}


def check_one(tok):
    import torch
    root = RootG["root"]
    out = []
    for f, (L, D) in SPEC.items():
        p = root / f / f"{tok}.pt"
        if not p.exists():
            out.append(f"{f}/{tok}.pt 없음"); continue
        try:
            d = torch.load(p, map_location="cpu", weights_only=True)
        except Exception as e:  # 깨진 파일
            out.append(f"{f}/{tok}: 읽기 실패 {type(e).__name__}"); continue
        keys = {"hidden", "attn_mask"} | ({"decoded"} if f == "reghead" else set())
        if set(d) != keys:
            out.append(f"{f}/{tok}: 키 {sorted(d)}"); continue
        h, m = d["hidden"], d["attn_mask"]
        if tuple(h.shape) != (L, D) or h.dtype != torch.bfloat16 or tuple(m.shape) != (L,) or m.dtype != torch.uint8:
            out.append(f"{f}/{tok}: 모양 {tuple(h.shape)} {h.dtype} {tuple(m.shape)} {m.dtype}"); continue
        if not bool(torch.isfinite(h.float()).all()):
            out.append(f"{f}/{tok}: hidden 비유한")
        if f == "reghead":
            dc = d["decoded"]
            if tuple(dc.shape) != (300, 23) or dc.dtype != torch.float32 or not bool(torch.isfinite(dc).all()):
                out.append(f"reghead/{tok}: decoded {tuple(dc.shape)} {dc.dtype}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--shards", type=int, required=True)
    ap.add_argument("--total", type=int, default=34149)
    ap.add_argument("--jobs", type=int, default=48)
    ap.add_argument("--only_index", action="store_true", help="시험 전용: 배정 전체 대신 색인에 있는 표본만(개수 검사 생략)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    root = Path(a.root).resolve()
    problems, toks, per = [], [], {}
    for f, (L, D) in SPEC.items():
        m = json.load(open(root / f / "_meta.json"))
        want = dict(teacher_version="v4HS2", layer=20, L=L, hidden_dim=D, cache_option="inference_light_A", constrained_decoding="none_prefix_only_A",
                    dtype="bfloat16", prompt_mode="B")
        bad = {k: m.get(k) for k, v in want.items() if m.get(k) != v}
        if bad:
            problems.append(f"{f}/_meta 불일치 {bad}")
        if not a.only_index and set(m.get("teachers", {})) != {"A", "B"}:
            problems.append(f"{f}/_meta 교사 기록 {sorted(m.get('teachers', {}))}")
    seen = {}
    for T in ("A", "B"):
        items, _, _ = X.assigned_records(V4_DIR, S.FOLD_FILE, T)
        exp = {r["token"]: p for p, r in items}
        got = {}
        for k in range(a.shards):
            p = root / "_index" / f"teacher_{T}.shard{k}of{a.shards}.jsonl"
            if not p.exists():
                if not a.only_index:
                    problems.append(f"{p.name} 없음")
                continue
            for line in open(p):
                if not line.strip():
                    continue
                e = json.loads(line)
                t = e["token"]
                if t in got or t in seen:
                    problems.append(f"중복 {T} {t}")
                got[t] = e
                if e.get("teacher") != T or e.get("teacher_version") != "v4HS2" or e.get("layout_ok") is not True \
                        or e.get("cache_option") != "inference_light_A" or e.get("constrained_decoding") != "none_prefix_only_A" \
                        or e.get("context_len") != 3999:
                    problems.append(f"색인 표식 불량 {T} {t}")
                if t not in exp:
                    problems.append(f"배정 밖 표본 {T} {t}")
                elif exp[t] != e.get("part"):
                    problems.append(f"part 불일치 {T} {t} {e.get('part')} != {exp[t]}")
        sig = {(e.get("checkpoint_sha"), e.get("head_sha256")) for e in got.values()}   # 수정(2026-12-14): 검토 2 — 교사마다 병합본·머리 하나
        if len(sig) > 1 or (got and None in next(iter(sig))):
            problems.append(f"{T}: 구간마다 다른 병합본·머리(또는 기록 없음) {sorted(map(str, sig))[:3]}")
        miss = [t for t in exp if t not in got]
        if miss and not a.only_index:
            problems.append(f"{T}: 누락 {len(miss)} (배정 {len(exp)}), 예 {miss[:3]}")
        per[T] = dict(assigned=len(exp), indexed=len(got))
        seen.update({t: T for t in got})
        toks += list(got)
    if not a.only_index and len(seen) != a.total:
        problems.append(f"합 {len(seen)} != {a.total}")
    RootG["root"] = root
    with Pool(a.jobs, initializer=RootG.update, initargs=({"root": root},)) as pool:
        for r in pool.imap_unordered(check_one, toks, chunksize=64):
            problems += r
    summ = dict(root=str(root), n=len(seen), per_teacher=per, ok=not problems, n_problems=len(problems), problems=problems[:50])
    tmp = a.out + ".tmp"
    json.dump(summ, open(tmp, "w"), indent=1, ensure_ascii=False); os.replace(tmp, a.out)
    if problems:
        print(f"[check v4HS2] FAIL {len(problems)}: {problems[:10]}", flush=True)
        sys.exit(1)
    print(f"[check v4HS2] OK {len(seen)} 표본 × context·reghead 전부 열어 모양·dtype·유한성 확인 ({per})", flush=True)


if __name__ == "__main__":
    main()
