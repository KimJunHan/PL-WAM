# 신규(2026-12-14): 교사 v4HS2 τ — 보류 장면 reghead 캐시(extract_cache_v4hs2.py --assign holdout)의 해독 값(300×23)을
#   score_v4hs.py --mode tau 의 입력 형식({token: H.decode dict})으로 되돌린 뒤, 같은 채점 규칙(F1@2 m 최대, 격자 0.05..0.95)으로 τ 를 고른다.
#   score_v4hs.py 는 무수정 import 하고 출력 폴더(OUT)만 바꾼다. CPU 전용.
"""사용: python tools/teacher_v4hs2/tau_v4hs2.py --root <laq_cache_v4hs2_holdout_A> --fold A --out results/teacher_v4hs2/tau
출력: <out>/tau_v4HS2_<fold>.json ({"tau": ..., "best": {...}, ...}), <out>/head_holdout_<fold>.pkl"""
import argparse
import glob
import json
import os
import pickle
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "tools/teacher_v4h"))
sys.path.insert(0, os.path.join(ROOT, "tools/teacher_v4hs"))


def to_dict(dec):
    import numpy as np
    d = np.asarray(dec, np.float32)
    if d.shape != (300, 23) or not np.isfinite(d).all():
        raise ValueError(f"decoded 형식 {d.shape}")
    return dict(score=d[:, 0], cls=d[:, 1].astype(np.int64), x=d[:, 2], y=d[:, 3], z=d[:, 4], size=d[:, 5:8], yaw=d[:, 8],
                r_c=d[:, 9], r_near=d[:, 10], r_c_b=d[:, 11], vx=d[:, 12], vy=d[:, 13], speed=d[:, 14], v_rad=d[:, 15], v_b=d[:, 16],
                disp=d[:, 17:23].reshape(300, 3, 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--fold", choices=["A", "B"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=32)
    ap.add_argument("--allow_partial", action="store_true", help="시험 전용: 보류 표본 일부만")
    a = ap.parse_args()
    import torch
    os.makedirs(a.out, exist_ok=True)
    idx = {}
    for fp in sorted(glob.glob(os.path.join(a.root, "_index", f"teacher_{a.fold}*.jsonl"))):
        for ln in open(fp):
            if ln.strip():
                e = json.loads(ln)
                if e["teacher"] != a.fold or e["part"] != f"holdout.{a.fold}":
                    raise ValueError(f"보류 색인 {fp}: {e['token']} teacher={e['teacher']} part={e['part']}")
                idx[e["token"]] = e
    if not idx:
        raise SystemExit(f"보류 색인 없음 {a.root}/_index")
    if not a.allow_partial:   # 보류 장면 표본 전부여야 한다(일부로 τ 를 고르지 않음)
        from pathlib import Path
        sys.path.insert(0, os.path.join(ROOT, "tools/vla_teacher"))
        import sft_common as S
        _, ho, *_ = S.fold_select(S.load_records(Path(ROOT) / "data/vla_teacher/v4", "train"), a.fold, os.path.join(ROOT, S.FOLD_FILE))
        want = {r["token"] for r in ho}
        if set(idx) != want:
            raise SystemExit(f"보류 표본 불일치: 색인 {len(idx)} / 보류 {len(want)} (누락 {len(want - set(idx))})")
    Hd = {t: to_dict(torch.load(os.path.join(a.root, "reghead", f"{t}.pt"), map_location="cpu", weights_only=True)["decoded"].numpy())
          for t in sorted(idx)}
    pk = os.path.join(a.out, f"head_holdout_{a.fold}.pkl")
    pickle.dump(Hd, open(pk + ".tmp", "wb")); os.replace(pk + ".tmp", pk)
    import score_v4hs as SC
    SC.OUT = os.path.abspath(a.out)
    sys.argv = [sys.argv[0], "--mode", "tau", "--head", pk, "--split", "train", "--tag", f"v4HS2_{a.fold}", "--jobs", str(a.jobs)]
    SC.main()
    tj = json.load(open(os.path.join(a.out, f"tau_v4HS2_{a.fold}.json")))
    print(f"DONE τ_{a.fold} = {tj['tau']} (표본 {tj['n_frames']})", flush=True)


if __name__ == "__main__":
    main()
