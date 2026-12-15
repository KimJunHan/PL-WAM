# 신규(2026-12-15): 시험 전용 작은 가짜 교사 캐시(CPU) — tools/teacher_v4hs2_navsim/extract_cache_navsim.py·check_cache_navsim.py 가 쓰는 것과 같은 폴더·키·자료형·색인.
#   은닉 = 난수, reghead decoded = GT 상자(head_gt_navtrain, 교사 프레임) + 잡음(navtest·navhard 는 빈 검출). 결과가 아니다. 진짜 캐시 폴더 이름으로는 쓰지 않는다.
#   사용: PYTHONPATH=. python tools/navsim/pipeline_v4hs2/make_fake_cache.py --tokens <txt> --split navtrain --out <새 폴더> [--len 2468]
import argparse
import json
import math
import os
import pickle
import sys

import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_geom_reghead as BG  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", required=True); ap.add_argument("--split", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--len", type=int, default=2468)
    ap.add_argument("--reghead_only", action="store_true")
    a = ap.parse_args()
    if os.path.basename(os.path.normpath(a.out)).startswith("laq_cache"):
        raise SystemExit("진짜 캐시 이름으로는 쓰지 않는다")
    toks = open(a.tokens).read().split(); L = a.len; rng = np.random.default_rng(0)
    gt = pickle.load(open(os.path.join(ROOT, "data/vla_teacher/v4h_navsim/head_gt_navtrain.pkl"), "rb")) if a.split == "navtrain" else {}
    gt = gt.get("frames", gt) if isinstance(gt, dict) else gt
    for d in ("context", "reghead", "_index"):
        os.makedirs(os.path.join(a.out, d), exist_ok=True)
    com = dict(dtype="bfloat16", dataset="navsim", prompt_mode="B", teacher_version="v4HS2", cache_option="inference_light_A",
               constrained_decoding="none_prefix_only_A", fake=True)
    json.dump(dict(folder="context", L=L, hidden_dim=1536, **com), open(f"{a.out}/context/_meta.json", "w"))
    json.dump(dict(folder="reghead", L=300, hidden_dim=256, decoded_cols=BG.COLS, head_classes=BG.CLASSES, **com), open(f"{a.out}/reghead/_meta.json", "w"))
    fh = {T: open(f"{a.out}/_index/teacher_{T}.jsonl", "a") for T in "AB"}; n_gt = 0
    for i, t in enumerate(toks):
        D = np.zeros((300, 23), np.float32)
        g = gt.get(t)
        if g is not None:
            b = np.asarray(g["box"], float).reshape(-1, 7)[:300]; v = np.asarray(g.get("vel", np.zeros((len(b), 2))), float).reshape(-1, 2)[:300]; n = len(b); n_gt += n
            D[:n, 0] = rng.uniform(0.4, 0.95, n); D[:n, 1] = np.asarray(g["cls"])[:n]
            D[:n, 2:5] = b[:, :3] + rng.normal(0, 0.2, (n, 3)); D[:n, 5:8] = b[:, 3:6]; D[:n, 8] = b[:, 6]
            D[:n, 12:14] = np.nan_to_num(v); D[:n, 14] = np.hypot(*np.nan_to_num(v).T)
        if not a.reghead_only:
            torch.save(dict(hidden=torch.randn(L, 1536).to(torch.bfloat16), attn_mask=torch.ones(L, dtype=torch.uint8)), f"{a.out}/context/{t}.pt")
        torch.save(dict(hidden=torch.randn(300, 256).to(torch.bfloat16), attn_mask=torch.ones(300, dtype=torch.uint8), decoded=torch.from_numpy(D)), f"{a.out}/reghead/{t}.pt")
        T = "AB"[i % 2]
        fh[T].write(json.dumps(dict(token=t, teacher=T, part="train." + "BA"[i % 2], split=a.split, scene_token="fake", layout_ok=True, context_len=L,
                                    constrained_decoding="none_prefix_only_A", cache_option="inference_light_A", teacher_version="v4HS2")) + "\n")
    print(f"FAKE_DONE {len(toks)} token, GT 상자 {n_gt}")


if __name__ == "__main__":
    main()
