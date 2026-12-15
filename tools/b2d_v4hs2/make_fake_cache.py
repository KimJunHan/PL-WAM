# 신규(2026-12-15): 시험 전용 작은 가짜 B2D 캐시(CPU). 폴더·키·자료형·색인 = tools/teacher_v4hs2_b2d/extract_cache_b2d.py 와 같다.
#   은닉 = 난수, decoded = GT 상자(head_gt) + 잡음. 결과가 아니다. 진짜 캐시 이름으로는 쓰지 않는다.
#   사용: PYTHONPATH=. python tools/b2d_v4hs2/make_fake_cache.py --out <새 폴더> --clips 2 [--reghead_only]
import argparse
import json
import os
import pickle
import sys

import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
from tools.b2d_v4hs2 import build_geom as BG  # noqa: E402

L_CTX = 4056                      # 실제 모델 캐시 표본의 길이(results/teacher_v4hs2_b2d/logs/test_cpu.log)


def decoded_from_gt(g, rng):
    D = np.zeros((300, 23), np.float32); b = np.asarray(g["box"], float).reshape(-1, 7)[:300]; n = len(b)
    v = np.nan_to_num(np.asarray(g["vel"], float).reshape(-1, 2)[:300])
    D[:n, 0] = rng.uniform(0.4, 0.95, n); D[:n, 1] = np.asarray(g["cls"])[:n]
    D[:n, 2:5] = b[:, :3] + rng.normal(0, 0.2, (n, 3)); D[:n, 5:9] = b[:, 3:7]; D[:n, 12:14] = v; D[:n, 14] = np.hypot(*v.T)
    return D


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True); ap.add_argument("--clips", type=int, default=2, help="분할·fold 마다 clip 수"); ap.add_argument("--reghead_only", action="store_true")
    ap.add_argument("--max_kf", type=int, default=0, help="clip 마다 앞 키프레임 수(0 = 전부)")
    a = ap.parse_args()
    if os.path.basename(os.path.normpath(a.out)).startswith("laq_cache"):
        raise SystemExit("진짜 캐시 이름으로는 쓰지 않는다")
    sp = json.load(open(os.path.join(ROOT, "data/vla_teacher/b2d/fold_split_b2d_kf2hz.json")))
    rng = np.random.default_rng(0)
    com = dict(dtype="bfloat16", dataset="bench2drive", prompt_mode="B", teacher_version="v4HS2", cache_option="inference_light_A",
               constrained_decoding="none_prefix_only_A", fake=True)
    for d in ("context", "reghead", "_index"):
        os.makedirs(os.path.join(a.out, d), exist_ok=True)
    json.dump(dict(folder="context", L=L_CTX, hidden_dim=1536, **com), open(f"{a.out}/context/_meta.json", "w"))
    json.dump(dict(folder="reghead", L=300, hidden_dim=256, decoded_cols=BG.COLS, head_classes=BG.CLASSES, **com), open(f"{a.out}/reghead/_meta.json", "w"))
    lines = {"A": [], "B": []}; n = 0
    for s in ("train", "val"):
        gt = pickle.load(open(os.path.join(ROOT, f"data/vla_teacher/v4h_b2d/head_gt_{s}.pkl"), "rb"))     # 프로젝트 자체 산출
        by = {}
        for t in gt:
            by.setdefault(t.split("/")[0], []).append(t)
        for F in "AB":
            own = [c for c in sorted(by) if c in set(scenes(sp, s, F))][: a.clips]
            T = "B" if F == "A" else "A"
            for c in own:
                for t in (sorted(by[c])[: a.max_kf] if a.max_kf else sorted(by[c])):
                    for d in ("context", "reghead"):
                        os.makedirs(f"{a.out}/{d}/{c}", exist_ok=True)
                    if not a.reghead_only:
                        torch.save(dict(hidden=torch.randn(L_CTX, 1536).to(torch.bfloat16), attn_mask=torch.ones(L_CTX, dtype=torch.uint8)), f"{a.out}/context/{t}.pt")
                    torch.save(dict(hidden=torch.randn(300, 256).to(torch.bfloat16), attn_mask=torch.ones(300, dtype=torch.uint8),
                                    decoded=torch.from_numpy(decoded_from_gt(gt[t], rng))), f"{a.out}/reghead/{t}.pt")
                    lines[T].append(json.dumps(dict(token=t, teacher=T, part=f"{s}.{F}", scene_token=c, layout_ok=True, context_len=L_CTX,
                                                    constrained_decoding="none_prefix_only_A", cache_option="inference_light_A", teacher_version="v4HS2"))); n += 1
    for T in "AB":
        open(f"{a.out}/_index/teacher_{T}.jsonl", "w").write("\n".join(lines[T]) + "\n")
    print(f"FAKE_DONE {n} token")


def scenes(sp, split, fold):
    """분할 파일에서 '<split>.<fold>' 장면 목록."""
    return sp[split][fold]["scenes"]


if __name__ == "__main__":
    main()
