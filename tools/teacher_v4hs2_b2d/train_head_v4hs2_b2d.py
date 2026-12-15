# 신규(2026-12-15): v4HS2 B2D 머리 사전 학습 — tools/teacher_v4hs2/train_head_v4hs2.py 의 main 을 그대로 부른다(12,000 갱신 × 32, lr 2e-4, 인자 같음).
"""바꾸는 것: 머리(9 클래스)·분모·w̄, 분할 파일, 머리 정답 경로(targets --meta 가 만든 nusc_layout 링크), 특징 파일 목록(<clip>/<frame>.pt).
사용: CUDA_VISIBLE_DEVICES=0 python tools/teacher_v4hs2_b2d/train_head_v4hs2_b2d.py --fold A --cache <특징 폴더> --out <dir>"""
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sft_v4hs2_b2d as B2  # noqa: E402
import train_head_v4hs2 as TH  # noqa: E402


def cache_index(cache):
    d = os.path.join(cache, "context")
    m = json.load(open(os.path.join(d, "_meta.json")))
    if "b2d" not in os.path.basename(m["model"]):
        raise SystemExit(f"[거부] {cache}: B2D 출발 모델 특징이 아니다({m['model']})")
    out = {os.path.relpath(f, d)[:-3]: m["fold"] for f in glob.glob(os.path.join(d, "*", "*.pt"))}
    tr, ho, *_ = B2.S.fold_select([dict(token=t, scene_token=g["scene"]) for t, g in B2.SH4.head_gt("train").items()], m["fold"], B2.FOLD_FILE)
    miss = [r["token"] for r in tr + ho if r["token"] not in out]
    if miss and os.environ.get("B2D_ALLOW_PARTIAL_FEATS") != "1":      # 원본 main 은 없는 표본을 조용히 뺀다 → 여기서 먼저 막는다(1 = 시험 전용)
        raise SystemExit(f"[거부] 특징 누락 {len(miss)}(예 {miss[:2]})")
    return out


def install(th=TH):
    B2.install_modules(); B2.use_b2d_fold_file()
    view = os.path.join(B2.TGT_DIR, "nusc_layout")
    if os.path.realpath(os.path.join(view, "data/vla_teacher/v4h/head_gt_train.pkl")) != os.path.realpath(B2.HEAD_GT):
        raise SystemExit(f"[거부] {view} 링크가 B2D 머리 정답이 아니다 — targets_v4hs2_b2d.py --meta")
    th.ROOT, th.cache_index = view, cache_index
    return th


if __name__ == "__main__":
    install()
    TH.main()
