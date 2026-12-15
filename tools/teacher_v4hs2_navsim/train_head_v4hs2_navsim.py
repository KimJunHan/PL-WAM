# 신규(2026-12-15): v4HS2 NAVSIM 머리 사전 학습 — tools/teacher_v4hs2/train_head_v4hs2.py 의 main 을 그대로 부른다(12,000 갱신 × 32, lr 2e-4, 인자 같음).
"""바꾸는 것: 머리·투영·분모·w̄(install_modules), fold 선택(NAVSIM 로그), 머리 정답 경로(targets --meta 가 만든 nusc_layout 링크 → head_gt_navtrain.pkl).
사용: CUDA_VISIBLE_DEVICES=0 python tools/teacher_v4hs2_navsim/train_head_v4hs2_navsim.py --fold A --cache <특징 폴더> --out <dir>"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sft_v4hs2_navsim as SN2  # noqa: E402
import train_head_v4hs2 as TH  # noqa: E402


def install(th=TH):
    SN2.install_modules()
    view = os.path.join(SN2.TGT_DIR, "nusc_layout")
    if os.path.realpath(os.path.join(view, "data/vla_teacher/v4h/head_gt_train.pkl")) != os.path.realpath(SN2.SHN.GT_PATH):
        raise SystemExit(f"[거부] {view} 링크가 NAVSIM 머리 정답이 아니다 — targets_v4hs2_navsim.py --meta")
    th.ROOT = view
    SN2.S.fold_select = SN2.fold_select_nav
    return th


def check_cache(argv):
    c = argv[argv.index("--cache") + 1]
    m = json.load(open(os.path.join(c, "context", "_meta.json")))
    if m.get("dataset") != "navsim":
        raise SystemExit(f"[거부] {c}: NAVSIM 특징이 아니다")


if __name__ == "__main__":
    install()
    if "--cache" in sys.argv:
        check_cache(sys.argv)
    TH.main()
