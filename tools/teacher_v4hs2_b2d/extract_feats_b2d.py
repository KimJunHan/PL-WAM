# 신규(2026-12-15): v4HS2 B2D 머리 사전 학습 입력 — tools/teacher_v4hs2/extract_feats_v4hs2.py 의 main 을 그대로 부른다(출발 모델 20 층, fp32, SDPA math).
"""바꾸는 것: 자료 폴더·분할 파일, 출발 모델 검사(B2D fold·분할 해시·fp32), clip 하위 폴더 만들기(token 에 '/' 가 있다).
사용: CUDA_VISIBLE_DEVICES=0 python tools/teacher_v4hs2_b2d/extract_feats_b2d.py --fold A --model_fp32 results/vla_teacher/b2d/b2d_merged_foldA_qa --out <dir> [--shard k/N]"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sft_v4hs2_b2d as B2  # noqa: E402
import extract_feats_v4hs2 as F2  # noqa: E402


def prepare(argv):
    """argv 에 B2D 자료 폴더를 넣고 출력 clip 폴더를 만든다."""
    if "--data_dir" in argv:
        raise SystemExit("--data_dir 는 B2D 고정")
    g = {k: argv[argv.index(k) + 1] for k in ("--fold", "--model_fp32", "--out")}
    B2.check_start_model(g["--model_fp32"], g["--fold"])
    B2.use_b2d_fold_file()
    tr, ho = B2.fold_records(g["--fold"])
    for c in {r["scene_token"] for r in tr + ho}:
        os.makedirs(os.path.join(g["--out"], "context", c), exist_ok=True)
    return argv + ["--data_dir", B2.B2D_DIR]


if __name__ == "__main__":
    sys.argv = prepare(sys.argv)
    F2.main()
