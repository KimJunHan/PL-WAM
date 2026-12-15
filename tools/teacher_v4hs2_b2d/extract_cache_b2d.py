# 신규(2026-12-15): v4HS2 B2D 학생 캐시 — tools/teacher_v4hs2/extract_cache_v4hs2.py 의 main 을 그대로 부른다(20 층 접두 순전파 1 번, fp32, SDPA math).
"""표본 = 2 Hz 키프레임(train 47,346 + val 2,583). 10 Hz 학생 프레임은 로더 LoadTeacherCacheB2D 가 0.4 s 안의 키프레임으로 잇는다.
파일 = <out_root>/{context,reghead}/<clip>/<frame>.pt, 색인·meta 키는 nuScenes 와 같고 meta 에 dataset·head_classes 를 더한다.
사용: CUDA_VISIBLE_DEVICES=0 python tools/teacher_v4hs2_b2d/extract_cache_b2d.py --teacher A --model_fp32 <병합본> --head <final_ema/reghead.pt> \
        --out_root data/bench2drive/laq_cache_v4hs2 [--shard k/N] [--assign holdout]   (holdout = τ 용, 폴더 laq_cache_v4hs2_holdout)"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sft_v4hs2_b2d as B2  # noqa: E402
import extract_cache_v4hs2 as C2  # noqa: E402

X = C2.X
ROOTS = dict(cross="laq_cache_v4hs2", holdout="laq_cache_v4hs2_holdout")


def install():
    B2.install_modules(); B2.use_b2d_fold_file()
    C2.V4_DIR = B2.B2D_DIR
    um, ts = X.update_meta, X.atomic_torch_save

    def update_meta(folder, common, teacher, tinfo):
        x = dict(dataset="bench2drive", **({"head_classes": B2.CLASSES} if folder.name == "reghead" else {}))
        return um(folder, {**common, **x}, teacher, tinfo)

    def save(obj, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        return ts(obj, path)
    X.update_meta, X.atomic_torch_save = update_meta, save


def check_args(argv):
    a = argv[argv.index("--assign") + 1] if "--assign" in argv else "cross"
    root = os.path.abspath(argv[argv.index("--out_root") + 1])
    if os.path.basename(root) != ROOTS[a]:
        raise SystemExit(f"[거부] {a} 캐시 폴더 이름은 {ROOTS[a]} 이어야 한다: {root}")


if __name__ == "__main__":
    install()
    check_args(sys.argv)
    C2.main()
