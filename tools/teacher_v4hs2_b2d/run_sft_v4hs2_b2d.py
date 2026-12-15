# 신규(2026-12-15): v4HS2 B2D 공동 SFT 진입점. 학습 루프 = tools/teacher_v4hs2/train_sft_v4hs2b.py(무수정),
#   자료·fold·출발 모델 검사 = tools/teacher_v4hs_b2d/run_sft_v4hs_b2d.py 의 install(무수정, 대상 모듈만 v4HS2 루프로).
"""사용(GPU): CUDA_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node 2 tools/teacher_v4hs2_b2d/run_sft_v4hs2_b2d.py --fold A \
   --base results/vla_teacher/b2d/b2d_merged_foldA_qa --head_init <best.pt> --max_answer_tokens 1400 --batch 1 --accum 16 --epochs 2 \
   --adam_beta2 0.95 --system data --prev on --out <dir> [--stage_from <앞 단계>/final] [--no_grad_ckpt]
 자료 검사만(CPU): CUDA_VISIBLE_DEVICES="" python … --dry_run"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sft_v4hs2_b2d as B2  # noqa: E402
import train_sft_v4hs2b as TS  # noqa: E402


def install():
    B2.R4.TS = TS
    B2.R4.install()
    TS.TeacherSFTDataset = B2.S2.V4HS2Dataset
    B2.install_modules()


if __name__ == "__main__":
    install()
    if "--denoms_dir" in sys.argv:
        raise SystemExit("B2D 분모 폴더는 V4HS2_B2D_TGT_DIR 로만 정한다(정답과 분모가 갈리지 않게)")
    TS.main()
