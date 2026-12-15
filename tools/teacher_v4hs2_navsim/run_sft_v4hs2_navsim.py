# 신규(2026-12-15): v4HS2 NAVSIM 공동 SFT 진입점. 학습 루프 = tools/teacher_v4hs2/train_sft_v4hs2b.py(무수정),
#   자료·fold·출발 모델 검사 = tools/teacher_v4hs_navsim/run_sft_v4hs_navsim.py 의 install(무수정, 대상 모듈만 v4HS2 루프로),
#   데이터셋·머리·분모·가중 = sft_v4hs2_navsim.install_modules.
"""사용(GPU): CUDA_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node 2 tools/teacher_v4hs2_navsim/run_sft_v4hs2_navsim.py --fold A \
   --navsim_sft_dir data/vla_teacher/v4h_navsim/sft --base results/vla_teacher/navsim_merged_foldA_qa --head_init <best.pt> \
   --max_answer_tokens 1400 --batch 1 --accum 16 --epochs 2 --adam_beta2 0.95 --system data --prev on --out <dir> [--no_grad_ckpt] [--stage_from <앞 단계>/final]
 자료 검사만(CPU): CUDA_VISIBLE_DEVICES="" python … --dry_run"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sft_v4hs2_navsim as SN2  # noqa: E402
sys.path.insert(1, os.path.join(SN2.ROOT, "tools/teacher_v4hs_navsim"))
import run_sft_v4hs_navsim as R4  # noqa: E402
import train_sft_v4hs2b as TS  # noqa: E402


def install():
    R4.TS = TS
    R4.install()
    TS.TeacherSFTDataset = SN2.V4HS2NavDataset
    SN2.install_modules()


if __name__ == "__main__":
    install()
    if "--denoms_dir" in sys.argv:
        raise SystemExit("NAVSIM 분모 폴더는 V4HS2_NAV_TGT_DIR 로만 정한다(정답과 분모가 갈리지 않게)")
    TS.main()
