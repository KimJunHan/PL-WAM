# 수정(2026-12-14): 교사 v4HS2 복구 — teacher_v4hs/run_sft_v4hs.py 사본. 같은 런타임 치환을 train_sft_v4hs2b 에 적용 + 데이터셋 = V4HS2Dataset.
"""사용(GPU): python tools/teacher_v4hs2/run_sft_v4hs2b.py --fold A --data_dir data/vla_teacher/v4 --base <출발 병합 모델 fold A> \
   --head_init <train_head_v4hs2 best.pt> --denoms_dir data/vla_teacher/v4hs2 --max_answer_tokens 1400 --batch 1 --accum 16 --epochs 8 \
   --system data --prev on --out <dir> [--stage_from <앞 단계>/final --adam_beta2 0.95]"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
for p in ("tools/vla_teacher", "tools/vla_teacher_v3", "tools/teacher_v4", "tools/teacher_v4h", "tools/teacher_v4hs"):
    sys.path.insert(0, os.path.join(ROOT, p))
sys.path.insert(0, HERE)
import sft_v3 as S3  # noqa: E402
import sft_v4 as SV  # noqa: E402
import sft_v4hs2 as SH  # noqa: E402  # 수정(2026-12-14): 교사 v4HS2
import train_sft_v4hs2b as TS  # noqa: E402  # 수정(2026-12-14): 교사 v4HS2


def install():
    S3.install_chain()
    TS.base_chain_info = S3.base_chain_info_v3
    TS.add_special_tokens = S3.add_special_tokens_v3
    TS.init_new_rows = S3.init_new_rows_v3
    TS.TeacherSFTDataset = SH.V4HS2Dataset  # 수정(2026-12-14): 교사 v4HS2

    def resolve_v4(args):
        if args.navsim_sft_dir is not None:
            raise SystemExit("v4HS2 SFT 는 nuScenes 만(NAVSIM·B2D 는 같은 설계의 별도 진입점 — 미작성)")
        if args.pixels not in (None, SV.PIXELS) or args.num_cams not in (None, SV.CAM_N):
            raise SystemExit(f"v4H 는 pixels={SV.PIXELS}·6 캠 고정")
        args.num_cams, args.pixels = SV.CAM_N, SV.PIXELS
    TS.resolve_navsim_args = resolve_v4
    sub = os.environ.get("V4_TRAIN_SUBSET")
    if sub:
        import json
        keep = set(json.load(open(sub))["tokens"])
        orig = TS.select_train_holdout

        def select_sub(args, recs, nav_sel=None):
            tr, ho, *rest = orig(args, recs, nav_sel)
            tr2 = [r for r in tr if r["token"] in keep]
            if len(tr2) != len(keep):
                raise SystemExit(f"부분집합 {len(keep)} 중 학습 쪽 {len(tr2)}")
            return (tr2, ho, *rest)
        TS.select_train_holdout = select_sub


if __name__ == "__main__":
    install()
    TS.main()
