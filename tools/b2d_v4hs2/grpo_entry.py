# 신규(2026-12-15): B2D 현재 모델 GRPO 진입점 — 기존 도구(tools/b2d/grpo/train_loop.py, tools/grpo_unified/train_loop_b2d.py)는 고치지 않고 롤아웃 모듈의 두 곳만 바꾼다.
"""(1) RL_META 에 teacher_key 를 더한다. 롤아웃은 Collect 의 meta_keys 를 이 목록으로 바꾸는데, 기하 사전이 키프레임을 teacher_key 로 찾는다.
    (영상 투영 행렬 teacher_l2i 는 평가 pipeline 의 Collect 키라 롤아웃이 그대로 물려받는다 — 없으면 멈춘다.)
(2) load_model_cfg: 기존 함수는 MCMC 정답을 쓸 때 옛 디코더 이름(SparseOneDecoderB2DSFT)만 받는다. 현재 디코더는 같은 plan_sft_key_multi 규칙을
    스스로 지원하므로 이름 검사만 현재 모델에 맞춘다. 나머지 플래그 처리는 NAVSIM 공용 함수와 같다.
사용: python tools/b2d_v4hs2/grpo_entry.py <gate|train> <원래 스크립트의 인자...>
  gate  = tools/b2d/grpo/train_loop.py (--gate-dump 전용. 통일판에는 기준값 덤프가 없다)   train = tools/grpo_unified/train_loop_b2d.py (σ_ref 측정, 학습)"""
import os
import runpy
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
TARGET = dict(gate="tools/b2d/grpo/train_loop.py", train="tools/grpo_unified/train_loop_b2d.py")
DECODER = "SparseOneDecoderDNC2RPEB2D_LM"


def patch():
    sys.path.insert(0, os.path.join(ROOT, "tools/b2d/grpo"))
    import b2d_rollout as RO
    if "teacher_key" not in RO.RL_META:
        RO.RL_META.append("teacher_key")

    def load_model_cfg(path, bc_target="sft", flags=True):
        if bc_target not in ("sft", "gt"):
            raise ValueError(f"bc_target {bc_target} — gt|sft")
        cfg = RO.NRO.load_model_cfg(path, bc_target="sft", flags=flags)       # "sft" = 정답 항목을 건드리지 않는다
        dh, tr = cfg.model.head.onedecoder_head, cfg.data.train
        if dh.type != DECODER or tr.type != "Bench2DriveSFTDataset":
            raise RuntimeError(f"모델 config 의 디코더 {dh.type}, 데이터셋 {tr.type} — configs/b2d/c2_final_v4hs2/sft_mcmc.py 계열을 쓸 것")
        col = [p for p in cfg.data.test.pipeline if p["type"] == "Collect"]
        if len(col) != 1 or "teacher_l2i" not in col[0]["keys"]:
            raise RuntimeError("평가 pipeline 의 Collect 에 teacher_l2i 가 없다")
        if bc_target == "gt":
            dh.plan_sft_key_multi = None; tr.pop("plan_sft_target_file", None)
        elif not dh.get("plan_sft_key_multi") or not tr.get("plan_sft_target_file"):
            raise RuntimeError("bc_target='sft' 인데 모델 config 에 MCMC 정답 파일·키가 없다")
        return cfg
    RO.load_model_cfg = load_model_cfg
    return RO


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in TARGET:
        raise SystemExit(__doc__)
    what = sys.argv.pop(1); path = os.path.join(ROOT, TARGET[what])
    if what == "gate" and "--gate-dump" not in sys.argv:
        raise SystemExit("gate 는 --gate-dump 전용")
    patch()
    sys.argv[0] = path
    runpy.run_path(path, run_name="__main__")
