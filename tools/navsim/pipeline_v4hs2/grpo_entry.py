# 신규(2026-12-15): NAVSIM 현재 모델 GRPO 진입점 — 기존 도구(dump_rollout.py, train_loop_navsim.py)는 고치지 않고 RL 배치 키에 teacher_l2i 만 더한다.
"""학습 지도 사전(LangMapPriorNavsim)은 카메라 투영 행렬 teacher_l2i 를 배치에서 읽는다. 기존 GRPO 롤아웃은 Collect 키를 rollout.RL_KEYS 로
바꿔 이 키를 버리므로, 같은 모듈의 목록에 키를 더한 뒤 원래 스크립트를 그대로 실행한다.
사용: python tools/navsim/pipeline_v4hs2/grpo_entry.py <dump|train> <원래 스크립트의 인자...>"""
import os
import runpy
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
TARGET = dict(dump="tools/navsim/grpo/dump_rollout.py", train="tools/grpo_unified/train_loop_navsim.py")


def add_key():
    sys.path.insert(0, os.path.join(ROOT, "tools/navsim/grpo"))
    import rollout
    if "teacher_l2i" not in rollout.RL_KEYS:
        rollout.RL_KEYS.append("teacher_l2i")
    return rollout


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in TARGET:
        raise SystemExit(__doc__)
    path = os.path.join(ROOT, TARGET[sys.argv.pop(1)])
    add_key()
    sys.argv[0] = path
    runpy.run_path(path, run_name="__main__")
