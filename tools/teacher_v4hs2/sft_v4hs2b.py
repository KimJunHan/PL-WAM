# 수정(2026-12-14): 교사 v4HS2 복구 — 새 파일(원본 미백업). 논문 "학습 안정화" 기준: 고정 분모 + β-NLL + 학습 변수 전체 EMA(감쇠 0.99).
"""최종 v4HS2(= v4HS + 설계 수정 + 학습 안정화) 공동 손실과 EMA.
- joint_loss_v4hs2b: sft_v4hs2.joint_loss_v4hs2 에 loss_v4hs2b.set_loss_v4hs2b(fold 고정 분모, β = 0.5)를 꽂은 것.
- EMA: LoRA 인자, 새 토큰 행, 회귀 머리, 조밀 머리의 지수 이동 평균(fp32 그림자). 판정·캐시에는 평균 가중치를 쓴다.
  첫 학습(안정화 전)의 가중치는 판정에 쓰지 않는다(사전 등록)."""
import functools
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import loss_v4hs2b as LB  # noqa: E402
import sft_v4hs2 as S2  # noqa: E402

EMA_DECAY = 0.99


def joint_loss_v4hs2b(model, head, dense, batch, denoms, rope="mrope", beta=LB.BETA):
    fn = functools.partial(LB.set_loss_v4hs2b, denoms=denoms, beta=beta)
    return S2.joint_loss_v4hs2(model, head, dense, batch, loss_fn=fn, rope=rope)


class EMA:
    """params: 이름 → 파라미터. update() 는 optimizer step 뒤. swap() 으로 평균 ↔ 현재를 맞바꾼다(평가·저장 앞뒤로 두 번)."""

    def __init__(self, named_params, decay=EMA_DECAY):
        import torch
        self.decay = decay
        self.p = dict(named_params)
        self.shadow = {k: v.detach().float().clone() for k, v in self.p.items()}
        self.n = 0
        self._t = torch

    def update(self):
        self.n += 1
        with self._t.no_grad():
            for k, v in self.p.items():
                self.shadow[k].mul_(self.decay).add_(v.detach().float(), alpha=1 - self.decay)

    def swap(self):
        with self._t.no_grad():
            for k, v in self.p.items():
                tmp = v.detach().clone()
                v.copy_(self.shadow[k].to(v.dtype))
                self.shadow[k] = tmp.float()

    def state_dict(self):
        return dict(decay=self.decay, n=self.n, shadow={k: v.cpu() for k, v in self.shadow.items()})

    def load_state_dict(self, sd):
        if set(sd["shadow"]) != set(self.shadow):
            raise KeyError("EMA 이름 집합이 다르다 — 재개 설정 확인")
        self.decay, self.n = sd["decay"], sd["n"]
        for k, v in sd["shadow"].items():
            self.shadow[k].copy_(v)
