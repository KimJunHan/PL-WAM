# 안전 병합 + 정지 신호 기억 — 학습 환경(residual_env_v3)과 WAM 에이전트(wam_cascade_agent)가 같은 코드를 쓴다.
import math

import numpy as np

A_POS, A_NEG, D_RES = 1.0, 5.0, 0.05       # v3 잔차 한계: 가속 +1.0 / 감속 −5.0 m/s² (정지 계획이 깜빡일 때 제동을 이어 갈 권한), 앞바퀴각 ±0.05 rad


def safe_merge(th, br, v, sh_th, sh_br, desired, ratio=1.25, launch=True):
    """cascade 페달 + 그림자 B2D PID → (th, br, 코드). 코드: 0 그대로, 1 가속 차단, 2 강제 제동, 4 출발 보조 (WAM_SAFE=1 WAM_SAFE_LAUNCH=1 과 같음)."""
    if sh_br > 0:
        if desired < 0.4 or v / max(desired, 1e-3) > ratio:
            return 0.0, max(float(br), float(sh_br)), 2
        return 0.0, float(br), 1
    if launch and v < 1.0 and sh_th > float(th):
        return float(sh_th), 0.0, 4
    return float(th), float(br), 0


def res_v3(act):
    """정책 출력 [-1,1]² → (Δδ rad, Δa m/s²)."""
    return float(act[0]) * D_RES, float(act[1]) * (A_POS if act[1] > 0 else A_NEG)


class StopMemory:
    """그림자 PID 제동·목표 속도의 짧은 기억 — 계획의 정지 신호가 한두 번만 켜졌다 꺼지는 것을 정책이 알 수 있게."""
    DIM = 6

    def __init__(self):
        self.f = self.s = 0.0
        self.d = []
        self.last = np.zeros(self.DIM, np.float32)

    def update(self, sh_br, desired, v, dt=0.05):
        b = float(sh_br > 0)
        self.f += (b - self.f) * (1 - math.exp(-dt / 0.5))
        self.s += (b - self.s) * (1 - math.exp(-dt / 2.0))
        self.d = (self.d + [float(desired)])[-20:]
        self.last = np.array([b, self.f, self.s, desired / 20.0, min(self.d) / 20.0, np.clip((v - min(self.d)) / 10.0, -2, 2)], np.float32)
        return self.last
