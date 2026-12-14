# 비켜 가기 에이전트: 정지한 채 앞 8 m 에 선 차를 12 s 넘게 보면 켜지고, 왼쪽으로 조향하며 출발하는지(CARLA 없이)
import math, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../rl/park_out"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../rl/pid_track"))
import controllers as C
from bypass_agent import BypassAgent


def det(X):
    b = np.array([[0.0, X - C.LIDAR_TO_REAR, 0, 4.6, 2.0, 1.5, math.pi / 2, 0, 0]])
    return b, np.array([0.8]), np.array([0])


def run(moving_before=False):
    a = BypassAgent(); spat = np.c_[np.zeros(6), np.arange(1, 7) * 2.0]; out = None; on_at = None
    for k in range(int(20 / 0.05)):
        X = 8.0 + (max(0, 3 - k * 0.05) * 3 if moving_before else 0)
        out = a.step((0.0, 0.0), math.pi / 2, 0.0, det(X) if k % 5 == 0 else None, spat)
        if out is not None and on_at is None: on_at = k * 0.05
    return a, out, on_at


a, out, on = run()
assert a.state == "on" and on is not None and 12 <= on <= 14, (a.state, on)
assert out[0] > 0.05 or out[1] > 0 or out[2] > 0, out      # 왼쪽(steer>0? CARLA 는 오른쪽 +) 확인은 아래
print("켜짐", on, "s, 명령", np.round(out[:3], 2), "후진", out[3], "쪽", a.bp.side)
assert a.bp.side > 0
a2, out2, on2 = run(moving_before=True)
assert a2.state == "off" and on2 is None, (a2.state, on2)   # 움직이다 선 차(신호 대기 줄)는 비켜 가지 않음
print("ok")
