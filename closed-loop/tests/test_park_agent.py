# 실제 에이전트용 ParkOut 을 가상 세계(자전거 모델)에 붙여 좌표 부호·인계 조건을 검증: CARLA 좌표(y 아래, 나침반) → 왼쪽 차로로 빠져나와야 한다
import math, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../rl/park_out"))
from park_agent import ParkOut, M, C


def drive(yaw0, left, gap=4.2, seed=0):
    r = np.random.default_rng(seed); p = ParkOut(); x, y, yaw, v, d = 5.0, -7.0, yaw0, 0.0, 0.0                    # 오른손 세계, 후륜축
    n = (x - left * math.sin(yaw0), y + left * math.cos(yaw0)); W = [(M.FRONT + gap + 2.3, 4.6, 2.1), (-7.2, 5.6, 2.1)]
    W = [(x + a * math.cos(yaw0), y + a * math.sin(yaw0), l, w) for a, l, w in W]; cmin = 9
    for k in range(1200):
        pos, comp = np.array([x, -y]) + r.normal(0, .55, 2), math.pi / 2 - yaw                # GPS 잡음 0.55 m(leaderboard)
        if p.state == "init": p.start(pos, comp, np.array([n[0], -n[1]]), v)
        B = []
        for bx, by, l, w in W:
            X = math.cos(yaw) * (bx - x) + math.sin(yaw) * (by - y); Y = -math.sin(yaw) * (bx - x) + math.cos(yaw) * (by - y)
            B.append([-Y, X - C.LIDAR_TO_REAR, 0, l, w, 1.5, yaw0 - yaw + math.pi / 2, 0, 0, 0])
            cmin = min(cmin, M.clearance(np.array([0.]), np.array([0.]), np.array([0.]), np.array([[X, Y, l, w, yaw0 - yaw, 0, 0]]), np.zeros(1)).min())
        o = p.step(pos, comp, v, (np.array(B), np.ones(2), np.zeros(2, int)) if k % 5 == 0 else None)
        if p.state == "init": continue
        if o is None: break
        d = -o[0] * C.MAX_STEER * C._steer_ratio(v); v = max(0, v + (3 * o[1] - 6 * o[2] - .1) * .05)
        x, y, yaw = x + v * math.cos(yaw) * .05, y + v * math.sin(yaw) * .05, yaw + v / M.WB * math.tan(d) * .05
    e = -(x - n[0]) * math.sin(yaw0) + (y - n[1]) * math.cos(yaw0)
    return p.state, cmin, k * .05, e


def test_park():
    for yaw0 in (0.3, -2.0):
        for left in (3.7, -3.7):
            for seed in range(5):
                s, c, t, e = drive(yaw0, left, seed=seed); assert s == "done" and c > 0.05 and t < 30 and abs(e) < 1.1, (yaw0, left, s, c, t, e)
    assert all(drive(0.3, 0.2, seed=k)[0] == "off" for k in range(10))


if __name__ == "__main__":
    test_park(); print("ok")
