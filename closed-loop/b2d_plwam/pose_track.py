# 신규(2026-12-15): 속도계·나침반으로 이어 붙인 라이다 자세(짧은 구간의 상대 자세 전용).
"""왜 필요한가: 학습은 정확한 자세를 썼는데 평가용 GPS 는 위도·경도 잡음(5e-6°, 약 0.55 m)이 있다. 1.0 s 전 카메라 → 현재 라이다 변환과
키프레임 → 현재 라이다 변환에 GPS 를 쓰면 그 잡음이 물체 속도로 읽힌다. 회전할 때 옆 속도가 0 인 점을 속도 × 시간으로 적분하고
라이다는 그 점에서 앞으로 0.5 m 에 둔다(기록된 val clip 절반에서 1.0 s 오차 95% 가 가장 작은 값; 나머지 절반 중앙 0.013 m, 95% 0.095 m). 나침반이 NaN 인 틱은 직전 방향을 유지한다."""
import math

import numpy as np

LIDAR_FROM_REAR = 0.5


class PoseTrack:
    def __init__(self, dt=0.05):
        self.dt, self.p, self.th, self.v, self.hist = dt, np.zeros(2), None, None, {}

    def push(self, step, speed, compass, keep=45):
        """compass = CARLA 나침반(rad). 방향 = −compass + π/2(hipad_b2d_agent.run_step 과 같은 오른손 좌표)."""
        th = self.th if math.isnan(compass) else -compass + math.pi / 2
        if self.th is not None and self.v is not None:
            d = math.atan2(math.sin(th - self.th), math.cos(th - self.th)); m = self.th + d / 2; s = 0.5 * (self.v + speed) * self.dt
            self.p = self.p + s * np.array([math.cos(m), math.sin(m)])
        self.th, self.v = th, float(speed)
        self.hist[step] = (self.p.copy(), th)
        for k in [k for k in self.hist if k < step - keep]:
            del self.hist[k]

    def _l2w(self, step):
        p, th = self.hist[step]; th = math.pi / 2 if th is None else th
        c, s = math.cos(th), math.sin(th); T = np.eye(4)
        T[:3, 0], T[:3, 1] = (s, -c, 0), (c, s, 0)           # 라이다 x = 오른쪽, y = 앞
        T[:2, 3] = p + LIDAR_FROM_REAR * np.array([c, s])
        return T

    def rel(self, a, b):
        """a 틱 라이다 좌표 → b 틱 라이다 좌표 (4, 4)."""
        if self.hist[a][1] is None:                          # 나침반이 아직 한 번도 안 온 구간: 방향 변화는 모름 → b 방향으로 본다
            self.hist[a] = (self.hist[a][0], self.hist[b][1])
        return np.linalg.inv(self._l2w(b)) @ self._l2w(a)
