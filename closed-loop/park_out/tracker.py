# 장애물 추적: 프레임마다 튀고 사라지는 검출(실측: 놓침 11 %, 위치 ±0.26 m, 방향 ±0.12 rad, 속도 ±1.3~2.3 m/s)을 주행거리계 좌표에서 이어 붙인다.
#   선 물체는 누적 평균(3 s 까지 유지), 움직이는 물체는 위치 변화로 속도를 구한다(1 s 까지 유지). 박스 = [X, Y, 길이, 폭, yaw, vx, vy] 후륜축 기준.
import math

import numpy as np


class Track:
    def __init__(self, b, t):
        self.b, self.n, self.t, self.h = b.copy(), 1, t, [(t, b[0], b[1])]
        self.move = math.hypot(b[5], b[6]) > 4.0                           # 선 물체의 검출 속도 잡음(최대 3 m/s)을 움직임으로 보지 않음
        self.ever = False                                                     # 한 번이라도 움직였나(신호 대기 줄과 사고·공사 정지물 구분)


class Tracker:
    def __init__(self):
        self.T = []

    def update(self, det, x, y, yaw, t):
        c, s = math.cos(yaw), math.sin(yaw); det = np.asarray(det, float).reshape(-1, 7); w = det.copy()
        w[:, 0], w[:, 1], w[:, 4] = x + c * det[:, 0] - s * det[:, 1], y + s * det[:, 0] + c * det[:, 1], det[:, 4] + yaw
        w[:, 5], w[:, 6] = c * det[:, 5] - s * det[:, 6], s * det[:, 5] + c * det[:, 6]
        pr = np.array([[q.b[0] + q.b[5] * (t - q.t), q.b[1] + q.b[6] * (t - q.t)] for q in self.T]).reshape(-1, 2); used = set()
        for i in np.argsort(np.hypot(det[:, 0], det[:, 1])) if len(det) else []:
            d = np.hypot(pr[:, 0] - w[i, 0], pr[:, 1] - w[i, 1]) if len(pr) else np.array([])
            for j in used: d[j] = 99
            j = int(d.argmin()) if len(d) else -1
            if j >= 0 and d[j] < (3.0 if self.T[j].move or self.T[j].n < 3 else 1.6):
                used.add(j); self._fuse(self.T[j], w[i], t)
            else:
                self.T.append(Track(w[i], t))
        self.T = [q for q in self.T if t - q.t < (1.0 if q.move else 3.0) * (1.0 if q.n >= 3 else 0.35)]
        o = []; self.out = []
        for q in self.T:
            if q.n < 2 and t - q.h[0][0] > 0 and t > 0.6: continue               # 한 번만 보인 뒤 사라진 것은 무시
            dt = t - q.t; X, Y = q.b[0] + q.b[5] * dt - x, q.b[1] + q.b[6] * dt - y
            self.out.append(q); o.append([c * X + s * Y, -s * X + c * Y, q.b[2], q.b[3], q.b[4] - yaw, c * q.b[5] + s * q.b[6], -s * q.b[5] + c * q.b[6]])
        return np.array(o, float).reshape(-1, 7)

    def _fuse(self, q, z, t):
        dt = t - q.t; q.n += 1; q.t = t; q.h = [p for p in q.h if t - p[0] < 1.3] + [(t, z[0], z[1])]
        a = max(1.0 / q.n, 0.12); q.b[2:4] += a * (z[2:4] - q.b[2:4])
        dy = (z[4] - q.b[4] + math.pi / 2) % math.pi - math.pi / 2; q.b[4] += a * dy                  # 앞뒤 뒤집힘 무시
        H = np.array(q.h); span = H[-1, 0] - H[0, 0]
        if span > 0.7:
            T = H[:, 0] - H[:, 0].mean(); V = (T @ H[:, 1:]) / (T @ T); sp = float(np.hypot(*V))
            was = q.move; q.move = sp > (0.5 if q.move else 0.8)
            q.b[5:7] = V if q.move else 0.0
            q.ever |= q.move and sp > 1.2
            if was and not q.move: q.b[:2] = H[-4:, 1:].mean(0); q.n = 4
        elif q.move:
            q.b[5:7] += 0.4 * (z[5:7] - q.b[5:7])
        else:
            q.move = math.hypot(z[5], z[6]) > 4.0
            if q.move: q.b[5:7] = z[5:7]
            else: q.b[5:7] = 0.0
        if q.move:
            p = q.b[:2] + q.b[5:7] * dt; q.b[:2] = p + 0.5 * (z[:2] - p)
        else:
            q.b[:2] += a * (z[:2] - q.b[:2])
