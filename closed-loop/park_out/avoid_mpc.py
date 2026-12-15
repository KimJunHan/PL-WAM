# 저속 장애물 회피 MPC(표본 기반, CEM): 주차 칸에서 앞차를 피해 주행 차로로 합류. 입력 = 학생 3D 검출 박스 + 경로선(목표점)뿐.
#   좌표: 후륜축 기준 X 전방, Y 왼쪽 [m]. 박스 = [X, Y, 길이, 폭, yaw, vx, vy].
import math

import numpy as np

WB, LEN, WID, FRONT = 2.84, 4.90, 1.85, 2.45 + 1.42      # 축간거리, 차 길이·폭, 후륜축 → 앞 범퍼
D_MAX, D_RATE, A_MAX, A_BRK = 0.85, 1.2, 1.5, 3.5         # 앞바퀴각 rad, 각속도 rad/s, 가속·감속 m/s²
H, DT = 22, 0.2                                           # 예측 4.4 s
V_SET = np.array([0.0, 0.8, 1.6, 2.4, 3.2])
_u = np.linspace(-.5, .5, 4)
_C = np.array([[a, b] for a in np.linspace(-.5, .5, 6) for b in (-.5, .5)] + [[b, a] for a in _u[1:-1] for b in (-.5, .5)])
EGO_PTS = _C * [LEN, WID] + [FRONT - LEN / 2, 0]
BOX_PTS = _C


def _sd(p, hl, hw):
    """원점 중심 사각형까지 부호 거리(밖 +)."""
    dx, dy = np.abs(p[..., 0]) - hl, np.abs(p[..., 1]) - hw
    return np.hypot(np.maximum(dx, 0), np.maximum(dy, 0)) + np.minimum(np.maximum(dx, dy), 0)


def clearance(x, y, psi, boxes, t):
    """자차 자세(…)와 박스들(등속 예측, 시각 t) 사이 최소 간격 → (…, 박스 수)."""
    if len(boxes) == 0:
        return np.full(x.shape + (1,), 9.0)
    b = boxes; c, s = np.cos(psi)[..., None], np.sin(psi)[..., None]
    bx, by = b[:, 0] + b[:, 5] * t[..., None], b[:, 1] + b[:, 6] * t[..., None]
    px = x[..., None] + c * EGO_PTS[:, 0] - s * EGO_PTS[:, 1]; py = y[..., None] + s * EGO_PTS[:, 0] + c * EGO_PTS[:, 1]
    cb, sb = np.cos(b[:, 4]), np.sin(b[:, 4])
    dx, dy = px[..., None] - bx[..., None, :], py[..., None] - by[..., None, :]
    d1 = _sd(np.stack([cb * dx + sb * dy, -sb * dx + cb * dy], -1), b[:, 2] / 2, b[:, 3] / 2).min(-2)
    qx = BOX_PTS[:, 0:1] * b[:, 2]; qy = BOX_PTS[:, 1:2] * b[:, 3]                        # (점, 박스)
    wx, wy = bx[..., None, :] + cb * qx - sb * qy - x[..., None, None], by[..., None, :] + sb * qx + cb * qy - y[..., None, None]
    c2, s2 = c[..., None], s[..., None]
    d2 = _sd(np.stack([c2 * wx + s2 * wy - (FRONT - LEN / 2), -s2 * wx + c2 * wy], -1), LEN / 2, WID / 2).min(-2)
    return np.minimum(d1, d2)


class AvoidMPC:
    """후보 = 합류 차로선을 향한 순수 추종(조준 거리 9 × 속도 4 × 먼저 직진/후진 없는 지연 2)을 폐쇄루프로 굴린 궤적.
    여유를 지키며 합류하는 후보 중 비용 최소를 고르고, 없으면 완전히 정지(기어가며 공간을 쓰지 않음)."""
    LD = np.array([2.2, 2.6, 3.0, 3.6, 4.4, 5.4, 6.8, 8.5, 11.0])
    VS = np.array([1.0, 1.8, 2.6, 3.4])

    def __init__(self, margin=0.25, seed=0, **_):
        g = np.array(np.meshgrid(self.LD, self.VS, (0.0, 1.2))).reshape(3, -1); self.ld, self.vs, self.delay = g; self.margin = margin
        self.reset()

    def reset(self):
        self.prev, self.mu, self.go, self.d0 = None, np.zeros(3), False, None

    def rollout(self, ref, d0, v0, done=0.0):
        (rx, ry), rp = ref; n = len(self.ld); c, s = math.cos(rp), math.sin(rp)
        x = y = psi = np.zeros(n); d, v = np.full(n, d0), np.full(n, v0); run = np.full(n, done); out = np.zeros((5, n, H)); cmd = None
        for k in range(H):
            e = -(x - rx) * s + (y - ry) * c; a = psi - rp                  # 차로선 기준 횡오차·방향
            tx = np.sqrt(np.maximum(self.ld ** 2 - np.minimum(np.abs(e), self.ld * .94) ** 2, 0)); al = np.arctan2(-np.sign(e) * np.minimum(np.abs(e), self.ld * .94), tx) - a
            want = np.clip(np.arctan2(2 * WB * np.sin(al), self.ld), -D_MAX, D_MAX) * (run >= self.delay)
            if k == 0: cmd = want
            d = d + np.clip(want - d, -D_RATE * DT, D_RATE * DT); v = v + np.clip(self.vs - v, -A_BRK * DT, A_MAX * DT)
            x, y, psi = x + v * np.cos(psi) * DT, y + v * np.sin(psi) * DT, psi + v / WB * np.tan(d) * DT; run = run + v * DT
            out[:, :, k] = x, y, psi, d, v
        return out, cmd

    def plan(self, boxes, ref, v, d, dist=0.0, bound=None, psi_max=None):
        """ref = (점 xy, 방향 psi): 합류할 차로 중심선. → (목표 앞바퀴각, 목표 속도, 정보)."""
        (rx, ry), rp = ref; tt = DT * np.arange(1, H + 1); boxes = np.asarray(boxes, float).reshape(-1, 7)
        if self.d0 is None: self.d0 = dist
        (X, Y, P, D, V), cmd = self.rollout(ref, d, v, dist - self.d0)   # 직진 지연은 출발 뒤 실제로 간 거리만큼 줄어든다(매 계획마다 다시 1.2 m 직진하던 버그)
        mv = np.hypot(boxes[:, 5], boxes[:, 6]) > 1.0; T = np.broadcast_to(tt, X.shape)
        cs = clearance(X, Y, P, boxes[~mv], T).min(-1); cm = clearance(X, Y, P, boxes[mv], T).min(-1)
        c = cs.min(1); m = cm.min(1)
        e = -(X - rx) * math.sin(rp) + (Y - ry) * math.cos(rp); s = (X - rx) * math.cos(rp) + (Y - ry) * math.sin(rp)
        need = min(self.margin, max(float(cs[:, 0].max()) - .05, .08))      # 이미 가까이 서 있으면 그만큼은 허용
        ok = (c > need) & (m > 0.6)
        if bound is not None:                                               # 도로 끝: 기준선에서 (오른쪽, 왼쪽) 횡 한계 안에 차 네 모서리
            a_ = P - rp; ca, sa = np.cos(a_), np.sin(a_); w = WID / 2
            lat = np.stack([e + q * sa + r * ca for q in (-1.0, FRONT) for r in (-w, w)])
            ok &= (lat.min((0, 2)) > bound[0]) & (lat.max((0, 2)) < bound[1])
        if psi_max is not None:
            ok &= np.abs((P - rp + np.pi) % (2 * np.pi) - np.pi).max(1) < psi_max
        J = 2.0 * np.abs(e[:, -1]) + .5 * np.abs(e).mean(1) + 2.0 * np.abs(P[:, -1] - rp) - .6 * (s[:, -1] - s[:, 0]) + 4 * np.maximum(.5 - c, 0) + .15 * np.abs(np.diff(D, axis=1)).sum(1)
        if self.prev is not None:
            J = J - .4 * (np.arange(len(J)) == self.prev)
        self.dbg = (int((c > need).sum()), int((m > 0.6).sum()), int(ok.sum()))
        esc = np.abs(e[:, -1]) < max(.6, .35 * abs(e[0, 0]))               # 예측 끝에 차로에 거의 들어옴
        pick = np.where(ok & esc)[0]
        if len(pick) == 0 and self.go:
            pick = np.where(ok)[0]
        if len(pick):
            i = int(pick[np.argmin(J[pick])]); self.prev, self.go = i, True; u, vt = float(cmd[i]), float(self.vs[i])
        else:
            i = int(np.argmax(np.minimum(c, m) - 9.0 * ~esc)); u, vt = float(cmd[i]), 0.0; self.prev = None
        self.mu = np.array([self.ld[i] / 10, self.vs[i] / 3, float(len(pick) > 0)])
        return u, vt, dict(J=float(J[i]), clear=float(c[i]), move=float(m[i]), e_end=float(e[i, -1]), n_ok=len(pick), dbg=self.dbg + (int(esc.sum()),))
