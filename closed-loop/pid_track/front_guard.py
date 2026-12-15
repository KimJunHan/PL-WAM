# 앞 물체 간격 추적 + 계획 제약. 학습 환경(residual_env_v4)과 WAM 에이전트가 같은 코드를 쓴다.
#   FrontTracker: 학생 검출(4 Hz)의 (간격, 속도)를 20 Hz 로 이어 준다(놓치면 0.75 s 까지 유지).
#   limit_plan  : 시간 계획(plan_speed_5hz)을 앞 물체 뒤 STOP 에 설 수 있는 속도까지만 줄인다(경로 모양은 그대로) → MPC·PP+PID·그림자 PID 공통 입력.
import math

import numpy as np

YSTOP = 0.5                               # 교차 진로 앞 여유 m
STOP, A_BRK, HOLD = 2.5, 4.0, 0.75        # 정지 간격 m, 계획 제동 m/s², 놓침 유지 s
Y0 = 0.39                                 # 시간 계획 시작점(차 중심)의 라이다 y


class FrontTracker:
    DIM = 6

    def __init__(self):
        self.g, self.vo, self.age = None, 0.0, 9.0
        self.odo, self.h = 0.0, []                                # 자차 주행거리, 최근 1 s 의 (주행거리 시각, 물체 위치)
        self.t = 0.0

    def update(self, det, fresh, v, dt=0.05):
        """det = (간격, 속도) 또는 None, fresh = 이번 틱이 학생 추론 틱인가."""
        self.odo += v * dt; self.t += dt
        if self.g is not None:
            self.g += (self.vo - v) * dt; self.age += dt
        if fresh and det is not None:
            g, vo = float(det[0]), max(float(det[1]), 0.0)
            same = self.g is not None and abs(g - self.g) < 4.0
            # 모델 속도는 방금 선 차를 4~8 m/s 로 내기도 한다(24330) → 위치 변화(1 s 직선 맞춤)로 구한 속도 + 1 m/s 를 넘지 못하게
            self.h = [q for q in self.h if self.t - q[0] < 1.05] if same else []
            self.h.append((self.t, self.odo + g))
            if len(self.h) >= 3:
                T, X = np.array(self.h).T
                vo = min(vo, max(float(np.polyfit(T - T[0], X, 1)[0]), 0.0) + 1.0)
            self.vo = 0.5 * self.vo + 0.5 * vo if same else vo
            if len(self.h) >= 3 and vo <= 1.0 and self.vo > vo:     # 선 차로 확인되면 바로 반영
                self.vo = vo
            self.g, self.age = g, 0.0
        if self.age > HOLD:
            self.g = None
        return self.get()

    def get(self):
        return None if self.g is None else (self.g, self.vo)

    def obs(self, v):
        if self.g is None:
            return np.array([0, 2.0, 0, 0, 0, 1.0], np.float32)
        need = max(v * v - self.vo ** 2, 0.0) / (2 * max(self.g - 1.0, 0.5))
        return np.array([1, min(self.g / 20, 2), self.vo / 15, np.clip((v - self.vo) / 10, -2, 2), min(need / 7, 3), self.age / HOLD], np.float32)


def vmax(gap, vo, stop=STOP):
    return math.sqrt(vo * vo + 2 * A_BRK * (gap - stop)) if gap > stop else vo * max(gap, 0.0) / stop


class Restart:
    """오래 선 뒤 다시 출발(12-11, dev44 에서 앞 물체 2.5 m 뒤에 선 채 200 s 시간 초과).
    near : 3 s 넘게 섰고 앞 물체도 서 있음 → 정지 간격 2.5 → 0.6 m, 통로 여유 0, 1.5 m/s 이하로 돌아 나갈 수 있게.
    creep: 40 s 넘게 섬(신호 대기보다 김) → 모델 계획이 정지여도 경로를 따라 1.5 m/s 로 전진(앞 0.6 m·교차 양보는 지킴).
    둘 다 10 m 움직이거나 2.5 m/s 를 넘으면 풀린다."""
    T_NEAR, T_CREEP, V, STOP, DIST = 3.0, 40.0, 1.5, 0.6, 10.0

    def __init__(self):
        self.t, self.near, self.creep, self.d = 0.0, False, False, 0.0

    def update(self, v, front, dt=0.05):
        if v < 0.2:
            self.t += dt
        if self.near or self.creep:
            self.d += max(v, 0.0) * dt
            if self.d > self.DIST or v > 2.5:
                self.__init__()
        elif v > 1.0:
            self.t = 0.0
        if not self.near and self.t > self.T_NEAR and front is not None and front[1] < 0.5 and front[0] < 6.0:
            self.near = True
        if not self.creep and self.t > self.T_CREEP:
            self.creep = self.near = True

    def plan(self, temp, spat):
        """creep 일 때 시간 계획을 경로 위 1.5 m/s 등속으로 바꾼다(계획이 더 빠르면 그대로)."""
        if not self.creep:
            return temp
        P = np.vstack([[0.0, Y0], np.asarray(temp, float)])
        if np.linalg.norm(np.diff(P, axis=0), axis=1).sum() > self.V * 1.2:
            return temp
        Q = np.vstack([[0.0, Y0], np.asarray(spat, float)])
        if np.linalg.norm(Q[-1] - Q[0]) < 3.0 or Q[1, 1] <= Y0:
            Q = np.array([[0.0, Y0], [0.0, Y0 + 4.0]])
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1) + 1e-9)]
        q = self.V * 0.2 * np.arange(1, 7)
        return np.c_[np.interp(q, s, Q[:, 0]), np.interp(q, s, Q[:, 1])]


def limit_plan(temp, front, yield_gap=None, stop=STOP, cap=None):
    """→ (제약된 temp, 줄였는가). yield_gap = 교차·끼어드는 차의 진로와 겹치는 지점까지 간격(그 앞에 정지), 없으면 None."""
    if front is None and yield_gap is None and cap is None:
        return temp, False
    g, vo = front if front is not None else (99.0, 0.0)
    P = np.vstack([[0.0, Y0], np.asarray(temp, float)])
    d = np.linalg.norm(np.diff(P, axis=0), axis=1); S = np.r_[0, np.cumsum(d)]
    s, out, cut = 0.0, [], False
    for k in range(len(d)):
        lim = vmax(g + vo * 0.2 * k - s, vo, stop)
        if cap is not None:
            lim = min(lim, cap)
        if yield_gap is not None:
            q = yield_gap - s - YSTOP
            lim = min(lim, math.sqrt(2 * A_BRK * q) if q > 0 else 0.0)
        lim *= 0.2
        cut |= d[k] > lim + 1e-3
        s += min(d[k], lim); out.append(s)
    if not cut:
        return temp, False
    S2 = S + np.arange(len(S)) * 1e-9
    return np.c_[np.interp(out, S2, P[:, 0]), np.interp(out, S2, P[:, 1])], True
