# 계획 경로 위 가장 가까운 앞 물체까지의 범퍼 간격 (학생 3D 검출만 사용). 학습 환경의 검출 잡음 모형은 det_eval.py 로 잰 값.
#   좌표: B2D 라이다(x 오른쪽, y 전방, 원점 = 차 중심 후방 0.39 m). 박스 = [x, y, z, l, w, h, 방향(라이다 x 축 기준), vx, vy]
import numpy as np

FRONT = 0.39 + 2.45            # 라이다 원점 → 자차 앞 범퍼
HALF_W = 0.95                  # 자차 반폭
CLS = (0, 1, 2, 3, 7)          # car, van, truck, bicycle, pedestrian


def front_gap(spat, xy, l, w, yaw, vxy, margin=0.3, smax=40.0):
    """경로(spat, 2 m 간격 6 점 + 직선 연장) 통로 안 가장 가까운 물체 → (간격 m, 경로 방향 속도 m/s, 번호) 또는 None.
    yaw: 진행 방향(라이다 x 축 기준 반시계)."""
    if len(xy) == 0:
        return None
    P = np.vstack([[0.0, 0.0], spat])
    d = P[-1] - P[-2]; d = d / (np.linalg.norm(d) + 1e-6)
    if np.linalg.norm(P[-1]) < 3.0:                        # 정지 계획(점이 뭉침): 직진으로 본다
        P, d = np.array([[0.0, 0.0], [0.0, 2.0]]), np.array([0.0, 1.0])
    P = np.vstack([P, P[-1] + d * smax])
    s0 = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    best = None
    for i in range(len(xy)):
        c, s = np.cos(yaw[i]), np.sin(yaw[i])
        lo = np.array([[a, b] for a in (-.5, 0, .5) for b in (-.5, 0, .5)]) * [l[i], w[i]]
        C = xy[i] + lo @ np.array([[c, s], [-s, c]])       # 박스 점 9 개
        ss, hit, u = [], False, d
        for q in C:
            t = np.clip(np.einsum("ij,ij->i", q - P[:-1], np.diff(P, axis=0)) / (np.diff(s0) ** 2 + 1e-9), 0, 1)
            r = np.linalg.norm(P[:-1] + t[:, None] * np.diff(P, axis=0) - q, axis=1); j = int(r.argmin())
            if r[j] < HALF_W + margin and q[1] > 0.5:
                hit = True; ss.append(s0[j] + t[j] * (s0[j + 1] - s0[j])); u = (P[j + 1] - P[j]) / (s0[j + 1] - s0[j] + 1e-9)
        if hit:
            g = min(ss) - FRONT
            if -2.0 < g < smax and (best is None or g < best[0]):
                best = (float(g), float(vxy[i] @ u), i)
    return best


def from_boxes(spat, box, score, label, thr=0.3, margin=0.3):
    m = (score > thr) & np.isin(label, CLS)
    b = box[m]
    return front_gap(np.asarray(spat), b[:, :2], b[:, 3], b[:, 4], b[:, 6], b[:, 7:9], margin=margin)


COS_MAX = 0.87                 # 진로 각 30° 미만이면 교차로 보지 않음
T_PRED, T_TAIL = 3.0, 0.8      # 교차 차량 진로 예측 시간, 차가 지나간 뒤 여유 [s]
T_AFTER, A_GO = 1.5, 2.5       # 자차가 겹치는 지점에 닿은 뒤 이 시간 안에 오는 차까지 양보 [s], 출발 가속 [m/s²]


def yield_gap(spat, xy, l, w, yaw, vxy, v):
    """움직이는 차(>2 m/s)를 등속으로 2.5 s 굴려 자차 경로(spat 12 m 이내)와 겹치는 첫 지점 → 그 지점까지 앞 범퍼 간격 또는 None.
    자차가 그 지점에 그 차가 지나가기 전(+여유)에 닿을 때만. 같은 방향 앞차(front_gap 담당)·같은 차로 뒤차·이미 겹친 지점은 제외."""
    P = np.vstack([[0.0, FRONT], np.asarray(spat)])
    P = P[np.r_[True, P[1:, 1] > -5]]
    if len(xy) == 0 or np.linalg.norm(P[-1]) < 3.0:
        return None
    sg = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    S = np.arange(0, min(sg[-1], 12.0), 0.5)                # 앞 범퍼가 지나는 점들
    Q = np.c_[np.interp(S, sg, P[:, 0]), np.interp(S, sg, P[:, 1])]
    H = np.gradient(Q, axis=0); H /= np.linalg.norm(H, axis=1, keepdims=True) + 1e-9
    best = None
    for i in range(len(xy)):
        sp = float(np.linalg.norm(vxy[i]))
        if sp < 2.0 or (abs(xy[i][0]) < 1.6 and xy[i][1] < 0):
            continue
        u = np.array([np.cos(yaw[i]), np.sin(yaw[i])]); n = np.array([-u[1], u[0]])
        for t in np.arange(0.0, T_PRED + 1e-6, 0.25):
            d = Q - (xy[i] + vxy[i] * t)
            hit = (np.abs(d @ u) < l[i] / 2 + 0.5) & (np.abs(d @ n) < w[i] / 2 + HALF_W + 0.2)
            if not hit.any():
                continue
            k = int(np.argmax(hit))
            if abs(float(H[k] @ vxy[i])) / sp > COS_MAX and abs(float(vxy[i][1])) / sp > COS_MAX:   # 경로와도 자차 방향과도 나란함(옆 차로·마주 오는 차) → 교차 아님
                break
            if S[k] < 0.5 and t < 0.3:                      # 이미 진로 안(서면 오히려 길을 막음)
                break
            # 자차 도착 시각(현재 속도에서 2.5 m/s² 가속, 8 m/s 까지) 앞뒤 창 안에 그 차가 지나가면 양보 — 흐름 간격 2~3 s 라 '앞으로 2.5 s 안에 아무도 없음' 을 요구하면 영영 못 간다
            tin = (-v + np.sqrt(v * v + 2 * A_GO * S[k])) / A_GO
            if t - T_AFTER < tin < t + T_TAIL + l[i] / sp and (best is None or S[k] < best):
                best = float(S[k])
                break
    return best


def yield_from_boxes(spat, box, score, label, v, thr=0.3):
    m = (score > thr) & np.isin(label, (0, 1, 2, 3))
    b = box[m]
    return yield_gap(spat, b[:, :2], b[:, 3], b[:, 4], b[:, 6], b[:, 7:9], v)
