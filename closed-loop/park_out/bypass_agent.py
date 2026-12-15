# 실제 주행 에이전트용 정지물 비켜 가기: WAM 계획이 '정지'로 굳고 내 차로를 한 번도 움직인 적 없는 물체가 막고 있으면 bypass.Bypass 가 운전한다.
#   켜짐 조건(모두): 12 s 넘게 정지, 앞 범퍼 앞 12 m 안 내 차로에 정지물(차·콘·표지·기타, 보행자 제외), 그 물체가 추적 동안 움직인 적 없음(신호 대기 줄 배제).
#   입력 = 학생 3D 검출, GPS·나침반·속도, WAM 공간 계획(차로 방향)만. 시뮬레이터 진값은 쓰지 않는다.
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../pid_track"))
import avoid_mpc as M  # noqa: E402
import bypass as BP  # noqa: E402
import bypass_env as BE  # noqa: E402
from park_agent import ParkOut  # noqa: E402
from tracker import Tracker  # noqa: E402
import controllers as C  # noqa: E402

CLS = (0, 1, 2, 3, 4, 5, 7, 8)          # 차·밴·트럭·자전거·표지·콘·보행자·기타
STATIC_CLS = (0, 1, 2, 4, 5, 8)
T_TRIG = float(os.environ.get("BYP_TRIG", "12"))


class BypassAgent(ParkOut):
    def __init__(self, policy=""):
        super().__init__(policy); self.state = "off"; self.trk = Tracker(); self.bp = BP.Bypass()
        self.still, self.cool, self.n_on, self.lab, self.hist = 0.0, 0.0, 0, np.zeros(0, int), []

    def boxes(self, box, score, label, thr=0.3):
        m = (score > thr) & np.isin(label, CLS); b = box[m]
        o = np.c_[b[:, 1] + C.LIDAR_TO_REAR, -b[:, 0], b[:, 3], b[:, 4], b[:, 6] - math.pi / 2, b[:, 8], -b[:, 7]].astype(float).reshape(-1, 7)
        k = np.hypot(o[:, 0], o[:, 1]) < 40; self.lab_det = label[m][k]
        return o[k]

    def step(self, pos, compass, v, det, spat, dt=0.05):
        """→ (steer, throttle, brake, reverse) 또는 None(WAM 이 운전)."""
        self.t += dt; self.dist += abs(v) * dt; self.cool = max(self.cool - dt, 0.0)
        x, y, yaw = self.track(pos, compass, v)
        if abs(v) > 0.5 and (not self.hist or math.hypot(x - self.hist[-1][0], y - self.hist[-1][1]) > 1.0):
            self.hist = (self.hist + [(x, y, yaw)])[-20:]                 # 최근 20 m 주행 궤적(차로 방향 추정)
        if det is not None:
            ob = self.boxes(*det); self.b = self.trk.update(ob, x, y, yaw, self.t)
            lab = []                                                     # 추적 박스마다 가장 가까운 검출의 종류
            for q in self.trk.out:
                dd = [math.hypot(*(np.array([x, y]) + np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]]) @ o[:2] - q.b[:2])) for o in ob] if len(ob) else []
                lab.append(int(self.lab_det[int(np.argmin(dd))]) if len(dd) and min(dd) < 2.5 else -1)
            self.lab = np.array(lab, int)
            self.blk = np.array([not q.ever for q in self.trk.out], bool) & np.isin(self.lab, STATIC_CLS) if len(self.lab) else np.zeros(0, bool)
        if self.state == "off":
            self.still = self.still + dt if abs(v) < 0.3 else 0.0
            if det is None or self.still < T_TRIG or self.cool > 0 or self.n_on >= 4 or not len(self.b):
                return None
            P = C.to_vehicle(np.asarray(spat, float)) if spat is not None and len(spat) else np.zeros((0, 2))
            h = math.atan2(P[-1, 1] - P[0, 1], P[-1, 0] - P[0, 0]) if len(P) >= 2 and np.hypot(*(P[-1] - P[0])) > 3 else 0.0
            H = np.array([q for q in self.hist if math.hypot(q[0] - x, q[1] - y) < 16.0])
            lp = yaw + float(np.clip(h, -0.1, 0.1))                       # 기본: 지금 자세 + WAM 계획 방향(작게)
            if len(H) >= 8 and np.ptp(np.unwrap(H[:, 2])) < 0.08:          # 멈추기 전 곧게 달렸으면 그 변위 방향(나침반 하나보다 정확)
                lp = math.atan2(H[-1, 1] - H[0, 1], H[-1, 0] - H[0, 0])
            line = (x, y, lp)
            if not self.bp.start((x, y, yaw), line, self.b[self.blk]):
                return None
            self.state, self.n_on, self.t_on, self.d = "on", self.n_on + 1, self.t, 0.0
            print(f"[Bypass] 켜짐 #{self.n_on}: 정지 {self.still:.0f} s, {'왼쪽' if self.bp.side > 0 else '오른쪽'} {self.bp.off:.1f} m, 정지물 끝 {self.bp.end:.1f} m", flush=True)
        if det is not None:
            p = self.bp.plan(self.b, (x, y, yaw), v, self.d, self.dist, dt=0.25, blk=self.blk)
            if p is None:
                self.state, self.still, self.cool = "off", 0.0, 30.0 if self.bp.gaveup else 8.0; self.bp = BP.Bypass()
                print(f"[Bypass] 끝: {self.t - self.t_on:.1f} s", flush=True); return None
            a = np.zeros(2)
            if self.pol is not None and p[1] >= 0:
                a = self.pol(self.torch.as_tensor(BE.make_obs(v, self.d, p[2]["e"], 0.0, p, p[2], self.b, self.t - self.t_on))[None]).detach().numpy()[0]
            self.cmd = BE.apply_res(p, a)
            self.log.append((self.t, v, p[2]["e"], p[2]["s"], self.cmd[0], self.cmd[1], a[0], a[1], p[2]["clear"], p[2]["move"], p[2]["n_ok"]))
        dc, vt = self.cmd
        self.d += float(np.clip(dc - self.d, -M.D_RATE * dt, M.D_RATE * dt))
        if vt < 0:                                                       # 후진: 조향 부호는 앞바퀴각 그대로(CARLA 후진도 같은 조향 의미)
            return C.delta_to_steer(self.d, abs(v)), float(np.clip(0.35 + 0.3 * (abs(vt) - abs(v)), 0, 0.6)), 0.0, True
        if vt < 0.1 and v < 0.3:
            return C.delta_to_steer(self.d, v), 0.0, 1.0, False
        if vt > v:
            return C.delta_to_steer(self.d, v), float(np.clip(0.30 + 0.25 * (vt - v), 0.0, 0.75)), 0.0, False
        return C.delta_to_steer(self.d, v), 0.0, (1.0 if vt < 0.1 else 0.3 if v - vt > 1.0 else 0.0), False
