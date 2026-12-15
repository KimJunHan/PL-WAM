# 주차 칸에서 출발하는 경로(ParkingExit): 차로에 들어갈 때까지 회피 MPC(+ 잔차 RL)가 운전하고 WAM 에 넘긴다.
#   입력 = 학생 3D 검출, GPS·나침반·속도, 희소 경로점(목표점과 같은 정보)만. 시뮬레이터 진값은 쓰지 않는다.
#   켜짐: 출발 때 첫 경로점 차로선에서 2.3 m 넘게 옆에 있을 때만(일반 경로는 차로 위에서 출발하므로 켜지지 않음).
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../pid_track"))
import avoid_mpc as M  # noqa: E402
import park_env as E  # noqa: E402
from tracker import Tracker  # noqa: E402
import controllers as C  # noqa: E402

CLS = (0, 1, 2, 3, 7)


class ParkOut:
    def __init__(self, policy=""):
        self.mpc, self.trk, self.pol, self.state = M.AvoidMPC(), Tracker(), None, "init"
        if policy:
            import torch
            self.pol = torch.jit.load(policy, map_location="cpu"); self.torch = torch
        self.d, self.t, self.k, self.dist, self.cmd, self.log = 0.0, 0.0, 0, 0.0, (0.0, 0.0), []

    def pose(self, pos, compass):
        """GPS 점(차 중심 뒤 1.4 m = 후륜축) → 오른손 좌표 (x, y, yaw)."""
        return float(pos[0]), -float(pos[1]), math.pi / 2 - (compass if math.isfinite(compass) else 0.0) - 0.0

    def track(self, pos, compass, v, dt=0.05):
        """GPS 잡음(표준편차 약 0.55 m)이 커서 위치는 속도+나침반 적분으로 잇고, GPS 는 누적 평균으로 원점만 맞춘다."""
        gx, gy, yaw = self.pose(pos, compass)
        if not hasattr(self, "ox"):
            self.ox = self.oy = 0.0; self.n = 0; self.sx = self.sy = 0.0
        self.sx += v * math.cos(yaw) * dt; self.sy += v * math.sin(yaw) * dt
        self.n += 1; self.ox += (gx - self.sx - self.ox) / self.n; self.oy += (gy - self.sy - self.oy) / self.n
        return self.ox + self.sx, self.oy + self.sy, yaw

    def start(self, pos, compass, node0, v):
        """처음 20 틱(1 s) 정지한 채 GPS 평균을 낸 뒤 켤지 정한다. 일반 경로도 이 동안은 WAM 이 그대로 운전한다(state=init 에서 None)."""
        x, y, yaw = self.track(pos, compass, v)
        if self.n < 20:
            return
        dx, dy = node0[0] - x, -node0[1] - y
        c, s = math.cos(yaw), math.sin(yaw); fwd, left = c * dx + s * dy, -s * dx + c * dy
        on = 2.3 < abs(left) < 6.5 and abs(fwd) < 15 and v < 1.5
        self.state = "on" if on else "off"
        self.line, self.side = (node0[0], -node0[1], yaw), math.copysign(1.0, left)     # 주차 방향 = 차로 방향
        print(f"[ParkOut] 첫 경로점: 앞 {fwd:.1f} m, 왼쪽 {left:.1f} m → {'켜짐' if on else '꺼짐'}", flush=True)

    def boxes(self, box, score, label, thr=0.3):
        b = box[(score > thr) & np.isin(label, CLS)]
        o = np.c_[b[:, 1] + C.LIDAR_TO_REAR, -b[:, 0], b[:, 3], b[:, 4], b[:, 6] - math.pi / 2, b[:, 8], -b[:, 7]].astype(float).reshape(-1, 7)
        return o[(np.hypot(o[:, 0], o[:, 1]) < 35)]

    def step(self, pos, compass, v, det, dt=0.05):
        """det = (box, score, label) 추론 틱에만, 아니면 None → (steer, throttle, brake) 또는 None(WAM 이 운전)."""
        if self.state != "on":
            return None
        self.t += dt; self.dist += max(v, 0) * dt
        x, y, yaw = self.track(pos, compass, v); lx, ly, lp = self.line
        psi = (yaw - lp + math.pi) % (2 * math.pi) - math.pi; e = -(x - lx) * math.sin(lp) + (y - ly) * math.cos(lp)
        if (abs(e) < 0.5 and abs(psi) < 0.15) or self.dist > 40 or self.t > 90:
            self.state = "done"; print(f"[ParkOut] 끝: {self.t:.1f} s, {self.dist:.1f} m, 횡오차 {e:.2f} m, 방향 {psi:.2f} rad", flush=True); return None
        if det is not None:
            b = self.trk.update(self.boxes(*det), x, y, yaw, self.t); c, s = math.cos(yaw), math.sin(yaw); dx, dy = lx - x, ly - y
            u = self.mpc.plan(b, ((c * dx + s * dy, -s * dx + c * dy), -psi), v, self.d, self.dist); a = np.zeros(2)
            if self.pol is not None:
                a = self.pol(self.torch.as_tensor(E.make_obs(v, self.d, e, psi, self.side, u, self.mpc.mu, b, self.t))[None]).detach().numpy()[0]
            self.cmd = E.apply_res(u, a, self.side)
            self.log.append((self.t, v, e, psi, u[0], u[1], a[0], a[1], u[2]["clear"], u[2]["move"], u[2]["n_ok"]))
        dc, vt = self.cmd
        self.d += float(np.clip(dc - self.d, -M.D_RATE * dt, M.D_RATE * dt))
        if vt < 0.1 and v < 0.3:
            return C.delta_to_steer(self.d, v), 0.0, 1.0
        if vt > v:                                                                     # 저속 출발: 페달 역맵은 정지 마찰을 못 이겨 v~0 에 머묾(26393) → B2D PID 처럼 크게
            return C.delta_to_steer(self.d, v), float(np.clip(0.30 + 0.35 * (vt - v), 0.0, 0.75)), 0.0
        return C.delta_to_steer(self.d, v), 0.0, (1.0 if vt < 0.1 else 0.3 if v - vt > 1.0 else 0.0)
