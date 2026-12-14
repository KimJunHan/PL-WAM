# 차로를 막은 정지물 비켜 지나가기(ParkedObstacle·Accident·Construction·…TwoWays): WAM 계획이 장애물 앞에서 '정지'로 굳으면
#   제어 층이 직접 옆 차로(기본 왼쪽 = 반대 차로)로 비켜 갔다가 돌아온다. 궤적 = avoid_mpc 의 충돌 검사 순수 추종 궤적 묶음.
#   입력 = 학생 3D 검출(추적기), 자차 속도·나침반·GPS 뿐. 좌표: 후륜축, X 전방, Y 왼쪽.
import math

import numpy as np

import avoid_mpc as M

LANE = 3.5


class BypassMPC(M.AvoidMPC):
    LD = np.array([3.0, 4.4, 6.0, 8.0, 10.5, 14.0])
    VS = np.array([1.5, 3.0, 4.5, 6.0])

    def __init__(self, **k):
        super().__init__(**k)
        self.delay = np.zeros_like(self.delay)                      # 비켜 가기는 처음부터 조향


def lane_coords(b, pose, line):
    """자차 좌표 박스 → 차로 좌표 (s 앞, l 왼쪽, 길이, 폭, 방향)."""
    x, y, yaw = pose; lx, ly, lp = line; c, s = math.cos(yaw), math.sin(yaw)
    wx, wy = x + c * b[:, 0] - s * b[:, 1], y + s * b[:, 0] + c * b[:, 1]
    cl, sl = math.cos(lp), math.sin(lp)
    return np.c_[(wx - lx) * cl + (wy - ly) * sl, -(wx - lx) * sl + (wy - ly) * cl, b[:, 2], b[:, 3], b[:, 4] + yaw - lp]


def blockers(L, s_ego, half=1.25, reach=12.0):
    """자차 차로(|l| < half + 상대 반폭)를 막는 정지물 중 앞쪽에 이어진 것들 → (첫 s, 마지막 끝 s, 왼쪽 끝 l, 오른쪽 끝 l) 또는 None."""
    if not len(L):
        return None
    ext = 0.5 * (np.abs(np.cos(L[:, 4])) * L[:, 3] + np.abs(np.sin(L[:, 4])) * L[:, 2])      # 차로 가로 방향 반폭
    exs = 0.5 * (np.abs(np.cos(L[:, 4])) * L[:, 2] + np.abs(np.sin(L[:, 4])) * L[:, 3])
    m = (np.abs(L[:, 1]) < half + ext) & (L[:, 0] + exs > s_ego - 1.0)
    if not m.any():
        return None
    k = np.argsort(L[m, 0]); S, E_, l, e = L[m, 0][k] - exs[m][k], L[m, 0][k] + exs[m][k], L[m, 1][k], ext[m][k]
    if S[0] > s_ego + 3.9 + reach:
        return None
    end, j = E_[0], 1
    while j < len(S) and S[j] < end + 9.0:                          # 9 m 안쪽 간격은 한 무리(콘 줄, 사고 차 2 대)
        end = max(end, E_[j]); j += 1
    return float(S[0]), float(end), float((l[:j] + e[:j]).max()), float((l[:j] - e[:j]).min())


class Bypass:
    """state: off → on(out → back) → done. plan() 은 5 Hz 로 부른다."""

    def __init__(self):
        self.mpc, self.mpc_b = BypassMPC(margin=0.35), BypassMPC(margin=0.35); self.state = "off"

    def start(self, pose, line, boxes):
        L = lane_coords(boxes, pose, line); B = blockers(L, 0.0)
        if B is None:
            return False
        offL = B[2] + M.WID / 2 + 0.55; offR = -B[3] + M.WID / 2 + 0.55
        self.side = -1.0 if offR < 1.1 and offL > offR + 1.0 else 1.0          # 오른쪽은 차로 안에서 비켜 갈 수 있을 때만(연석·갓길 주차)
        self.off = float(np.clip(offL if self.side > 0 else offR, 1.2, LANE + 0.3)); self.line, self.phase = line, "out"
        self.state, self.t, self.end, self.s0, self.still, self.rev0, self.hold = "on", 0.0, B[1], B[0], 0.0, 0.0, 0.0
        self.stuck, self.gaveup = 0.0, False
        self.mpc.reset(); self.mpc_b.reset(); return True

    def _run(self, mpc, tgt, boxes, pose, v, d, dist, pm=0.9):
        x, y, yaw = pose; lx, ly, lp = self.line; cl, sl = math.cos(lp), math.sin(lp)
        px, py = lx - sl * tgt, ly + cl * tgt; c, s = math.cos(yaw), math.sin(yaw); dx, dy = px - x, py - y
        lo, hi = -1.75 - 0.15 - tgt, LANE + 1.75 + 0.15 - tgt                  # 오른쪽 연석 ~ 반대 차로 바깥 끝(목표선 기준)
        return mpc.plan(boxes, ((c * dx + s * dy, -s * dx + c * dy), lp - yaw), max(v, 0.0), d, dist, bound=(lo, hi), psi_max=pm)

    def oncoming(self, boxes, pose, s_ego):
        """옆 차로에서 마주 오는 차가 비켜 가는 동안 닿는가(검출 35 m 안): 남은 정지물 길이 + 6 m 를 3.5 m/s 로 지나는 시간과 비교."""
        x, y, yaw = pose; lx, ly, lp = self.line; a = yaw - lp; ca, sa = math.cos(a), math.sin(a)
        L = lane_coords(boxes, pose, self.line); vs = ca * boxes[:, 5] - sa * boxes[:, 6]
        tgt = self.side * self.off; need = (self.end - s_ego + 6.0) / 3.5 + 1.5
        m = (np.abs(L[:, 1] - tgt) < 2.2) & (vs < -1.0) & (L[:, 0] > s_ego - 3)
        return bool(np.any((L[m, 0] - s_ego) / (-vs[m] + 0.5) < need))

    def plan(self, boxes, pose, v, d, dist, dt=0.2, blk=None, force=None):
        """force = RL 의 판단(None 규칙 그대로 / 'wait' 정지 / 'go' 마주 오는 차 대기 무시 / 'retreat' 후진) — 궤적·충돌 검사는 MPC 가 그대로."""
        """→ (앞바퀴각, 목표 속도, 정보) ; 끝나면 None(WAM 이 운전)."""
        x, y, yaw = pose; lx, ly, lp = self.line; self.t += dt
        cl, sl = math.cos(lp), math.sin(lp); s_ego, e = (x - lx) * cl + (y - ly) * sl, -(x - lx) * sl + (y - ly) * cl
        psi = (yaw - lp + math.pi) % (2 * math.pi) - math.pi
        L = lane_coords(boxes, pose, self.line); B = blockers(L if blk is None else L[blk], s_ego, reach=20.0)   # blk = 정지물(보행자·움직인 적 있는 차 제외)
        if B is not None:
            self.end = max(self.end, B[1]) if B[0] < self.end + 9.0 else self.end
        if self.phase == "out" and s_ego - 1.2 > self.end + 1.0:         # 뒤 범퍼가 마지막 정지물을 지남
            self.phase = "back"
        if self.phase == "back" and (abs(e) < 0.45 and abs(psi) < 0.12 or s_ego > self.end + 10 and abs(e) < 1.0 and abs(psi) < 0.15) or self.t > 75 or s_ego > self.end + 40:
            self.state = "done"; return None
        corner = e + np.array([-1.0, M.FRONT]) * math.sin(psi); far = float(np.max(corner * self.side)) + M.WID / 2 * abs(math.cos(psi))
        self.still = self.still + dt if abs(v) < 0.1 else 0.0; self.hold = max(self.hold - dt, 0.0)
        if self.phase == "out" and self.stuck > 6.0 and abs(e) < 0.5:         # 내 차로에서 길이 안 나옴(MPC 해 없음) → 포기, WAM 에 넘김
            self.state, self.gaveup = "done", True; return None
        if self.phase == "out" and (self.still > 2.0 and far > 1.75 + 0.2 and s_ego + M.FRONT < self.end or self.stuck > 3.0 and abs(e) >= 0.5 or force == "retreat" and abs(e) >= 0.5):
            self.stuck = 0.0
            self.phase, self.rev0 = "retreat", dist                    # 반대 차로에 반쯤 걸친 채 막힘(마주 오는 차가 섬) → 내 차로로 후진
        if self.phase == "retreat":
            rear = float(M.clearance(np.array([-1.5]), np.zeros(1), np.zeros(1), np.column_stack([boxes[:, :5], np.zeros((len(boxes), 2))]),
                                     np.zeros(1)).min()) if len(boxes) else 9.0      # 1.5 m 뒤 자세(자차 좌표)의 여유
            if (far < 1.75 - 0.1 and abs(psi) < 0.3) or abs(dist - self.rev0) > max(7.0, s_ego + M.FRONT - self.s0 + 6.0) or rear < 0.4:
                self.phase, self.hold = "out", 2.5; self.mpc.reset()
            else:
                alongside = s_ego - 1.0 > self.s0 - 0.8                          # 뒤 범퍼가 아직 정지물 옆: 곧게 후진, 지나면 내 차로로
                pd = 0.0 if alongside else float(np.clip(0.5 * e, -0.5, 0.5)); dr = float(np.clip(1.5 * (psi - pd), -M.D_MAX, M.D_MAX))
                return dr, -1.2, dict(clear=9.0, move=9.0, e_end=e, n_ok=0, J=0.0, dbg=(), phase="retreat", e=e, s=s_ego, end=self.end)
        if self.phase == "out" and s_ego + M.FRONT > self.end + 0.5:     # 앞 범퍼가 정지물을 지났으면 일찍 돌아오기도 검사(마주 오는 차와 교착 방지)
            u, vt, info = self._run(self.mpc_b, 0.0, boxes, pose, v, d, dist, 0.4)
            if info["n_ok"] > 0:
                self.phase = "back"; info.update(phase=self.phase, e=e, s=s_ego, end=self.end); return u, vt, info
        u, vt, info = self._run(self.mpc if self.phase == "out" else self.mpc_b, self.side * self.off if self.phase == "out" else 0.0, boxes, pose, v, d, dist, 0.9 if self.phase == "out" else 0.4)
        self.stuck = self.stuck + dt if info["n_ok"] == 0 and abs(v) < 0.1 else 0.0     # 기다림이 아니라 해가 없어서 멈춤
        if force == "wait" or self.phase == "out" and force != "go" and (self.hold > 0 or s_ego + M.FRONT < self.s0 - 0.3 and self.oncoming(boxes, pose, s_ego)):   # 아직 정지물 앞: 마주 오는 차가 지나갈 때까지 기다림
            vt = 0.0; info["n_ok"] = 0; self.mpc.go = False
        info.update(phase=self.phase, e=e, s=s_ego, end=self.end)
        return u, vt, info
