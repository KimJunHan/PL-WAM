# 주차 빠져나오기 가상 환경(자전거 모델, CARLA 불필요) — 회피 MPC 평가와 잔차 RL 학습용. 5 Hz 결정, 20 Hz 적분.
#   치수: B2D ParkingExit(앞·뒤 주차차 중심 거리 9 m, 차로 옆 3.2~4.6 m)를 중심으로 넓게 흔든다. 검출 잡음은 det_eval.py 실측(위치 0.25 m, 재현 0.95).
import math
import os
import sys

import gymnasium as gym
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import avoid_mpc as M  # noqa: E402
from tracker import Tracker  # noqa: E402

TRACK = os.environ.get("PARK_TRACK", "1") == "1"

D_RES, V_RES, TMAX = 0.35, 1.5, 40.0
NB = 5


def make_obs(v, d, e, psi, m, u, k, b, t):
    """학습 환경과 실제 에이전트 공용 관측. e = 차로 중심선 기준 횡위치(왼쪽 +), m = 합류 방향(왼쪽 +1) → 왼쪽 합류로 거울 대칭."""
    o = [v / 3, m * d, m * e / 4, m * psi, m * u[0], u[1] / 3, min(u[2]["clear"], 2), t / TMAX]
    b = b[np.argsort(np.hypot(b[:, 0] - 1.4, b[:, 1]))][:NB] if len(b) else b
    f = np.zeros((NB, 7)); f[:len(b)] = b * [.1, m * .25, .2, .5, m, .1, m * .1] if len(b) else 0
    return np.clip(np.r_[o, k, 1.0, f.ravel()], -5, 5).astype(np.float32)


def apply_res(u, a, m):
    """MPC 명령 + 잔차 → (앞바퀴각, 속도)."""
    a = np.clip(np.asarray(a, float), -1, 1)
    return float(np.clip(u[0] + m * a[0] * D_RES, -M.D_MAX, M.D_MAX)), float(np.clip(u[1] + a[1] * V_RES, 0, 4.0))


class ParkEnv(gym.Env):
    """행동 = 잔차 (Δδ ±0.35 rad, Δv ±1.5 m/s). 정보 없는 관측: 잡음 낀 박스, 경로선, 자차 상태, MPC 명령."""
    OBS = 8 + 4 + NB * 7

    def __init__(self, seed=0, noise=True, traffic=True):
        self.r, self.noise, self.traffic = np.random.default_rng(seed), noise, traffic
        self.mpc = M.AvoidMPC(n=96, iters=2, seed=seed)
        self.action_space = gym.spaces.Box(-1, 1, (2,), np.float32)
        self.observation_space = gym.spaces.Box(-5, 5, (self.OBS,), np.float32)

    def reset(self, seed=None, options=None):
        if seed is not None:
            self.r = np.random.default_rng(seed); self.mpc.r = np.random.default_rng(seed)
        r = self.r; self.mpc.reset(); self.lane = float(r.uniform(3.0, 4.6)); self.side = 1.0 if r.random() < .8 else -1.0
        c = M.FRONT - M.LEN / 2                                  # 차 중심의 X
        self.odo = 0.0; self.x, self.y, self.psi, self.v, self.d = -c, 0.0, float(r.normal(0, .02)), 0.0, 0.0
        L = lambda: (float(r.uniform(3.8, 5.8)), float(r.uniform(1.8, 2.2)))
        (l1, w1), (l2, w2) = L(), L()
        gap = float(r.uniform(2.0, 5.5))                         # 앞 범퍼 사이 간격(B2D 약 4.2 m)
        S = [[M.LEN / 2 + gap + l1 / 2, r.normal(0, .15), l1, w1, r.normal(0, .04), 0, 0], [-9 + r.uniform(-1, 1), r.normal(0, .15), l2, w2, 0, 0, 0]]
        for k in range(int(r.integers(0, 3))):
            S.append([S[0][0] + 8 + 7 * k + r.uniform(0, 4), r.normal(0, .2), *L(), 0, 0, 0])
        self.boxes = np.array(S, float); self.fv = []
        if self.traffic and r.random() < .75:                    # 합류할 차로의 흐름(뒤에서 옴)
            sp, x = float(r.uniform(4, 11)), float(r.uniform(-5, 15))
            for _ in range(int(r.integers(1, 7))):
                l, w = L(); self.fv.append([x, self.side * self.lane + r.normal(0, .1), l, w, 0, sp, 0]); x -= l + sp * r.uniform(1.2, 5.0)
        if r.random() < .3:                                      # 반대 차로
            self.fv += [[40 + 25 * k, self.side * (self.lane + 3.5), 4.6, 2.0, math.pi, -8.0, 0] for k in range(3)]
        self.fv = np.array(self.fv, float).reshape(-1, 7)
        self.t = 0.0; self.e0 = self.lane; self.trk = Tracker()
        self.bias = float(r.normal(0, .15)) if self.noise else 0.0        # 정지 평균 뒤 남는 GPS 오차
        self.lag = float(r.uniform(0, .5)) if self.noise else 0.0         # 출발 지연(정지 마찰)
        self.still = 0.0
        return self._obs(), {}

    def _all(self):
        return np.vstack([self.boxes, self.fv])

    def _see(self):
        """자차 좌표의 검출 박스(잡음)."""
        b = self._all().copy(); c, s = math.cos(self.psi), math.sin(self.psi); dx, dy = b[:, 0] - self.x, b[:, 1] - self.y
        o = b.copy(); o[:, 0], o[:, 1] = c * dx + s * dy, -s * dx + c * dy; o[:, 4] -= self.psi; o[:, 5], o[:, 6] = c * b[:, 5] + s * b[:, 6], -s * b[:, 5] + c * b[:, 6]
        o = o[np.hypot(o[:, 0], o[:, 1]) < 35]
        if self.noise and len(o):
            r = self.r; o = o[r.random(len(o)) < .89]; n = len(o); sp = np.hypot(o[:, 5], o[:, 6]) > 1           # 실측(2026-12-12, 실제 주차 출발 4 경로)
            o[:, 0] += r.normal(0, .26, n); o[:, 1] += r.normal(0, .26, n); o[:, 2] += r.normal(0, .29, n); o[:, 3] += r.normal(0, .07, n); o[:, 4] += r.normal(0, .12, n)
            o[:, 5] += np.where(sp, r.normal(-.6, 2.2, n), r.normal(.1, 1.25, n)); o[:, 6] += r.normal(0, .6, n)
        return o

    def _obs(self):
        b = self._see()
        if TRACK:
            b = self.trk.update(b, self.x, self.y, self.psi, self.t)
        Y = self.side * self.lane + self.bias; c, s = math.cos(self.psi), math.sin(self.psi)
        ref = ((-s * -0.0 + (-self.x) * c + (Y - self.y) * s, (self.x) * s + (Y - self.y) * c), -self.psi)
        self.u = self.mpc.plan(b, ref, self.v, self.d, self.odo)
        return make_obs(self.v, self.d, self.y - Y, self.psi, self.side, self.u, self.mpc.mu, b, self.t)

    def step(self, a):
        a = np.clip(np.asarray(a, float), -1, 1); m = self.side
        dc, vc = apply_res(self.u, a, m)
        hit = False; s0 = self.x; e_prev = abs(self.y - m * self.lane); h = .05; cmin = 9.0
        for _ in range(4):
            self.d += float(np.clip(dc - self.d, -M.D_RATE * h, M.D_RATE * h)); self.still = self.still + h if self.v < .05 and vc > .2 else 0.0 if self.v < .05 else self.still
            go = self.v >= .05 or vc <= self.v or self.still > self.lag
            self.v = max(0.0, self.v + float(np.clip((vc - self.v) / .3, -M.A_BRK, M.A_MAX)) * h * go)
            self.odo += self.v * h; self.x += self.v * math.cos(self.psi) * h; self.y += self.v * math.sin(self.psi) * h; self.psi += self.v / M.WB * math.tan(self.d) * h
            if len(self.fv):                                     # 흐름 차: 자차가 진로 안이면 4 m/s² 로 감속(TM 과 비슷)
                for q in self.fv:
                    ahead = (self.x + 1.4 - q[0]) * np.sign(q[5] or 1)
                    if abs(self.y + 1.4 * math.sin(self.psi) - q[1]) < 1.9 and 0 < ahead < 4.9 + 1.0 + q[5] ** 2 / 8:
                        q[5] = np.sign(q[5]) * max(0.0, abs(q[5]) - 4.0 * h)
                    q[0] += q[5] * h
            self.t += h
            c = M.clearance(np.array([self.x]), np.array([self.y]), np.array([self.psi]), np.column_stack([self._all()[:, :5], np.zeros((len(self._all()), 2))]), np.zeros(1))[0]
            cmin = min(cmin, float(c.min())); hit |= cmin < 0.0 and (self.v > .05)
            if hit: break
        e = abs(self.y - m * self.lane)
        ok = not hit and e < .6 and abs(self.psi) < .2 and self.v > .8; out = e - 0 > self.lane + 1.5 or m * self.y > self.lane + 2.2 or abs(self.psi) > 1.5
        R = 2.0 * (e_prev - e) / self.lane + .05 * (self.x - s0) - .04 - .05 * max(0, .25 - cmin) / .25 - .02 * float(np.abs(a).sum()) + (10.0 if ok else 0) - (10.0 if hit or out else 0)
        done = hit or ok or out; tr = not done and self.t > TMAX
        return (self._obs() if not done else np.zeros(self.OBS, np.float32)), float(R), done, tr, dict(ok=ok, hit=hit, out=out, t=self.t, cmin=cmin)


def rollouts(args):
    """(정책 경로 또는 None, 시드 목록) → 결과 목록."""
    pol, seeds = args; f = None
    if pol:
        import torch
        torch.set_num_threads(1); f = torch.jit.load(pol) if pol.endswith(".ts") else None
    out = []
    for s in seeds:
        e = ParkEnv(); o, _ = e.reset(seed=int(s)); R = 0
        while True:
            a = np.zeros(2) if f is None else f(torch.as_tensor(o)[None]).detach().numpy()[0]
            o, r, d, tr, i = e.step(a); R += r
            if d or tr: break
        out.append(dict(i, R=R, seed=int(s), time=tr))
    return out


def evaluate(pol, seeds, procs=16):
    from multiprocessing import get_context
    with get_context("spawn").Pool(procs) as p:
        r = sum(p.map(rollouts, [(pol, c) for c in np.array_split(seeds, procs * 2)]), [])
    g = lambda k: 100 * np.mean([bool(q[k]) for q in r])
    return dict(n=len(r), 성공=g("ok"), 충돌=g("hit"), 이탈=g("out"), 시간초과=g("time"), 걸린시간=float(np.mean([q["t"] for q in r if q["ok"]] or [0])), R=float(np.mean([q["R"] for q in r]))), r


if __name__ == "__main__":
    import time
    t = time.time(); s, r = evaluate(sys.argv[1] if len(sys.argv) > 1 else None, np.arange(50000, 50320)); print({k: round(v, 2) for k, v in s.items()}, f"{time.time()-t:.0f} s")
    print("충돌 시드", [q["seed"] for q in r if q["hit"]][:12], "초과", [q["seed"] for q in r if q["time"]][:12], "이탈", [q["seed"] for q in r if q["out"]][:12])
