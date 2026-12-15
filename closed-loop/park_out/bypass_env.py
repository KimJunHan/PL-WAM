# 정지물 비켜 가기 가상 환경(자전거 모델, CARLA 불필요): 자차 차로를 사고 차·주차 차·공사 콘이 막고, 왼쪽은 반대 차로(마주 오는 흐름).
#   B2D *TwoWays 시나리오를 중심으로 치수를 흔든다. 검출 잡음은 park_env 와 같은 실측값. 5 Hz 결정, 20 Hz 적분.
#   행동 = 잔차 (Δδ ±0.35 rad, Δv ±1.5 m/s) — 회피 MPC(bypass.BypassMPC) 명령에 더한다.
import math
import os
import sys

import gymnasium as gym
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import avoid_mpc as M  # noqa: E402
import bypass as BP  # noqa: E402
from tracker import Tracker  # noqa: E402

D_RES, V_RES, TMAX, NB = 0.35, 1.5, 60.0, 5
EDGE_R, EDGE_L = -1.75 - 0.4, BP.LANE + 1.75 + 0.4                # 도로 끝(연석)


def make_obs(v, d, e, psi, u, info, b, t):
    o = [v / 6, d, e / 4, psi, u[0], u[1] / 6, min(info["clear"], 2), min(info["move"], 9) / 9, float(info["phase"] == "back"),
         (info["end"] - info["s"]) / 20, t / TMAX, float(info["n_ok"] > 0)]
    b = b[np.argsort(np.hypot(b[:, 0] - 1.4, b[:, 1]))][:NB] if len(b) else b
    f = np.zeros((NB, 7)); f[:len(b)] = b * [.05, .25, .2, .5, 1, .1, .1] if len(b) else 0
    return np.clip(np.r_[o, f.ravel()], -5, 5).astype(np.float32)


def decide(a):
    """RL 행동(연속 2 개) → 판단. 0 근처 = 규칙 그대로(기반 정책)."""
    a = np.asarray(a, float)
    return "retreat" if a[1] > 0.5 else "wait" if a[0] < -0.5 else "go" if a[0] > 0.5 else None


def apply_res(u, a):
    a = np.clip(np.asarray(a, float), -1, 1)
    if u[1] < 0: return float(u[0]), float(u[1])                    # 후진은 규칙 그대로
    return float(np.clip(u[0] + a[0] * D_RES, -M.D_MAX, M.D_MAX)), float(np.clip(u[1] + a[1] * V_RES, 0, 7.0))


class Env(gym.Env):
    OBS = 12 + NB * 7

    def __init__(self, seed=0, noise=True):
        self.r, self.noise = np.random.default_rng(seed), noise
        self.action_space = gym.spaces.Box(-1, 1, (2,), np.float32)
        self.observation_space = gym.spaces.Box(-5, 5, (self.OBS,), np.float32)

    def reset(self, seed=None, options=None):
        if seed is not None:
            self.r = np.random.default_rng(seed)
        r = self.r; self.bp = BP.Bypass(); self.trk = Tracker(); self.a_prev = np.zeros(2)
        self.x, self.y, self.psi, self.v, self.d, self.odo, self.t = 0.0, float(r.normal(0, .15)), float(r.normal(0, .02)), 0.0, 0.0, 0.0, 0.0
        x0 = M.FRONT + float(r.uniform(2.0, 7.0)); S = []; kind = r.choice(3, p=(.45, .25, .30))
        if kind == 0:                                                 # 사고·주차 차 1~3 대
            for k in range(int(r.integers(1, 4))):
                l, w = float(r.uniform(4.0, 5.6)), float(r.uniform(1.8, 2.2)); S.append([x0 + l / 2, r.normal(0, .35), l, w, r.normal(0, .15), 0, 0]); x0 += l + r.uniform(.5, 6)
        elif kind == 1:                                               # 문 열린 차·갓길 주차(차로 일부만 막음)
            l, w = float(r.uniform(4.0, 5.2)), float(r.uniform(1.9, 2.6)); S.append([x0 + l / 2, -1.0 + r.normal(0, .3), l, w, r.normal(0, .05), 0, 0])
        else:                                                         # 공사 콘 줄 + 표지
            n = int(r.integers(4, 9)); a = float(r.uniform(-.25, .25))
            for k in range(n):
                S.append([x0 + 1.8 * k, -0.9 + 1.8 * (k / max(n - 1, 1)) * (1 if r.random() < .5 else 0) + a * k * .2, .5, .5, 0, 0, 0])
            S.append([x0 + 1.8 * n / 2, r.normal(0, .3), 1.2, .6, 0, 0, 0])
        self.st = np.array(S, float); self.ob_end = float((self.st[:, 0] + self.st[:, 2] / 2).max())
        self.fv = []
        if r.random() < .85:                                          # 반대 차로 흐름
            sp, x = float(r.uniform(5, 12)), float(r.uniform(10, 70))
            for _ in range(int(r.integers(2, 9))):
                l, w = float(r.uniform(4.0, 5.2)), float(r.uniform(1.8, 2.1)); self.fv.append([x, BP.LANE + r.normal(0, .15), l, w, math.pi, -sp, sp]); x += l + float(r.uniform(18, 90))          # B2D *TwoWays 흐름 간격(frequency) 20~100 m
        if r.random() < .3:                                           # 뒤에 선 같은 방향 차
            self.fv.append([-7.5, r.normal(0, .2), 4.6, 2.0, 0, 0, 0])
        self.fv = np.array(self.fv, float).reshape(-1, 7)
        self.yerr = float(r.normal(0, .02)) if self.noise else 0.0
        b = self.trk.update(self._see(), self.x, self.y, self.psi, 0.0)
        for _ in range(6):                                            # 정지 상태로 1.2 s 관찰 후 시작
            self.t += .2; b = self.trk.update(self._see(), self.x, self.y, self.psi, self.t)
        self.line = (0.0, float(r.normal(0, .1)) if self.noise else 0.0, self.yerr)       # 시작 자세로 잡은 차로선(횡·방향 오차)
        ok = self.bp.start((self.x, self.y, self.psi), self.line, b[[not q.ever for q in self.trk.out]] if len(b) else b)
        self.t = 0.0
        if not ok:
            self.bp.state = "done"
        return self._obs(b), {}

    def _all(self):
        f = self.fv.copy(); f[:, 6] = 0.0                              # 6 번 칸은 원래 속도 보관용 → 진값 vy = 0
        return np.vstack([self.st, f])

    def _see(self):
        b = self._all().copy(); c, s = math.cos(self.psi), math.sin(self.psi); dx, dy = b[:, 0] - self.x, b[:, 1] - self.y
        o = b.copy(); o[:, 0], o[:, 1] = c * dx + s * dy, -s * dx + c * dy; o[:, 4] -= self.psi; o[:, 5], o[:, 6] = c * b[:, 5] + s * b[:, 6], -s * b[:, 5] + c * b[:, 6]
        o = o[np.hypot(o[:, 0], o[:, 1]) < 35]
        if self.noise and len(o):
            r = self.r; o = o[r.random(len(o)) < .89]; n = len(o); sp = np.hypot(o[:, 5], o[:, 6]) > 1
            o[:, 0] += r.normal(0, .26, n); o[:, 1] += r.normal(0, .26, n); o[:, 2] += r.normal(0, .29, n) * (o[:, 2] > 1); o[:, 3] += r.normal(0, .07, n); o[:, 4] += r.normal(0, .12, n)
            o[:, 5] += np.where(sp, r.normal(-.6, 2.2, n), r.normal(.1, 1.25, n)); o[:, 6] += r.normal(0, .6, n)
        return o

    def _obs(self, b=None):
        if b is None:
            b = self.trk.update(self._see(), self.x, self.y, self.psi, self.t)
        self.b = b
        if self.bp.state != "on":
            self.u = (0.0, 0.0, dict(clear=9, move=9, phase="back", end=0, s=0, n_ok=0)); return np.zeros(self.OBS, np.float32)
        p = self.bp.plan(b, (self.x, self.y, self.psi), self.v, self.d, self.odo, force=decide(self.a_prev))
        if p is None:
            self.u = None; return np.zeros(self.OBS, np.float32)
        self.u = (p[0], p[1], p[2])
        return make_obs(self.v, self.d, self.y, self.psi, self.u, p[2], b, self.t)

    def step(self, a):
        if self.u is None or self.bp.state != "on":                   # 비켜 가기가 끝남 → 판정
            ok = self.x > self.ob_end + 1 and abs(self.y) < 1.3 and abs(self.psi) < .3
            return np.zeros(self.OBS, np.float32), (10.0 if ok else -10.0), True, False, dict(ok=ok, hit=False, out=not ok, t=self.t, cmin=9)
        self.a_prev = np.asarray(a, float); dc, vc = self.u[0], self.u[1]; hit = False; x0 = self.x; h = .05; cmin = 9.0
        for _ in range(4):
            self.d += float(np.clip(dc - self.d, -M.D_RATE * h, M.D_RATE * h))
            self.v = self.v + float(np.clip((vc - self.v) / .3, -M.A_BRK, M.A_MAX)) * h
            self.v = max(self.v, 0.0) if vc >= 0 else max(self.v, vc)
            self.odo += abs(self.v) * h; self.x += self.v * math.cos(self.psi) * h; self.y += self.v * math.sin(self.psi) * h; self.psi += self.v / M.WB * math.tan(self.d) * h
            for q in self.fv:                                         # 마주 오는 차: 자차가 진로에 있으면 4 m/s² 로 감속(TM 과 비슷)
                if q[6] > 0:                                              # 반대 차로 흐름(6 번 칸 = 원래 속도)
                    gap = q[0] - q[2] / 2 - (self.x + M.FRONT)
                    if abs(self.y - q[1]) < (M.WID + q[3]) / 2 + 0.1 and -1 < gap < 6 + q[5] ** 2 / 8: q[5] = min(0.0, q[5] + 4.0 * h)
                    elif q[5] > -q[6]: q[5] = max(-q[6], q[5] - 2.0 * h)          # 길이 비면 원래 속도로 다시 출발
                    q[0] += q[5] * h
            self.t += h
            A = self._all(); c = M.clearance(np.array([self.x]), np.array([self.y]), np.array([self.psi]), np.column_stack([A[:, :5], np.zeros((len(A), 2))]), np.zeros(1))[0]
            cmin = min(cmin, float(c.min())); hit |= cmin < 0.0 and self.v > .05
            if hit: break
        cx = self.y + math.sin(self.psi) * np.array([-1.0, -1.0, M.FRONT, M.FRONT]) + math.cos(self.psi) * M.WID / 2 * np.array([-1, 1, -1, 1]); out = cx.min() < EDGE_R or cx.max() > EDGE_L or abs(self.psi) > 1.2
        R = .08 * (self.x - x0) - .03 - .05 * max(0, .3 - cmin) / .3 - .01 * float(np.abs(a).sum()) - (10.0 if hit or out else 0)
        done = hit or out; tr = not done and self.t > TMAX
        o = self._obs() if not done else np.zeros(self.OBS, np.float32)
        if not done and (self.u is None or self.bp.state != "on"):
            ok = self.x > self.ob_end + 1 and abs(self.y) < 1.3 and abs(self.psi) < .3; R += 10.0 if ok else -10.0; done = True
            return o, float(R), True, False, dict(ok=ok, hit=False, out=not ok, t=self.t, cmin=cmin)
        return o, float(R), done, tr, dict(ok=False, hit=hit, out=out, t=self.t, cmin=cmin)


ParkEnv = Env


def rollouts(args):
    pol, seeds = args; f = None
    if pol:
        import torch
        torch.set_num_threads(1); f = torch.jit.load(pol)
    out = []
    for s in seeds:
        e = Env(); o, _ = e.reset(seed=int(s)); R = 0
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
    t = time.time(); s, r = evaluate(None, np.arange(int(sys.argv[1]) if len(sys.argv) > 1 else 0, (int(sys.argv[1]) if len(sys.argv) > 1 else 0) + 320), 8)
    print({k: round(v, 2) for k, v in s.items()}, f"{time.time()-t:.0f} s")
    print("충돌", [q["seed"] for q in r if q["hit"]][:15], "이탈", [q["seed"] for q in r if q["out"] and not q["hit"]][:15], "초과", [q["seed"] for q in r if q["time"]][:15])
