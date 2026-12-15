# 잔차 RL v3 환경: 추종 과제(route/stop/lane_change) + 가상 앞차(lead)·급정지 장애물(hard).
#   v2 가 WAM 폐루프에서 나빠진 이유(DS 52.4: 장애물·급정지 계획·안전 병합이 학습에 없었음)를 고친다.
#   - 기반 제어 = 배포와 같은 cascade(MPC → PP+PID) + 그림자 B2D PID 안전 병합(safe_merge)
#   - 계획 결함: 학생 4 Hz(5 틱 유지), 인지 지연 0~0.4 s, 정지 신호 깜빡임(앞차를 놓친 계획), 드문 오정지
#   - 앞차는 기준 경로 위 가상 물체(렌더·물리 없음), 간격 < 0 이면 충돌로 종료
#   (sv 컨테이너) 학습: train_residual.py --env v3 ... / 평가: python3 residual_env_v3.py --port 2300 --policy zip1,zip2
import math
import os
import sys

import gymnasium as gym
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import residual_env as RE  # noqa: E402
import safe_merge as SM  # noqa: E402
from b2d_pid import B2DPID  # noqa: E402
from track_env import A_ACC, A_DEC, DT, TrackEnv  # noqa: E402

CAR = 4.9                                     # 중심 간 거리 − CAR = 범퍼 간격
GAP_STOP = 4.0                                # 계획이 앞차 뒤에 서려는 간격
OBS_DIM = RE.OBS_DIM + SM.StopMemory.DIM
KINDS = ("route", "stop", "lane_change", "lead", "lead", "hard", "hard")


class TrafficTrackEnv(TrackEnv):
    ob = None                                 # 가상 앞차 dict(s, v) 또는 None

    def reset(self, kind="route", v_kmh=None):
        self.ob, self.traffic, self.crash, self._held = None, None, False, None
        super().reset("route" if kind in ("lead", "hard") else kind, v_kmh)
        r = self.rng
        self.traffic = kind if kind in ("lead", "hard") else None
        self.p_miss = float(r.uniform(0.0, 0.5)) if self.traffic else 0.0      # 재계획마다 앞차를 놓칠 확률(깜빡임)
        self.p_false = 0.01                                                    # 앞이 비었는데 정지 계획
        self.delay = float(r.uniform(0.0, 0.4))
        self.k, self._held = 0, None
        if kind == "lead":
            self.ob = dict(s=self.cur["s"] + CAR + float(r.uniform(6, 30)), v=0.0, f=float(r.uniform(0.5, 1.0)), mode="go",
                           until=float(r.uniform(4, 12)), dec=3.0, seen=-1.0)
        self.next_hard = float(r.uniform(5, 14)) if kind == "hard" else None
        self.cur = self._obs()
        return self.cur

    def _move_ob(self):
        o, r = self.ob, self.rng
        if self.traffic == "hard":
            if o is None and self.t > self.next_hard and self.cur["v"] > 3.0:
                v = self.cur["v"]                                              # 멈출 수는 있는 거리(필요 감속 3.5~6 m/s²)에 나타남
                d = v * (0.45 + self.delay) + v * v / (2 * float(r.uniform(3.5, 6.0))) + 2.0
                self.ob = dict(s=self.cur["s"] + CAR + d, v=0.0, mode="static", until=self.t + float(r.uniform(4, 10)), seen=self.t + self.delay)
            elif o is not None and self.t > o["until"]:
                self.ob, self.next_hard = None, self.t + float(r.uniform(6, 14))
        elif o is not None:
            if self.t > o["until"]:
                if o["mode"] == "go":
                    o.update(mode="brake", dec=float(r.uniform(2, 7)), until=self.t + float(r.uniform(2, 7)))
                else:
                    o.update(mode="go", until=self.t + float(r.uniform(4, 12)))
            tgt = 0.0 if o["mode"] == "brake" else o["f"] * float(np.interp(o["s"] + 1.0, self.ref.s, self.ref.v))
            o["v"] = max(0.0, o["v"] + float(np.clip((tgt - o["v"]) / 0.3, -o["dec"], 2.0)) * DT)
            o["s"] += o["v"] * DT
            if o["s"] > self.ref.s[-1] - 12:
                self.ob = None

    def _v_lead(self, s, o, dec):
        """앞차 뒤 GAP_STOP 에 맞춰 설 수 있는 최대 속도."""
        g = o["s"] - CAR - s                                                   # 범퍼 간격
        return math.sqrt(o["v"] ** 2 + 2 * dec * (g - GAP_STOP)) if g > GAP_STOP else o["v"] * max(g, 0.0) / GAP_STOP

    def plans(self, xy, yaw, v, s0):
        if self._held is not None and self.k % 5 != 0:                         # 학생 4 Hz: 사이 틱은 직전 계획(차량 좌표) 그대로
            return self._held
        o = self.ob
        if o is not None and self.t < o["seen"]:
            o = None
        if o is not None and self.rng.random() < getattr(self, "p_miss", 0.0):
            o = None
        false_stop = o is None and self.traffic is not None and self.rng.random() < self.p_false
        hold = false_stop or (self.stop_until is not None and self.t < self.stop_until)
        sl, ts, s, vv = self.s_lim(), [], s0, v
        ov = o["v"] if o else 0.0
        for k in range(24):
            vt, dmax = (0.0 if hold else float(self.ref.v_at(s + 1.0, sl, self.s_go))), A_DEC * 1.6
            if o is not None:
                vt = min(vt, self._v_lead(s - ov * 0.05 * k, o, 3.0)); dmax = 7.0
            if false_stop: dmax = 7.0
            vv = max(0.0, vv + float(np.clip((vt - vv) / (0.25 if dmax > 5 else 0.6), -dmax, A_ACC * 1.3)) * DT)
            s += vv * DT
            if sl is not None and s > sl:
                s, vv = max(sl, s0), 0.0
            if k % 4 == 3:
                ts.append(s)
        n = self.rng.normal(0, 0.03, (6, 1)) * [[1.0, 0.0]]
        temp = self._to_lidar(self.ref.at(np.array(ts)), xy, yaw) + n
        spat = self._to_lidar(self.ref.at(s0 + np.arange(2, 14, 2.0)), xy, yaw) + n
        self._held = (temp, spat)
        return self._held

    def _obs(self):
        c = super()._obs()
        c["gap"] = 99.0
        if self.ob is not None:                                                # 보상용 참 기준 속도(정책은 못 봄)
            c["gap"] = self.ob["s"] - CAR - c["s"]
            c["v_ref"] = min(c["v_ref"], self._v_lead(c["s"], self.ob, 4.0))
        return c

    def step(self, st, th, br):
        self.k = getattr(self, "k", 0) + 1
        self._move_ob()
        o, done = super().step(st, th, br)
        self.crash = o["gap"] < 0.0
        return o, done or self.crash


class ResidualEnvV3(RE.ResidualEnv):
    """RE.ResidualEnv 의 접속·복구를 그대로 쓰고 환경·관측·기반 제어·보상만 바꾼다."""

    def __init__(self, kinds=KINDS, **kw):
        kw.pop("wset", None)
        super().__init__(kinds=kinds, wset="v2", **kw)
        self.observation_space = gym.spaces.Box(-5, 5, (OBS_DIM,), np.float32)

    def _connect(self, town):
        orig = RE.TrackEnv
        RE.TrackEnv = TrafficTrackEnv
        try:
            return super()._connect(town)
        finally:
            RE.TrackEnv = orig

    def _features(self):
        c = self.env.cur
        _, self.sh_th, self.sh_br, m = self.shadow(c["temp"], c["spat"], c["v"])
        self.desired = m["desired"]
        return np.r_[RE.features(self.env, self.prev_act, self.meta), self.mem.update(self.sh_br, self.desired, c["v"])].astype(np.float32)

    def _reset(self):
        self.shadow, self.mem = B2DPID(), SM.StopMemory()
        super()._reset()
        return self._features(), {}

    def reset_to(self, town, kind, v_kmh, seed):
        """평가용: 시나리오 고정."""
        e = self.env
        e.load(town)
        e.rng = np.random.default_rng(seed)
        self.shadow, self.mem = B2DPID(), SM.StopMemory()
        e.reset(kind, v_kmh)
        e.prev_steer, self.prev_act = 0.0, np.zeros(2, np.float32)
        self.a_s, self.yaw_prev, self.v_hist = 0.0, e.cur["yaw"], [e.cur["v"]] * 3
        e.pid.res = (0.0, 0.0); self._base(); e.pid.reset()
        return self._features()

    def step(self, action):
        e, W = self.env, self.W
        act = np.clip(np.asarray(action, np.float32), -1, 1)
        e.pid.res = SM.res_v3(act)
        try:
            st, th, br = self._base()
            th, br, self.merge = SM.safe_merge(th, br, e.cur["v"], self.sh_th, self.sh_br, self.desired)
            o, done = e.step(st, th, br)
        except RuntimeError as ex:
            print(f"[ResidualEnvV3:{self.port}] step 실패: {ex}", flush=True)
            self._recover()
            return np.zeros(OBS_DIM, np.float32), 0.0, False, True, dict(ep_done=0.0, crash=0.0)
        v = o["v"]
        a_new = 0.7 * self.a_s + 0.3 * (v - self.v_hist[-1]) / DT
        jerk, self.a_s = (a_new - self.a_s) / DT, a_new
        self.v_hist = self.v_hist[1:] + [v]
        a_lat = v * (((o["yaw"] - self.yaw_prev + math.pi) % (2 * math.pi) - math.pi) / DT)
        self.yaw_prev = o["yaw"]
        sr, e.prev_steer = (st - e.prev_steer) / DT, st
        ev = v - o["v_ref"]
        cost = (W["cte"] * o["cte"] ** 2 + W["hdg"] * o["hdg"] ** 2 + W["v"] * min(ev ** 2, 25) + W["over"] * min(max(ev, 0) ** 2, 25)
              + 0.001 * min(jerk ** 2, 2500) + W["sr"] * sr ** 2 + W["alat"] * max(abs(a_lat) - 2.5, 0) ** 2 + W["res"] * float(act @ act))
        if o["gap"] < 2.0:
            cost += 2.0 * (2.0 - o["gap"]) * min(v, 2.0)
        r = -2.0 * math.tanh(cost / 8.0)                       # 틱당 벌점 ≤ 2 → γ=0.99 에서 남은 벌점 합 ≤ 200 < 충돌·이탈 벌점(일찍 끝내는 것이 이득이 되지 않게)
        info = {}
        if done:
            r -= 300.0 * (abs(o["cte"]) > 6.0) + 200.0 * e.stuck + (300.0 + 10.0 * v) * e.crash
            r -= sum(W["stop"] * abs(x) for x in e.stopped_at.values()) + 10.0 * bool(e.ref.stops and not e.stopped_at)
            info = dict(ep_done=float(o["s"] >= e.ref.s[-1] - 3.0), crash=float(e.crash))
        self.prev_act = act
        return self._features(), float(r), bool(done), False, info


if __name__ == "__main__":                    # 고정 시나리오 비교: 정책 없음(base) vs zip 들
    import argparse
    import json
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="172.18.0.1"); ap.add_argument("--port", type=int, default=2300)
    ap.add_argument("--policy", default="", help="쉼표 구분 zip"); ap.add_argument("--towns", default="Town03,Town05")
    ap.add_argument("--kinds", default="route,stop,lane_change,lead,hard"); ap.add_argument("--speeds", default="30,50")
    ap.add_argument("--n", type=int, default=3); ap.add_argument("--out", default="")
    a = ap.parse_args()
    from stable_baselines3 import PPO
    pols = {"base": None, **{p.split("/")[-2] + "/" + os.path.basename(p)[:-4]: PPO.load(p, device="cpu") for p in a.policy.split(",") if p}}
    env, rows = ResidualEnvV3(host=a.host, port=a.port, towns=a.towns.split(",")), []
    for town in a.towns.split(","):
        for kind in a.kinds.split(","):
            for vk in map(float, a.speeds.split(",")):
                for n in range(a.n):
                    for name, pol in pols.items():
                        ob, done, R, c2, vs, k = env.reset_to(town, kind, vk, 9000 + n * 17 + int(vk)), False, 0.0, [], [], 0
                        info = {}
                        while not done:
                            act = np.zeros(2, np.float32) if pol is None else pol.predict(ob, deterministic=True)[0]
                            ob, r, done, tr, info = env.step(act); R += r; done = done or tr
                            c2.append(env.env.cur["cte"] ** 2); vs.append(env.env.cur["v"])
                        rows.append(dict(pol=name, town=town, kind=kind, v=vk, n=n, R=R, crash=info.get("crash", 0), done=info.get("ep_done", 0),
                                         stuck=float(env.env.stuck), cte=float(np.sqrt(np.mean(c2))), vmean=float(np.mean(vs)), t=env.env.t))
    for name in pols:
        for kind in a.kinds.split(",") + ["all"]:
            x = [q for q in rows if q["pol"] == name and kind in (q["kind"], "all")]
            print(f"{name:28s} {kind:12s} n {len(x):3d} " + " ".join(f"{m} {np.mean([q[m] for q in x]):.2f}" for m in ("crash", "done", "stuck", "cte", "vmean", "R")), flush=True)
    if a.out:
        json.dump(rows, open(a.out, "w"), indent=0)
