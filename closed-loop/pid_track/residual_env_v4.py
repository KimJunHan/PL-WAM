# 잔차 RL v4 = v3 환경 + 앞 물체 간격(학생 3D 검출). 검출 잡음은 실제 WAM 폐쇄루프 6 경로에서 잰 값(rl/wam_cl/det_eval.py, 2026-12-10):
#   재현율 0.95(5 m 이내 0.77), 간격 오차 −0.25±0.5 m, 속도 = 1.5 s 지연 + ±1.2 m/s(막 선 차를 2~8 m/s 로 내는 오차, 24330), 오검출 0/232 → 0.3 % 로 둠, 연속 놓침 드물게 최대 7 학생 틱.
#   기반 제어 = limit_plan(앞차 제약 속도 계획) → cascade(MPC → PP+PID) + 안전 병합. guard=False 면 제약 없이(관측은 같음).
#   평가: python3 residual_env_v4.py --port 2300 --policy zip1,zip2   (base = 검출 안 씀, guard = 제약만, 이름 = 제약 + 잔차 RL)
import os
import sys

import gymnasium as gym
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import front_guard as FG  # noqa: E402
import residual_env as RE  # noqa: E402
import residual_env_v3 as V3  # noqa: E402

OBS_DIM = V3.OBS_DIM + FG.FrontTracker.DIM


class DetTrackEnv(V3.TrafficTrackEnv):
    guard = True

    def reset(self, *a, **k):
        self.trk, self.miss_left = FG.FrontTracker(), 0
        return super().reset(*a, **k)

    def _detect(self, s0):
        o, r = self.ob, self.rng
        if self.miss_left > 0:
            self.miss_left -= 1
            return None
        if o is None or self.t < o["seen"]:
            return (float(r.uniform(5, 15)), 0.0) if (self.traffic and r.random() < 0.003) else None
        g = o["s"] - V3.CAR - s0
        if g > 35 or r.random() < (0.05 if g > 5 else 0.23):
            if r.random() < 0.08:
                self.miss_left = int(r.integers(2, 7))
            return None
        self.v_lag = o["v"] if getattr(self, "v_lag_ob", None) is not o else self.v_lag + (o["v"] - self.v_lag) * (1 - np.exp(-0.25 / 1.5))
        self.v_lag_ob = o
        return g - 0.25 + float(r.normal(0, 0.5)), self.v_lag + float(r.normal(0, 1.2))

    def plans(self, xy, yaw, v, s0):
        fresh = self._held is None or self.k % 5 == 0
        temp, spat = super().plans(xy, yaw, v, s0)
        self.trk.update(self._detect(s0) if fresh else None, fresh, v)
        return (FG.limit_plan(temp, self.trk.get())[0] if self.guard else temp), spat


class ResidualEnvV4(V3.ResidualEnvV3):
    def __init__(self, **kw):
        super().__init__(**kw)
        self.observation_space = gym.spaces.Box(-5, 5, (OBS_DIM,), np.float32)

    def _connect(self, town):
        orig, V3.TrafficTrackEnv = V3.TrafficTrackEnv, DetTrackEnv
        try:
            return super()._connect(town)
        finally:
            V3.TrafficTrackEnv = orig

    def _features(self):
        return np.r_[super()._features(), self.env.trk.obs(self.env.cur["v"])].astype(np.float32)

    def step(self, action):
        o, r, d, t, i = super().step(action)
        r = 0.25 * r if not d else r                              # v3 보상은 완주(−1453)가 추돌(−913)보다 나빴다 → 틱당 비용 1/4
        return (np.zeros(OBS_DIM, np.float32) if len(o) != OBS_DIM else o), r, d, t, i


if __name__ == "__main__":
    import argparse
    import json
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="172.18.0.1"); ap.add_argument("--port", type=int, default=2300)
    ap.add_argument("--policy", default=""); ap.add_argument("--towns", default="Town03")
    ap.add_argument("--kinds", default="route,stop,lane_change,lead,hard"); ap.add_argument("--speeds", default="30,50")
    ap.add_argument("--n", type=int, default=8); ap.add_argument("--out", default=""); ap.add_argument("--seed", type=int, default=9000)
    a = ap.parse_args()
    from stable_baselines3 import PPO
    pols = {"base": None, "guard": None, **{os.path.basename(p)[:-4]: PPO.load(p, device="cpu") for p in a.policy.split(",") if p}}
    env, rows = ResidualEnvV4(host=a.host, port=a.port, towns=a.towns.split(",")), []
    for town in a.towns.split(","):
        for kind in a.kinds.split(","):
            for vk in map(float, a.speeds.split(",")):
                for n in range(a.n if kind in ("lead", "hard") else max(a.n // 2, 1)):
                    for name, pol in pols.items():
                        env.env.guard = name != "base"
                        ob, done, R, c2, vs, jk, info = env.reset_to(town, kind, vk, a.seed + n * 17 + int(vk)), False, 0.0, [], [], [], {}
                        while not done:
                            act = np.zeros(2, np.float32) if pol is None else pol.predict(ob, deterministic=True)[0]
                            vp, ap_ = env.v_hist[-1], env.a_s
                            ob, r, done, tr, info = env.step(act); R += r; done = done or tr
                            c2.append(env.env.cur["cte"] ** 2); vs.append(env.env.cur["v"]); jk.append((env.a_s - ap_) / 0.05)
                        rows.append(dict(pol=name, town=town, kind=kind, v=vk, n=n, R=R, crash=info.get("crash", 0), done=info.get("ep_done", 0),
                                         stuck=float(env.env.stuck), cte=float(np.sqrt(np.mean(c2))), vmean=float(np.mean(vs)), jerk=float(np.sqrt(np.mean(np.square(jk))))))
    if a.out:
        json.dump(rows, open(a.out, "w"), indent=0)
    for kind in a.kinds.split(",") + ["all"]:
        for name in pols:
            x = [q for q in rows if q["pol"] == name and kind in (q["kind"], "all")]
            print(f"{kind:12s}{name:22s} n {len(x):3d} crash {sum(q['crash'] for q in x):.0f} done {sum(q['done'] for q in x):.0f} stuck {sum(q['stuck'] for q in x):.0f} " +
                  " ".join(f"{m} {np.mean([q[m] for q in x]):.2f}" for m in ("cte", "vmean", "jerk", "R")), flush=True)
