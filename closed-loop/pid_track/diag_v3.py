# v3 추돌 원인 진단: 고정 시나리오에서 기반/정책/수동 규칙(간격을 아는 오라클 감속)을 돌려 추돌 직전 상태를 출력
import sys, numpy as np
from stable_baselines3 import PPO
from residual_env_v3 import ResidualEnvV3
port, town = int(sys.argv[1]), sys.argv[2]
env = ResidualEnvV3(host="172.18.0.1", port=port, towns=(town,))
pol = PPO.load("/workspace/sv/rl/pid_track/runs/res_v3/ppo_750000_steps.zip", device="cpu")
def oracle(ob):
    c, o = env.env.cur, env.env.ob
    if o is None or env.env.t < o["seen"]: return np.zeros(2, np.float32)
    need = (max(c["v"] ** 2 - o["v"] ** 2, 0)) / (2 * max(c["gap"] - 2.0, 0.3))
    return np.array([0, -1.0 if (need > 2.0 or c["gap"] < 3) else 0.0], np.float32)
tot = {}
for kind in ("lead", "hard"):
    for vk in (30., 50.):
        for n in range(4):
            for name in ("base", "ppo", "oracle"):
                ob, done, H = env.reset_to(town, kind, vk, 9000 + n * 17 + int(vk)), False, []
                while not done:
                    act = {"base": lambda o: np.zeros(2, np.float32), "ppo": lambda o: pol.predict(o, deterministic=True)[0], "oracle": oracle}[name](ob)
                    v0 = env.env.cur["v"]
                    ob, r, done, tr, info = env.step(act); done = done or tr
                    q = env.env.log[-1] if env.env.log else {}
                    H.append((env.env.cur["gap"], v0, env.env.ob["v"] if env.env.ob else -1, act[1], q.get("throttle", 0), q.get("brake", 0), env.merge, env.desired))
                cr = info.get("crash", 0); tot.setdefault((kind, name), []).append(cr)
                if cr and name != "ppo":
                    print(f"{kind} {vk:.0f} #{n} {name} p_miss {env.env.p_miss:.2f} delay {env.env.delay:.2f} | 추돌 전 2 s (0.2 s 간격) gap/v/v앞/act/th/br/merge/des")
                    print("   " + " | ".join("%.1f %.1f %.1f %+.1f %.2f %.2f %d %.1f" % h for h in H[-41::4]), flush=True)
for k, v in tot.items(): print(k, f"추돌 {sum(v):.0f}/{len(v)}")
