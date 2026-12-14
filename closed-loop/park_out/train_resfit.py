# 주차 빠져나오기 잔차 RL (off-policy, ResFiT 계열: arXiv 2509.19301): 기반 = 회피 MPC(고정), 잔차 = SAC 행위자.
#   크리틱 5 개 앙상블 + LayerNorm(목표 = 무작위 2 개의 최솟값), 3-step, 배치 절반은 기반 제어 데이터(RLPD), 크리틱 예열 뒤 행위자 학습, 행위자 초기 출력 0.
import argparse, json, os, sys, time
from multiprocessing import get_context
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--steps", type=int, default=300000); ap.add_argument("--envs", type=int, default=14)
ap.add_argument("--warm", type=int, default=30000); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--utd", type=float, default=.5)


def worker(c, seed):
    import importlib
    e = importlib.import_module(os.environ.get("RL_ENV", "park_env")).ParkEnv(seed=seed); o, _ = e.reset(); c.send(o)
    while True:
        a = c.recv()
        if a is None: return
        o2, r, d, t, i = e.step(a); n = e.reset()[0] if d or t else o2
        c.send((o2, r, d, t, i, n))


if __name__ == "__main__":
    a = ap.parse_args(); import torch, torch.nn as nn, torch.nn.functional as F, importlib; park_env = importlib.import_module(os.environ.get("RL_ENV", "park_env"))   # RL_ENV=bypass_env: 정지물 비켜 가기
    torch.set_num_threads(5); torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed); os.makedirs(a.out, exist_ok=True)
    O, A, G, N = park_env.ParkEnv.OBS, 2, .98, 3

    class Ens(nn.Module):
        def __init__(s, i, o, n, h=256):
            super().__init__(); s.n = n
            s.W = nn.ParameterList([nn.Parameter(torch.empty(n, x, y)) for x, y in ((i, h), (h, h), (h, o))]); s.B = nn.ParameterList([nn.Parameter(torch.zeros(n, 1, y)) for y in (h, h, o)])
            for w in s.W:
                for k in range(n): nn.init.orthogonal_(w[k])
            s.ln = nn.ModuleList([nn.LayerNorm(h), nn.LayerNorm(h)])
        def forward(s, x):
            x = x.expand(s.n, *x.shape)
            for k in range(2): x = F.relu(s.ln[k](torch.baddbmm(s.B[k], x, s.W[k])))
            return torch.baddbmm(s.B[2], x, s.W[2])[..., 0]

    class Actor(nn.Module):
        def __init__(s):
            super().__init__(); s.f = nn.Sequential(nn.Linear(O, 256), nn.LayerNorm(256), nn.ReLU(), nn.Linear(256, 256), nn.LayerNorm(256), nn.ReLU()); s.m = nn.Linear(256, A); s.s = nn.Linear(256, A)
            for l in (s.m, s.s): nn.init.zeros_(l.weight); nn.init.zeros_(l.bias)
            nn.init.constant_(s.s.bias, -1.6)
        def forward(s, o): return torch.tanh(s.m(s.f(o)))
        def sample(s, o):
            h = s.f(o); m, ls = s.m(h), s.s(h).clamp(-5, 0); u = m + ls.exp() * torch.randn_like(m); y = torch.tanh(u)
            return y, (-.5 * ((u - m) / ls.exp()) ** 2 - ls - .919 - torch.log(1 - y * y + 1e-6)).sum(-1)

    pi, Q, Qt = Actor(), Ens(O + A, 1, 5), Ens(O + A, 1, 5); Qt.load_state_dict(Q.state_dict()); la = torch.tensor(np.log(.02), requires_grad=True, dtype=torch.float32)
    op, oq, ol = torch.optim.Adam(pi.parameters(), 1e-4), torch.optim.Adam(Q.parameters(), 3e-4), torch.optim.Adam([la], 1e-4)

    class Buf:
        def __init__(s, n): s.n, s.i, s.k = n, 0, 0; s.o, s.p = np.zeros((2, n, O), np.float32); s.a = np.zeros((n, A), np.float32); s.r, s.g = np.zeros((2, n), np.float32)
        def add(s, *x):
            for z, y in zip((s.o, s.a, s.r, s.p, s.g), x): z[s.i] = y
            s.i = (s.i + 1) % s.n; s.k = min(s.k + 1, s.n)
        def get(s, b): j = rng.integers(0, s.k, b); return [torch.from_numpy(z[j]) for z in (s.o, s.a, s.r, s.p, s.g)]
    off, on = Buf(a.warm + 100), Buf(a.steps)
    cx = get_context("spawn"); C = []
    for k in range(a.envs):
        x, y = cx.Pipe(); cx.Process(target=worker, args=(y, 1000 + 97 * a.seed + k), daemon=True).start(); C.append(x)
    ob = np.stack([c.recv() for c in C]); H = [[] for _ in C]; ep = []; t0 = time.time(); upd = 0.; best = (-1, 0); log = open(a.out + "/log.jsonl", "a"); S = 0

    def learn(actor):
        b1, b2 = off.get(128), (on if on.k > 1000 else off).get(128); o, ac, r, p, g = [torch.cat(z) for z in zip(b1, b2)]
        with torch.no_grad():
            an, lp = pi.sample(p); q = Qt(torch.cat([p, an], -1))[torch.randperm(5)[:2]].min(0)[0]; y = r + g * (q - la.exp() * lp)
        l = ((Q(torch.cat([o, ac], -1)) - y) ** 2).mean(1).sum(); oq.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(Q.parameters(), 10); oq.step()
        with torch.no_grad():
            for x, z in zip(Qt.parameters(), Q.parameters()): x.lerp_(z, .005)
        if actor:
            an, lp = pi.sample(o); lo = (la.exp().detach() * lp - Q(torch.cat([o, an], -1)).mean(0)).mean(); op.zero_grad(); lo.backward(); op.step()
            ll = -(la.exp() * (lp.detach() - 1.0)).mean(); ol.zero_grad(); ll.backward(); ol.step()
        return float(l)

    class Gate(nn.Module):
        """크리틱 앙상블이 모두(평균 − 2σ) 기반(잔차 0)보다 낫다고 할 때만 잔차를 쓴다. 아니면 0 → 기반 제어 그대로."""
        def __init__(s): super().__init__(); s.pi, s.Q = pi, Q
        def forward(s, o):
            x = s.pi(o); g = s.Q(torch.cat([o, x], -1)) - s.Q(torch.cat([o, torch.zeros_like(x)], -1))
            return x * ((g.mean(0) - 2 * g.std(0)) > GATE).float()[:, None]
    GATE = .05; gate = Gate()

    def save(p): torch.jit.trace(gate, torch.zeros(1, O), check_trace=False).save(p)
    ql = 0.
    while S < a.warm + a.steps:
        warm = S < a.warm
        if warm: ac = np.clip(rng.normal(0, .25, (a.envs, A)), -1, 1) * (rng.random((a.envs, 1)) < .5)   # 절반은 기반 그대로, 절반은 작은 탐색
        else:
            with torch.no_grad():
                ot = torch.from_numpy(ob).float(); ac = pi.sample(ot)[0].numpy(); ga = gate(ot).numpy()
            w = rng.random((a.envs, 1)); ac = np.where(w < .4, ac, np.where(w < .7, ga, 0.0)).astype(np.float32)      # 탐색 40 %, 게이트 정책 30 %, 기반 30 %
        for c, x in zip(C, ac): c.send(x)
        for k, c in enumerate(C):
            o2, r, d, t, i, n = c.recv(); H[k].append((ob[k], ac[k], r)); buf = off if warm else on
            while H[k] and (len(H[k]) == N or d or t):
                R = sum(G ** j * h[2] for j, h in enumerate(H[k])); buf.add(H[k][0][0], H[k][0][1], R, o2, 0. if d else G ** len(H[k])); H[k].pop(0)
            if d or t: ep.append((i["ok"], i["hit"], i["t"])); H[k] = []
            ob[k] = n
        S += a.envs
        if S >= a.warm:
            upd += a.envs * a.utd if not warm else 0
            if S - a.envs < a.warm:
                for _ in range(4000): ql = learn(False)
            while upd >= 1: ql = learn(True); upd -= 1
        if S // 20000 != (S - a.envs) // 20000:
            e = np.array(ep[-600:], float); m = dict(step=S, ok=round(100 * e[:, 0].mean(), 1), hit=round(100 * e[:, 1].mean(), 1), q=round(ql, 3), alpha=round(float(la.exp()), 4), sec=round(time.time() - t0)); print(m, flush=True); log.write(json.dumps(m) + "\n"); log.flush()
            if S > a.warm + 40000: save(f"{a.out}/pi_{S//1000}k.ts")
    save(a.out + "/final.ts")
    for c in C: c.send(None)
