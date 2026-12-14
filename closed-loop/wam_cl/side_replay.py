# 옆에서 들어오는 차(횡방향 접근) 경고를 기록에 개방루프로 적용: 접촉 전 첫 경고 시점 vs 평상시 오경고
import glob, os, pickle, sys
import numpy as np
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), "/workspace/sv/rl/pid_track"]
from guard_replay import rect
def side(q, ttc, vmin):
    m = (q["score"] > .3) & np.isin(q["label"], (0, 1, 2, 3)); out = False
    for b in q["box"][m]:
        x, y, l, w, vx, vy = b[0], b[1], b[3], b[4], b[7], b[8]
        gap = abs(x) - .925 - w/2; close = -np.sign(x) * vx
        if vy < 2 or not 0 < gap < 2.5 or close < vmin: continue
        t = gap / close; yt = y + (vy - q["v"]) * t
        if t < ttc and abs(yt) < 2.45 + l/2 + 1.0: out = True
    return out
R = {}
for run in sys.argv[1:]:
    for f in sorted(glob.glob(f"{run}/save/det_*.pkl")): R[os.path.basename(run)[:7] + f.split("RouteScenario_")[1][:5]] = pickle.load(open(f, "rb"))
for ttc in (1.5, 2.0, 2.5):
    for vmin in (.4, .7):
        fp = n = 0; msg = []
        for name, D in R.items():
            m = np.array([min([rect(g) for g in q["gt"]], default=99) for q in D]); fl = np.array([side(q, ttc, vmin) for q in D])
            near = np.zeros(len(D), bool); hit = [k for k in range(1, len(D)) if m[k] < .15 <= m[k-1]]
            for h in hit:
                near[max(0, h-16):h+40] = True
                a = [k for k in range(max(0, h-12), h) if fl[k]]
                if a: msg.append(f"{name}@{h}:{(a[0]-h)*.25:+.2f}s({len(a)})")
                else: msg.append(f"{name}@{h}:-")
            mv = ~near & np.array([q["v"] > 1 for q in D]); fp += int(fl[mv].sum()); n += int(mv.sum())
        print(f"ttc<{ttc} v>{vmin}: 오경고 {fp}/{n} |", " ".join(msg))
