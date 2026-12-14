# 기록(det_*.pkl)에 새 제약을 개방루프로 적용: 접촉 전 경고 시점과, 접촉과 무관한 구간의 개입 비율
import glob, os, pickle, sys
import numpy as np
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), "/workspace/sv/rl/pid_track"]
import front_guard as G, front_obstacle as F
if os.environ.get("COS"): F.COS_MAX = float(os.environ["COS"])
def rect(g):
    c, s = np.cos(np.pi/2-g[4]), np.sin(np.pi/2-g[4]); u = np.linspace(-.5, .5, 9)
    e = np.r_[[[a, b] for a in u for b in (-.5, .5)], [[b, a] for a in u for b in (-.5, .5)]] * [g[2], g[3]]
    d = np.maximum(np.abs(g[:2] + e @ np.array([[c, s], [-s, c]]) - [0, .39]) - [.925, 2.45], 0); return np.linalg.norm(d, axis=1).min()
for run in (sys.argv[1:] if __name__ == "__main__" else []):
    for f in sorted(glob.glob(f"{run}/save/det_*.pkl")):
        D = pickle.load(open(f, "rb")); tr = G.FrontTracker(); fl = []
        for q in D:
            for j in range(4): tr.update(None, False, q["v"])
            det = F.from_boxes(q["spat"], q["box"], q["score"], q["label"]); fr = tr.update(det, True, q["v"])
            y = F.yield_from_boxes(q["spat"], q["box"], q["score"], q["label"], q["v"])
            fl.append((G.limit_plan(q["temp"], fr)[1], y is not None and G.limit_plan(q["temp"], None, y)[1]))
        m = np.array([min([rect(g) for g in q["gt"]], default=99) for q in D]); fl = np.array(fl)
        hit = [k for k in range(1, len(D)) if m[k] < .15 <= m[k-1]]; near = np.zeros(len(D), bool)
        for h in hit: near[max(0, h-16):h+40] = True
        msg = [f"{h}: 앞차 {[round((k-h)*.25,2) for k in range(max(0,h-12),h) if fl[k,0]]} 교차 {[round((k-h)*.25,2) for k in range(max(0,h-12),h) if fl[k,1]]}" for h in hit[:3]]
        mv = ~near & np.array([q["v"] > 1 for q in D])
        print(f.split("RouteScenario_")[1][:5], os.path.basename(run)[:6], "틱", len(D), f"평상시 주행 중 개입: 앞차 {fl[mv,0].sum()}/{mv.sum()} 교차 {fl[mv,1].sum()}/{mv.sum()}", "| 접촉", msg)
