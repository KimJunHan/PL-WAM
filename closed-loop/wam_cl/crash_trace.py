# 충돌 직전 추적: det_*.pkl(검출·실제 위치) + ctrl_*.npz(제어). 실제 물체와 겹치기 시작한(여유<0.15 m) 순간 앞 5 s 를 출력
import glob, os, pickle, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import front_obstacle as F
run, rids = sys.argv[1], sys.argv[2].split(",")
def rect_gap(g):
    """자차 사각형(중심 (0,.39), 4.9×1.85)과 물체 사이 대략 거리: 물체 테두리 점 → 자차 사각형."""
    c, s = np.cos(np.pi/2-g[4]), np.sin(np.pi/2-g[4]); u = np.linspace(-.5, .5, 9)
    e = np.r_[[[a, b] for a in u for b in (-.5, .5)], [[b, a] for a in u for b in (-.5, .5)]] * [g[2], g[3]]
    q = g[:2] + e @ np.array([[c, s], [-s, c]])
    d = np.maximum(np.abs(q - [0, .39]) - [.925, 2.45], 0); return np.linalg.norm(d, axis=1).min()
for rid in rids:
    D = pickle.load(open(sorted(glob.glob(f"{run}/save/det_*_{rid}_*.pkl"))[-1], "rb"))
    Z = np.load(sorted(glob.glob(f"{run}/save/ctrl_*_{rid}_*.npz"))[-1]); L = Z["log"]
    dist = [min([(rect_gap(g), i) for i, g in enumerate(q["gt"])], default=(99, -1)) for q in D]
    hits = [k for k in range(1, len(D)) if dist[k][0] < 0.15 and dist[k-1][0] >= 0.15][:3]
    print(f"\n=== {rid} 틱 {len(D)} 접촉 시점(학생 틱) {hits}")
    for h in hits[:2]:
        for k in range(max(0, h-20), min(len(D), h+2)):
            q, (m, i) = D[k], dist[k]
            if len(q["gt"]) == 0: print(f"{(k-h)*.25:+5.2f}s v {q['v']:4.1f} 주변 물체 없음"); continue
            g = q["gt"][dist[h][1]] if dist[h][1] < len(q["gt"]) else q["gt"][i]
            t = F.front_gap(q["spat"], q["gt"][:, :2], q["gt"][:, 2], q["gt"][:, 3], np.pi/2-q["gt"][:, 4], q["gt"][:, 5:7]); d = F.from_boxes(q["spat"], q["box"], q["score"], q["label"])
            near = np.linalg.norm(q["box"][:, :2]-g[:2], axis=1) if len(q["box"]) else np.array([99.]); j = int(near.argmin())
            f = lambda x: "  -  " if x is None else f"{x[0]:5.1f}/{x[1]:4.1f}"; tk = min(int(q["step"])-int(D[0]["step"]), len(L)-1)
            print(f"{(k-h)*.25:+5.2f}s v {q['v']:4.1f} 경로앞 실제 {f(t)} 검출 {f(d)} | 상대 x {g[0]:5.1f} y {g[1]:5.1f} yaw {np.degrees(g[4]):5.0f} v({g[5]:4.1f},{g[6]:4.1f}) 최근접박스 {near[j]:4.1f}m s{q['score'][j] if len(q['score']) else 0:.2f} | 최소거리 {m:4.1f} merge {q['merge']} br {q['sh_br']:.0f} steer {L[tk,2]:+.2f} temp끝 {np.linalg.norm(q['temp'][-1]):.1f} spat끝({q['spat'][-1][0]:.1f},{q['spat'][-1][1]:.1f})")
