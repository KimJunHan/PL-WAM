# 26956: 교차 양보 중 정지 위치와 지나가는 차와의 최소 간격, 조금씩 밀고 나간 거리
import glob, os, pickle, sys
import numpy as np
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), "/workspace/sv/rl/pid_track"]
import front_obstacle as F, front_guard as G
from guard_replay import rect
for run in sys.argv[1:]:
    for f in glob.glob(f"{run}/save/det_*26956*.pkl"):
        D = pickle.load(open(f, "rb")); print("##", os.path.basename(run), len(D), "틱"); odo = 0; prev = None; mins = []
        for k, q in enumerate(D):
            odo += max(q["v"], 0) * .25
            y = F.yield_from_boxes(q["spat"], q["box"], q["score"], q["label"], q["v"])
            g = [a for a in q["gt"] if abs(a[0]) < 8 and abs(a[1]) < 10]; m = min([rect(a) for a in g], default=9)
            if m < 1.0: mins.append((k, round(float(m), 2), round(odo, 2), round(float(q["v"]), 2)))
            if 60 < k and k % 12 == 0: print(f"  틱{k} 주행 {odo:.2f} m v {q['v']:.2f} 양보간격 {y} temp끝 {np.linalg.norm(q['temp'][-1]-[0,.39]):.2f} 최소거리 {m:.2f}")
        print("  1 m 안으로 지나간 순간 (틱, 간격, 누적주행, v):", mins)
