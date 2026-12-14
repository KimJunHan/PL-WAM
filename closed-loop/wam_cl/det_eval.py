# det_log 기록으로 앞 물체 간격 검출 품질: 재현율·오차·연속 놓침·오검출 + 계획이 정지 신호를 낼 때와의 관계
import glob, os, pickle, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import front_obstacle as F
d = sys.argv[1]; R = []
for f in sorted(glob.glob(os.path.join(d, "det_*.pkl"))):
    for k, q in enumerate(pickle.load(open(f, "rb"))):
        g = q["gt"]
        t = F.front_gap(q["spat"], g[:, :2], g[:, 2], g[:, 3], np.pi / 2 - g[:, 4], g[:, 5:7])
        row = [f.split("RouteScenario_")[1][:5], k, q["v"], q["merge"], q["sh_br"], t]
        row += [F.from_boxes(q["spat"], q["box"], q["score"], q["label"], thr) for thr in (0.2, 0.3, 0.4)]
        R.append(row)
pickle.dump(R, open(os.path.join(d, "front.pkl"), "wb"))
print("틱", len(R), "앞 물체 있음(실제)", sum(r[5] is not None for r in R))
for j, thr in ((6, .2), (7, .3), (8, .4)):
    for lo, hi in ((-2, 5), (5, 10), (10, 20), (20, 30)):
        x = [r for r in R if r[5] and lo <= r[5][0] < hi]
        ok = [r for r in x if r[j] and abs(r[j][0] - r[5][0]) < max(3, .25 * r[5][0])]
        if x:
            e = np.array([r[j][0] - r[5][0] for r in ok]) if ok else np.zeros(1); ev = np.array([r[j][1] - r[5][1] for r in ok]) if ok else np.zeros(1)
            print(f"thr {thr} 간격 {lo:3d}~{hi:2d} n {len(x):4d} 재현 {len(ok)/len(x):.2f} 간격오차 {np.median(e):+.2f}±{e.std():.2f} 속도오차 {np.median(ev):+.2f}±{ev.std():.2f}")
    n = [r for r in R if r[5] is None or r[5][0] > 25]
    print(f"thr {thr} 오검출(실제 25 m 안 없음, 검출 <15 m): {sum(bool(r[j] and r[j][0] < 15) for r in n)}/{len(n)}")
run, c = [], 0
for r in R:
    if r[5] and r[5][0] < 15:
        if r[7] and abs(r[7][0] - r[5][0]) < 4: run += [c] if c else []; c = 0
        else: c += 1
    else: run += [c] if c else []; c = 0
print("연속 놓침(학생 틱 0.25 s, 간격<15 m):", np.bincount(run) if run else "없음")
x = [r for r in R if r[5] and r[5][0] < 8 and r[2] > r[5][1] + 2 and r[2] > 2]
print(f"위험(간격<8 m, 접근>2 m/s): n {len(x)}, 계획이 제동 {np.mean([r[4] > 0 for r in x]) if x else 0:.2f}, 검출 있음 {np.mean([bool(r[7]) for r in x]) if x else 0:.2f}")
