# 시간 초과 경로: 정지 구간에서 무엇이 차를 세웠나 — 계획 자체 정지 / 앞차 제약 / 교차 양보(기록에 같은 규칙을 다시 적용)
import glob, os, pickle, sys
import numpy as np
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), "/workspace/sv/rl/pid_track"]
import front_guard as G, front_obstacle as F
from guard_replay import rect
for run in sys.argv[2:]:
    for r in sys.argv[1].split(","):
        for f in glob.glob(f"{run}/save/det_*_{r}_*.pkl"):
            D = pickle.load(open(f, "rb")); tr = G.FrontTracker(); rows = []
            for q in D:
                for j in range(4): tr.update(None, False, q["v"])
                fr = tr.update(F.from_boxes(q["spat"], q["box"], q["score"], q["label"]), True, q["v"])
                y = F.yield_from_boxes(q["spat"], q["box"], q["score"], q["label"], q["v"])
                P = np.vstack([[0, .39], q["temp"]]); L = np.linalg.norm(np.diff(P, axis=0), axis=1).sum()
                gt = F.front_gap(q["spat"], *[np.zeros((0, 2))] * 0) if False else None
                near = min([rect(g) for g in q["gt"]], default=99)
                rows.append((q["v"], L, fr[0] if fr else 99, fr[1] if fr else 0, -1 if y is None else y, near, q["merge"] if "merge" in q else -1, q["brake"] if "brake" in q else -1))
            A = np.array(rows, float); st = A[:, 0] < .2
            print(f"## {os.path.basename(run)} {r} 틱 {len(A)} 정지 {st.mean()*100:.0f}% | 정지 중: 기록된 계획 길이<0.5 m {np.mean(A[st,1]<.5)*100:.0f}% (이미 제약 적용값일 수 있음), 앞차<6 m {np.mean(A[st,2]<6)*100:.0f}%, 양보 {np.mean(A[st,4]>=0)*100:.0f}%, 실제 1 m 안 물체 {np.mean(A[st,5]<1)*100:.0f}%")
            for k in range(0, len(A), max(len(A)//16, 1)): print("   ", k, " ".join(f"{n} {x:.2f}" for n, x in zip(("v", "계획", "앞간격", "앞속도", "양보", "최근접", "merge", "br"), A[k])))
