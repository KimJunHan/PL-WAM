import glob, pickle, sys, os
import numpy as np
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), "/workspace/sv/rl/pid_track"]
import front_obstacle as F
np.set_printoptions(precision=1, suppress=True, linewidth=220)
L = lambda t: np.linalg.norm(np.diff(np.vstack([[0, .39], t]), axis=0), axis=1).sum()
for f in sys.argv[2:]:
    D = pickle.load(open(f, "rb")); print("##", f.split("runs/")[1], len(D))
    c = np.load(glob.glob(os.path.dirname(f) + "/ctrl_" + os.path.basename(f)[4:-4] + "_*.npz")[0]); C = {n: c["log"][:, i] for i, n in enumerate(c["cols"])}
    for k in list(range(0, 24, 3)) + list(range(24, len(D), int(sys.argv[1]))):
        q = D[k]; j = int(np.argmin(abs(C["step"] - q["step"]))); g = F.from_boxes(q["spat"], q["box"], q["score"], q["label"], margin=0.0)
        n = sorted([[round(float(a), 1) for a in (r[0], r[1], r[2], r[3], np.degrees(r[4]), r[6])] for r in q["gt"] if abs(r[0]) < 7 and abs(r[1]) < 12], key=lambda r: abs(r[1]))[:4]
        print(k, f"v {q['v']:.2f} 원계획 {L(q['temp_raw']) if q.get('temp_raw') is not None else -1:.1f} 제약후 {L(q['temp']):.1f} spat1 {q['spat'][1]} 끝 {q['spat'][-1]} 앞 {None if g is None else round(g[0],2)} rs {q.get('rs')} yg {q.get('yg')} steer {C['steer'][j]:+.2f} th {C['th'][j]:.2f} br {C['br'][j]:.2f} b2d {C['b2d_th'][j]:.2f}/{C['b2d_br'][j]:.2f} m{q['merge']} 실제 {n}")
