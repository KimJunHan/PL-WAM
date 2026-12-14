# v4 체크포인트 고르기: 검증 시드(9000)에서 선택 → 다른 시드(19000)에서 base/guard/선택본 재확인 → best.zip 은 재확인에서 guard 보다 나을 때만 만든다
import json, os, shutil, subprocess, sys
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); D = f"{H}/runs/res_v4"
C = [p for p in (f"{D}/ppo_{k}_steps.zip" for k in (600000, 800000, 1000000, 1050000)) if os.path.exists(p)]   # 1.05M 에서 학습이 끊김(controllers.build_path 버그) — final 없음
def ev(pols, seed, out, port, n):
    return subprocess.Popen([sys.executable, f"{H}/residual_env_v4.py", "--port", str(port), "--policy", ",".join(pols), "--seed", str(seed), "--n", str(n), "--out", out])
def load(*fs):
    rows = sum((json.load(open(f)) for f in fs), [])
    return {k: (sum(q["crash"] for q in x), -sum(q["done"] for q in x), -float(np.mean([q["R"] for q in x])), len(x))
            for k in dict.fromkeys(q["pol"] for q in rows) for x in [[q for q in rows if q["pol"] == k]]}
assert all(p.wait() == 0 for p in [ev(C[:2], 9000, f"{D}/val_a.json", 2200, 8), ev(C[2:], 9000, f"{D}/val_b.json", 2300, 8)])
# base/guard 는 두 파일에 다 있으므로 선택은 정책만 본다
V = load(f"{D}/val_a.json", f"{D}/val_b.json"); P = {k: v for k, v in V.items() if k not in ("base", "guard")}
b = min(P, key=lambda k: P[k][:3]); print("검증 (충돌, -완주, -R, n):", V, "\n선택:", b, flush=True)
assert all(p.wait() == 0 for p in [ev([f"{D}/{b}.zip"], 19000, f"{D}/test_a.json", 2200, 8), ev([f"{D}/{b}.zip"], 29000, f"{D}/test_b.json", 2300, 8)])
T = load(f"{D}/test_a.json", f"{D}/test_b.json"); print("재확인:", T)
ok = T[b][:3] < T["guard"][:3]; print("guard 보다 나음:", ok)
if ok: shutil.copy(f"{D}/{b}.zip", f"{D}/best.zip")
