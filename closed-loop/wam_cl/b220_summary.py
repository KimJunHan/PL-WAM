# B2D 결과 집계(기본 220 경로, --total N 이면 N 경로 세트): DS = Σ score_composed / N, SR = (Completed|Perfect 이고 min_speed 외 위반 없음) / N
#   (bench2drive/tools/merge_route_json.py 와 같은 정의). 미완료면 평가한 경로 수 기준 값도 함께.
import json
import os
import sys

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs")
a = sys.argv[1:]
T = 220
if a[:1] == ["--total"]:
    T, a = int(a[1]), a[2:]
names = a or ["cascade_b220", "cascade_res_b220"]
out = {}
for n in names:
    f = os.path.join(R, n, "ckpt.json")
    if not os.path.exists(f):
        continue
    rec = json.load(open(f))["_checkpoint"]["records"]
    ds = [r["scores"]["score_composed"] for r in rec]
    ok = [r for r in rec if r["status"] in ("Completed", "Perfect")
          and not any(len(v) > 0 and k != "min_speed_infractions" for k, v in r["infractions"].items())]
    inf = {}
    for r in rec:
        for k, v in r["infractions"].items():
            if v and k != "min_speed_infractions":
                inf[k] = inf.get(k, 0) + len(v)
    out[n] = dict(n=len(rec), DS=round(sum(ds) / T, 2), SR=round(100 * len(ok) / T, 2),
                  DS_on_eval=round(sum(ds) / max(len(rec), 1), 2), SR_on_eval=round(100 * len(ok) / max(len(rec), 1), 2),
                  infractions=inf, status={s: sum(r["status"] == s for r in rec) for s in sorted({r["status"] for r in rec})})
    print(n, json.dumps(out[n], ensure_ascii=False))
json.dump(out, open(os.path.join(R, "b220_summary.json" if T == 220 else f"summary_{T}.json"), "w"), indent=1, ensure_ascii=False)
