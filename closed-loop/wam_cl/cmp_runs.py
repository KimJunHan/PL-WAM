# 같은 경로끼리 설정 비교: cmp_runs.py <꼬리표> <설정...>
import json, os, sys
R = {n: {x["route_id"].split("_")[1]: x for x in json.load(open(p))["_checkpoint"]["records"]} for n in sys.argv[2:] for p in [f"/workspace/sv/rl/wam_cl/runs/{n}_{sys.argv[1]}/ckpt.json"] if os.path.exists(p)}
ok = lambda x: x["status"] in ("Completed", "Perfect") and not any(v for k, v in x["infractions"].items() if k != "min_speed_infractions")
ks = [k for k in next(iter(R.values())) if all(k in r for r in R.values())]
for n, r in R.items():
    q = [r[k] for k in ks]; m = max(len(q), 1)
    print(f"{n:16s} 기록 {len(r)} 공통 {len(q)} DS {sum(x['scores']['score_composed'] for x in q)/m:.2f} SR {100*sum(map(ok,q))/m:.1f} 차량충돌 {sum(len(x['infractions'].get('collisions_vehicle',[])) for x in q)} 시간초과 {sum('TickRuntime' in x['status'] for x in q)}")
for k in dict.fromkeys(k for r in R.values() for k in r):
    print(k, next(r[k]["scenario_name"] for r in R.values() if k in r), " | ".join(f"{r[k]['scores']['score_composed']:.0f} {r[k]['meta']['duration_game']:.0f}s " + ",".join(f"{a}{len(b)}" for a, b in r[k]["infractions"].items() if b and "speed" not in a) + ("" if r[k]["status"] == "Completed" else " " + r[k]["status"]) if k in r else "-" for r in R.values()))
