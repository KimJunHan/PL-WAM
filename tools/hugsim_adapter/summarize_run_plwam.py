# 수정(2026-12-14): HUGSIM 실행 1 회 요약(새 파일) — trivial_client.py 와 hugsim_client_plwam.py 기록 둘 다 읽는다(옛 summarize_run.py 는 옛 클라이언트 전용).
#   인자: 실행 출력 폴더(…/<tag>/<scene>_<mode>). 출력: timing_summary.json + 화면.
import json
import statistics as st
import sys
from pathlib import Path

o = Path(sys.argv[1])
sim = [json.loads(l) for l in open(o / "sim_timing.jsonl")]
cli = [json.loads(l) for l in open(o / "client_timing.jsonl")] if (o / "client_timing.jsonl").exists() else []


def med(xs):
    xs = [x for x in xs if x is not None]
    return round(st.median(xs), 1) if xs else None


out = dict(steps=len(sim))
dts = [b["step"] - a["step"] for a, b in zip(sim, sim[1:])]
out["sim"] = dict(env_step_ms_median=med([s["env_step_ms"] for s in sim]),
                  ad_roundtrip_ms_median=med([s["ad_roundtrip_ms"] for s in sim[1:]]),
                  control_ms_median=med([s["control_ms"] for s in sim]),
                  gpu_max_alloc_gb=round(max(s["gpu_max_alloc_gb"] for s in sim), 2),
                  speed_m_s=[round(min(s["ego_velo"] for s in sim), 2), round(max(s["ego_velo"] for s in sim), 2)],
                  acc_range=[round(min(s["acc"] for s in sim), 2), round(max(s["acc"] for s in sim), 2)],
                  steer_rate_range=[round(min(s["steer_rate"] for s in sim), 3), round(max(s["steer_rate"] for s in sim), 3)])
if cli:
    c1 = cli[1:] or cli
    if "vlm" in cli[0]:
        out["client"] = dict(total_ms_median=med([c["client_total_ms"] for c in c1]),
                             vlm_prep_ms=med([c["vlm"]["prep_ms"] for c in c1]),
                             vlm_prefix_ms=med([c["vlm"]["prefix_ms"] for c in c1]),
                             vlm_head_ms=med([c["vlm"]["head_ms"] for c in c1]),
                             drive_fwd_ms=med([c.get("drive_fwd_ms") for c in c1]),
                             step0_total_ms=round(cli[0]["client_total_ms"], 0),
                             seq_len=sorted({c["vlm"]["seq_len"] for c in cli}), user_tokens=sorted({c["vlm"]["user_tokens"] for c in cli}),
                             drive_in_shape=cli[0]["drive_in_shape"],
                             prev_steps=[(c["step"], c["prev_step"], round(c["dt_prev"], 2)) for c in cli[:6]],
                             l2c_dev_max_m=max(c["l2c_dev_max_m"] for c in cli),
                             gpu_max_alloc_gb=round(max(c.get("gpu_max_alloc_gb", 0) for c in cli), 2))
    else:
        out["client"] = dict(cams=cli[0].get("cams"), shape=cli[0].get("shape"), bytes=cli[0].get("bytes"),
                             recv_ms_median=med([c["recv_ms"] for c in c1]), cmds=sorted({c["cmd"] for c in cli}))
summ = o / "run_summary.json"
if summ.exists():
    r = json.load(open(summ))
    out["end_reason"] = r.get("end_reason")
    out["score"] = {k: r["results"][k] for k in ("nc", "dac", "ttc", "c", "pdms", "rc", "hdscore") if k in r["results"]}
json.dump(out, open(o / "timing_summary.json", "w"), indent=1)
print(json.dumps(out, indent=1, ensure_ascii=False))
