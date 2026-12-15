# 신규(2026-12-15): 220 경로 결과 집계. 점수 계산은 공식 도구(커밋 55831bf)와 엄격한 기존 집계기를 그대로 부른다.
"""1) tools/eval_b2d_laq_closedloop.py — 경로 수 220·중복·환경 문제 실패를 검사(있으면 숫자를 내지 않음), 주행 점수·성공률
2) 공식 merge_route_json.py 의 값과 같은지 확인  3) 공식 ability_benchmark.py(지도는 파일에서 읽음, CARLA 서버 불필요)  4) 공식 효율·승차감
사용: source env.sh; $PY score.py <run_220 결과 폴더> [--expect 220]"""
import argparse
import glob
import json
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE)); O = os.path.join(ROOT, "closed-loop/b2d_official_routes_55831bf")


def run(*c, **k):
    r = subprocess.run([sys.executable, *c], cwd=ROOT, capture_output=True, text=True, **k)
    if r.returncode:
        sys.exit(f"[실패] {' '.join(c)}\n{r.stdout[-3000:]}\n{r.stderr[-3000:]}")
    return r.stdout


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--expect", type=int, default=220); a = ap.parse_args()
    out = os.path.abspath(a.out); S = f"{out}/score"; sub = [] if a.expect == 220 else ["--subset"]
    shutil.rmtree(S, ignore_errors=True); os.makedirs(f"{S}/strict"); os.makedirs(f"{S}/official"); os.makedirs(f"{S}/metric")
    for p in sorted(glob.glob(f"{out}/ckpt/*.json")):
        shutil.copy(p, f"{S}/strict/"); shutil.copy(p, f"{S}/official/")
    txt = run("tools/eval_b2d_laq_closedloop.py", f"{S}/strict", "--expect", str(a.expect), *sub, "--write-merged"); open(f"{S}/strict.txt", "w").write(txt)
    run(f"{O}/merge_route_json.py", "-f", f"{S}/official"); M = f"{S}/official/merged.json"; m = json.load(open(M)); rec = m["_checkpoint"]["records"]
    ms = json.load(open(f"{S}/strict/merged.json"))
    for k in ("driving score", "success rate"):
        x, y = m[k] * 220 / a.expect, ms[k]             # 공식 도구는 분모가 늘 220
        if abs(x - y) > 1e-6:
            sys.exit(f"[실패] {k}: 공식 {x} != 엄격 집계 {y}")
    for r in rec:                                   # 에이전트 기록 폴더 이름 = <경로 파일 이름>_<save_name>
        d = [x for x in glob.glob(f"{out}/save/*_{r['save_name']}") if os.path.isfile(f"{x}/metric_info.json")]
        if len(d) != 1:
            sys.exit(f"[실패] {r['route_id']}: 주행 기록 폴더 {len(d)} 개({r['save_name']})")
        os.symlink(d[0], f"{S}/metric/{r['save_name']}")
    ab = run(f"{O}/ability_benchmark.py", "-f", json.load(open(f"{out}/run.json"))["routes"], "-r", M); open(f"{S}/ability.txt", "w").write(ab)
    ef = run(f"{O}/efficiency_smoothness_benchmark.py", "-f", M, "-m", f"{S}/metric"); open(f"{S}/efficiency.txt", "w").write(ef)
    res = dict(n=len(rec), driving_score=m["driving score"] * 220 / a.expect, success_rate=m["success rate"] * 220 / a.expect, ability=json.load(open(M[:-5] + "_ability.json")), efficiency=ef.strip().splitlines()[-4:])
    json.dump(res, open(f"{S}/summary.json", "w"), indent=1, ensure_ascii=False); print(json.dumps(res, ensure_ascii=False)); print("SCORE_DONE")


if __name__ == "__main__":
    main()
