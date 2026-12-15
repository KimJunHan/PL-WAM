# 신규(2026-12-15): 실시간 비전-언어 모델 출력 = 학습 캐시인지 확인(GPU 1 장, 폐쇄 루프 전에 한 번). 같은 기록 영상·자세를 넣고 캐시 파일과 비교한다.
#   남는 차이 = 에이전트 보정 상수(소수 8 자리)와 자료 보정값의 차이뿐이어야 한다. 사용: PLWAM_* 환경 변수를 정하고 $PY verify_vs_cache.py [--n 6] --out <json>
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE)); os.chdir(ROOT); sys.path.insert(0, HERE)
import vlm_online_b2d as V  # noqa: E402


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=6); ap.add_argument("--out", required=True); a = ap.parse_args()
    from PIL import Image
    m = V.build("cuda"); C = os.environ["PLWAM_CACHE"]
    tk = {json.loads(x)["token"] for x in open(f"{C}/_index/teacher_{m.fold}.jsonl") if '"val.' in x}
    rs = [r for r in map(json.loads, open("data/vla_teacher/v4h_b2d/teacher_gt_b2d_val.jsonl")) if r["token"] in tk]; rs = rs[:: max(1, len(rs) // a.n)][: a.n]
    if not rs:
        sys.exit("비교할 val 표본이 없다")
    out = []
    for r in rs:
        e = r["ego_status"]; u, _ = m.user(r["command"]["raw"], np.asarray(r["target_point"], np.float32), (e["speed"], e["accel_long"], e["yaw_rate"])); meta = m.B2.S2.frame_meta("val")[0]
        c, p = meta[r["token"]], meta[m.B2.past_token(r)]; T = np.eye(4); Rc, tc = c["l2g"]; Rp, tp = p["l2g"]; T[:3, :3], T[:3, 3] = Rc.T @ Rp, Rc.T @ (tp - tc)
        enc = m.encode([Image.open(x).convert("RGB") for x in r["cams_past"][-1]], [Image.open(x).convert("RGB") for x in r["cams"]], u); g = m.geometry(T, (c["ts"] - p["ts"]) / 1e6)
        torch.cuda.synchronize(); t0 = time.time(); H, Q, dec = m.forward(enc, g); torch.cuda.synchronize(); ms = (time.time() - t0) * 1e3
        x = torch.load(f"{C}/context/{r['token']}.pt", weights_only=True)["hidden"].float(); y = torch.load(f"{C}/reghead/{r['token']}.pt", weights_only=True)
        rel = lambda q, z: float((q - z).abs().mean() / z.abs().mean())
        o, _, _ = m.BG.rows(dec, m.tau); o1, _, _ = m.BG.rows(y["decoded"].numpy(), m.tau); same = (o[:, :2] == o1[:, :2]).all()
        out.append(dict(token=r["token"], context=rel(H.cpu().to(torch.bfloat16).float(), x), query=rel(Q.cpu().to(torch.bfloat16).float(), y["hidden"].float()),
                        objects_same=bool(same), object_xy_max=float(np.abs(o[:, 2:4] - o1[:, 2:4]).max()) if same else None, forward_ms=round(ms)))
        print(json.dumps(out[-1]), flush=True)
    json.dump(dict(rows=out, peak_gib=torch.cuda.max_memory_allocated() / 2**30), open(a.out, "w"), indent=1)
    bad = [x["token"] for x in out if x["context"] > 0.01 or x["query"] > 0.05 or (x["object_xy_max"] or 0) > 0.1]
    if bad or sum(x["objects_same"] for x in out) < 0.8 * len(out):
        sys.exit(f"[실패] 캐시와 다르다 {bad}")
    print("VERIFY_OK")


if __name__ == "__main__":
    main()
