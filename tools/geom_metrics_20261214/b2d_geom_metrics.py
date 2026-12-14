# 신규(2026-12-14): 사용자 지시 "Bench2Drive NAVSIM 에서도 재현율 정밀도 … 하자" — CPU 전용, 기존 소스 무수정(import 만).
"""이전 v2 기하정보 언어 모델(B2D, 폴드 A/B)의 Bench2Drive 공식 val 50 clip 키프레임(2 Hz) 답을 GT 상자와 짝지어
재현율·정밀도·거리 오차·속도 오차를 계산한다. 짝 규칙은 nuScenes C1 표와 같다(tg_common.greedy_class, 같은 클래스 2 m 탐욕; 4 m 민감도).

입력(HF SelfDriving-VLA/PL-WAM-bench2drive-v2 에서 읽기 전용 내려받기):
  teacher/laq_cache_meta/_index/teacher_{A,B}.s{0,1}of2.jsonl — 교사 캐시 색인, gen_text(문법 제약 생성 답), part(val.A/val.B)
  infos/b2d_infos_val.pkl — GT 상자(라이다 좌표 +x 오른쪽 +y 전방, [x y z l w h yaw vx vy])
  teacher/gt_v2_sensor_b2d/teacher_gt_b2d_val.jsonl — 학습 정답 라벨 8 칸의 box_index(라벨 8 재현율 분모)
GT 후보: 학습 GT 와 같은 처리(Bench2DriveDataset.get_ann_info: num_points ≠ 0, NameMapping) 후 9 클래스, BEV ≤ 57 m.
답 속도: static → (0,0), moving → speed × 속도 방위 8 분할 단위벡터(tg_common.sec_unit; nuScenes v2_objects 와 같음).
속도 제외 클래스: traffic_sign, traffic_cone, traffic_light, others(정적 시설물·잔해).
구간: clip 단위 부트스트랩 95 %.
사용: python tools/geom_metrics_20261214/b2d_geom_metrics.py --dl /home1/irteam/data-vol1/dl/b2d_geom_20261214 --out-dir evaluation/geom_metrics_20261214
"""
import argparse
import glob
import json
import os
import pickle
import sys
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "tools/teacher_geometry_sensors"))
sys.path.insert(0, os.path.join(ROOT, "tools/vla_teacher"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tg_common as T  # noqa: E402
import common_b2d as B  # noqa: E402
import navsim_geom_metrics as NG  # noqa: E402  (요약 함수 재사용)

NAME_MAPPING_SRC = os.path.join(ROOT, "models/loader/bench2drive/dataset.py")
NO_VEL_B2D = ("traffic_sign", "traffic_cone", "traffic_light", "others")


def name_mapping():
    src = open(NAME_MAPPING_SRC).read()
    i = src.index("NameMapping = {"); j = src.index("\n}\n", i)
    ns = {}
    exec(src[i:j + 2], ns)   # 사전 리터럴만(학습 코드와 같은 표)
    return ns["NameMapping"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dl", required=True)
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    t0 = time.time()
    B.set_action_k(int(os.environ.get("B2D_ACTION_K", "2040")))
    NM = name_mapping()
    # 답
    ans = {}
    for f in sorted(glob.glob(os.path.join(a.dl, "teacher/laq_cache_meta/_index/teacher_*.jsonl"))):
        for line in open(f):
            k = line.find('"part": "') + 9
            if not line[k:k + 4] == "val.":
                continue
            d = json.loads(line)
            assert d["token"] not in ans
            assert (d["teacher"] == "A") == d["part"].endswith(".B"), "교차 적합 위반"
            ans[d["token"]] = (d["teacher"], d["part"], B.parse_answer(d["gen_text"]), bool(d["parse_ok"]) and bool(d["grammar_ok"]))
    lab8 = {}
    for line in open(os.path.join(a.dl, "teacher/gt_v2_sensor_b2d/teacher_gt_b2d_val.jsonl")):
        r = json.loads(line)
        lab8[r["token"]] = [(int(o["box_index"]), o["x"], o["y"], o["name"]) for o in r["targets"]["objects"]]
    infos = pickle.load(open(os.path.join(a.dl, "infos/b2d_infos_val.pkl"), "rb"))
    by = {f"{i['folder'].split('/')[-1]}/{int(i['frame_idx']):05d}": i for i in infos}
    toks = sorted(ans)
    assert set(toks) == set(lab8), (len(toks), len(lab8))
    RT, RG = [], []
    n_lab_check = 0
    for t in toks:
        te, pa, p, ok = ans[t]
        info = by[t]; clip = t.split("/")[0]
        m = np.asarray(info["num_points"]) != 0
        gb = np.asarray(info["gt_boxes"], np.float64)[m]
        gn = np.array([NM.get(str(n), str(n)) for n in np.asarray(info["gt_names"])[m]])
        rG = np.hypot(gb[:, 0], gb[:, 1]) if len(gb) else np.zeros(0)
        cand = np.nonzero(np.isin(gn, B.DET_CLASSES) & (rG <= T.CAND_R))[0] if len(gb) else np.zeros(0, int)
        L8 = set()
        for j, x, y, nm in lab8[t]:
            assert abs(gb[j, 0] - x) < 1e-2 and abs(gb[j, 1] - y) < 1e-2 and gn[j] == nm, f"box_index 불일치 {t}"
            L8.add(j); n_lab_check += 1
        inr = cand[rG[cand] <= B.OBJ_RANGE]
        near8 = set(inr[np.argsort(rG[inr], kind="stable")[:8]].tolist())
        objs = p["objects"]
        tp = np.array([[o["lat"], o["lon"]] for o in objs]).reshape(-1, 2)
        tn = [o["name"] for o in objs]
        gp = gb[cand, :2] if len(cand) else np.zeros((0, 2))
        p2 = T.greedy_class(tp, tn, gp, gn[cand], T.GATE)
        p4 = T.greedy_class(tp, tn, gp, gn[cand], T.GATE2)
        inv2 = {cand[j]: i for i, j in p2.items()}; inv4 = {cand[j]: i for i, j in p4.items()}
        for i in range(len(objs)):
            RT.append((clip, tn[i], i in p2, i in p4))
        for j in cand:
            row = dict(log=clip, cls=str(gn[j]), rG=float(rG[j]), lab8=j in L8, near8=j in near8,
                       ok2=j in inv2, ok4=j in inv4, gvx=gb[j, 7], gvy=gb[j, 8])
            if j in inv2:
                o = objs[inv2[j]]
                row["dr"] = abs(float(np.hypot(o["lat"], o["lon"])) - row["rG"])
                row["dpos"] = float(np.hypot(o["lat"] - gb[j, 0], o["lon"] - gb[j, 1]))
                if o["motion"] == "static":
                    tv = (0.0, 0.0)
                elif o["motion"] == "moving":
                    u = T.sec_unit(o["vel_sector"]); tv = (float(o["speed"] * u[0]), float(o["speed"] * u[1]))
                else:
                    tv = (np.nan, np.nan)
                row["tvx"], row["tvy"] = tv
            RG.append(row)
    TE = np.array([ans[t][0] for t in toks])
    NG.NO_VEL = NO_VEL_B2D
    out = NG.summarize("b2d_val", toks, TE, RT, RG)
    out["label8_box_index_checked"] = n_lab_check
    out["parse_or_grammar_flag_bad"] = int(sum(not ans[t][3] for t in toks))
    out["seconds"] = time.time() - t0
    res = dict(b2d_val=out, _defs=__doc__)
    os.makedirs(a.out_dir, exist_ok=True)
    json.dump(res, open(os.path.join(a.out_dir, "b2d_geom_metrics.json"), "w"), indent=1, ensure_ascii=False, default=float)
    print(json.dumps({k: out[k] for k in ("n_samples", "precision_2m", "recall_all_2m", "recall_label8_2m", "dist_err_abs_range_all")}), flush=True)
    print("B2D_GEOM_DONE", flush=True)


if __name__ == "__main__":
    main()
