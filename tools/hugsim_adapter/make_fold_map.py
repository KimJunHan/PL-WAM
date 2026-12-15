# 신규(2026-12-15): HUGSIM nuScenes 장면 이름 → (그 장면을 학습하지 않은 비전-언어 모델 fold, train/val). 캐시 추출의 교차 배정(assignment.teacher_X.generate)과 같은 파일을 읽는다.
#   실행(CPU): python tools/hugsim_adapter/make_fold_map.py  → tools/hugsim_adapter/configs/hugsim_nusc_folds.json
import json, os, sys
from pathlib import Path
R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / "tools/vla_teacher"))
import sft_common as S
from nuscenes.utils.splits import train, val
D = "/home1/irteam/data-vol1/datasets"
names = sorted(os.listdir(f"{D}/hugsim/scenes/nuscenes"))
sc = {s["name"]: s for s in json.load(open(f"{D}/nuscenes/v1.0-trainval/scene.json"))}
loc = {l["token"]: l["location"].split("-")[0] for l in json.load(open(f"{D}/nuscenes/v1.0-trainval/log.json"))}
sys.path.insert(0, str(R / "tools/teacher_geometry_sensors"))
from tg_common import condition
tok = {s["name"]: s["token"] for s in json.load(open(f"{D}/nuscenes/v1.0-trainval/scene.json"))}
fd = json.load(open(S.FOLD_FILE))
out = {}
for n in names:
    hit = []
    for t in "AB":
        g = fd["assignment"][f"teacher_{t}"]["generate"]
        for part in (g if isinstance(g, list) else g.replace("+", ",").split(",")):
            sp, f = part.strip().split(".")
            if tok[n] in fd[sp][f]["scenes"]:
                hit.append((t, sp))
    assert len(hit) == 1, (n, hit)
    t, sp = hit[0]
    assert n in (train if sp == "train" else val), (n, sp)
    out[n] = dict(fold=t, split=sp, cond=condition(sc[n]["description"]), city=loc[sc[n]["log_token"]])
p = R / "tools/hugsim_adapter/configs/hugsim_nusc_folds.json"
json.dump(out, open(p, "w"), indent=1)
for k, v in out.items(): print(k, v)
