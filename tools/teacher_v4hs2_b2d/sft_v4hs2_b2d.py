# 신규(2026-12-15): v4HS2 B2D 판 공용 부품. nuScenes v4HS2(tools/teacher_v4hs2)·B2D v4HS(tools/teacher_v4hs_b2d) 모듈은 무수정 import.
"""install_modules(): v4HS2 학습 루프·손실·추출기가 모듈 속성으로 찾는 이름을 B2D 판으로 바꾼다(이 프로세스 안에서만, 파일은 그대로).
  머리       RegHead3D2 구조 그대로, 분류 출력만 B2D 9 클래스. 표집 높이도 그대로(B2D 라이다 높이 1.84 m = nuScenes 지면 z −1.84 m).
  geometry   sft_v4hs2.geometry 와 같은 값. nuScenes 는 이전 프레임을 영상 파일 이름으로 찾지만 B2D 파일 이름(00010.jpg)은 clip 마다 겹친다
             → '<clip>/<frame>' token 으로 찾는다. dt = 프레임 차 × 0.1 s.
  분모·w̄    B2D 학습 표본에서 계산한 값. 파일이 없으면 nuScenes 논문 값으로 대신하지 않고 멈춘다.
데이터셋은 sft_v4hs2.V4HS2Dataset 그대로 쓴다(6 캠 × [t−1.0 s, t], 1600×900 로 nuScenes 와 같은 형식)."""
import functools
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
for p in ("tools/vla_teacher", "tools/vla_teacher_v3", "tools/teacher_v4", "tools/teacher_v4h", "tools/teacher_v4hs", "tools/teacher_v4hs_b2d",
          "tools/teacher_v4hs2"):
    sys.path.insert(0, os.path.join(ROOT, p))
sys.path.insert(0, HERE)
import run_sft_v4hs_b2d as R4  # noqa: E402  (B2D 자료 폴더·분할·클래스·광선·출발 모델 검사)
import head_v4hs2 as M  # noqa: E402
import loss_v4hs2 as L2  # noqa: E402
import loss_v4hs2b as LB  # noqa: E402
import sft_v4hs2 as S2  # noqa: E402
import targets_v4hs2 as TG  # noqa: E402

S, SV, SH4, H = R4.S, R4.SV, R4.SH4, R4.H
B2D_DIR, FOLD_FILE, CLASSES = R4.B2D_DIR, R4.B2D_FOLD_FILE, R4.B2D_CLASSES
TGT_DIR = os.environ.get("V4HS2_B2D_TGT_DIR", os.path.join(ROOT, "data/vla_teacher/v4hs2_b2d"))
HEAD_GT = os.path.join(B2D_DIR, "head_gt_train.pkl")
DT = 0.1                                          # 10 Hz
_HEAD = M.RegHead3D2


class RegHead3D2B2D(_HEAD):
    def __init__(self, d_in=1536, d=256, nh=8, ff=1024, n_layers=6, n_q=300, n_cls=len(CLASSES), seed=0):
        super().__init__(d_in=d_in, d=d, nh=nh, ff=ff, n_layers=n_layers, n_q=n_q, n_cls=n_cls, seed=seed)


def frame_token(path):
    """data/bench2drive/v1/<clip>/camera/rgb_front/<frame>.jpg → '<clip>/<frame>'."""
    q = path.split("/")
    return f"{q[-4]}/{os.path.splitext(q[-1])[0]}"


def past_token(rec):
    return frame_token(rec["cams_past"][-1][0])


def geometry(rec, split):
    meta, _ = S2.frame_meta(split)
    tok, pt = rec["token"], past_token(rec)
    if frame_token(rec["cams"][0]) != tok or pt.split("/")[0] != tok.split("/")[0]:
        raise ValueError(f"{tok}: 영상 경로와 token 이 다르다(이전 {pt})")
    cur, pm = meta[tok], meta[pt]
    pc = TG.prev_calib(pm, cur)
    dt = (cur["ts"] - pm["ts"]) / 1e6
    if not (0.0 <= dt <= 1.0 + 1e-6):               # 1.0 s, clip 앞쪽은 더 가까운 과거, 첫 표본은 현재(0)
        raise ValueError(f"{tok}: 이전 프레임 간격 {dt:.3f} s 가 범위 밖")
    return dict(P=M.proj_mats(cur["calib"]), P_prev=M.proj_mats(pc), rays_prev=H.cam_rays(pc), prev_token=pt, dt_prev=np.float32(dt))


def load_denoms_b2d(fold, tgt_dir=None):
    p = os.path.join(tgt_dir or S2.TGT_DIR, f"denoms_fold{fold}.json")
    d = json.load(open(p))
    if d.get("dataset") != "bench2drive" or d.get("fold") != fold:
        raise SystemExit(f"[거부] {p}: B2D fold {fold} 분모가 아니다")
    return {k: float(d[k]) for k in ("gt", "L", "R")}


def install_modules():
    M.RegHead3D2 = RegHead3D2B2D
    SH4.GT_DIR, SH4.rays_for = B2D_DIR, R4.rays_for_b2d
    S2.TGT_DIR, S2.geometry = TGT_DIR, geometry
    LB.load_denoms = load_denoms_b2d
    if not isinstance(L2.mean_dyn_weight, functools.partial):
        L2.mean_dyn_weight = functools.partial(L2.mean_dyn_weight, head_gt_path=HEAD_GT)


def use_b2d_fold_file():
    """기본 분할 파일을 인자로 받지 않는 nuScenes 스크립트(머리 사전 학습·특징·캐시·τ)용. os.path.join(ROOT, 절대 경로) = 절대 경로."""
    S.FOLD_FILE = FOLD_FILE


def check_start_model(model_dir, fold):
    info = R4.base_chain_info_b2d(model_dir, fold)
    if S.load_meta(model_dir).get("merged_dtype") != "fp32":
        raise SystemExit(f"[거부] {model_dir}: fp32 병합본이 아니다")
    return info


def records(split):
    from pathlib import Path
    return S.load_records(Path(B2D_DIR), split)


def fold_records(fold):
    """→ (학습, 보류) 레코드. 장면·표본 수는 fold_select 가 분할 파일과 정확히 대조한다."""
    return S.fold_select(records("train"), fold, FOLD_FILE)[:2]
