# 신규(2026-12-15): v4HS2 NAVSIM 판 데이터셋과 런타임 치환. nuScenes v4HS2(tools/teacher_v4hs2)·NAVSIM v4H 모듈은 무수정 import.
"""- V4HS2NavDataset: V4HNavDataset(6 장 영상, 머리 정답, 현재 광선) + P·P_prev·rays_prev·dt_prev + 현재·이전 프레임 토큰 센서 정답 + 물체 LiDAR 정답.
  영상 경로는 sft_common.local_path 로 바꾼다(v4 NAVSIM 레코드는 /mnt/nas2/..., sft_v4.load_images_v4 는 경로 대응을 하지 않는다).
- install_modules(): 공동 손실(sft_v4hs2.joint_loss_v4hs2)·학습 루프(train_sft_v4hs2b, train_head_v4hs2)가 모듈 속성으로 찾는 이름을
  NAVSIM 판으로 바꾼다. 이 프로세스 안에서만 바뀌고 파일은 그대로다.
- 레이더가 없다: 토큰 vr·물체 vr_radar 는 전부 NaN → L_vr^tok = L_vr^obj = 0. 시선 속도 출력은 머리 손실의 주석 속도(v·u)로 배운다."""
import functools
import json
import os
import pickle
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
for p in ("tools/vla_teacher", "tools/vla_teacher_v3", "tools/teacher_v4", "tools/teacher_v4h", "tools/teacher_v4hs", "tools/teacher_v4h_navsim",
          "tools/teacher_v4hs2"):
    sys.path.insert(0, os.path.join(ROOT, p))
sys.path.insert(0, HERE)
import sft_common as S  # noqa: E402
import navsim_sft_common as NS  # noqa: E402
import sft_v4h_navsim as SHN  # noqa: E402
import head_v4hs2 as M  # noqa: E402
import head_v4hs2_navsim as MN  # noqa: E402
import loss_v4hs2 as L2  # noqa: E402
import loss_v4hs2b as LB  # noqa: E402
import sft_v4hs2 as S2  # noqa: E402
import targets_v4hs2 as TG  # noqa: E402

SFT_DIR = os.path.join(ROOT, "data/vla_teacher/v4h_navsim/sft")
TGT_DIR = os.environ.get("V4HS2_NAV_TGT_DIR", os.path.join(ROOT, "data/vla_teacher/v4hs2_navsim"))
CAM_N = SHN.CAM_N


def localize(rec):
    """영상 경로를 이 서버 경로로(제자리)."""
    rec["cams"] = [S.local_path(p) for p in rec["cams"]]
    rec["cams_past"] = [[S.local_path(p) for p in fr] for fr in rec["cams_past"]]
    return rec


def geometry(rec, split):
    """sft_v4hs2.geometry 와 같은 값(P, P_prev, rays_prev, prev_token, dt_prev). 이전 프레임은 레코드 past_token 으로 찾고 영상 파일 이름으로 확인한다."""
    meta, _ = S2.frame_meta(split)
    cur, pt = meta[rec["token"]], rec["past_token"]
    pm = meta[pt]
    k = MN.CAM_ORDER.index("CAM_F0")
    if os.path.basename(rec["cams_past"][-1][k]) != os.path.basename(pm["front_path"]) or \
            os.path.basename(rec["cams"][k]) != os.path.basename(cur["front_path"]):
        raise ValueError(f"{rec['token']}: 영상과 frame_meta_{split} 의 프레임이 다르다(past_token {pt})")
    pc = TG.prev_calib(pm, cur)
    dt = (cur["ts"] - pm["ts"]) / 1e6
    if not (0.0 <= dt <= 1.25):            # common_v4_navsim.past_frames: 1.0 ± 0.25 s, 없으면 더 가까운 과거, 없으면 현재(0)
        raise ValueError(f"{rec['token']}: 이전 프레임 간격 {dt:.3f} s 가 범위 밖")
    return dict(P=MN.proj_mats(cur["calib"]), P_prev=MN.proj_mats(pc), rays_prev=MN.cam_rays(pc), prev_token=pt, dt_prev=np.float32(dt))


class V4HS2NavDataset(SHN.V4HNavDataset):
    split = "train"

    def __init__(self, records, *a, **k):
        super().__init__([localize(r) for r in records], *a, **k)

    def __getitem__(self, i):
        import torch
        item = super().__getitem__(i)
        rec = self.recs[i]; tok = rec["token"]
        g = geometry(rec, self.split)
        for k in ("P", "P_prev", "rays_prev"):
            item[k] = torch.from_numpy(g[k])
        item["dt_prev"] = torch.tensor(g["dt_prev"])
        t = S2.targets(); mm = t["mm"]
        if tok not in t["row"] or g["prev_token"] not in t["row"]:
            raise KeyError(f"{tok}: 센서 정답 행 없음(현재 또는 이전 프레임 {g['prev_token']})")
        r, rp = t["row"][tok], t["row"][g["prev_token"]]
        item["tok_tgt"] = {k: torch.from_numpy(np.array(mm[k][r])) for k in S2.TOK_KEYS}
        item["tok_tgt_prev"] = {k: torch.from_numpy(np.array(mm[k][rp])) for k in S2.TOK_KEYS}
        if item["tok_tgt"]["src"].shape[0] != MN.N_TOK:
            raise ValueError(f"{tok}: 토큰 정답 {item['tok_tgt']['src'].shape[0]} != {MN.N_TOK}")
        o = t["obj"][tok]
        if len(o["r_L_near"]) != len(item["head_gt"]["cls"]):
            raise ValueError(f"{tok}: 물체 센서 정답 {len(o['r_L_near'])} != 머리 GT {len(item['head_gt']['cls'])}")
        item["obj_tgt"] = {k: o[k] for k in ("r_L_near", "vr_radar")}
        return item


def fold_tokens(fold, fold_file=NS.NAVSIM_FOLD_FILE):
    """분할 파일 → (학습 로그, 보류 로그, 분할 dict). 교사 제외 로그(NuPlanQA-Eval)는 둘 다에서 뺀다(navsim_sft_common 과 같은 규칙)."""
    d, p = S.load_fold_split(fold_file)
    ex = NS.exclude_logs(d)
    mine, hold = set(d["train"][fold]["scenes"]), set(d["holdout"][fold]["scenes"])
    return mine - hold - ex, hold - ex, d, p


def fold_select_nav(records, fold, path=None):
    """sft_common.fold_select 자리(머리 사전 학습): head_gt 전체(token, scene_token=로그) → 같은 6 값. 표본 수를 v4 manifest 와 대조한다."""
    tr_l, ho_l, d, p = fold_tokens(fold)
    tr = [r for r in records if r["scene_token"] in tr_l]
    ho = [r for r in records if r["scene_token"] in ho_l]
    cnt = json.load(open(os.path.join(SFT_DIR, "manifest.json")))["counts"]
    if (len(tr), len(ho)) != (cnt[f"fold{fold}_train"], cnt[f"fold{fold}_holdout"]):
        raise RuntimeError(f"fold {fold}: 학습 {len(tr)}·보류 {len(ho)} != manifest {cnt}")
    return tr, ho, ho_l, d["holdout"][fold]["sha256"], p, d


def read_fold(fold, part):
    """v4 NAVSIM 레코드(sha256 = manifest, 로그 집합 = 분할 파일), 영상 경로는 로컬."""
    man = json.load(open(os.path.join(SFT_DIR, "manifest.json")))
    name = f"fold{fold}_{part}"; p = os.path.join(SFT_DIR, f"{name}.jsonl")
    if NS.sha256_file(p) != man["files"][name]:
        raise RuntimeError(f"{p}: sha256 != manifest")
    rs = NS.read_jsonl(p)
    tr_l, ho_l, _, _ = fold_tokens(fold)
    if {r["scene_token"] for r in rs} != (tr_l if part == "train" else ho_l) or len(rs) != man["counts"][name]:
        raise RuntimeError(f"{p}: 로그 집합·표본 수가 분할 파일·manifest 와 다르다")
    return [localize(r) for r in rs]


def load_denoms_nav(fold, tgt_dir=None):
    """NAVSIM 고정 분모. nuScenes 판(loss_v4hs2b.load_denoms)과 달리 파일이 없으면 논문 값으로 대신하지 않고 멈춘다."""
    p = os.path.join(tgt_dir or S2.TGT_DIR, f"denoms_fold{fold}.json")
    d = json.load(open(p))
    if d.get("dataset") != "navsim" or d.get("fold") != fold:
        raise SystemExit(f"[거부] {p}: NAVSIM fold {fold} 분모가 아니다")
    return {k: float(d[k]) for k in ("gt", "L", "R")}


def install_modules():
    M.RegHead3D2, M.frame_feats, M.proj_mats, M.N_TOK = MN.RegHead3D2Nav, MN.frame_feats, MN.proj_mats, MN.N_TOK
    S2.TGT_DIR = TGT_DIR
    S2.geometry = geometry
    LB.load_denoms = load_denoms_nav
    if not isinstance(L2.mean_dyn_weight, functools.partial):      # w̄ 도 NAVSIM 머리 정답에서
        L2.mean_dyn_weight = functools.partial(L2.mean_dyn_weight, head_gt_path=SHN.GT_PATH)
