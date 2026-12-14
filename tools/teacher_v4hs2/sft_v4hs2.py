# 수정(2026-12-14): 교사 v4HS2 복구 — 새 파일(원본 미백업). 논문 eq:v4h_loss·eq:v4hs_sens 기준 재작성. v4H/v4HS 부품은 무수정 import.
"""v4HS2 공동 지도 미세조정 부품.

- V4HS2Dataset: v4H 표본(sft_v4h.V4HDataset: 1,312 토큰 답, 12 장 영상, head_gt) +
    투영 행렬 P(현재) · P_prev(이전 프레임 → 현재 라이다, 자차 운동 보정) · 이전 프레임 광선 +
    현재·이전 프레임 토큰 센서 정답(targets_v4hs2 행; 이전 프레임 = 레코드 cams_past 의 CAM_FRONT 파일로 찾은 행) + 물체 센서 정답.
- token_terms2: 한 프레임의 토큰 항 L_bin + L_med + L_min + w_DA (L^DA_med + L^DA_min) + 0.5 L_vr^tok.
- joint_loss_v4hs2: lm_forward 한 번 → CE + λ·L_head + λ_s·L_sens, L_sens = ½ Σ_{f∈{t, t−1}} [토큰 항]_f + 0.5 L_vr^obj + L_L^obj.
  층 20 의 현재·이전 프레임 영상 토큰을 회귀 머리(RegHead3D2)와 조밀 머리(DenseHead)가 읽는다. 머리 손실 함수는 인자로 받는다
  (첫 판 loss_v4hs2.set_loss_v4hs2, 최종 loss_v4hs2b.set_loss_v4hs2b — sft_v4hs2b)."""
import json
import os
import pickle
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
for p in ("tools/vla_teacher", "tools/teacher_v4", "tools/teacher_v4h", "tools/teacher_v4hs"):
    sys.path.insert(0, os.path.join(ROOT, p))
sys.path.insert(0, HERE)
import sft_common as S  # noqa: E402
import sft_v4h as SH  # noqa: E402
import head_v4h as H  # noqa: E402
import head_v4hs2 as M  # noqa: E402
import loss_v4hs2 as L2  # noqa: E402
import targets_v4hs2 as TG  # noqa: E402

LAYER = M.LAYER                 # 20
LAMBDA = 0.1                    # 회귀 머리(v4H 와 같음)
LAMBDA_S = 0.1                  # 센서 감독(사전 등록)
W_DA = 0.3
W_VR_TOK = 0.5
TGT_DIR = os.environ.get("V4HS2_TGT_DIR", TG.OUT)
TGT_SFX = os.environ.get("V4HS2_TGT_SFX", "")
TOK_KEYS = ("hist", "dmin", "dmed", "da_dmin", "da_dmed", "src", "vr")
_T = {}


def targets():
    if "row" not in _T:
        meta = json.load(open(os.path.join(TGT_DIR, f"targets_train{TGT_SFX}.json")))
        _T["row"] = {t: i for i, t in enumerate(meta["tokens"])}
        # 프로젝트 자체 생성 파일(targets_v4hs2.py 산출, 신뢰 경로) — pickle 사용은 그 이유로 허용
        _T["obj"] = pickle.load(open(os.path.join(TGT_DIR, f"obj_train{TGT_SFX}.pkl"), "rb"))
    if "mm" not in _T or _T.get("pid") != os.getpid():
        _T["mm"] = {k: np.load(os.path.join(TGT_DIR, f"tok_train_{k}{TGT_SFX}.npy"), mmap_mode="r") for k in TOK_KEYS}
        _T["pid"] = os.getpid()
    return _T


def frame_meta(split):
    k = f"meta_{split}"
    if k not in _T:
        m = pickle.load(open(os.path.join(TGT_DIR, f"frame_meta_{split}.pkl"), "rb"))   # targets_v4hs2.py --meta 산출(신뢰 경로)
        _T[k] = m
        _T[f"by_file_{split}"] = {os.path.basename(v["front_path"]): t for t, v in m.items()}
    return _T[k], _T[f"by_file_{split}"]


def prev_token(rec, split):
    """레코드의 t−1.0 s 프레임(cams_past 마지막 = 가장 최근 과거, 시간 오름차순) CAM_FRONT 파일 → 표본 token.
    장면 첫 표본은 생성기 규칙(gen_teacher_gt_v4: 과거 없으면 가장 이른 실재 프레임, 없으면 현재)대로 다른 행이거나 자기 자신이다."""
    _, by_file = frame_meta(split)
    f = os.path.basename(rec["cams_past"][-1][0])
    if f not in by_file:
        raise KeyError(f"{rec['token']}: 이전 프레임 파일 {f} 이 frame_meta_{split} 에 없다(키프레임이 아님?)")
    return by_file[f]


def geometry(rec, split):
    meta, _ = frame_meta(split)
    cur = meta[rec["token"]]
    pt = prev_token(rec, split)
    pc = TG.prev_calib(meta[pt], cur)
    dt = (cur["ts"] - meta[pt]["ts"]) / 1e6   # 수정(2026-12-14): 실제 과거 간격(초; 보통 0.8–1.25, 장면 두 번째 표본 0.39–0.75, 첫 표본 = 0) — 이전 프레임 표집점 이동용
    if not (0.0 <= dt <= 2.0):
        raise ValueError(f"{rec['token']}: 이전 프레임 간격 {dt:.3f} s 가 범위 밖")
    return dict(P=M.proj_mats(cur["calib"]), P_prev=M.proj_mats(pc), rays_prev=H.cam_rays(pc), prev_token=pt, dt_prev=np.float32(dt))


class V4HS2Dataset(SH.V4HDataset):
    def __getitem__(self, i):
        import torch
        item = super().__getitem__(i)
        rec = self.recs[i]
        g = geometry(rec, self.split)
        item["P"] = torch.from_numpy(g["P"]); item["P_prev"] = torch.from_numpy(g["P_prev"])
        item["rays_prev"] = torch.from_numpy(g["rays_prev"])
        item["dt_prev"] = torch.tensor(g["dt_prev"])  # 수정(2026-12-14)
        if self.split != "train":
            return item
        t = targets(); mm = t["mm"]
        tok = rec["token"]
        if tok not in t["row"] or g["prev_token"] not in t["row"]:
            raise KeyError(f"{tok}: 센서 정답 행 없음(현재 또는 이전 프레임 {g['prev_token']})")
        r, rp = t["row"][tok], t["row"][g["prev_token"]]
        item["tok_tgt"] = {k: torch.from_numpy(np.array(mm[k][r])) for k in TOK_KEYS}
        item["tok_tgt_prev"] = {k: torch.from_numpy(np.array(mm[k][rp])) for k in TOK_KEYS}
        o = t["obj"][tok]
        if len(o["vr_radar"]) != len(item["head_gt"]["cls"]):
            raise ValueError(f"{tok}: 물체 센서 정답 {len(o['vr_radar'])} != 머리 GT {len(item['head_gt']['cls'])}")
        item["obj_tgt"] = {k: o[k] for k in ("r_L_near", "vr_radar")}
        return item


def collate_v4hs2(items, pad_id):
    import torch
    out = SH.collate_v4h(items, pad_id)
    for k in ("P", "P_prev", "rays_prev", "dt_prev"):  # 수정(2026-12-14): dt_prev
        out[k] = torch.stack([x[k] for x in items], 0)
    if "tok_tgt" in items[0]:
        for k in ("tok_tgt", "tok_tgt_prev"):
            out[k] = {kk: torch.stack([x[k][kk] for x in items], 0) for kk in items[0][k]}
        out["obj_tgt"] = [x["obj_tgt"] for x in items]
    return out


def token_terms2(to, tt):
    """한 프레임. to: DenseHead 출력, tt: dict(hist (B,T,NB), dmin, dmed, da_dmin, da_dmed (B,T) m, src (B,T) 비트, vr (B,T) NaN)."""
    import torch
    import torch.nn.functional as F
    src = tt["src"].long()
    ml = (src & TG.SRC_LIDAR) > 0; md = (src & TG.SRC_DA) > 0
    one = torch.ones_like(to["logits"][..., 0])

    def lap(k, val, m):
        y = torch.where(m, val.float(), one).clamp(0.5, 200.0).log()
        nll = H.laplace_nll(to[k][..., 0], to[k][..., 1], y)
        return (nll * m).sum() / m.sum().clamp_min(1)

    logp = F.log_softmax(to["logits"], -1)
    ce = -(tt["hist"].float() * logp).sum(-1)
    t = dict(bin=(ce * ml).sum() / ml.sum().clamp_min(1),
             med=lap("dmed", tt["dmed"], ml), min=lap("dmin", tt["dmin"], ml),
             da_med=lap("dmed", tt["da_dmed"], md), da_min=lap("dmin", tt["da_dmin"], md))
    vr = tt["vr"].float(); mv = torch.isfinite(vr)
    nll_vr = H.laplace_nll(to["vr"][..., 0], to["vr"][..., 1], torch.where(mv, vr, torch.zeros_like(vr)))
    t["vr_tok"] = (nll_vr * mv).sum() / mv.sum().clamp_min(1)
    t["frame"] = t["bin"] + t["med"] + t["min"] + W_DA * (t["da_med"] + t["da_min"]) + W_VR_TOK * t["vr_tok"]
    return t


def sensor_total2(tok_cur, tok_prev, sens_obj):
    tot = 0.5 * (tok_cur["frame"] + tok_prev["frame"]) + L2.obj_total(sens_obj)
    st = {f"t_{k}": float(v.detach()) for k, v in tok_cur.items()}
    st.update({f"p_{k}": float(v.detach()) for k, v in tok_prev.items()})
    st.update({k: float(v.detach()) if hasattr(v, "detach") else float(v) for k, v in sens_obj.items()})
    return tot, st


def joint_loss_v4hs2(model, head, dense, batch, loss_fn=None, rope="mrope", lam=LAMBDA, lam_s=LAMBDA_S):
    """loss_fn(outs, gts, objs) → (머리 손실, 항목, 물체 센서). 기본 = 첫 판 set_loss_v4hs2."""
    import torch
    import torch.nn.functional as F
    loss_fn = loss_fn or L2.set_loss_v4hs2
    out = S.lm_forward(model, batch, rope, output_hidden_states=True)
    h = out.last_hidden_state
    lab = batch["labels"][:, 1:]; w = batch["weights"][:, 1:]
    m = lab != -100
    logits = S.base_of(model).lm_head(h[:, :-1][m]).float()
    tgt = lab[m]
    ce = F.cross_entropy(logits, tgt, reduction="none")
    n = int(m.sum())
    loss_txt = (ce * w[m].to(ce.dtype)).sum() / max(n, 1)
    img_id = S.base_of(model).config.image_token_id
    cur, prev = M.frame_feats(out.hidden_states[LAYER], batch["input_ids"], img_id)
    dev = cur.device
    outs = head(cur, batch["P"].to(dev), prev, batch["P_prev"].to(dev), batch["dt_prev"].to(dev))  # 수정(2026-12-14): 이전 프레임 표집점 v̂·dt 이동
    gts = [H.gt_to_device(g, dev) for g in batch["head_gt"]]
    objs = [{k: torch.as_tensor(v, device=dev, dtype=torch.float32) for k, v in o.items()} for o in batch["obj_tgt"]]
    loss_head, parts, sens_obj = loss_fn(outs, gts, objs)
    tc = token_terms2(dense(cur, batch["rays"].to(dev)), {k: v.to(dev) for k, v in batch["tok_tgt"].items()})
    tp = token_terms2(dense(prev, batch["rays_prev"].to(dev)), {k: v.to(dev) for k, v in batch["tok_tgt_prev"].items()})
    loss_s, sp = sensor_total2(tc, tp, sens_obj)
    st = dict(ce=ce.mean().item() if n else 0.0, acc=(logits.argmax(-1) == tgt).float().mean().item() if n else 0.0, n=n,
              head=float(loss_head.detach()), sens=float(loss_s.detach()), **{f"h_{k}": v for k, v in parts.items()},
              **{f"hs_{k}": v for k, v in sp.items()})
    return loss_txt + lam * loss_head + lam_s * loss_s, n, st
