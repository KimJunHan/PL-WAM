# 수정(2026-12-14): 교사 v4HS2 복구 — 새 파일(원본 미백업, 논문 식 eq:v4h_loss·eq:v4hs_obj 기준으로 재작성).
"""v4HS2 머리 집합 손실 + 물체 센서 항(설계 결함 2·3 의 수정).

v4HS(head_v4hs.set_loss_hs)는 LiDAR r_near 를 평가에 쓰지 않는 별도 출력(거리 머리 1 번)에, 레이더 시선 속도를 별도 출력(속도 머리 3 번)에 걸었다.
v4HS2 는 평가에 쓰는 중심·크기·방향·2차원 속도 출력에 직접 건다:
  L_L^obj  = Σ_l Σ_i ( |r_box(ĉ_i, ŝ_i, θ̂_i) − r^L_i| + max(0, r^L_i − ‖ĉ_i‖) ) / (6 N_L)
  L_vr^obj = Σ_l Σ_i |v̂_i · u_i − v^R_i| / (6 N_R),   u_i = 자차 원점 → 정답 중심 단위 벡터
r_box = 예측 조감도 직사각형에서 원점까지 가장 가까운 거리(teacher_v4/geom_v4.surface_range 와 같은 정의, 미분 가능 사본).
머리 항(W, 짝, 정규화)은 head_v4h.set_loss 와 같다. 이 파일은 표본 묶음마다의 정답 수로 나누는 첫 판이다.
고정 분모·β-NLL 판은 loss_v4hs2b.set_loss_v4hs2b(최종)."""
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import head_v4hs2 as M  # noqa: E402

H = M.H
W = H.W
W_OBJ = dict(vr_obj=0.5, rnear_obj=1.0)      # 논문 eq:v4hs_sens: 0.5·L_vr^obj + L_L^obj

# 수정(2026-12-14): 동적 오차 — 이동 물체 속력 가중. 학습 물체의 73 % 가 정지(<0.5 m/s), 2 m/s 이상은 10.5 % 뿐이라
#   중심·거리·속도·변위 항의 기울기 대부분이 정지 물체에서 왔다. 짝지은 물체마다 w = (1 + min(|v_GT| / s0, cap)) / w̄ 를
#   그 네 항에 곱한다(분류·크기·방향·z 는 그대로). w̄ = 학습 split 전체 물체의 평균 (1 + min(|v|/s0, cap)) 이라 항의 평균 크기
#   (고정 분모 N̄ 와의 비)는 종전과 같다. 속도 NaN 물체는 |v| = 0 으로 친다. set_dyn_weight(False) 면 종전과 같다(w ≡ 1).
DYN = dict(on=False, s0=2.0, cap=2.0, wbar=1.0)
DYN_TERMS = ("ctr", "dist", "speed", "disp")
MOVE_TH = 0.5       # 기록용 이동/정지 문턱(m/s, 논문 세분 평가와 같음)
FAST_TH = 2.0


def mean_dyn_weight(s0, cap, head_gt_path=None):
    """학습 split 머리 정답(build_head_gt_v4h 산출)의 물체 평균 (1 + min(|v|/s0, cap))."""
    import pickle
    import numpy as np
    p = head_gt_path or os.path.join(os.path.dirname(os.path.dirname(HERE)), "data/vla_teacher/v4h/head_gt_train.pkl")
    g = pickle.load(open(p, "rb"))      # 프로젝트 자체 생성 파일(신뢰 경로)
    sp = np.concatenate([np.hypot(v["vel"][:, 0], v["vel"][:, 1]) for v in g.values()])
    sp = np.where(np.isfinite(sp), sp, 0.0)
    return float(np.mean(1.0 + np.minimum(sp / s0, cap)))


def set_dyn_weight(on, s0=2.0, cap=2.0, wbar=None):
    """학습 시작 때 한 번. wbar None 이면 head_gt_train.pkl 에서 계산."""
    if s0 <= 0 or cap < 0:
        raise ValueError(f"dyn weight s0 {s0} > 0, cap {cap} >= 0")
    DYN.update(on=bool(on), s0=float(s0), cap=float(cap),
               wbar=float(wbar if wbar is not None else (mean_dyn_weight(s0, cap) if on else 1.0)))
    return dict(DYN)


def dyn_weight(vel):
    """vel (n, 2) GT(NaN 가능) → (n,) 물체 가중."""
    if not DYN["on"]:
        return vel.new_ones(vel.shape[0])
    s = torch.nan_to_num(vel.norm(dim=1), nan=0.0)
    return (1.0 + (s / DYN["s0"]).clamp(max=DYN["cap"])) / DYN["wbar"]


def laplace_nll_beta(mu, logb, y, beta=0.0):
    """sg(b^β)·(|y−μ|/b + log b). β = 0 이면 head_v4h.laplace_nll 과 같다. log b 는 [−5, 5] 로 자른다(v4H 와 같음)."""
    logb = logb.clamp(-5.0, 5.0)
    nll = (y - mu).abs() * torch.exp(-logb) + logb
    if beta:
        nll = nll * torch.exp(beta * logb).detach()
    return nll


def r_box(xy, size_log, yaw_sc):
    """xy (n, 2) m, size_log (n, 3) log l,w,h, yaw_sc (n, 2) sin,cos → (n,) 원점에서 조감도 직사각형까지 가장 가까운 거리."""
    l, w = size_log[:, 0].exp(), size_log[:, 1].exp()
    th = torch.atan2(yaw_sc[:, 0], yaw_sc[:, 1])
    c, s = th.cos(), th.sin()
    x, y = xy[:, 0], xy[:, 1]
    u = -x * c - y * s; v = x * s - y * c
    du = (u.abs() - l / 2).clamp_min(0); dv = (v.abs() - w / 2).clamp_min(0)
    return torch.sqrt(du ** 2 + dv ** 2 + 1e-6)


def _pair_terms(o, b, qi, g, gi, acc, beta):
    box = g["box"][gi]
    w = dyn_weight(g["vel"][gi])   # 수정(2026-12-14): 동적 오차 — 이동 물체 속력 가중(DYN off 면 1)
    acc["ctr"] = acc["ctr"] + ((o["xy"][b, qi] - box[:, :2]).abs().sum(1) * w).sum()
    acc["z"] = acc["z"] + (o["z"][b, qi] - box[:, 2]).abs().sum()
    acc["size"] = acc["size"] + (o["size"][b, qi] - box[:, 3:6].clamp_min(0.05).log()).abs().sum()
    acc["yaw"] = acc["yaw"] + (o["yaw"][b, qi] - torch.stack([box[:, 6].sin(), box[:, 6].cos()], 1)).abs().sum()
    dd = o["dist"][b, qi]
    ry = torch.stack([g["r_c"][gi].clamp_min(0.1).log(), g["r_near"][gi].clamp_min(0.1).log()], 1)
    acc["dist"] = acc["dist"] + (laplace_nll_beta(dd[:, :2], dd[:, 2:], ry, beta).sum(1) * w).sum()
    vel = g["vel"][gi]; vm = torch.isfinite(vel).all(1)
    if vm.any():
        sp = o["speed"][b, qi][vm]; vv = vel[vm]
        u = box[vm, :2] / box[vm, :2].norm(dim=1, keepdim=True).clamp_min(1e-3)
        vy = torch.stack([vv[:, 0], vv[:, 1], vv.norm(dim=1), (vv * u).sum(1)], 1)
        acc["speed"] = acc["speed"] + (laplace_nll_beta(sp[:, :4], sp[:, 4:], vy, beta).sum(1) * w[vm]).sum()
    dm = g["disp_m"][gi]
    if dm.any():
        pd_ = o["disp"][b, qi].view(-1, 3, 2)
        acc["disp"] = acc["disp"] + ((pd_ - g["disp"][gi]).abs().sum(-1) * dm * w[:, None]).sum()


DYN_KEYS = ("n_sta", "n_mov", "n_fast", "rc_sta", "rc_mov", "rc_fast", "ctr_sta", "ctr_mov", "ctr_fast",
            "v_sta", "v_mov", "v_fast")


@torch.no_grad()
def _dyn_stats(o, b, qi, g, gi, st):
    """수정(2026-12-14): 동적 오차 — 마지막 층 짝(헝가리안, 손실과 같은 짝)의 정지(<0.5)/이동(≥0.5)/빠름(≥2 m/s) 묶음별 오차 합·개수.
    rc = |exp(log r_c 예측) − r_c| (평가 거리 머리, m), ctr = ‖xy − xy_GT‖ (m), v = ‖(vx,vy) − v_GT‖ (m/s, 속도 유한만)."""
    vel = g["vel"][gi]
    s = vel.norm(dim=1)
    fin = torch.isfinite(s)
    rc = (o["dist"][b, qi, 0].clamp(-5, 6).exp() - g["r_c"][gi]).abs()
    ce = (o["xy"][b, qi] - g["box"][gi][:, :2]).norm(dim=1)
    ve = torch.nan_to_num((o["speed"][b, qi, :2] - vel).norm(dim=1), nan=0.0)
    # 수정(2026-12-14): 독립 검토 2 — GPU 동기화를 표본당 12 회 → 1 회(값은 같음)
    ks = ("sta", "mov", "fast")
    ms = (fin & (s < MOVE_TH), fin & (s >= MOVE_TH), fin & (s >= FAST_TH))
    vals = torch.stack([torch.stack([m.sum().to(rc.dtype), rc[m].sum(), ce[m].sum(), ve[m].sum()]) for m in ms]).detach().double().tolist()
    for k, (n_, rc_, ce_, ve_) in zip(ks, vals):
        st["n_" + k] += n_; st["rc_" + k] += rc_; st["ctr_" + k] += ce_; st["v_" + k] += ve_


def dyn_summary(st):
    """합·개수 dict → 평균 dict(개수 0 이면 None). 여러 묶음 합을 모은 뒤 부른다."""
    out = {}
    for k in ("sta", "mov", "fast"):
        n = st.get("n_" + k, 0.0)
        out["n_" + k] = int(n)
        for q in ("rc", "ctr", "v"):
            out[f"{q}_{k}"] = (st[f"{q}_{k}"] / n) if n else None
    return out


def _obj_terms(o, b, qi, g, gi, ob):
    """같은 짝에서 물체 센서 항 합(LiDAR, 레이더)."""
    z = o["logits"].new_zeros(())
    s_rl, s_vr = z, z
    rl = ob["r_L_near"][gi]; ml = torch.isfinite(rl)
    if ml.any():
        q = qi[ml]
        xy = o["xy"][b, q]
        rb = r_box(xy, o["size"][b, q], o["yaw"][b, q])
        s_rl = ((rb - rl[ml]).abs() + (rl[ml] - xy.norm(dim=1)).clamp_min(0)).sum()
    vr = ob["vr_radar"][gi]; mv = torch.isfinite(vr)
    if mv.any():
        box = g["box"][gi][mv]
        u = box[:, :2] / box[:, :2].norm(dim=1, keepdim=True).clamp_min(1e-3)
        s_vr = ((o["speed"][b, qi[mv], :2] * u).sum(1) - vr[mv]).abs().sum()
    return s_rl, s_vr


def set_loss_core(outs, gts, objs, denom, beta, use_obj=True):
    """denom = dict(gt, L, R): 분모(묶음 전체). 반환 (머리 손실, 항목별 dict, 물체 센서 dict(텐서))."""
    tot, parts = 0.0, {}
    sens = {"vr_obj": 0.0, "rnear_obj": 0.0}
    nl = len(outs)
    dyn = {k: 0.0 for k in DYN_KEYS}   # 수정(2026-12-14): 동적 오차 — 마지막 층 묶음별 오차 합(parts["_dyn"])
    for o in outs:
        tgt = torch.zeros_like(o["logits"])
        acc = {k: o["logits"].new_zeros(()) for k in W}
        s_rl = s_vr = o["logits"].new_zeros(())
        last = o is outs[-1]
        for b, g in enumerate(gts):
            qi, gi = H.match(o, g, b)
            if len(qi) == 0:
                continue
            qi = torch.as_tensor(qi, device=tgt.device); gi = torch.as_tensor(gi, device=tgt.device)
            tgt[b, qi, g["cls"][gi]] = 1.0
            _pair_terms(o, b, qi, g, gi, acc, beta)
            if last:   # 수정(2026-12-14): 동적 오차 — 기록 전용(손실 무관)
                _dyn_stats(o, b, qi, g, gi, dyn)
            if use_obj:
                a_, b_ = _obj_terms(o, b, qi, g, gi, objs[b])
                s_rl, s_vr = s_rl + a_, s_vr + b_
        acc["cls"] = H.focal(o["logits"], tgt).sum()
        for k in W:
            v = acc[k] / denom["gt"]
            parts[k] = parts.get(k, 0.0) + float(v.detach()) / nl
            tot = tot + W[k] * v / nl
        sens["rnear_obj"] = sens["rnear_obj"] + s_rl / denom["L"] / nl
        sens["vr_obj"] = sens["vr_obj"] + s_vr / denom["R"] / nl
    parts["_dyn"] = dyn   # 수정(2026-12-14): 동적 오차 — 합·개수(평균은 dyn_summary)
    return tot, parts, sens


def batch_denoms(gts, objs):
    return dict(gt=max(sum(len(g["cls"]) for g in gts), 1),
                L=max(sum(int(torch.isfinite(o["r_L_near"]).sum()) for o in objs), 1),
                R=max(sum(int(torch.isfinite(o["vr_radar"]).sum()) for o in objs), 1))


def set_loss_v4hs2(outs, gts, objs):
    """첫 판: 묶음 정답 수로 나눔, β = 0."""
    return set_loss_core(outs, gts, objs, batch_denoms(gts, objs), beta=0.0)


def obj_total(sens):
    return sum(W_OBJ[k] * sens[k] for k in W_OBJ)
