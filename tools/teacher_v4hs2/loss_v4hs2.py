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
    acc["ctr"] = acc["ctr"] + (o["xy"][b, qi] - box[:, :2]).abs().sum()
    acc["z"] = acc["z"] + (o["z"][b, qi] - box[:, 2]).abs().sum()
    acc["size"] = acc["size"] + (o["size"][b, qi] - box[:, 3:6].clamp_min(0.05).log()).abs().sum()
    acc["yaw"] = acc["yaw"] + (o["yaw"][b, qi] - torch.stack([box[:, 6].sin(), box[:, 6].cos()], 1)).abs().sum()
    dd = o["dist"][b, qi]
    ry = torch.stack([g["r_c"][gi].clamp_min(0.1).log(), g["r_near"][gi].clamp_min(0.1).log()], 1)
    acc["dist"] = acc["dist"] + laplace_nll_beta(dd[:, :2], dd[:, 2:], ry, beta).sum()
    vel = g["vel"][gi]; vm = torch.isfinite(vel).all(1)
    if vm.any():
        sp = o["speed"][b, qi][vm]; vv = vel[vm]
        u = box[vm, :2] / box[vm, :2].norm(dim=1, keepdim=True).clamp_min(1e-3)
        vy = torch.stack([vv[:, 0], vv[:, 1], vv.norm(dim=1), (vv * u).sum(1)], 1)
        acc["speed"] = acc["speed"] + laplace_nll_beta(sp[:, :4], sp[:, 4:], vy, beta).sum()
    dm = g["disp_m"][gi]
    if dm.any():
        pd_ = o["disp"][b, qi].view(-1, 3, 2)
        acc["disp"] = acc["disp"] + ((pd_ - g["disp"][gi]).abs().sum(-1) * dm).sum()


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
    for o in outs:
        tgt = torch.zeros_like(o["logits"])
        acc = {k: o["logits"].new_zeros(()) for k in W}
        s_rl = s_vr = o["logits"].new_zeros(())
        for b, g in enumerate(gts):
            qi, gi = H.match(o, g, b)
            if len(qi) == 0:
                continue
            qi = torch.as_tensor(qi, device=tgt.device); gi = torch.as_tensor(gi, device=tgt.device)
            tgt[b, qi, g["cls"][gi]] = 1.0
            _pair_terms(o, b, qi, g, gi, acc, beta)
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
