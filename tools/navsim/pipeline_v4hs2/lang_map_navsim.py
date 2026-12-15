# 신규(2026-12-15): NAVSIM 학습형 지도 사전 + 교사 카메라 저장 단계 + 디코더 등록 — nuScenes models/decoder/c2_r/lang_map_prior.py 와 teacher_cam.py 의
#   NAVSIM 판. 구조·손실·게이트(tanh(g_map), 0 초기화)는 같고 데이터셋 상수만 다르다(원본은 모듈 전역 상수를 쓰므로 해당 함수·클래스만 사본, 나머지는 import).
#     카메라 CAM_L0·F0·R0(교사 CAM_ORDER) × 16 × 32 = 1,536 토큰, 원본 1920 × 1080 → 896 × 448(비등방 축척)
#     지도 ROI = ego x ∈ [−30, 30](전방), y ∈ [−15, 15](왼쪽) (VectorizeMap roi_size (60, 30)) → 질의 50 × 25(1.2 m) → 출력 100 × 50(0.6 m)
#     기준점 높이 = NAVSIM 지면 −0.375 m 주변 (−0.6, 0, +0.6) m. nuScenes 는 지면 −1.8 m 주변 같은 간격.
import math
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn
from mmcv.parallel import DataContainer as DC
from mmdet.datasets.builder import PIPELINES
from mmdet.models import HEADS

from tools.navsim.pipeline_v4hs2 import plugin_base

_LMP = plugin_base("models.decoder.c2_r.lang_map_prior")
_C2N = plugin_base("models.decoder.c2_navsim.c2_navsim_decoder")
_C2R = plugin_base("models.decoder.c2_r.c2r_decoder")
_SCA, cam_grid_coords, focal, GH, GW, N_CLS = _LMP._SCA, _LMP.cam_grid_coords, _LMP.focal, _LMP.GH, _LMP.GW, _LMP.N_CLS
NB, RES, X0 = _C2R.NB, _C2R.RES, _C2R.X0

CAM_ORDER = ["CAM_L0", "CAM_F0", "CAM_R0"]     # = tools/teacher_v4h_navsim/head_v4h_navsim.CAM_ORDER
SRC_W, SRC_H, IMG_W, IMG_H = 1920, 1080, 896, 448
N_VIS = len(CAM_ORDER) * GH * GW               # 1,536
ROI_X, ROI_Y = 30.0, 15.0
QX, QY, QRES = 50, 25, 1.2
OX, OY = 2 * QX, 2 * QY
Z_REF = (-0.975, -0.375, 0.225)


@PIPELINES.register_module()
class StashTeacherCamNavsim(object):
    """교사 영상 축척의 lidar2img (3, 4, 4)를 학생 증강(ResizeCropFlipImage) 전에 저장한다 → teacher_l2i."""

    def __call__(self, results):
        names = list(results["camera_names"])
        if len(names) != len(results["lidar2img"]) or any(names.count(c) != 1 for c in CAM_ORDER):
            raise RuntimeError(f"{results.get('token')}: 카메라 이름 {names}")
        for c in CAM_ORDER:
            s = tuple(results["img"][names.index(c)].shape[:2]) if "img" in results else (SRC_H, SRC_W)
            if s != (SRC_H, SRC_W):
                raise RuntimeError(f"{results.get('token')}: {c} 원본 영상 크기 {s} != {(SRC_H, SRC_W)}(증강 전에 놓아야 한다)")
        S = np.diag([IMG_W / SRC_W, IMG_H / SRC_H, 1.0, 1.0])
        l2i = np.stack([S @ np.asarray(results["lidar2img"][names.index(c)], np.float64) for c in CAM_ORDER]).astype(np.float32)
        results["teacher_l2i"] = DC(torch.from_numpy(l2i), stack=True)
        return results


class LangMapPriorNavsim(nn.Module):
    def __init__(self, in_dim=1536, d=256, layers=2, heads=8, k=2):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(in_dim, d), nn.LayerNorm(d))
        self.tok_pos = nn.Parameter(torch.zeros(len(CAM_ORDER), GH * GW, d))
        nn.init.normal_(self.tok_pos, std=0.02)
        self.q = nn.Parameter(torch.zeros(QY * QX, d))
        nn.init.normal_(self.q, std=0.02)
        self.qpos = nn.Sequential(nn.Linear(2, d), nn.ReLU(inplace=True), nn.Linear(d, d))
        self.sca = nn.ModuleList([_SCA(d, heads, len(Z_REF), k) for _ in range(layers)])
        self.n1 = nn.ModuleList([nn.LayerNorm(d) for _ in range(layers)])
        self.ffn = nn.ModuleList([nn.Sequential(nn.Linear(d, 2 * d), nn.ReLU(inplace=True), nn.Linear(2 * d, d)) for _ in range(layers)])
        self.n2 = nn.ModuleList([nn.LayerNorm(d) for _ in range(layers)])
        self.head = nn.Sequential(nn.Conv2d(d, 64, 3, padding=1), nn.ReLU(inplace=True), nn.Conv2d(64, N_CLS + 2, 1))
        nn.init.constant_(self.head[-1].bias[:N_CLS], -math.log(99.0))     # 점유 사전 확률 0.01
        xs = -ROI_X + QRES * (torch.arange(QX, dtype=torch.float32) + 0.5)
        ys = -ROI_Y + QRES * (torch.arange(QY, dtype=torch.float32) + 0.5)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")                      # 행 = y, 열 = x
        self.register_buffer("qxy", torch.stack([gx, gy], -1).reshape(-1, 2), persistent=False)

    def forward(self, vis, l2i):
        """vis (B, 1536, in_dim) 현재 프레임 3 캠 영상 토큰(CAM_ORDER, 캠마다 행 우선 16 × 32), l2i (B, 3, 4, 4) → (B, 5, OY, OX) 로짓·방향."""
        B = vis.shape[0]
        x = self.inp(vis.float()).reshape(B, len(CAM_ORDER), GH * GW, -1) + self.tok_pos[None]
        vmap = x.reshape(B, len(CAM_ORDER), GH, GW, -1).permute(0, 1, 4, 2, 3)
        nz = len(Z_REF)
        p = torch.cat([self.qxy[:, None, :].expand(-1, nz, -1), self.qxy.new_tensor(Z_REF)[None, :, None].expand(self.qxy.shape[0], -1, -1)], -1)
        p = p.reshape(1, -1, 3).expand(B, -1, -1)
        ref, valid = cam_grid_coords(l2i.float(), p)                         # (B, 3, Nq·nz, 2)
        Nq = self.qxy.shape[0]
        ref = ref.reshape(B, len(CAM_ORDER), Nq, nz, 2); valid = valid.reshape(B, len(CAM_ORDER), Nq, nz)
        q = self.q[None].expand(B, -1, -1) + self.qpos(self.qxy / self.qxy.new_tensor([ROI_X, ROI_Y]))[None]
        for sca, n1, ffn, n2 in zip(self.sca, self.n1, self.ffn, self.n2):
            q = n1(q + sca(q, vmap, ref, valid))
            q = n2(q + ffn(q))
        f = q.transpose(1, 2).reshape(B, -1, QY, QX)
        f = Fn.interpolate(f, scale_factor=2, mode="bilinear", align_corners=False)
        return self.head(f)


def map_gt_raster(pts_list, lab_list, dev, thr=0.45):
    """정답 지도(표본별 (M, P_perm, 20, 2) 점·(M,) 류) → 점유 (B, 3, OY, OX)·방향 목표 (B, 2, OY, OX)(cos 2θ, sin 2θ, 무방향). 순열 0 사용."""
    xs = -ROI_X + 0.6 * (torch.arange(OX, device=dev, dtype=torch.float32) + 0.5)
    ys = -ROI_Y + 0.6 * (torch.arange(OY, device=dev, dtype=torch.float32) + 0.5)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    c = torch.stack([gx, gy], -1).reshape(-1, 2)                               # (OY·OX, 2)
    occ, dirt = [], []
    for pts, lab in zip(pts_list, lab_list):
        o = torch.zeros(N_CLS, c.shape[0], device=dev); dv = torch.zeros(2, c.shape[0], device=dev); best = torch.full((c.shape[0],), 1e9, device=dev)
        if pts.numel() > 0:
            P = pts.to(dev).float()[:, 0]                                       # (M, 20, 2)
            a, b = P[:, :-1].reshape(-1, 2), P[:, 1:].reshape(-1, 2)            # 선분 (S, 2)
            sl = lab.to(dev).long()[:, None].expand(-1, P.shape[1] - 1).reshape(-1)
            ab = b - a
            L2 = (ab * ab).sum(-1).clamp_min(1e-6)
            t = (((c[:, None] - a[None]) * ab[None]).sum(-1) / L2[None]).clamp(0, 1)
            dist = (c[:, None] - (a[None] + t[..., None] * ab[None])).norm(dim=-1)   # (cells, S)
            for k in range(N_CLS):
                dk = torch.where(sl[None] == k, dist, torch.full_like(dist, 1e9))
                o[k] = (dk.min(1).values <= thr).float()
            dmin, idx = dist.min(1)
            th = torch.atan2(ab[idx, 1], ab[idx, 0])
            dv = torch.stack([torch.cos(2 * th), torch.sin(2 * th)], 0)
            best = dmin
        occ.append(o.reshape(N_CLS, OY, OX)); dirt.append(torch.cat([dv, (best <= thr).float()[None]], 0).reshape(3, OY, OX))
    occ = torch.stack(occ); dd = torch.stack(dirt)
    return occ, dd[:, :2], dd[:, 2:]


class _LangMapNavsimMixin:
    """C2-RE / C2-RPE 의 교사 점유 사전에 학습형 지도 몫을 더한다(교사 영상 토큰 → BEV 지도)."""

    def __init__(self, lang_map=None, **kwargs):
        super().__init__(**kwargs)
        cfg = dict(lang_map or {})
        self.lm_w = dict(occ=float(cfg.pop("w_occ", 1.0)), dir=float(cfg.pop("w_dir", 1.0)))
        self.lang_map = LangMapPriorNavsim(**cfg)
        self.g_map = nn.Parameter(torch.zeros(()))                           # 0 초기화 게이트
        self._lm_occ = None

    def _teacher_occ(self, tokens, dev):
        t = super()._teacher_occ(tokens, dev)
        if self._lm_occ is None:
            raise RuntimeError("학습형 지도 사전: _lm_occ 없음(forward 순서 오류)")
        return (t + torch.tanh(self.g_map) * self._lm_occ).clamp(0.0, 1.0)

    def _lm_forward(self, metas):
        qh = metas.get("qwen_hidden"); l2i = metas.get("teacher_l2i")
        if qh is None or l2i is None:
            raise RuntimeError("학습형 지도 사전: metas 에 qwen_hidden·teacher_l2i 필요")
        if tuple(l2i.shape[1:]) != (len(CAM_ORDER), 4, 4):
            raise RuntimeError(f"학습형 지도 사전: teacher_l2i 모양 {tuple(l2i.shape)}")
        qt = metas.get("qwen_type")
        if qt is not None and bool((qt[:, :N_VIS] != 0).any()):
            raise RuntimeError("학습형 지도 사전: qwen_hidden 앞 1,536 행이 context 가 아니다")
        with torch.autocast("cuda", enabled=False):
            out = self.lang_map(qh[:, :N_VIS], l2i.to(qh.device))
            occ = torch.sigmoid(out[:, :N_CLS]).amax(1, keepdim=True).detach()   # 분리: C2 쪽 기울기는 지도 모듈로 가지 않는다
            B = occ.shape[0]
            dev = occ.device
            c = X0 + RES * (torch.arange(NB, device=dev, dtype=torch.float32) + 0.5)
            gy, gx = torch.meshgrid(c, c, indexing="ij")
            grid = torch.stack([gx / ROI_X, gy / ROI_Y], -1)[None].expand(B, -1, -1, -1)
            self._lm_occ = Fn.grid_sample(occ, grid, mode="bilinear", padding_mode="zeros", align_corners=False)   # (B, 1, NB, NB)
            loss = {}
            if self.training:
                g_occ, g_dir, g_m = map_gt_raster(metas["gt_map_pts"], metas["gt_map_labels"], dev)
                loss["lm_loss_occ"] = self.lm_w["occ"] * focal(out[:, :N_CLS], g_occ)
                dpred = torch.tanh(out[:, N_CLS:])
                loss["lm_loss_dir"] = self.lm_w["dir"] * ((dpred - g_dir).abs() * g_m).sum() / (2 * g_m.sum()).clamp_min(1.0)
                for k, v in loss.items():
                    if not torch.isfinite(v):
                        raise RuntimeError(f"학습형 지도 사전 비유한 손실 {k}")
                if os.environ.get("LM_STAT"):
                    print(f"[LM] occ_pos={float(g_occ.mean()):.4f} pred={float(torch.sigmoid(out[:, :N_CLS]).mean()):.4f} g_map={float(self.g_map):.4f}", flush=True)
        return loss

    def forward(self, img, feature_maps, metas):
        lm_loss = self._lm_forward(metas)
        try:
            out = super().forward(img, feature_maps, metas)
        finally:
            self._lm_occ = None
        if self.training:
            self._c2r_loss.update(lm_loss)
        return out


@HEADS.register_module()
class SparseOneDecoderDNC2RENavsim_LM(_LangMapNavsimMixin, _C2N.SparseOneDecoderDNC2RENavsim):
    """1 단계: NAVSIM C2-RE + 학습형 지도 사전."""


@HEADS.register_module()
class SparseOneDecoderDNC2RPENavsim_LM(_LangMapNavsimMixin, _C2N.SparseOneDecoderDNC2RPENavsim):
    """2 단계·평가: NAVSIM C2-RPE + 학습형 지도 사전."""
