# 신규(2026-12-15): B2D 학습형 지도 사전 + 디코더 등록 — nuScenes models/decoder/c2_r/lang_map_prior.py 의 B2D 판.
#   구조·손실·게이트·ROI(x ±15, y ±30)·카메라 순서·기준점 높이(지면 ≈ −1.84 m)는 nuScenes 와 같다. 다른 것은 지도 클래스 수뿐:
#   B2D 는 4 류(Broken, Solid, SolidSolid, Center)이고 원본은 3 류로 고정돼 있어 그대로 쓰면 Center 정답이 조용히 빠진다.
#   원본 함수가 모듈 전역 N_CLS 를 읽으므로 그 부분(머리·래스터·손실)만 사본이고 나머지는 상속한다.
import math

import torch
import torch.nn as nn
import torch.nn.functional as Fn
from mmdet.models import HEADS

from tools.b2d_v4hs2 import plugin_base

_LMP = plugin_base("models.decoder.c2_r.lang_map_prior")
_C2B = plugin_base("models.decoder.c2_b2d.c2_b2d_decoder")
_C2R = plugin_base("models.decoder.c2_r.c2r_decoder")
NB, RES, X0 = _C2R.NB, _C2R.RES, _C2R.X0
N_VIS, ROI_X, ROI_Y, OX, OY, focal = _LMP.N_VIS, _LMP.ROI_X, _LMP.ROI_Y, _LMP.OX, _LMP.OY, _LMP.focal
MAP_CLASSES = ("Broken", "Solid", "SolidSolid", "Center")     # = config map_classes(생성기·시험이 대조)
N_CLS = len(MAP_CLASSES)


class LangMapPriorB2D(_LMP.LangMapPrior):
    def __init__(self, in_dim=1536, d=256, layers=2, heads=8, k=2):
        super().__init__(in_dim=in_dim, d=d, layers=layers, heads=heads, k=k)
        self.head = nn.Sequential(nn.Conv2d(d, 64, 3, padding=1), nn.ReLU(inplace=True), nn.Conv2d(64, N_CLS + 2, 1))
        nn.init.constant_(self.head[-1].bias[:N_CLS], -math.log(99.0))     # 점유 사전 확률 0.01


def map_gt_raster(pts_list, lab_list, dev, thr=0.45):
    """lang_map_prior.map_gt_raster 와 같은 식, 클래스 4 개. → 점유 (B, 4, OY, OX), 방향 (B, 2, OY, OX), 방향 유효 (B, 1, OY, OX)."""
    xs = -ROI_X + 0.6 * (torch.arange(OX, device=dev, dtype=torch.float32) + 0.5)
    ys = -ROI_Y + 0.6 * (torch.arange(OY, device=dev, dtype=torch.float32) + 0.5)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    c = torch.stack([gx, gy], -1).reshape(-1, 2)
    occ, dirt = [], []
    for pts, lab in zip(pts_list, lab_list):
        o = torch.zeros(N_CLS, c.shape[0], device=dev); dv = torch.zeros(2, c.shape[0], device=dev); best = torch.full((c.shape[0],), 1e9, device=dev)
        if pts.numel() > 0:
            if int(lab.min()) < 0 or int(lab.max()) >= N_CLS:
                raise ValueError(f"지도 라벨 범위 {int(lab.min())}..{int(lab.max())} (클래스 {N_CLS})")
            P = pts.to(dev).float()[:, 0]                                       # (M, 20, 2), 순열 0
            a, b = P[:, :-1].reshape(-1, 2), P[:, 1:].reshape(-1, 2)
            sl = lab.to(dev).long()[:, None].expand(-1, P.shape[1] - 1).reshape(-1)
            ab = b - a
            t = (((c[:, None] - a[None]) * ab[None]).sum(-1) / (ab * ab).sum(-1).clamp_min(1e-6)[None]).clamp(0, 1)
            dist = (c[:, None] - (a[None] + t[..., None] * ab[None])).norm(dim=-1)   # (cells, S)
            for k in range(N_CLS):
                o[k] = (torch.where(sl[None] == k, dist, torch.full_like(dist, 1e9)).min(1).values <= thr).float()
            best, idx = dist.min(1)
            th = torch.atan2(ab[idx, 1], ab[idx, 0])
            dv = torch.stack([torch.cos(2 * th), torch.sin(2 * th)], 0)
        occ.append(o.reshape(N_CLS, OY, OX)); dirt.append(torch.cat([dv, (best <= thr).float()[None]], 0).reshape(3, OY, OX))
    occ, dd = torch.stack(occ), torch.stack(dirt)
    return occ, dd[:, :2], dd[:, 2:]


class _LangMapB2DMixin(_LMP._LangMapMixin):
    """_teacher_occ(게이트 합)·forward 는 부모 그대로. 지도 모듈과 _lm_forward 만 4 류로."""

    def __init__(self, lang_map=None, **kwargs):
        super().__init__(lang_map=lang_map, **kwargs)
        self.lang_map = LangMapPriorB2D(**{k: v for k, v in dict(lang_map or {}).items() if k not in ("w_occ", "w_dir")})

    def _lm_forward(self, metas):
        qh, l2i, qt = metas.get("qwen_hidden"), metas.get("teacher_l2i"), metas.get("qwen_type")
        if qh is None or l2i is None or qt is None:
            raise RuntimeError("학습형 지도 사전: metas 에 qwen_hidden·qwen_type·teacher_l2i 필요")
        if tuple(l2i.shape[1:]) != (6, 4, 4) or bool((qt[:, :N_VIS] != 0).any()):
            raise RuntimeError(f"학습형 지도 사전: teacher_l2i {tuple(l2i.shape)} 또는 앞 {N_VIS} 행이 context 가 아님")
        with torch.autocast("cuda", enabled=False):
            out = self.lang_map(qh[:, :N_VIS], l2i.to(qh.device))
            occ = torch.sigmoid(out[:, :N_CLS]).amax(1, keepdim=True).detach()
            dev = occ.device
            c = X0 + RES * (torch.arange(NB, device=dev, dtype=torch.float32) + 0.5)
            gy, gx = torch.meshgrid(c, c, indexing="ij")
            grid = torch.stack([gx / ROI_X, gy / ROI_Y], -1)[None].expand(occ.shape[0], -1, -1, -1)
            self._lm_occ = Fn.grid_sample(occ, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
            loss = {}
            if self.training:
                g_occ, g_dir, g_m = map_gt_raster(metas["gt_map_pts"], metas["gt_map_labels"], dev)
                loss["lm_loss_occ"] = self.lm_w["occ"] * focal(out[:, :N_CLS], g_occ)
                loss["lm_loss_dir"] = self.lm_w["dir"] * ((torch.tanh(out[:, N_CLS:]) - g_dir).abs() * g_m).sum() / (2 * g_m.sum()).clamp_min(1.0)
                for k, v in loss.items():
                    if not torch.isfinite(v):
                        raise RuntimeError(f"학습형 지도 사전 비유한 손실 {k}")
        return loss


@HEADS.register_module()
class SparseOneDecoderDNC2REB2D_LM(_LangMapB2DMixin, _C2B.SparseOneDecoderDNC2REB2D):
    """1 단계: B2D C2-RE + 학습형 지도 사전."""


@HEADS.register_module()
class SparseOneDecoderDNC2RPEB2D_LM(_LangMapB2DMixin, _C2B.SparseOneDecoderDNC2RPEB2D):
    """2 단계·평가: B2D C2-RPE + 학습형 지도 사전."""

    def set_online_geometry(self, key, obj, mp, l2w, calib):
        """폐쇄루프 전용: npz 대신 지금 쓰는 교사 출력 하나의 기하(build_geom.rows 형식)를 넣는다. 렌더·보정 경로는 학습과 같다."""
        import numpy as np
        self._t_index = {key: 0}
        self._t_np = dict(obj=np.asarray(obj, np.float64)[None], mp=np.asarray(mp, np.float64)[None], l2w=np.asarray(l2w, np.float64)[None])
        self._t_calib = calib
