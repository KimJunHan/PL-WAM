# 신규(2026-12-15): v4HS2 NAVSIM 판 머리 — nuScenes tools/teacher_v4hs2/head_v4hs2.py(무수정 import)를 상속하고 NAVSIM 값만 바꾼다.
"""nuScenes 와 다른 값
  * 전방 3 캠(CAM_L0·F0·R0) × 16 × 32 = 1,536 토큰, 원본 1920×1080, 7 클래스, 좌표 = NAVSIM 교사 프레임(라이다를 z 축 +90° 돌린 것, +y = 전방).
  * 투영 표집 높이: nuScenes 원점 = LIDAR_TOP(지면 z ≈ −1.84 m, sensor_targets_v4hs 의 대체값), NAVSIM 원점 = 뒤차축
    (지면 z 중앙값 −0.375 m, targets_navtrain.json 'ground_z' 실측). 높이를 그대로 쓰면 지면 위 2.3–3.4 m 와 땅속을 읽으므로
    지면 위 높이(0.34 / 1.34 / 2.34 / 3.34 m)가 같도록 +1.465 m 옮긴다.
구조·질의 수·층 수·손실은 같다. 조밀 머리 DenseHead 는 토큰마다 독립이라 그대로 쓴다."""
import os
import sys

import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
for p in ("tools/teacher_v4h_navsim", "tools/teacher_v4hs2"):
    sys.path.insert(0, os.path.join(ROOT, p))
import head_v4h_navsim as HN  # noqa: E402
import head_v4hs2 as M  # noqa: E402

LAYER = M.LAYER                                  # 20
CAM_ORDER, CLASSES, N_TOK = HN.CAM_ORDER, HN.CLASSES, HN.N_TOK
GH, GW = M.GH, M.GW
GROUND_NUSC, GROUND_NAV = -1.84, -0.375
HEIGHTS = tuple(round(h + GROUND_NAV - GROUND_NUSC, 3) for h in M.HEIGHTS)   # (-0.035, 0.965, 1.965, 2.965)
cam_rays = HN.cam_rays


def proj_mats(calib):
    """head_v4hs2.proj_mats 와 같은 식, NAVSIM 3 캠·1920×1080 → (3, 3, 4) float32."""
    S = np.diag([GW / HN.SRC_W, GH / HN.SRC_H, 1.0])
    out = []
    for c in CAM_ORDER:
        R, t, K = [np.asarray(x, np.float64) for x in calib[c]]
        out.append(S @ K @ np.concatenate([R.T, (-R.T @ t)[:, None]], 1))
    return np.stack(out, 0).astype(np.float32)


class RegHead3D2Nav(M.RegHead3D2):
    def __init__(self, d_in=1536, d=256, nh=8, ff=1024, n_layers=6, n_q=300, n_cls=len(CLASSES), seed=0):
        super().__init__(d_in=d_in, d=d, nh=nh, ff=ff, n_layers=n_layers, n_q=n_q, n_cls=n_cls, seed=seed)
        self.cam = nn.Embedding(len(CAM_ORDER), d)                    # 6 → 3
        for L in self.layers:
            for ps in (L.ps, L.ps_prev):
                ps.hz.copy_(torch.tensor(HEIGHTS))

    def to_grid(self, feats, prev=False):
        x = self.inp(feats.float()).view(feats.shape[0], len(CAM_ORDER), GH, GW, self.d) + self.cam.weight[None, :, None, None]
        if prev:
            x = x + self.frame
        return x.permute(0, 1, 4, 2, 3).contiguous()


def frame_feats(hidden, input_ids, image_token_id, n_frames=2):
    """hidden (B, L, D) → (현재 (B, 1536, D), 이전 (B, 1536, D)). prev_first: 앞 3 장 = t−1.0 s, 뒤 3 장 = t."""
    cur, prev = [], []
    for b in range(hidden.shape[0]):
        pos = (input_ids[b] == image_token_id).nonzero(as_tuple=True)[0]
        if len(pos) != N_TOK * n_frames:
            raise ValueError(f"영상 토큰 {len(pos)} != {N_TOK * n_frames}")
        cur.append(hidden[b, pos[-N_TOK:]]); prev.append(hidden[b, pos[:N_TOK]])
    return torch.stack(cur, 0), torch.stack(prev, 0)
