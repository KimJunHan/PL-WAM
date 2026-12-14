# 수정(2026-12-14): 교사 v4HS2 복구 — 새 파일. 옛 서버(kimjunhan-hipad-ws) 원본이 백업되지 않아 학위논문 main.tex
#   §"최종 기하정보 언어 모델 v4HS2" 서술을 기준으로 다시 작성했다. 하위 머리·짝·복호는 v4H(head_v4h, 무수정 import)와 같다.
"""v4HS2 3차원 회귀 머리(6.56 M)와 조밀 머리(0.56 M).

v4HS(head_v4h.RegHead3D) 대비 바뀐 점(논문 v4HS 설계 결함 1·5 의 수정):
  * 입력 층 18 → 20(층 선택 탐침 결과, LAYER).
  * 교차 어텐션 + 광선 위치 부호화 → 투영 표집. 질의마다 조감도 참조점 (x, y) 위 네 높이(−1.5, −0.5, 0.5, 1.5 m)의 3차원 점을
    보정값으로 6 카메라 16×32 특징 격자에 투영, 쌍선형 보간으로 읽어 보이는 카메라끼리 평균하고 질의가 낸 높이 가중(softmax 4)으로 합한다.
    보정값이 위치를 직접 주므로 영상 토큰에 광선 부호화를 더하지 않는다. 키 = 선형 사영 + 학습 카메라 임베딩.
  * 이전 프레임(t−1.0 s) 분기: 같은 3차원 점을 자차 운동 보정 보정값(이전 프레임 카메라 → 현재 라이다 좌표, targets_v4hs2.prev_calib)으로
    이전 프레임 격자에 투영해 읽고, 학습 프레임 표식을 더한 격자에서 읽은 값에 tanh(g)(g 는 0 에서 시작, 층마다 하나)를 곱해 더한다.
  * DETR 형 6 계층(질의 300, 폭 256, 헤드 8, FFN 1,024): 자기 어텐션 → 투영 표집 → FFN.
조밀 머리 DenseHead = v4HS TokHead 와 같은 구조(정규화·사영 + 광선 푸리에 → 2 층 MLP, 출력 32 + 6). 20 층 특징을 읽으므로 새로 초기화.
모든 계산 fp32."""
import math
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
for p in ("tools/teacher_v4h", "tools/teacher_v4hs"):
    sys.path.insert(0, os.path.join(ROOT, p))
import head_v4h as H  # noqa: E402

LAYER = 20
HEIGHTS = (-1.5, -0.5, 0.5, 1.5)
CAM_ORDER = H.CAM_ORDER
GH, GW = H.GRID_H, H.GRID_W
N_TOK = H.N_TOK
NB = 32


def proj_mats(calib):
    """calib {cam: (R s2l, t s2l, K)}(원본 1600×900 화소) → (6, 3, 4) float32: 라이다 점 → (u·z, v·z, z), u·v 는 16×32 격자 칸 단위."""
    S = np.diag([GW / H.SRC_W, GH / H.SRC_H, 1.0])
    out = []
    for c in CAM_ORDER:
        R, t, K = [np.asarray(x, np.float64) for x in calib[c]]
        Rt = np.concatenate([R.T, (-R.T @ t)[:, None]], 1)       # p_cam = Rᵀ (p − t)
        out.append(S @ K @ Rt)
    return np.stack(out, 0).astype(np.float32)


class ProjSample(nn.Module):
    """참조점 위 네 높이 점을 6 카메라 격자에 투영해 읽는다. 반환 (B, Q, d)."""

    def __init__(self, d):
        super().__init__()
        self.hw = nn.Linear(d, len(HEIGHTS))
        self.out = nn.Linear(d, d)
        self.register_buffer("hz", torch.tensor(HEIGHTS), persistent=False)

    def read(self, grid, P, xy):
        """grid (B, 6, d, GH, GW), P (B, 6, 3, 4), xy (B, Q, 2) m → (B, Q, Z, d), 보이는 카메라 평균(어느 카메라에도 안 보이면 0)."""
        B, C, d = grid.shape[:3]
        Q, Z = xy.shape[1], len(HEIGHTS)
        pts = torch.cat([xy[:, :, None].expand(B, Q, Z, 2), self.hz.view(1, 1, Z, 1).expand(B, Q, Z, 1),
                         xy.new_ones(B, Q, Z, 1)], -1).view(B, 1, Q * Z, 4)
        uvz = torch.einsum("bcij,bcnj->bcni", P, pts.expand(B, C, Q * Z, 4))
        z = uvz[..., 2]
        u = uvz[..., 0] / z.clamp_min(1e-3); v = uvz[..., 1] / z.clamp_min(1e-3)
        vis = (z > 0.5) & (u >= 0) & (u <= GW) & (v >= 0) & (v <= GH)
        g = torch.stack([u / GW * 2 - 1, v / GH * 2 - 1], -1).view(B * C, 1, Q * Z, 2)
        s = F.grid_sample(grid.reshape(B * C, d, GH, GW), g.clamp(-2, 2), mode="bilinear", align_corners=False)
        s = s.view(B, C, d, Q * Z).permute(0, 1, 3, 2)              # (B, C, QZ, d)
        w = vis.float().unsqueeze(-1)
        m = (s * w).sum(1) / w.sum(1).clamp_min(1.0)
        return m.view(B, Q, Z, d)

    def forward(self, q, xy, grid, P):
        hwt = self.hw(q).softmax(-1)                                  # (B, Q, Z)
        return self.out((self.read(grid, P, xy) * hwt.unsqueeze(-1)).sum(2))


class Layer2(nn.Module):
    def __init__(self, d, nh, ff, drop=0.0):
        super().__init__()
        self.sa = nn.MultiheadAttention(d, nh, dropout=drop, batch_first=True)
        self.ps = ProjSample(d)
        self.ps_prev = ProjSample(d)
        self.g_prev = nn.Parameter(torch.zeros(()))                   # tanh(0) = 0. 수정(2026-12-14): 공동 학습 시작 때 --g_prev_init(기본 0.1)으로 연다(train_sft_v4hs2b)
        self.ff = nn.Sequential(nn.Linear(d, ff), nn.ReLU(inplace=True), nn.Linear(ff, d))
        self.n1, self.n2, self.n3 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)

    def forward(self, q, qpos, xy, grid, P, grid_p=None, P_p=None, xy_p=None):
        # 수정(2026-12-14): 이동 물체 거리 오차 — 이전 프레임은 물체가 dt 초 전에 있던 자리(xy_p = xy − v̂·dt)에서 읽는다.
        #   종전에는 현재 자리 xy 를 그대로 써서, 1 초에 자기 크기보다 멀리 가는 이동 물체는 이전 프레임에서 배경을 읽었다. xy_p=None 이면 종전과 같다.
        x = q + qpos
        q = self.n1(q + self.sa(x, x, q, need_weights=False)[0])
        r = self.ps(q + qpos, xy, grid, P)
        if grid_p is not None:
            r = r + torch.tanh(self.g_prev) * self.ps_prev(q + qpos, xy if xy_p is None else xy_p, grid_p, P_p)
        q = self.n2(q + r)
        return self.n3(q + self.ff(q))


class RegHead3D2(nn.Module):
    """출력 형식은 head_v4h.RegHead3D 와 같다(logits, xy, z, size, yaw, dist, speed, disp, q) → H.match·H.decode 를 그대로 쓴다."""

    def __init__(self, d_in=1536, d=256, nh=8, ff=1024, n_layers=6, n_q=300, n_cls=10, seed=0):
        super().__init__()
        self.n_q, self.n_cls = n_q, n_cls
        self.inp = nn.Sequential(nn.LayerNorm(d_in), nn.Linear(d_in, d))
        self.cam = nn.Embedding(len(CAM_ORDER), d)
        self.frame = nn.Parameter(torch.zeros(d))                     # 이전 프레임 표식
        self.qfeat = nn.Embedding(n_q, d)
        g = torch.Generator().manual_seed(seed)
        r = torch.sqrt(torch.rand(n_q, generator=g)) * 0.95; a = torch.rand(n_q, generator=g) * 2 * math.pi
        ref = torch.stack([r * a.cos(), r * a.sin()], 1)
        self.ref0 = nn.Parameter(torch.atanh(ref.clamp(-0.99, 0.99)))
        self.qpe = H.mlp(2 * 17, d, d)
        self.layers = nn.ModuleList([Layer2(d, nh, ff) for _ in range(n_layers)])
        self.h_cls = H.mlp(d, d, n_cls)
        self.h_ctr = H.mlp(d, d, 3)
        self.h_size = H.mlp(d, d, 3)
        self.h_yaw = H.mlp(d, d, 2)
        self.h_dist = H.mlp(d, d, 4)        # log r_c, log r_near, log b_c, log b_near
        self.h_speed = H.mlp(d, d, 8)       # vx vy |v| v_rad + log b ×4
        self.h_disp = H.mlp(d, d, 6)
        nn.init.constant_(self.h_cls[-1].bias, -math.log((1 - 0.01) / 0.01))
        nn.init.zeros_(self.h_ctr[-1].weight); nn.init.zeros_(self.h_ctr[-1].bias)
        self.d = d

    def to_grid(self, feats, prev=False):
        B = feats.shape[0]
        x = self.inp(feats.float()).view(B, len(CAM_ORDER), GH, GW, self.d) + self.cam.weight[None, :, None, None]
        if prev:
            x = x + self.frame
        return x.permute(0, 1, 4, 2, 3).contiguous()                  # (B, 6, d, GH, GW)

    V_MAX = 30.0   # 수정(2026-12-14): 이전 프레임 표집 위치 이동에 쓰는 속도 추정의 상한(m/s) — 학습 초기 큰 출력이 표집점을 멀리 보내지 않게

    def forward(self, feats, P, feats_prev=None, P_prev=None, dt_prev=None):
        """feats (B, 3072, 1536) 현재 프레임 20 층 영상 토큰, P (B, 6, 3, 4) proj_mats. 이전 프레임은 둘 다 주거나 둘 다 None(사전 학습)."""
        if (feats_prev is None) != (P_prev is None):
            raise ValueError("feats_prev 와 P_prev 는 함께 주어야 한다")
        if feats_prev is not None and (dt_prev is None or tuple(dt_prev.shape) != (feats.shape[0],)):  # 수정(2026-12-14): 검토 — 학습과 다른 표집을 조용히 쓰지 않게
            raise ValueError("이전 프레임이 있으면 dt_prev (B,) 초 단위가 필수다(학습과 같은 표집점 이동)")
        B = feats.shape[0]
        grid = self.to_grid(feats)
        grid_p = self.to_grid(feats_prev, prev=True) if feats_prev is not None else None
        q = self.qfeat.weight[None].expand(B, -1, -1)
        ref = torch.tanh(self.ref0)[None].expand(B, -1, -1)
        outs = []
        # 수정(2026-12-14): 앞 층의 속도 출력(vx, vy; 현재 라이다 좌표 m/s, detach)으로 이전 프레임 표집점을 옮긴다(Sparse4D 의 앵커 운동 보정과 같은 방식).
        #   첫 층은 v̂=0(종전과 같음). dt_prev (B,) 는 실제 과거 간격(초; 과거 없음 = 0). 새 파라미터가 없어 사전 학습 머리를 그대로 적재한다.
        v_hat = torch.zeros(B, self.n_q, 2, device=feats.device)
        for L in self.layers:
            xy_m = ref * H.R_MAX
            xy_p = None if (grid_p is None or dt_prev is None) else xy_m - v_hat * dt_prev.to(xy_m).view(B, 1, 1)
            q = L(q, self.qpe(H.fourier(ref)), xy_m, grid, P.float(), grid_p, None if P_prev is None else P_prev.float(), xy_p)
            c = self.h_ctr(q)
            xy = torch.tanh(torch.atanh(ref.clamp(-0.999, 0.999)) + c[..., :2])
            outs.append(dict(logits=self.h_cls(q), xy=xy * H.R_MAX, z=c[..., 2], size=self.h_size(q), yaw=self.h_yaw(q),
                             dist=self.h_dist(q), speed=self.h_speed(q), disp=self.h_disp(q), q=q))
            ref = xy.detach()
            v = outs[-1]["speed"][..., :2].detach()   # 수정(2026-12-14): 검토 — 성분별이 아니라 크기로 V_MAX 제한
            v_hat = v * (self.V_MAX / v.norm(dim=-1, keepdim=True).clamp_min(self.V_MAX))
        return outs


class DenseHead(nn.Module):
    """토큰마다 독립: 깊이 칸 로짓 32, log 중앙값 깊이(μ, log b), log 최소 깊이(μ, log b), 시선 속도(μ, log b). 학습 전용(캐시·추론에서 실행 안 함)."""

    def __init__(self, d_in=1536, d=256, nb=NB):
        super().__init__()
        self.inp = nn.Sequential(nn.LayerNorm(d_in), nn.Linear(d_in, d))
        self.kpe = H.mlp(6 * 17, d, d)
        self.body = nn.Sequential(nn.GELU(), nn.Linear(d, d), nn.GELU())
        self.out = nn.Linear(d, nb + 6)
        self.nb = nb

    def forward(self, feats, rays):
        x = self.inp(feats.float()) + self.kpe(H.fourier(rays.float()))
        y = self.out(self.body(x))
        nb = self.nb
        return dict(logits=y[..., :nb], dmed=y[..., nb:nb + 2], dmin=y[..., nb + 2:nb + 4], vr=y[..., nb + 4:nb + 6])


def frame_feats(hidden, input_ids, image_token_id, n_frames=2):
    """hidden (B, L, D) → (현재 (B, 3072, D), 이전 (B, 3072, D)). prev_first 순서: 영상 토큰 앞 3,072 = t−1.0 s, 뒤 3,072 = t."""
    cur, prev = [], []
    for b in range(hidden.shape[0]):
        pos = (input_ids[b] == image_token_id).nonzero(as_tuple=True)[0]
        if len(pos) != N_TOK * n_frames:
            raise ValueError(f"영상 토큰 {len(pos)} != {N_TOK * n_frames}")
        cur.append(hidden[b, pos[-N_TOK:]]); prev.append(hidden[b, pos[:N_TOK]])
    return torch.stack(cur, 0), torch.stack(prev, 0)


def n_params(m):
    return sum(p.numel() for p in m.parameters())
