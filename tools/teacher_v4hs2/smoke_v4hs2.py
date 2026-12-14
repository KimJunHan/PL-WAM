# 수정(2026-12-14): 교사 v4HS2 복구 — 새 파일. 사용: CUDA_VISIBLE_DEVICES=0 python tools/teacher_v4hs2/smoke_v4hs2.py
"""v4HS2 부품 스모크(가짜 텐서): 투영·r_box·β-NLL·머리/조밀 머리 순전파·역전파·손실·EMA·prev_calib 항등."""
import math
import sys

import numpy as np
import torch

import os
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, R + "/teacher_v4hs2"); sys.path.insert(0, R + "/teacher_v4")
import head_v4hs2 as M
import loss_v4hs2 as L2
import loss_v4hs2b as LB
import sft_v4hs2 as S2
import sft_v4hs2b as S2B
import targets_v4hs2 as TG
from geom_v4 import surface_range

torch.manual_seed(0); np.random.seed(0)
dev = os.environ.get("SMOKE_DEV", "cuda")  # 수정(2026-12-14): 동적 오차 — CPU 스모크(SMOKE_DEV=cpu) 허용
ok = lambda c, m: print(("PASS " if c else "FAIL ") + m) or (c or sys.exit(1))

# 1) 가짜 보정값: 카메라 6 대가 라이다 원점에서 60° 간격으로 바깥을 본다(nuScenes 비슷한 K)
K = np.array([[1266.0, 0, 800], [0, 1266.0, 450], [0, 0, 1]])
calib = {}
for i, c in enumerate(M.CAM_ORDER):
    yaw = [0, 55, -55, 110, 180, -110][i] * math.pi / 180
    fwd = np.array([math.cos(yaw), math.sin(yaw), 0]); left = np.array([-math.sin(yaw), math.cos(yaw), 0]); up = np.array([0, 0, 1.0])
    Rs2l = np.stack([-left, -up, fwd], 1)      # 카메라 x=오른쪽, y=아래, z=앞 → 라이다
    calib[c] = (Rs2l.astype(np.float32), np.array([0.0, 0, 1.5], np.float32), K.astype(np.float32))
P = M.proj_mats(calib)
p = np.array([20.0, 0.0, 1.5, 1.0])            # 전방 20 m, 카메라 높이 → CAM_FRONT 영상 중앙
uvz = P[0] @ p
ok(abs(uvz[0] / uvz[2] - 16) < 1e-3 and abs(uvz[1] / uvz[2] - 8) < 1e-3, f"투영: 전방 점 → 격자 중앙 (u,v)=({uvz[0]/uvz[2]:.3f},{uvz[1]/uvz[2]:.3f})")

# 2) 투영 표집이 맞는 칸을 읽는가: CAM_FRONT 격자 (8,16) 근처에 큰 값, 나머지 0
ps = M.ProjSample(4).to(dev)
grid = torch.zeros(1, 6, 4, 16, 32, device=dev); grid[0, 0, :, 7:9, 15:17] = 1.0
r = ps.read(grid, torch.from_numpy(P)[None].to(dev), torch.tensor([[[20.0, 0.0]]], device=dev))
ok(float(r[0, 0, 3].mean()) > 0.5 and float(r[0, 0, 0].mean()) < 1e-6, f"투영 표집: 카메라 높이(1.5 m) 점은 표시 칸 값 {float(r[0,0,3].mean()):.3f}, 3 m 아래(−1.5 m) 점은 {float(r[0,0,0].mean()):.3f}")
r2 = ps.read(grid, torch.from_numpy(P)[None].to(dev), torch.tensor([[[-20.0, 0.0]]], device=dev))
ok(float(r2.abs().max()) < 1e-6, "투영 표집: 뒤쪽 점은 CAM_FRONT 값을 읽지 않음")

# 3) r_box = geom_v4.surface_range
xy = torch.tensor([[10.0, 3.0], [-5.0, 0.2], [0.3, 0.1]]); sz = torch.tensor([[4.0, 2.0, 1.5], [2.0, 1.0, 1.0], [3.0, 3.0, 1.0]]).log()
th = torch.tensor([0.3, -1.2, 0.0]); sc = torch.stack([th.sin(), th.cos()], 1)
rb = L2.r_box(xy, sz, sc)
ref = [surface_range([float(xy[i, 0]), float(xy[i, 1]), 0, float(sz[i, 0].exp()), float(sz[i, 1].exp()), 0, float(th[i])]) for i in range(3)]
ok(np.allclose(rb.numpy(), ref, atol=2e-3), f"r_box {rb.numpy().round(3)} == surface_range {np.round(ref, 3)}")

# 4) β-NLL: β=0 이면 v4H 와 같고, β>0 이면 값은 sg(b^β) 배
import head_v4h as H
mu, lb, y = torch.randn(5), torch.randn(5), torch.randn(5)
ok(torch.allclose(L2.laplace_nll_beta(mu, lb, y, 0.0), H.laplace_nll(mu, lb, y)), "β=0 → head_v4h.laplace_nll")
ok(torch.allclose(L2.laplace_nll_beta(mu, lb, y, 0.5), H.laplace_nll(mu, lb, y) * torch.exp(0.5 * lb.clamp(-5, 5))), "β=0.5 → × b^0.5")

# 5) 머리·조밀 머리 순전파/역전파 + 손실(묶음 2, 정답 3·0 개)
head = M.RegHead3D2().to(dev); dense = M.DenseHead().to(dev)
B = 2
feats = torch.randn(B, 3072, 1536, device=dev); featp = torch.randn(B, 3072, 1536, device=dev)
Pt = torch.from_numpy(P)[None].expand(B, -1, -1, -1).to(dev)
outs = head(feats, Pt, featp, Pt, torch.ones(B, device=dev))  # 수정(2026-12-14): 이전 프레임 표집점 v̂·dt 이동 경로
with torch.no_grad():  # 수정(2026-12-14): dt=0 이면 표집점을 옮기지 않은 것과 같아야 한다
    for L_ in head.layers: L_.g_prev.fill_(0.1)
    _o0 = head(feats, Pt, featp, Pt, torch.zeros(B, device=dev)); _vh = head.V_MAX; head.V_MAX = 0.0
    _o1 = head(feats, Pt, featp, Pt, torch.ones(B, device=dev)); head.V_MAX = _vh
    for L_ in head.layers: L_.g_prev.fill_(0.0)
ok(all(torch.allclose(x["q"], y["q"]) for x, y in zip(_o0, _o1)), "dt=0 ≡ 표집점 이동 없음")
ok(len(outs) == 6 and outs[-1]["logits"].shape == (B, 300, 10), "머리 출력 6 층 × (B,300,10)")
def gt(n):
    box = torch.zeros(n, 7); box[:, 0] = torch.linspace(5, 30, n) if n else box[:, 0]; box[:, 3:6] = torch.tensor([4.0, 2.0, 1.6]); box[:, 6] = 0.2
    return dict(cls=torch.zeros(n, dtype=torch.long, device=dev), box=box.to(dev), vel=torch.randn(n, 2, device=dev),
                r_c=box[:, :2].norm(dim=1).to(dev), r_near=(box[:, :2].norm(dim=1) - 1).to(dev),
                disp=torch.randn(n, 3, 2, device=dev), disp_m=torch.ones(n, 3, dtype=torch.bool, device=dev))
gts = [gt(3), gt(0)]
objs = [dict(r_L_near=torch.tensor([4.0, float("nan"), 28.0], device=dev), vr_radar=torch.tensor([1.0, -0.5, float("nan")], device=dev)),
        dict(r_L_near=torch.zeros(0, device=dev), vr_radar=torch.zeros(0, device=dev))]
den = LB.load_denoms("A")
tot, parts, sens = LB.set_loss_v4hs2b(outs, gts, objs, den)
lp = LB.set_loss_pretrain(outs, gts, objs, den)[0]
ok(torch.isfinite(tot) and torch.isfinite(sens["rnear_obj"]) and torch.isfinite(sens["vr_obj"]), f"손실 유한: head {float(tot):.3f} rL {float(sens['rnear_obj']):.3f} vR {float(sens['vr_obj']):.3f}")
ok(abs(float(lp - tot - 0.5 * sens["vr_obj"] - sens["rnear_obj"])) < 1e-4, "사전 학습 손실 = 머리 + 0.5 vR + 1.0 rL")
# 수정(2026-12-14): 동적 오차 — 이동 물체 속력 가중·β=1·기록
with torch.no_grad():
    outs_d = [{k: v.detach() for k, v in o_.items()} for o_ in outs]
    gz = [dict(g_, vel=torch.zeros_like(g_["vel"])) for g_ in gts]
    L2.set_dyn_weight(False); p_off = LB.set_loss_v4hs2b(outs_d, gz, objs, den)[1]
    L2.set_dyn_weight(True, 2.0, 2.0, wbar=1.25); p_on = LB.set_loss_v4hs2b(outs_d, gz, objs, den)[1]
    ok(all(abs(p_on[k] - p_off[k] / 1.25) < 1e-4 * max(1, abs(p_off[k])) for k in L2.DYN_TERMS)
       and all(abs(p_on[k] - p_off[k]) < 1e-6 for k in ("cls", "size", "yaw", "z")),
       "가중 on·정지 물체 → 중심·거리·속도·변위 항 = 종전/w̄, 나머지 항 그대로")
    gf = [dict(g_, vel=torch.full_like(g_["vel"], 10.0)) for g_ in gts]   # |v| = 14 m/s → 1 + cap = 3
    L2.set_dyn_weight(False); pf_off = LB.set_loss_v4hs2b(outs_d, gf, objs, den)[1]
    L2.set_dyn_weight(True, 2.0, 2.0, wbar=1.25); pf_on = LB.set_loss_v4hs2b(outs_d, gf, objs, den)[1]
    ok(abs(pf_on["ctr"] - pf_off["ctr"] * 3 / 1.25) < 1e-4 * max(1, pf_off["ctr"]), "빠른 물체(14 m/s) 중심 항 × (1+cap)/w̄ = 2.4")
    dy = L2.dyn_summary(p_off["_dyn"]); dyf = L2.dyn_summary(pf_off["_dyn"])
    ok(dy["n_sta"] == 3 and dy["n_mov"] == 0 and dyf["n_fast"] == 3 and dyf["rc_fast"] is not None and dy["rc_mov"] is None,
       f"동적 기록: 정지 {dy['n_sta']} 이동 {dy['n_mov']} / 빠름 {dyf['n_fast']} rc {dyf['rc_fast']:.2f} m ctr {dyf['ctr_fast']:.2f} m v {dyf['v_fast']:.2f} m/s")
    L2.set_dyn_weight(False)
_mu = torch.randn(6, requires_grad=True); _lb = torch.randn(6) * 2; _y = torch.randn(6)
L2.laplace_nll_beta(_mu, _lb, _y, 1.0).sum().backward()
ok(torch.allclose(_mu.grad, -torch.sign(_y - _mu.detach())), "β=1 → 평균 기울기 = L1 의 부호(b 와 무관)")
_mu.grad = None; L2.laplace_nll_beta(_mu, _lb, _y, 0.5).sum().backward()
ok(torch.allclose(_mu.grad, -torch.sign(_y - _mu.detach()) * torch.exp(-0.5 * _lb.clamp(-5, 5))), "β=0.5 → 평균 기울기 ∝ b^−0.5(큰 b 덜 배움)")
L2.set_dyn_weight(True, 2.0, 2.0, wbar=1.25)
tot, parts, sens = LB.set_loss_v4hs2b(outs, gts, objs, den, beta=1.0)   # 아래 역전파는 최종 설정(가중 on, β=1)으로
ok(torch.isfinite(tot), f"가중 on·β=1 머리 손실 유한 {float(tot):.3f}")
# 조밀 머리 토큰 항
rays = torch.randn(B, 3072, 6, device=dev)
to = dense(feats, rays)
src = torch.randint(0, 4, (B, 3072), dtype=torch.uint8, device=dev)
hist = torch.rand(B, 3072, 32, device=dev); hist = hist / hist.sum(-1, keepdim=True)
tt = dict(hist=hist, dmin=torch.rand(B, 3072, device=dev) * 50 + 1, dmed=torch.rand(B, 3072, device=dev) * 50 + 2,
          da_dmin=torch.rand(B, 3072, device=dev) * 50 + 1, da_dmed=torch.rand(B, 3072, device=dev) * 50 + 2, src=src,
          vr=torch.where(torch.rand(B, 3072, device=dev) < 0.1, torch.randn(B, 3072, device=dev), torch.full((B, 3072), float("nan"), device=dev)))
tc = S2.token_terms2(to, tt)
exp_frame = tc["bin"] + tc["med"] + tc["min"] + 0.3 * (tc["da_med"] + tc["da_min"]) + 0.5 * tc["vr_tok"]
ok(torch.allclose(tc["frame"], exp_frame), f"토큰 항 frame = bin+med+min+0.3(DA)+0.5vr ({float(tc['frame']):.3f})")
ls, sp = S2.sensor_total2(tc, tc, sens)
ok(torch.allclose(ls, tc["frame"] + 0.5 * sens["vr_obj"] + sens["rnear_obj"]), "L_sens = ½Σ_f frame + 0.5 vR + rL")
(tot + ls).backward()
gp = head.layers[0].ps_prev.out.weight.grad
ok(gp is not None, "이전 프레임 분기에 기울기 경로 있음(게이트 g 를 통해)")
ok(head.layers[0].g_prev.grad is not None and float(head.layers[0].g_prev.grad.abs()) > 0, f"게이트 g 기울기 {float(head.layers[0].g_prev.grad):.2e} (0 에서 시작해도 학습됨)")
bad = [n for n, p_ in list(head.named_parameters()) + list(dense.named_parameters()) if p_.grad is not None and not torch.isfinite(p_.grad).all()]
ok(not bad, "모든 기울기 유한")

# 6) EMA
ema = S2B.EMA([("w", head.h_cls[0].weight)], 0.99)
w0 = head.h_cls[0].weight.detach().clone()
with torch.no_grad():
    head.h_cls[0].weight.add_(1.0)
ema.update()
ok(torch.allclose(ema.shadow["w"], w0 * 0.99 + (w0 + 1) * 0.01, atol=1e-6), "EMA 갱신 = 0.99·그림자 + 0.01·현재")
ema.swap(); ok(torch.allclose(head.h_cls[0].weight, w0 + 0.01, atol=1e-6), "swap → 평균 가중치"); ema.swap()
ok(torch.allclose(head.h_cls[0].weight, w0 + 1, atol=1e-6), "swap 두 번 → 원래 가중치")

# 7) prev_calib: 같은 프레임이면 보정값 그대로, 자차가 x 로 5 m 가면 이전 카메라는 현재 라이다 좌표에서 x −5
Rl = np.eye(3)
mc = dict(l2g=(Rl, np.array([105.0, 0, 0])), calib=calib); mp = dict(l2g=(Rl, np.array([100.0, 0, 0])), calib=calib)
pc_same = TG.prev_calib(mc, mc)
ok(all(np.allclose(pc_same[c][1], calib[c][1]) for c in calib), "prev_calib 항등(같은 프레임)")
pc = TG.prev_calib(mp, mc)
ok(np.allclose(pc["CAM_FRONT"][1], calib["CAM_FRONT"][1] + np.array([-5, 0, 0])), f"prev_calib 자차 운동 보정 t = {pc['CAM_FRONT'][1]}")
print("ALL PASS", f"peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB" if dev == "cuda" else "(cpu)")
