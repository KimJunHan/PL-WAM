# 수정(2026-12-14): 교사 v4HS2 복구 — 새 파일(원본 미백업). 논문 "학습 안정화"·추가 등록 4(고정 분모 N̄, β-NLL β = 0.5) 기준 재작성.
"""최종 v4HS2 손실 set_loss_v4hs2b.

(1) 고정 분모: 표본마다 그 표본 물체 수로 나누면 물체 1–2 개 표본의 물체가 물체 40 개 표본보다 수십 배 큰 기울기를 낸다.
    → 학습 전에 fold 학습 분할에서만 구한 표본당 평균 정답 수 N̄(머리), N̄_L(LiDAR 물체), N̄_R(레이더 물체)에 묶음 크기 B 를 곱해 나눈다.
    논문 값(fold A / B): N̄ 23.75 / 24.70, N̄_L 13.98 / 14.72, N̄_R 10.70 / 10.39. targets_v4hs2.py --denoms 가 같은 값을 다시 계산해
    denoms_fold{A,B}.json 에 쓰고, load_denoms 는 그 파일을 읽는다(파일 없으면 논문 값 — 다르면 경고).
(2) β-NLL(Seitzer et al. 2022): 로그 거리·속도 Laplace NLL 에 물체마다 sg(b^β), β = 0.5.
물체 센서 항(LiDAR·레이더)에는 β 를 쓰지 않는다(L1 항이라 척도 없음)."""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import loss_v4hs2 as L2  # noqa: E402

BETA = 0.5   # 논문 첫 설정. 수정(2026-12-14): 동적 오차 — 학습 진입점(train_head_v4hs2·train_sft_v4hs2b)의 --beta_nll 기본은 1.0
PAPER_DENOMS = {"A": dict(gt=23.75, L=13.98, R=10.70), "B": dict(gt=24.70, L=14.72, R=10.39)}


def load_denoms(fold, tgt_dir=None):
    if fold not in PAPER_DENOMS:
        raise ValueError(f"fold {fold}: A 또는 B")
    p = os.path.join(tgt_dir or "", f"denoms_fold{fold}.json")
    if tgt_dir and os.path.exists(p):
        d = json.load(open(p))
        d = {k: float(d[k]) for k in ("gt", "L", "R")}
        ref = PAPER_DENOMS[fold]
        off = {k: (d[k], ref[k]) for k in d if abs(d[k] - ref[k]) > 0.01}
        if off:
            print(f"[v4HS2b] 경고: 다시 계산한 분모가 논문 값과 다르다 {off} — 데이터·fold 분할 확인", flush=True)
        return d
    return dict(PAPER_DENOMS[fold])


def set_loss_v4hs2b(outs, gts, objs, denoms, beta=BETA):
    """denoms = load_denoms(fold): 표본당 평균. 묶음 크기 B 를 곱해 분모로 쓴다."""
    B = len(gts)
    den = {k: denoms[k] * B for k in ("gt", "L", "R")}
    return L2.set_loss_core(outs, gts, objs, den, beta=beta)


def set_loss_pretrain(outs, gts, objs, denoms, beta=BETA):
    """헤드 사전 학습용: 머리 손실 + 0.5 레이더 물체 항 + 1.0 LiDAR 물체 항(논문 '헤드 사전 학습')."""
    tot, parts, sens = set_loss_v4hs2b(outs, gts, objs, denoms, beta)
    return tot + L2.obj_total(sens), parts, sens
