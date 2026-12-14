# 수정(2026-12-14): 교사 v4HS2 복구 — 새 파일(원본 미백업). 논문 "헤드 사전 학습" 기준 재작성.
"""v4HS2 회귀 머리 사전 학습(설계 결함 1 의 수정: v4HS 머리는 공동 SFT 816 갱신 안에서 처음부터 배워 앵커 점수만 고르고 영상을 읽지 못했다).

입력  = 고정 v4HS 캐시(laq_cache_v4hs/context, 층 20)의 현재 프레임 영상 토큰 3,072 개(앞 3,072 행; _meta 의 layer·L 을 검사).
표본  = fold 의 학습 표본(fold_select: fold A 13,055 / B 13,064), 보류 = fold 보류 장면.
학습  = 묶음 32, 12,000 갱신, AdamW lr 2e-4, wd 0.01, 예열 500 갱신 뒤 코사인, 기울기 노름 1.0 자르기, fp32.
손실  = 머리 손실 + 0.5·레이더 물체 항 + 1.0·LiDAR 물체 항(loss_v4hs2b.set_loss_pretrain; --loss batch 면 묶음 분모·β 0).
이전 프레임 분기는 끈다(feats_prev = None). 1,000 갱신마다 보류 손실을 재고 가장 낮은 가중치를 best.pt 로 — 공동 SFT 머리 초기값
(train_sft_v4hs2b.py --head_init).
주의: v4HS 캐시는 2-fold 교차 배정(교사 A 가 B 쪽 장면 처리)이다. 그래서 fold X 학습 표본의 캐시 특징은 다른 fold 교사가 만든 것이다
(캐시 _index 의 teacher 를 로그에 남긴다). 원본 스크립트가 같은 fold 교사로 특징을 다시 뽑았는지는 백업이 없어 확인하지 못했다.
사용: CUDA_VISIBLE_DEVICES=0 python tools/teacher_v4hs2/train_head_v4hs2.py --fold A --cache <laq_cache_v4hs> --out <dir>"""
import argparse
import glob
import json
import math
import os
import pickle
import random
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
for p in ("tools/vla_teacher", "tools/teacher_v4h"):
    sys.path.insert(0, os.path.join(ROOT, p))
sys.path.insert(0, HERE)
import head_v4hs2 as M  # noqa: E402
import loss_v4hs2 as L2  # noqa: E402
import loss_v4hs2b as LB  # noqa: E402
import sft_v4hs2 as S2  # noqa: E402

H = M.H


def cache_index(cache):
    """token → 특징을 만든 교사. v4HS 캐시는 _index/*.jsonl, 출발 모델 특징(extract_feats_v4hs2)은 파일 목록과 _meta 의 fold."""
    if not os.path.isdir(os.path.join(cache, "_index")):   # 수정(2026-12-14): 출발 모델 특징
        fold = json.load(open(os.path.join(cache, "context", "_meta.json")))["fold"]
        return {os.path.basename(f)[:-3]: fold for f in glob.glob(os.path.join(cache, "context", "*.pt"))}
    out = {}
    for f in glob.glob(os.path.join(cache, "_index", "*.jsonl")):
        for line in open(f):
            e = json.loads(line)
            if e.get("layout_ok"):
                out[e["token"]] = e["teacher"]
    return out


class CacheDS:
    def __init__(self, toks, cache, head_gt, obj, meta):
        self.toks, self.cache, self.gt, self.obj, self.meta = toks, cache, head_gt, obj, meta

    def __len__(self):
        return len(self.toks)

    def __getitem__(self, i):
        import torch
        t = self.toks[i]
        d = torch.load(os.path.join(self.cache, "context", f"{t}.pt"), map_location="cpu", weights_only=True)
        x = d["hidden"][:M.N_TOK].float()
        g = {k: v for k, v in self.gt[t].items() if k not in ("calib", "scene")}
        return dict(feats=x, P=torch.from_numpy(M.proj_mats(self.meta[t]["calib"])), gt=g,
                    obj={k: self.obj[t][k] for k in ("r_L_near", "vr_radar")})


def collate(items):
    import torch
    return dict(feats=torch.stack([x["feats"] for x in items]), P=torch.stack([x["P"] for x in items]),
                gt=[x["gt"] for x in items], obj=[x["obj"] for x in items])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", choices=["A", "B"], required=True)
    ap.add_argument("--cache", required=True, help="v4HS 캐시 루트(context/, _index/)")
    ap.add_argument("--tgt_dir", default=S2.TGT_DIR)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--eval_every", type=int, default=1000)
    ap.add_argument("--loss", choices=["b", "batch"], default="b", help="b = 고정 분모·β-NLL(최종), batch = 묶음 분모·β 0(첫 판)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_samples", type=int, default=0, help="스모크 전용")
    # 수정(2026-12-14): 동적 오차 — β-NLL β(논문 0.5 → 1.0: 거리·속도 Laplace NLL 의 평균 기울기가 b 에 무관한 L1 과 같아져
    #   불확실성(b)이 큰 이동 물체가 덜 배우지 않는다; b 의 최적점 b = E|오차| 는 그대로)와 이동 물체 속력 가중(loss_v4hs2.DYN).
    ap.add_argument("--beta_nll", type=float, default=1.0, help="수정(2026-12-14): 동적 오차 — 0.5 = 논문 첫 설정")
    ap.add_argument("--dyn_weight", choices=["on", "off"], default="on", help="수정(2026-12-14): 동적 오차 — 이동 물체 속력 가중")
    ap.add_argument("--dyn_s0", type=float, default=2.0)
    ap.add_argument("--dyn_cap", type=float, default=2.0)
    a = ap.parse_args()
    import torch
    import sft_common as S
    from torch.utils.data import DataLoader
    from transformers import get_cosine_schedule_with_warmup
    torch.manual_seed(a.seed); random.seed(a.seed); np.random.seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    dev = torch.device("cuda")
    cm = json.load(open(os.path.join(a.cache, "context", "_meta.json")))
    if cm.get("layer") != M.LAYER or cm.get("teacher_version") not in ("v4HS", "start_for_v4HS2"):
        raise SystemExit(f"캐시 context: layer {cm.get('layer')} (필요 {M.LAYER}), teacher_version {cm.get('teacher_version')}")
    if cm.get("teacher_version") == "start_for_v4HS2" and cm.get("fold") != a.fold:   # 수정(2026-12-14): 출발 모델 특징은 fold 별
        raise SystemExit(f"특징 fold {cm.get('fold')} != --fold {a.fold}")
    head_gt = pickle.load(open(os.path.join(ROOT, "data/vla_teacher/v4h/head_gt_train.pkl"), "rb"))     # 프로젝트 자체 생성(신뢰 출처)
    obj = pickle.load(open(os.path.join(a.tgt_dir, "obj_train.pkl"), "rb"))                               # targets_v4hs2 산출(신뢰 출처)
    meta = pickle.load(open(os.path.join(a.tgt_dir, "frame_meta_train.pkl"), "rb"))                       # targets_v4hs2 --meta 산출
    idx = cache_index(a.cache)
    recs = [dict(token=t, scene_token=g["scene"]) for t, g in head_gt.items()]
    tr, ho, *_ = S.fold_select(recs, a.fold, os.path.join(ROOT, S.FOLD_FILE))
    tr = [r["token"] for r in tr if r["token"] in idx]; ho = [r["token"] for r in ho if r["token"] in idx]
    if a.max_samples:
        tr, ho = tr[:a.max_samples], ho[:max(a.max_samples // 4, 1)]
    teachers = {k: sum(idx[t] == k for t in tr) for k in ("A", "B")}
    print(f"[v4HS2 head] fold {a.fold} 학습 {len(tr)} 보류 {len(ho)} | 캐시 교사 {teachers}", flush=True)
    denoms = LB.load_denoms(a.fold, a.tgt_dir)
    dynw = L2.set_dyn_weight(a.dyn_weight == "on" and a.loss == "b", a.dyn_s0, a.dyn_cap)   # 수정(2026-12-14): 동적 오차
    print(f"[v4HS2 head] β={a.beta_nll if a.loss == 'b' else 0.0} 이동 물체 가중 {dynw}", flush=True)
    lossf = (lambda o, g, ob: LB.set_loss_pretrain(o, g, ob, denoms, beta=a.beta_nll)) if a.loss == "b" else \
        (lambda o, g, ob: (lambda r: (r[0] + L2.obj_total(r[2]), r[1], r[2]))(L2.set_loss_v4hs2(o, g, ob)))
    head = M.RegHead3D2(seed=a.seed).to(dev).float()
    opt = torch.optim.AdamW(head.parameters(), lr=a.lr, weight_decay=a.wd)
    sch = get_cosine_schedule_with_warmup(opt, a.warmup, a.steps)
    g = torch.Generator(); g.manual_seed(a.seed)
    dl = DataLoader(CacheDS(tr, a.cache, head_gt, obj, meta), batch_size=a.batch, shuffle=True, drop_last=True, generator=g,
                    num_workers=a.workers, collate_fn=collate, persistent_workers=a.workers > 0)
    dl_h = DataLoader(CacheDS(ho, a.cache, head_gt, obj, meta), batch_size=a.batch, num_workers=a.workers, collate_fn=collate)
    os.makedirs(a.out, exist_ok=True)
    json.dump(dict(vars(a), denoms=denoms, dyn_weight_cfg=dynw, n_train=len(tr), n_holdout=len(ho), cache_teachers=teachers, n_params=M.n_params(head)),
              open(os.path.join(a.out, "config.json"), "w"), indent=1)
    log = open(os.path.join(a.out, "log.jsonl"), "a")

    def run(b):
        x = b["feats"].to(dev, non_blocking=True); P = b["P"].to(dev)
        gts = [H.gt_to_device(q, dev) for q in b["gt"]]
        objs = [{k: torch.as_tensor(v, device=dev, dtype=torch.float32) for k, v in o.items()} for o in b["obj"]]
        return lossf(head(x, P), gts, objs)

    @torch.no_grad()
    def evaluate():
        head.eval(); s, n = 0.0, 0
        dacc = {k: 0.0 for k in L2.DYN_KEYS}   # 수정(2026-12-14): 동적 오차 — 보류 집합 정지/이동/빠름 오차
        for b in dl_h:
            loss, parts, _ = run(b); s += float(loss) * len(b["gt"]); n += len(b["gt"])
            for k in dacc:
                dacc[k] += parts["_dyn"][k]
        head.train()
        return s / max(n, 1), L2.dyn_summary(dacc)

    best, step, t0 = math.inf, 0, time.time()
    head.train()
    while step < a.steps:
        for b in dl:
            loss, parts, sens = run(b)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"step {step}: 손실 비유한 — 원인 진단 필요")
            opt.zero_grad(set_to_none=True); loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(head.parameters(), a.clip)
            opt.step(); sch.step(); step += 1
            dyn_b = parts.pop("_dyn")   # 수정(2026-12-14): 동적 오차 — 묶음 기록(평균)
            if step % 50 == 0:
                rec = dict(step=step, loss=float(loss), gnorm=float(gn), lr=sch.get_last_lr()[0], **parts,
                           dyn={k: (round(v, 3) if isinstance(v, float) else v) for k, v in L2.dyn_summary(dyn_b).items()},
                           **{k: float(v) for k, v in sens.items()}, s_per_step=(time.time() - t0) / step)
                log.write(json.dumps(rec) + "\n"); log.flush()
                print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()}), flush=True)
            if step % a.eval_every == 0 or step == a.steps:
                ev, ev_dyn = evaluate()   # 수정(2026-12-14): 동적 오차 — 선택은 종전대로 보류 손실, 동적 오차는 기록
                log.write(json.dumps(dict(step=step, holdout=ev, holdout_dyn=ev_dyn)) + "\n"); log.flush()
                print(f"[holdout] step {step} {ev:.4f} (best {best:.4f}) dyn {json.dumps(ev_dyn)}", flush=True)
                if ev < best:
                    best = ev
                    torch.save(head.state_dict(), os.path.join(a.out, "best.pt.tmp")); os.replace(os.path.join(a.out, "best.pt.tmp"), os.path.join(a.out, "best.pt"))
                    json.dump(dict(step=step, holdout=ev, holdout_dyn=ev_dyn), open(os.path.join(a.out, "best.json"), "w"))
            if step >= a.steps:
                break
    torch.save(head.state_dict(), os.path.join(a.out, "final.pt"))
    print("DONE best", best, flush=True)


if __name__ == "__main__":
    main()
