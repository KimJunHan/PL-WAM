# 신규(2026-12-15): v4HS2 NAVSIM 머리 사전 학습 입력 — nuScenes tools/teacher_v4hs2/extract_feats_v4hs2.py 와 같은 값(출발 병합 모델 20 층, fp32, SDPA math).
"""fold X 출발 모델로 fold X 학습·보류 표본의 현재 프레임 전방 3 캠 토큰 (1536, 1536) bf16 을 뽑는다(표본당 4.7 MB).
사용: CUDA_VISIBLE_DEVICES=0 python tools/teacher_v4hs2_navsim/extract_feats_navsim.py --fold A --model_fp32 results/vla_teacher/navsim_merged_foldA_qa --out <dir> [--shard k/N]"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common_run as CR  # noqa: E402

S, SN2, MN = CR.S, CR.SN2, CR.MN


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", choices=["A", "B"], required=True)
    ap.add_argument("--model_fp32", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--shard", default=None)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max_samples", type=int, default=0, help="시험 전용")
    ap.add_argument("--device", choices=["cuda", "cpu"], default="cuda", help="cpu = 시험 전용")
    a = ap.parse_args()
    dev = S.require_gpu_env(allow_cpu=a.device == "cpu")
    if dev != a.device:
        raise SystemExit(f"--device {a.device} 와 CUDA_VISIBLE_DEVICES 가 맞지 않는다")
    import torch
    CR.check_start_model(a.model_fp32, a.fold)
    items = SN2.read_fold(a.fold, "train") + SN2.read_fold(a.fold, "holdout")
    if a.shard:
        k, n = (int(x) for x in a.shard.split("/")); per = -(-len(items) // n); items = items[k * per:(k + 1) * per]
    if a.max_samples:
        items = items[:a.max_samples]
    out = Path(a.out) / "context"; out.mkdir(parents=True, exist_ok=True)
    meta = dict(layer=MN.LAYER, teacher_version="start_for_v4HS2", dataset="navsim", fold=a.fold, model=str(Path(a.model_fp32).resolve()),
                L=MN.N_TOK, hidden_dim=1536, dtype="bfloat16", input="v4 NAVSIM SFT 입력, 접두만")
    mp = out / "_meta.json"
    if mp.exists():
        if json.load(open(mp)) != meta:
            raise SystemExit(f"[거부] {mp} 가 다른 설정으로 이미 있다")
    else:
        tmp = mp.with_suffix(f".{os.getpid()}.tmp"); json.dump(meta, open(tmp, "w"), indent=1, ensure_ascii=False); os.replace(tmp, mp)
    todo = [r for r in items if not (out / f"{r['token']}.pt").exists()]
    print(f"[v4HS2 navsim feats] fold {a.fold}: {len(items)} 표본, 할 일 {len(todo)} → {out}", flush=True)
    if not todo:
        print("DONE 0", flush=True); return
    proc, IMG = CR.processor(a.model_fp32)
    fm, cap = CR.prefix_model(a.model_fp32, dev)
    t0, done = time.time(), 0
    for it in CR.loader(CR.PrefixDS(todo, proc), a.batch, a.workers):
        h, ids = CR.forward(fm, cap, [e for e, _ in it], dev)
        cur, _ = MN.frame_feats(h, ids, IMG)
        if not bool(torch.isfinite(cur).all()):
            raise FloatingPointError(f"{todo[done]['token']} 부근: 비유한 특징 — 원인 진단 필요")
        for x in cur:
            t = todo[done]["token"]; tmp = out / f"{t}.pt.tmp"
            torch.save({"hidden": x.to("cpu", torch.bfloat16).clone()}, tmp); os.replace(tmp, out / f"{t}.pt"); done += 1
        if done % 200 < len(it):
            print(f"  {done}/{len(todo)} {(time.time() - t0) / done:.3f} s/표본", flush=True)
    print(f"DONE {done}", flush=True)


if __name__ == "__main__":
    main()
