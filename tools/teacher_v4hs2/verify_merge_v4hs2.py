# 신규(2026-12-14): v4HS2 fp32 병합 검산(CPU) — 병합 가중치 = W_0 + (α/r)·B·A 인지 LoRA 모듈 몇 개에서 fp32 로 직접 다시 계산해 비교한다.
"""사용: python tools/teacher_v4hs2/verify_merge_v4hs2.py --adapter <final_ema> --merged <merged_fp32> [--n 8]
  W_0 = 어댑터 meta 의 base(출발 병합 모델) 가중치, A·B = adapter_model.safetensors, α·r = adapter_config.json.
  모든 가중치 fp32 인지, 고른 모듈마다 max|merged − (W_0 + s·BA)| ≤ 1e-5·max(1, max|W|) 인지, 병합본에 LoRA 키가 없는지 확인. 어긋나면 종료 코드 1."""
import argparse
import json
import os
import sys


def load_index(d):
    from safetensors import safe_open
    p = os.path.join(d, "model.safetensors.index.json")
    files = sorted(set(json.load(open(p))["weight_map"].values())) if os.path.exists(p) else ["model.safetensors"]
    out = {}
    for f in files:
        h = safe_open(os.path.join(d, f), "pt")
        for k in h.keys():
            out[k] = h
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--merged", required=True)
    ap.add_argument("--n", type=int, default=8)
    a = ap.parse_args()
    import torch
    from safetensors import safe_open
    meta = json.load(open(os.path.join(a.adapter, "teacher_meta.json")))
    cfg = json.load(open(os.path.join(a.adapter, "adapter_config.json")))
    if cfg.get("use_rslora") or cfg.get("use_dora"):
        raise SystemExit(f"rslora/dora 는 이 검산 대상이 아니다: {cfg}")
    s = float(cfg["lora_alpha"]) / float(cfg["r"])
    ad = safe_open(os.path.join(a.adapter, "adapter_model.safetensors"), "pt")
    akeys = sorted(k for k in ad.keys() if k.endswith("lora_A.weight"))
    if not akeys:
        raise SystemExit("어댑터에 lora_A 가중치 없음")
    base, merged = load_index(meta["base"]), load_index(a.merged)
    bad = [k for k in merged if "lora_" in k]
    if bad:
        raise SystemExit(f"병합본에 LoRA 키가 남음 {bad[:3]}")
    nonf32 = [k for k, h in merged.items() if h.get_slice(k).get_dtype() not in ("F32",)]
    if nonf32:
        raise SystemExit(f"fp32 아닌 병합 가중치 {len(nonf32)}: {nonf32[:3]}")
    step = max(1, len(akeys) // a.n)
    pick = akeys[::step][:a.n] + [akeys[-1]]
    worst = 0.0
    for ka in pick:
        mod = ka[:-len(".lora_A.weight")]
        kb = mod + ".lora_B.weight"
        k = mod.split("base_model.model.", 1)[-1] + ".weight"     # PEFT 이름 base_model.model.<모듈>.lora_A.weight → HF 이름 <모듈>.weight
        if k not in merged or k not in base:
            raise SystemExit(f"{mod}: 병합·출발 가중치 키 {k} 없음(병합 {k in merged}, 출발 {k in base})")
        W0 = base[k].get_tensor(k).float(); Wm = merged[k].get_tensor(k).float()
        A = ad.get_tensor(ka).float(); B = ad.get_tensor(kb).float()
        ref = W0 + s * (B @ A)
        err = float((Wm - ref).abs().max()); tol = 1e-5 * max(1.0, float(ref.abs().max()))
        dW = float((s * (B @ A)).abs().max())
        print(f"  {k}: max|ΔW|={dW:.3e} 오차 {err:.3e} (허용 {tol:.1e})", flush=True)
        if err > tol:
            raise SystemExit(f"[실패] {k}: 병합 오차 {err} > {tol}")
        if dW == 0.0:
            print(f"  [주의] {k}: LoRA 갱신이 0(학습 안 된 모듈?)", flush=True)
        worst = max(worst, err)
    print(f"OK 병합 = W_0 + {s:g}·BA (fp32), 모듈 {len(pick)} 개, 최대 오차 {worst:.2e}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
