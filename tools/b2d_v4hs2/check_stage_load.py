# 신규(2026-12-15): 1 단계 EMA → 2 단계 모델 적재의 엄격 검사(CPU). tools/train.py 의 load_from 은 strict=False 라 키가 어긋나도 조용히 넘어간다.
#   통과 조건: 체크포인트에만 있는 키 0(값이 config 상수와 같은 비저장 버퍼만 허용), 새 키 = 2 단계에서 처음 생기는 모듈의 662 개뿐,
#   모양이 다른 키 = 계획 앵커 하나뿐(1 단계 1 묶음 (48,12) → 2 단계 10 묶음 (480,12). 앵커 파일 값으로 시작하는 기존 설계).
#   사용: CUDA_VISIBLE_DEVICES="" PYTHONPATH=. python tools/b2d_v4hs2/check_stage_load.py --config <2 단계 config> --ckpt <1 단계 EMA>
import argparse
import importlib
import os

N_NEW = 662
H = "head.onedecoder_head."
NEW = tuple(H + k + "." for k in ("ego_input_encoder", "layers", "mfe", "motion_anchor_encoder", "motion_refine", "plan_diffusion", "plan_refine", "k_plan",
                                  "qwen_token_attn")) + (H + "k_plan", H + "motion_anchor")
RESHAPED = {H + "plan_instance_bank.anchor": ((48, 12), (480, 12))}


def compare(model_sd, buffers, ck):
    """→ 문제 목록(비면 통과), 새 키 목록."""
    import torch
    bad = []
    for k, v in ck.items():
        if k in model_sd:
            s = (tuple(v.shape), tuple(model_sd[k].shape))
            if s[0] != s[1] and RESHAPED.get(k) != s:
                bad.append(f"모양 불일치 {k} {s[0]} → {s[1]}")
        elif k not in buffers or v.shape != buffers[k].shape or not torch.equal(v.float(), buffers[k].float()):
            bad.append(f"모델에 없는 키 {k}")
    new = [k for k in model_sd if k not in ck]
    odd = [k for k in new if not k.startswith(NEW)]
    if odd:
        bad.append(f"빠지면 안 되는 키 {len(odd)} 개 {odd[:5]}")
    if len(new) != N_NEW:
        bad.append(f"새 키 {len(new)} 개(기대 {N_NEW})")
    bad += [f"비유한 값 {k}" for k, v in ck.items() if v.is_floating_point() and not torch.isfinite(v).all()]
    return bad, new


def model_of(config):
    from mmcv import Config
    from mmcv.utils import import_modules_from_strings
    from mmdet.models import build_detector
    cfg = Config.fromfile(config); import_modules_from_strings(**cfg.custom_imports)
    importlib.import_module(os.path.dirname(cfg.plugin_dir).replace("/", ".")); cfg.model.pretrained = None
    return build_detector(cfg.model, train_cfg=cfg.get("train_cfg"), test_cfg=cfg.get("test_cfg"))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True); ap.add_argument("--ckpt", required=True); a = ap.parse_args()
    import torch
    m = model_of(a.config); ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)["state_dict"]
    bad, new = compare(m.state_dict(), dict(m.named_buffers()), ck)
    if bad:
        raise SystemExit("[적재 검사 실패] " + a.ckpt + "\n" + "\n".join(bad[:40]))
    print(f"STAGE_LOAD_OK 체크포인트 키 {len(ck)}, 모델 키 {len(m.state_dict())}, 새 키 {len(new)}, 모양이 다른 키는 계획 앵커 하나")


if __name__ == "__main__":
    main()
