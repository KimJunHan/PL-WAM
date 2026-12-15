# 신규(2026-12-15): 1 단계 EMA → 2 단계 모델 적재의 엄격 검사(CPU). tools/train.py 의 load_from 은 strict=False 라 키가 어긋나도 조용히 넘어간다.
#   통과 조건: 체크포인트에만 있는 키 0(값이 config 상수와 같은 비저장 버퍼만 허용), 모양 불일치 0, 새 키 = 2 단계에서 처음 생기는 모듈의 152 개뿐.
#   사용: CUDA_VISIBLE_DEVICES="" PYTHONPATH=. python tools/navsim/pipeline_v4hs2/check_stage_load.py --config <2 단계 config> --ckpt <1 단계 EMA>
import argparse
import importlib
import os

N_NEW = 152
H = "head.onedecoder_head."
NEW = tuple(H + k + "." for k in ("ego_input_encoder", "layers", "mfe", "motion_anchor_encoder", "motion_refine", "plan_diffusion", "qwen_token_attn")) + (H + "k_plan", H + "motion_anchor")


def compare(model_sd, buffers, ck):
    """→ 문제 목록(비면 통과), 새 키 목록."""
    import torch
    bad = []
    for k in ck:
        if k in model_sd:
            if ck[k].shape != model_sd[k].shape:
                bad.append(f"모양 불일치 {k} {tuple(ck[k].shape)} → {tuple(model_sd[k].shape)}")
        elif k not in buffers or not torch.equal(ck[k].float(), buffers[k].float()):
            bad.append(f"모델에 없는 키 {k}")
    new = [k for k in model_sd if k not in ck]
    odd = [k for k in new if not k.startswith(NEW)]
    if odd:
        bad.append(f"빠지면 안 되는 키 {len(odd)} 개 {odd[:5]}")
    if len(new) != N_NEW:
        bad.append(f"새 키 {len(new)} 개(기대 {N_NEW})")
    return bad, new


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True); ap.add_argument("--ckpt", required=True); a = ap.parse_args()
    import torch
    from mmcv import Config
    from mmcv.utils import import_modules_from_strings
    from mmdet.models import build_detector
    cfg = Config.fromfile(a.config); import_modules_from_strings(**cfg.custom_imports)
    importlib.import_module(os.path.dirname(cfg.plugin_dir).replace("/", "."))
    m = build_detector(cfg.model, train_cfg=cfg.get("train_cfg"), test_cfg=cfg.get("test_cfg"))
    ck = torch.load(a.ckpt, map_location="cpu")["state_dict"]
    bad, new = compare(m.state_dict(), dict(m.named_buffers()), ck)
    if bad:
        raise SystemExit("[적재 검사 실패] " + a.ckpt + "\n" + "\n".join(bad[:40]))
    print(f"STAGE_LOAD_OK 체크포인트 키 {len(ck)}, 모델 키 {len(m.state_dict())}, 새 키 {len(new)}, 남는 키 0, 모양 불일치 0")


if __name__ == "__main__":
    main()
