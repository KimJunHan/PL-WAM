# 신규(2026-12-15): v4HS2 NAVSIM — Depth-Anything-V2 깊이(GPU, 추론만). 전처리·크기 축소 = tools/teacher_v4hs/da_depth_v4hs.py(영상 묶음 ImgDS 를 import).
"""targets_lidar.json 의 행 순서(SFT 표본 + 이전 프레임) × 전방 3 캠 → <tgt>/da/chunk_<k>.npy (≤2000, 3, 112, 224) f16, 미터.
조각 단위로 저장하므로 끊겨도 같은 명령으로 이어진다. 여러 GPU: --part 0/4 … 3/4.  모두 끝나면 targets_v4hs2_navsim.py --da(CPU).
사용: CUDA_VISIBLE_DEVICES=0 python tools/teacher_v4hs2_navsim/da_navsim.py --part 0/4"""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import targets_v4hs2_navsim as TN  # noqa: E402
import da_depth_v4hs as DD  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="0/1")
    ap.add_argument("--tgt_dir", default=TN.SN2.TGT_DIR)
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--device", choices=["cuda", "cpu"], default="cuda", help="cpu = 시험 전용")
    a = ap.parse_args()
    dev = TN.S.require_gpu_env(allow_cpu=a.device == "cpu")
    if dev != a.device:
        raise SystemExit(f"--device {a.device} 와 CUDA_VISIBLE_DEVICES 가 맞지 않는다")
    import torch
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation
    rows = json.load(open(os.path.join(a.tgt_dir, "targets_lidar.json")))["tokens"]
    out = os.path.join(a.tgt_dir, "da"); os.makedirs(out, exist_ok=True)
    meta = dict(rows_sha256=TN.rows_sha(rows), n=len(rows), chunk=TN.DA_CHUNK, cams=list(TN.CN.CAMS), model=str(DD.DA),
                sha256=hashlib.sha256(open(DD.DA / "model.safetensors", "rb").read()).hexdigest(),
                depth="camera z, 448x896 격자의 칸당 7x7(112x224, area)", src_wh=[TN.CN.SRC_W, TN.CN.SRC_H])
    mp = os.path.join(out, "_meta.json")
    if os.path.exists(mp):
        if json.load(open(mp)) != meta:
            raise SystemExit(f"[거부] {mp} 가 다른 행·모델로 이미 있다")
    else:
        tmp = f"{mp}.{os.getpid()}.tmp"; json.dump(meta, open(tmp, "w"), ensure_ascii=False, indent=1); os.replace(tmp, mp)
    k, n = (int(x) for x in a.part.split("/"))
    todo = [c for c in range(-(-len(rows) // TN.DA_CHUNK)) if c % n == k and not os.path.exists(os.path.join(out, f"chunk_{c:04d}.npy"))]
    by = TN.load_infos(TN.CN.NAVTRAIN_PKL)
    proc = AutoImageProcessor.from_pretrained(DD.DA)
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    model = AutoModelForDepthEstimation.from_pretrained(DD.DA, torch_dtype=torch.float32).to(dev).eval()
    t0 = time.time()
    for q, c in enumerate(todo):
        toks = rows[c * TN.DA_CHUNK:(c + 1) * TN.DA_CHUNK]
        paths = [TN.S.local_path(by[t]["cams"][cam]["data_path"]) for t in toks for cam in TN.CN.CAMS]
        buf = np.zeros((len(toks) * 3, DD.DH, DD.DW), np.float16)
        dl = torch.utils.data.DataLoader(DD.ImgDS(paths, proc), batch_size=a.batch, num_workers=a.workers, pin_memory=dev == "cuda")
        with torch.no_grad():
            for pv, idx in dl:
                dep = model(pixel_values=pv.to(dev, non_blocking=True)).predicted_depth
                dep = torch.nn.functional.interpolate(dep[:, None], size=(DD.DH, DD.DW), mode="area")[:, 0]
                if not torch.isfinite(dep).all():
                    raise FloatingPointError("DA 깊이 비유한 — 원인 진단 필요")
                buf[idx.numpy()] = dep.cpu().numpy().astype(np.float16)
        p = os.path.join(out, f"chunk_{c:04d}.npy")
        with open(p + ".tmp", "wb") as f:
            np.save(f, buf.reshape(len(toks), 3, DD.DH, DD.DW))
        os.replace(p + ".tmp", p)
        print(f"조각 {c} ({q + 1}/{len(todo)}) {time.time() - t0:.0f}s", flush=True)
    print("DONE", a.part, flush=True)


if __name__ == "__main__":
    main()
