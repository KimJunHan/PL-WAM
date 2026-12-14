# 교사 경량화 시험 E2: 폐쇄루프 기록(recorder.py, WAM_RECORD)을 그대로 다시 넣으며 교사 토큰만 바꿔 학생 계획이 얼마나 달라지는가.
#   변형: ref(기록 그대로) | noctx(문맥 1889 토큰 가림) | noans(답 토큰 가림) | txt(답 = 영상 없는 재인코딩, 문맥 그대로)
#         | txt_noctx(답 = 영상 없는 재인코딩, 문맥 가림 — 영상 없이 텍스트만으로 50 ms 안 교사 후보) | zero(교사 전부 가림)
#   txt 계열은 rl/teacher_lite/textonly_probe.py --save_dir 결과(답 은닉 + 원래 은닉 합 열쇠)를 기록의 qwen_<j>.pt 와 합으로 짝짓는다.
#   변형마다 학생을 처음부터 순서대로 돌린다(시간 상태 분리). 지표 = 계획(plan_spat_2m, plan_speed_5hz)의 ref 대비 차이.
#   (sv 컨테이너) CUDA_VISIBLE_DEVICES=1 /opt/hipad-venv/bin/python rl/wam_cl/student_ablate.py --rec <WAM_RECORD 폴더> --txt <save_dir>
import argparse
import glob
import importlib
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
R = "/workspace/sv/third_party/PseudoLanguage-WAM"
ap = argparse.ArgumentParser()
ap.add_argument("--rec", required=True)
ap.add_argument("--txt", default=None)
ap.add_argument("--variants", default="ref,noctx,noans,txt,txt_noctx,zero")
ap.add_argument("--out", default=None)
a = ap.parse_args()
os.chdir(R); sys.path.insert(0, R)
import numpy as np, torch  # noqa: E402
from mmcv import Config  # noqa: E402
from mmcv.runner import load_checkpoint  # noqa: E402
from mmdet.models import build_detector  # noqa: E402
import torch113_compat  # noqa: E402,F401

CFG = f"{R}/configs/b2d/v2_teacher/stage2/test_e3_nuim.py"
CKPT = "/workspace/sv/laq_ckpts/local_pc/b2d/student_grpo_full_s0/final_ema.pth"
cfg = Config.fromfile(CFG)
cfg.model.head.onedecoder_head.with_close_loop = True
if hasattr(cfg.model.head, "evaluate_bench2dive"):
    cfg.model.head.evaluate_bench2dive = False
importlib.import_module(".".join(os.path.dirname(cfg.plugin_dir).split("/")))


def build():
    m = build_detector(cfg.model, test_cfg=cfg.get("test_cfg"))
    if cfg.get("fp16", None) is not None:
        from mmcv.runner import wrap_fp16_model
        wrap_fp16_model(m)
    load_checkpoint(m, CKPT, map_location="cpu", logger=None)
    return m.cuda().eval()


def cuda(x):
    if torch.is_tensor(x):
        return x.cuda()
    if isinstance(x, dict):
        return {k: cuda(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return type(x)(cuda(v) for v in x)
    return x


ticks = sorted(glob.glob(os.path.join(a.rec, "tick_*.pt")))
Q = {int(os.path.basename(f)[5:9]): f for f in glob.glob(os.path.join(a.rec, "qwen_*.pt"))}
TX = []
if a.txt:
    for f in sorted(glob.glob(os.path.join(a.txt, "*.pt"))):
        d = torch.load(f, map_location="cpu"); TX.append((d["key"], d["ans"]))
print(f"[ablate] 틱 {len(ticks)}, 교사 출력 {len(Q)}, 영상 없는 답 {len(TX)}", flush=True)


def qwen(j, var, cache={}):
    if (j, var) in cache:
        return cache[(j, var)]
    q = torch.load(Q[j], map_location="cpu")
    h, m, t = q["qwen_hidden"].clone(), q["qwen_mask"].clone(), q["qwen_type"]
    tt = t.reshape(-1); mm = m.view(-1); hh = h.view(-1, h.shape[-1])
    ok = True
    if var.startswith("txt"):
        key = float(h.float().sum()); best = min(TX, key=lambda kv: abs(kv[0] - key)) if TX else None
        if best is None or abs(best[0] - key) > 1e-3 * max(1.0, abs(key)):
            ok = False                                            # 짝 없음 → 이 교사 출력은 비교에서 뺀다
        else:
            hh[tt > 0] = best[1].to(hh.dtype)
    if var in ("noctx", "txt_noctx", "zero"):
        mm[tt == 0] = 0
        hh[tt == 0] = 0
    if var in ("noans", "zero"):
        mm[tt > 0] = 0
        hh[tt > 0] = 0
    if var == "zero":                                           # 전부 가리면 어텐션이 비므로 토큰 1 개만 0 벡터로 열어 둔다
        mm[0] = 1
    cache[(j, var)] = (dict(qwen_hidden=h, qwen_mask=m, qwen_type=t), ok)
    return cache[(j, var)]


res = {}
ref_out = None
for var in a.variants.split(","):
    model = build(); outs, oks = [], []
    for f in ticks:
        d = torch.load(f, map_location="cpu")
        kw = dict(d["kwargs"]); qd, ok = qwen(d["q"], var); kw.update(qd)
        with torch.no_grad():
            o = model(*cuda(d["args"]), **cuda(kw))
        bb = o[0]["img_bbox"]
        outs.append({n: bb[n].detach().float().cpu() for n in ("plan_spat_2m", "plan_speed_5hz") if n in bb}); oks.append(ok)
        if var == "ref" and len(outs) == 1:
            rec = d["out"]
            print("[ablate] 기록과 재현 차이", {n: float((outs[0][n] - rec[n].float()).abs().max()) for n in outs[0] if n in rec}, flush=True)
    if var == "ref":
        ref_out = outs
    if ref_out is not None:
        r = {}
        for n in outs[0]:
            dif = [float((o[n] - q[n]).norm(dim=-1).mean()) for o, q, k in zip(outs, ref_out, oks) if k]
            r[n] = dict(mean=float(np.mean(dif)) if dif else None, p90=float(np.percentile(dif, 90)) if dif else None)
        r["n"] = int(sum(oks))
        res[var] = r
        print(f"[ablate] {var}: {json.dumps(r)}", flush=True)
    del model; torch.cuda.empty_cache()
if a.out:
    json.dump(res, open(a.out, "w"), indent=1)
