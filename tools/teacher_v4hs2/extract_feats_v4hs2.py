# 수정(2026-12-14): 교사 v4HS2 복구 — 새 파일. 사용자 12-14 결정: v4HS 를 다시 학습하지 않고 출발 병합 모델(fold 별)에서
#   바로 v4HS2 를 학습한다 → 머리 사전 학습 입력(논문: "v4HS 캐시의 20층")을 출발 모델의 20 층 특징으로 대신한다.
"""fold X 출발 병합 모델(fp32)로 fold X 학습·보류 표본의 20 층 현재 프레임 영상 토큰(3,072 × 1,536)을 한 번 뽑는다(train_head_v4hs2.py 입력).
v4 SFT 와 같은 입력(system data, v4 지시문·명령·자차 상태, 6 캠 × [t−1.0 s, t] = 12 장, 448×896 bicubic), 접두만(답 없음), SDPA math, 표본 하나씩.
fold X 머리는 fold X 언어 모델에 붙으므로 같은 fold 모델이 자기 학습 장면을 처리한다(캐시의 2-fold 교차 배정과 다름 — 사전 학습 전용).
출력 <out>/context/<token>.pt = {'hidden': (3072, 1536) bf16}, <out>/context/_meta.json(layer 20, teacher_version, fold, 모델 경로).
사용: CUDA_VISIBLE_DEVICES=0 python tools/teacher_v4hs2/extract_feats_v4hs2.py --fold A --model_fp32 <merged_foldA> --out <dir> [--shard k/N]"""
import argparse
import datetime
import json
import os
import sys
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
for p in ("tools/vla_teacher", "tools/vla_teacher_v3", "tools/teacher_v4", "tools/teacher_v4h"):
    sys.path.insert(0, os.path.join(ROOT, p))
sys.path.insert(0, HERE)
import sft_common as S  # noqa: E402
import sft_v4 as SV  # noqa: E402
import head_v4hs2 as M  # noqa: E402

TEACHER_VERSION = "start_for_v4HS2"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", choices=["A", "B"], required=True)
    ap.add_argument("--model_fp32", required=True, help="fold 의 출발 병합 모델(예: PL-WAM-nuscenes-v2-teacher merged_foldA_qa)")
    ap.add_argument("--data_dir", default=os.path.join(ROOT, "data/vla_teacher/v4"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--shard", default=None)
    ap.add_argument("--max_samples", type=int, default=0)
    a = ap.parse_args()
    S.require_gpu_env()
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from transformers import AutoProcessor, Qwen2VLForConditionalGeneration
    recs = S.load_records(Path(a.data_dir), "train")
    tr, ho, *_ = S.fold_select(recs, a.fold, os.path.join(ROOT, S.FOLD_FILE))
    items = tr + ho
    if a.shard:
        k, n = (int(x) for x in a.shard.split("/"))
        per = -(-len(items) // n); items = items[k * per:(k + 1) * per]
    if a.max_samples:
        items = items[:a.max_samples]
    out = Path(a.out) / "context"; out.mkdir(parents=True, exist_ok=True)
    mp = out / "_meta.json"
    meta = dict(layer=M.LAYER, teacher_version=TEACHER_VERSION, fold=a.fold, model=str(Path(a.model_fp32).resolve()), L=M.N_TOK,
                hidden_dim=1536, dtype="bfloat16", format="{'hidden': (3072, 1536) bf16} 현재 프레임 6 캠 영상 토큰(층 20 출력, norm 전)",
                input="v4 SFT 입력, 접두만", created=datetime.datetime.now().isoformat(timespec="seconds"))
    if mp.exists():
        old = json.load(open(mp))
        if any(old.get(k) != meta[k] for k in ("layer", "teacher_version", "fold", "model")):
            raise SystemExit(f"[거부] {mp} 가 다른 설정으로 이미 있다: {old}")
    else:
        # 수정(2026-12-14): 검토 — 여러 조각이 동시에 쓰다 다른 조각이 반쯤 쓴 파일을 읽고 죽었다(JSONDecodeError) → 원자적 쓰기
        tmpm = mp.with_suffix(f".{os.getpid()}.tmp"); json.dump(meta, open(tmpm, "w"), indent=1, ensure_ascii=False); os.replace(tmpm, mp)
    proc = AutoProcessor.from_pretrained(a.model_fp32, min_pixels=SV.PIXELS, max_pixels=SV.PIXELS)
    tok = proc.tokenizer
    IMG = tok.convert_tokens_to_ids("<|image_pad|>")
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False  # 수정(2026-12-14): 순수 fp32 — 공동 SFT(train_sft_v4hs2b:366-367, --tf32 없음)와 같게 cudnn TF32 도 끔
    fm = Qwen2VLForConditionalGeneration.from_pretrained(a.model_fp32, torch_dtype=torch.float32, attn_implementation="sdpa")
    fm.model.layers = fm.model.layers[:M.LAYER]
    fm.lm_head = None
    dev = torch.device("cuda")
    fm.to(dev).eval()
    cap = {}
    fm.model.layers[M.LAYER - 1].register_forward_hook(lambda m, i, o: cap.__setitem__("h", o[0]))
    todo = [r for r in items if not (out / f"{r['token']}.pt").exists()]
    print(f"[v4HS2 feats] fold {a.fold}: {len(items)} 표본, 할 일 {len(todo)} → {out}", flush=True)
    for i, r in enumerate(todo):
        sys0 = S.system_text(r, "data")
        n_img = 6 * (len(r["cams_past"]) + 1)
        text = proc.apply_chat_template(S.build_messages(sys0, S.build_user_text(r), n_img), tokenize=False, add_generation_prompt=True)
        enc = {k: v.to(dev) for k, v in proc(text=[text], images=SV.load_images_v4(r), return_tensors="pt").items()}
        # 확인(2026-12-14): MATH 유지 — 공동 SFT 도 --sdpa math 기본(2026-10-16 진단: fp32 memory-efficient SDPA 부정확 → 발산). 같은 커널이어야 한다.
        with torch.no_grad(), sdpa_kernel([SDPBackend.MATH]):
            S.lm_forward(fm, enc, "mrope")
            cur, _ = M.frame_feats(cap["h"], enc["input_ids"], IMG)
        x = cur[0].to("cpu", torch.bfloat16).contiguous()
        if not bool(torch.isfinite(x.float()).all()):
            raise FloatingPointError(f"{r['token']}: 비유한 특징 — 원인 진단 필요")
        tmp = out / f"{r['token']}.pt.tmp"
        torch.save({"hidden": x}, tmp); os.replace(tmp, out / f"{r['token']}.pt")
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{len(todo)}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
