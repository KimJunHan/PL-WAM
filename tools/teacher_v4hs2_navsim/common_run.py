# 신규(2026-12-15): v4HS2 NAVSIM — 특징·캐시 추출이 같이 쓰는 입력 준비와 20 층 접두 모델.
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sft_v4hs2_navsim as SN2  # noqa: E402

S, SV, MN = SN2.S, SN2.SHN.SV, SN2.MN
N_IMG = 2 * SN2.CAM_N


class PrefixDS:
    """레코드 → 처리기 출력(답 없음, SFT 와 같은 접두) + (split 을 주면) 투영 값. 스레드·프로세스 어느 쪽에서 읽어도 결과가 같다."""

    def __init__(self, recs, proc, split=None):
        self.recs, self.proc, self.split = recs, proc, split
        self.sys0 = S.system_text(recs[0], "data")

    def __len__(self):
        return len(self.recs)

    def __getitem__(self, i):
        r = self.recs[i]
        if S.system_text(r, "data") != self.sys0 or 3 * (len(r["cams_past"]) + 1) != N_IMG:
            raise RuntimeError(f"{r['token']}: system 문장 또는 영상 수가 다르다")
        text = self.proc.apply_chat_template(S.build_messages(self.sys0, S.build_user_text(r), N_IMG), tokenize=False, add_generation_prompt=True)
        enc = dict(self.proc(text=[text], images=SV.load_images_v4(r, n_cams=SN2.CAM_N), return_tensors="pt"))
        return enc, (None if self.split is None else SN2.geometry(r, self.split))


def loader(ds, batch, workers):
    from torch.utils.data import DataLoader
    return DataLoader(ds, batch_size=batch, shuffle=False, num_workers=workers, collate_fn=lambda x: x, prefetch_factor=2 if workers else None)


def processor(model_dir):
    from transformers import AutoProcessor
    proc = AutoProcessor.from_pretrained(model_dir, min_pixels=SV.PIXELS, max_pixels=SV.PIXELS)
    return proc, proc.tokenizer.convert_tokens_to_ids("<|image_pad|>")


def prefix_model(model_dir, dev):
    """fp32, TF32 끔, 20 층까지만(layers[19] 출력 = hidden_states[20], norm 전). → (모델, 포획 사전)"""
    import torch
    from transformers import Qwen2VLForConditionalGeneration
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    fm = Qwen2VLForConditionalGeneration.from_pretrained(model_dir, torch_dtype=torch.float32, attn_implementation="sdpa")
    fm.model.layers = fm.model.layers[:MN.LAYER]
    fm.lm_head = None
    fm.to(dev).eval().requires_grad_(False)
    cap = {}
    fm.model.layers[MN.LAYER - 1].register_forward_hook(lambda m, i, o: cap.__setitem__("h", o[0]))
    return fm, cap


def forward(fm, cap, encs, dev):
    """같은 길이 표본 묶음(채움 없음) → (은닉 (B, L, 1536), input_ids)."""
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel
    if len({e["input_ids"].shape[1] for e in encs}) != 1:
        raise RuntimeError("묶음 안 길이가 다르다 — NAVSIM 접두는 고정 길이여야 한다")
    b = {k: torch.cat([e[k] for e in encs]).to(dev) for k in ("input_ids", "attention_mask", "pixel_values", "image_grid_thw")}
    with torch.no_grad(), sdpa_kernel([SDPBackend.MATH]):
        S.lm_forward(fm, b, "mrope")
    return cap["h"], b["input_ids"]


def check_start_model(model_dir, fold):
    """출발 병합 모델: 같은 fold·분할 해시·특수 토큰(run_sft_v4hs_navsim.base_chain_info_nav) + fp32."""
    import run_sft_v4hs2_navsim as R
    info = R.R4.base_chain_info_nav(model_dir, fold)
    if S.load_meta(model_dir).get("merged_dtype") != "fp32":
        raise SystemExit(f"[거부] {model_dir}: fp32 병합본이 아니다")
    return info
