# 수정(2026-12-14): HUGSIM 폐쇄루프 — 현재 PL-WAM 기하정보 비전-언어 모델(v4HS2) 온라인 실행. 새 파일(옛 경로 online_teacher_nusc.py 는 참고용으로 그대로 둔다).
"""현재 모델 인터페이스(학습·캐시 경로와 같은 규약):
  입력   6 캠 × [t−1.0 s, t] = 12 장(prev_first, 카메라 순서 F, FL, FR, BL, B, BR), 각 896×448 bicubic
         + system 문장 + user 문장 = v4 지시문 + 명령 줄 + 자차 상태 줄(common_v2.command_line / ego_line, 학습 생성기와 같은 함수)
  계산   fp32 병합 모델 앞 20 층 접두 순전파 1 번(답 생성 없음, SDPA math, TF32 끔 — extract_feats_v4hs2 와 같은 설정)
  출력   H_ctx (3,999 × 1,536) = 현재 프레임 영상 토큰 6 × 512 + user 텍스트 927 (laq_cache_layout.context_positions, 블록 6..11)
         Q_reg (300 × 256)     = RegHead3D2(현재 20 층 특징, P, 이전 20 층 특징, P_prev, dt_prev) 마지막 층 쿼리 특징
  주행 모델 입력 = LoadTeacherCacheNuscLightARH 와 같은 형식:
         qwen_hidden (1, 3,999 + 300, 1,536) bf16 — 뒤 300 행은 Q_reg 를 [:256] 에 넣고 나머지 0
         qwen_mask   (1, 4,299) uint8 1,  qwen_type (1, 4,299) int64 = context 0 ×3,999 + reghead 7 ×300
보정값(proj_mats 입력): {cam: (R s2l, t s2l, K 1600×900 화소)} — 렌더 영상과 같은 기하에서 만든다(hugsim_client_plwam.py).
dry-run: vlm_path 에 출발 병합 모델(merged_fold?_qa)을, head_ckpt 없이(무작위 초기화 seed 0) 또는 사전 학습 머리로 — 모양·시간 확인 전용."""
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
for p in ("tools/vla_teacher", "tools/teacher_v4", "tools/teacher_v4h", "tools/teacher_v4hs2"):
    if str(REPO / p) not in sys.path:
        sys.path.insert(0, str(REPO / p))

QWEN_ORDER = ("CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT", "CAM_BACK_LEFT", "CAM_BACK", "CAM_BACK_RIGHT")
L_TEXT = 927                 # v4 user 문장 토큰 수(README·캐시 규약)
L_IMG = 6 * 512
L_CTX = L_IMG + L_TEXT       # 3,999
RH_LEN, RH_DIM, RH_TYPE = 300, 256, 7   # loading_light_a.LoadTeacherCacheNuscLightARH 와 같은 값
DEF_TEMPLATE = Path(__file__).resolve().parent / "configs" / "plwam_prompt_v4.json"


def sha(s):
    return hashlib.sha256(s.encode()).hexdigest()


def extract_template(jsonls, out):
    """학습 레코드(teacher_gt_{train,val}.jsonl)의 system 문장·지시문을 그대로 옮겨 적는다. 모든 레코드에서 같아야 한다(다르면 실패)."""
    sysx, ins, n = set(), set(), 0
    for jsonl in jsonls:
      with open(jsonl) as f:
        for ln in f:
            r = json.loads(ln)
            pp = r["prompt_parts"]
            sysx.add(pp["system"]); ins.add(pp["instruction"]); n += 1
            if r["prompt"]["user"] != "\n".join([pp["instruction"], pp["command"], pp["ego"]]):
                raise ValueError(f"{r['token']}: user 문장이 지시문·명령·자차 줄의 연결이 아니다")
    if len(sysx) != 1 or len(ins) != 1:
        raise ValueError(f"system {len(sysx)} 종, 지시문 {len(ins)} 종 — 하나여야 한다")
    s, i = sysx.pop(), ins.pop()
    d = dict(source=[str(j) for j in jsonls], n_records=n, system=s, instruction=i,
             system_sha256=sha(s), instruction_sha256=sha(i))
    json.dump(d, open(out, "w"), indent=1, ensure_ascii=False)
    return d


def ego_values(info, wheelbase):
    """HUGSIM info → (속도 m/s, 종가속 m/s², 요레이트 rad/s, 왼쪽 +). 학습 값(CAN)과 같은 정의.
    HUGSIM 운동학(hug_sim.step): θ += v·tan(δ)/L·dt, 진행 방향 (sin θ, cos θ) 이 (x 오른쪽, z 앞) 평면 → δ>0 = 오른쪽 회전.
    그래서 왼쪽 양수 요레이트 = −v·tan(δ)/L, L = Lr + Lf (configs/sim/kinematic.yaml). 종가속 = 직전 단계에 적용된 가속(info['accelerate'])."""
    import math
    v = float(info["ego_velo"])
    a = float(info["accelerate"])
    w = -v * math.tan(float(info["ego_steer"])) / wheelbase
    return v, a, w


class PLWAMVLMOnline:
    def __init__(self, vlm_path, head_ckpt=None, template=DEF_TEMPLATE, device="cuda", seed=0):
        import torch
        import head_v4hs2 as M
        import laq_cache_layout as LY
        import sft_v4 as SV
        import head_v4h as H
        from extract_cache_v4h import decoded_array
        self.H, self.decoded_array = H, decoded_array
        import common_v2 as C2
        from transformers import AutoProcessor, Qwen2VLForConditionalGeneration
        self.torch, self.M, self.LY, self.SV, self.C2 = torch, M, LY, SV, C2
        self.dev = torch.device(device)
        t = json.load(open(template))
        if sha(t["system"]) != t["system_sha256"] or sha(t["instruction"]) != t["instruction_sha256"]:
            raise ValueError(f"{template}: 문장 sha 불일치")
        self.system, self.instruction = t["system"], t["instruction"]
        self.proc = AutoProcessor.from_pretrained(vlm_path, min_pixels=SV.PIXELS, max_pixels=SV.PIXELS)
        tok = self.proc.tokenizer
        ids_of = tok.convert_tokens_to_ids
        self.IMG, self.VEND, self.IMEND = ids_of("<|image_pad|>"), ids_of("<|vision_end|>"), ids_of("<|im_end|>")
        self.tok = tok
        torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False   # 순수 fp32(학습·캐시와 같음)
        t0 = time.time()
        fm = Qwen2VLForConditionalGeneration.from_pretrained(vlm_path, torch_dtype=torch.float32, attn_implementation="sdpa")
        fm.model.layers = fm.model.layers[:M.LAYER]
        fm.lm_head = None
        self.fm = fm.to(self.dev).eval()
        self.cap = {}
        self.fm.model.layers[M.LAYER - 1].register_forward_hook(lambda m, i, o: self.cap.__setitem__("h", o[0]))
        torch.manual_seed(seed)
        self.head = M.RegHead3D2(seed=seed)
        self.head_src = "random_init_seed%d" % seed
        if head_ckpt:
            self.head.load_state_dict(torch.load(head_ckpt, map_location="cpu", weights_only=True))   # train_head best.pt·SFT reghead.pt = state_dict
            self.head_src = str(head_ckpt)
        self.head = self.head.to(self.dev).eval()
        for p in list(self.fm.parameters()) + list(self.head.parameters()):
            p.requires_grad_(False)
        self.load_s = time.time() - t0
        LY.TOKENS_PER_CAM = 512

    # ---- 문장
    def user_text(self, cmd_id, ego):
        """ego = (v, a, w) 또는 None(unavailable). 학습 생성기와 같은 함수로 줄을 만든다."""
        cmd = self.C2.command_line(int(cmd_id))
        eg = self.C2.ego_line(*ego) if ego is not None else self.C2.EGO_DROPPED
        return "\n".join([self.instruction, cmd, eg])

    # ---- 실행
    def __call__(self, rgb_prev, rgb_cur, P, P_prev, dt_prev, cmd_id, ego):
        """rgb_* {cam: (H, W, 3) uint8 RGB}, P·P_prev (6, 3, 4) proj_mats, dt_prev 초. 반환 (H_ctx (3999,1536) fp32, Q_reg (300,256) fp32, 시간·검사 dict)."""
        torch, M, SV = self.torch, self.M, self.SV
        from PIL import Image
        from torch.nn.attention import SDPBackend, sdpa_kernel
        tm = {}
        t0 = time.perf_counter()
        imgs = [Image.fromarray(np.ascontiguousarray(fr[c])).resize((SV.IMG_W, SV.IMG_H), Image.BICUBIC)
                for fr in (rgb_prev, rgb_cur) for c in QWEN_ORDER]
        user = self.user_text(cmd_id, ego)
        msgs = [{"role": "system", "content": [{"type": "text", "text": self.system}]},
                {"role": "user", "content": [{"type": "image"} for _ in imgs] + [{"type": "text", "text": user}]}]
        text = self.proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        enc = {k: v.to(self.dev) for k, v in self.proc(text=[text], images=imgs, return_tensors="pt").items()}
        enc["pixel_values"] = enc["pixel_values"].float()
        tm["prep_ms"] = (time.perf_counter() - t0) * 1e3
        ids = enc["input_ids"]
        self._sync(); t1 = time.perf_counter()
        import sft_common as S
        with torch.no_grad(), sdpa_kernel([SDPBackend.MATH]):
            S.lm_forward(self.fm, enc, "mrope")
            h = self.cap["h"]
            cur, prev = M.frame_feats(h, ids, self.IMG)
            self._sync(); t2 = time.perf_counter()
            outs = self.head(cur.float(), torch.as_tensor(P, device=self.dev)[None].float(), prev.float(),
                             torch.as_tensor(P_prev, device=self.dev)[None].float(),
                             torch.tensor([float(dt_prev)], device=self.dev))
        self._sync(); t3 = time.perf_counter()
        ctx_pos, (ua, ub) = self.LY.context_positions(ids[0].tolist(), self.IMG, self.VEND, self.IMEND, range(6, 12))
        if len(ctx_pos) != L_CTX:
            raise RuntimeError(f"context {len(ctx_pos)} != {L_CTX} (user 텍스트 {ub - ua} 토큰)")
        if self.tok.decode(ids[0, ua:ub].tolist()) != user:
            raise RuntimeError("context 텍스트 구간이 user 문장과 다르다")
        H_ctx = h[0][ctx_pos].float()
        Q_reg = outs[-1]["q"][0].float()
        self.decoded = self.decoded_array(self.H.decode(outs, 0))   # 수정(2026-12-15): (300, 23) 캐시 reghead decoded 와 같은 함수 → 기하 사전 입력
        if not (bool(torch.isfinite(H_ctx).all()) and bool(torch.isfinite(Q_reg).all())):
            raise FloatingPointError("비유한 H_ctx / Q_reg")
        tm.update(prefix_ms=(t2 - t1) * 1e3, head_ms=(t3 - t2) * 1e3, seq_len=int(ids.shape[1]), user_tokens=int(ub - ua),
                  n_det_ge_0p3=int((outs[-1]["logits"][0].sigmoid().max(-1).values >= 0.3).sum()))
        return H_ctx, Q_reg, tm

    def _sync(self):
        if self.dev.type == "cuda":
            self.torch.cuda.synchronize()


def to_driving_input(H_ctx, Q_reg):
    """[H_ctx; Q_reg] → LoadTeacherCacheNuscLightARH 와 같은 (qwen_hidden, qwen_mask, qwen_type). 캐시가 bf16 이므로 bf16 으로 맞춘다."""
    import torch
    if tuple(H_ctx.shape) != (L_CTX, 1536) or tuple(Q_reg.shape) != (RH_LEN, RH_DIM):
        raise ValueError(f"모양 {tuple(H_ctx.shape)} {tuple(Q_reg.shape)}")
    hp = torch.zeros(RH_LEN, 1536, dtype=torch.bfloat16)
    hp[:, :RH_DIM] = Q_reg.detach().to("cpu", torch.bfloat16)
    hid = torch.cat([H_ctx.detach().to("cpu", torch.bfloat16), hp], 0)[None]
    mask = torch.ones(1, L_CTX + RH_LEN, dtype=torch.uint8)
    typ = torch.cat([torch.zeros(L_CTX, dtype=torch.long), torch.full((RH_LEN,), RH_TYPE, dtype=torch.long)])[None]
    return hid, mask, typ


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="지시문 틀 만들기: python plwam_vlm_online.py --extract_template data/vla_teacher/v4/teacher_gt_val.jsonl")
    ap.add_argument("--extract_template", nargs="+", required=True)
    ap.add_argument("--out", default=str(DEF_TEMPLATE))
    a = ap.parse_args()
    d = extract_template(a.extract_template, a.out)
    print({k: v for k, v in d.items() if k not in ("system", "instruction")})
