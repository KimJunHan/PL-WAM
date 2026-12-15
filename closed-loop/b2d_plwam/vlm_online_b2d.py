# 신규(2026-12-15): Bench2Drive 폐쇄 루프에서 현재 PL-WAM 비전-언어 모델을 실시간으로 실행(표본 1 개).
"""캐시 추출(tools/teacher_v4hs2_b2d/extract_cache_b2d.py)과 같은 경로:
  입력   6 캠 × [t−1.0 s, t] = 12 장(이전 먼저, F, FL, FR, BL, B, BR), 896×448 bicubic + system + 지시문·명령·목표점·자차 줄
  계산   fp32 병합 모델 앞 20 층 접두 순전파 1 번(답 생성 없음, SDPA math, TF32 끔) + 3D 회귀 머리(9 클래스)
  출력   qwen_hidden (1, L_ctx + 300, 1536) bf16, qwen_mask, qwen_type(context 0, reghead 7) = LoadTeacherCacheB2DLightARH 와 같은 형식
         + geom(obj, mp) = build_geom.rows(그 fold 의 τ) — 키프레임 라이다 좌표
환경 변수: PLWAM_VLM(병합 fp32 폴더) PLWAM_HEAD(reghead.pt) PLWAM_FOLD(A|B) PLWAM_TAU(τ 폴더) PLWAM_CACHE(학습 캐시 루트; 체크포인트·문장 sha 대조)
에이전트는 부르기 전에 .cond = dict(T_prev2cur (4,4) 이전 라이다 → 현재 라이다, dt) 를 정한다. 경로가 바뀌어도 모델은 프로세스에 하나만 둔다.
지시문 틀: python vlm_online_b2d.py --extract_template  (학습 레코드 전부에서 system·지시문이 하나인지 확인해 prompt_b2d.json 을 쓴다)"""
import hashlib
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
for _p in (ROOT, os.path.join(ROOT, "tools/teacher_v4hs2_b2d")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
TEMPLATE = os.path.join(HERE, "prompt_b2d.json")
ORDER = ("CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT", "CAM_BACK_LEFT", "CAM_BACK", "CAM_BACK_RIGHT")
RH_LEN, RH_DIM, RH_TYPE = 300, 256, 7


def sha(s):
    return hashlib.sha256(s.encode()).hexdigest()


def extract_template():
    sy, ins, n = set(), set(), 0
    src = [f"data/vla_teacher/v4h_b2d/teacher_gt_b2d_{s}.jsonl" for s in ("train", "val")]
    for p in src:
        for ln in open(os.path.join(ROOT, p)):
            r = json.loads(ln); pp = r["prompt_parts"]
            sy.add(r["prompt"]["system"]); ins.add(pp["instruction"]); n += 1
            if r["prompt"]["user"] != "\n".join([pp["instruction"], pp["command"], pp["target"], pp["ego"]]):
                raise ValueError(f"{r['token']}: user 문장이 지시문·명령·목표점·자차 줄의 연결이 아니다")
    if len(sy) != 1 or len(ins) != 1:
        raise ValueError(f"system {len(sy)} 종, 지시문 {len(ins)} 종 — 하나여야 한다")
    s, i = sy.pop(), ins.pop()
    json.dump(dict(source=src, n_records=n, system=s, instruction=i, system_sha256=sha(s), instruction_sha256=sha(i)),
              open(TEMPLATE, "w"), indent=1, ensure_ascii=False)
    print(f"TEMPLATE_OK {n} 레코드, system {len(s)} 자, 지시문 {len(i)} 자")


def agent_calib():
    """에이전트 상수(LIDAR2CAM, CAM2IMG) → {카메라: (R s2l, t s2l, K)}."""
    from hipad_b2d_agent import CAM2IMG, LIDAR2CAM
    out = {}
    for c in ORDER:
        c2l = np.linalg.inv(LIDAR2CAM[c]); out[c] = (c2l[:3, :3], c2l[:3, 3], CAM2IMG[c][:3, :3])
    return out


class PromptB2D:
    """CPU 부분: 문장·영상 전처리·투영 행렬. 시험(test_agent_cpu.py)이 학습 경로와 대조한다."""

    def __init__(self, processor_path, calib):
        import sft_v4hs2_b2d as B2
        B2.install_modules(); B2.use_b2d_fold_file()
        import laq_cache_layout as LY
        import laq_teacher_builder_b2d as TB
        from tools.vla_teacher import common_b2d as B
        from transformers import AutoProcessor
        self.B2, self.S, self.SV, self.M, self.TG, self.LY, self.TB, self.B = B2, B2.S, B2.SV, B2.M, B2.TG, LY, TB, B
        LY.TOKENS_PER_CAM = 512
        t = json.load(open(TEMPLATE))
        if sha(t["system"]) != t["system_sha256"] or sha(t["instruction"]) != t["instruction_sha256"]:
            raise ValueError(f"{TEMPLATE}: 문장 sha 불일치")
        self.t, self.calib = t, calib
        self.proc = AutoProcessor.from_pretrained(processor_path, min_pixels=self.SV.PIXELS, max_pixels=self.SV.PIXELS)
        ids = self.proc.tokenizer.convert_tokens_to_ids
        self.IMG, self.VEND, self.IMEND = ids("<|image_pad|>"), ids("<|vision_end|>"), ids("<|im_end|>")

    def user(self, command, target_point, ego, ego_line=None):
        p = dict(command=self.B.command_line(command), target=self.B.target_line(target_point), ego=self.B.ego_line(*(float(v) for v in ego)))
        if ego_line is not None and p["ego"] != ego_line:
            raise RuntimeError(f"자차 줄 불일치 {ego_line!r} != {p['ego']!r}")
        return "\n".join([self.t["instruction"], p["command"], p["target"], p["ego"]]), p["ego"]

    def encode(self, cams_prev, cams, user):
        from PIL import Image
        ims = [im.resize((self.SV.IMG_W, self.SV.IMG_H), Image.BICUBIC) for im in list(cams_prev) + list(cams)]
        if len(ims) != 12:
            raise RuntimeError(f"영상 {len(ims)} != 12")
        text = self.proc.apply_chat_template(self.S.build_messages(self.t["system"], user, 12), tokenize=False, add_generation_prompt=True)
        return self.proc(text=[text], images=ims, return_tensors="pt")

    def geometry(self, T_prev2cur, dt):
        T = np.asarray(T_prev2cur, np.float64); I = np.eye(4)
        pc = self.TG.prev_calib(dict(l2g=(T[:3, :3], T[:3, 3]), calib=self.calib), dict(l2g=(I[:3, :3], I[:3, 3])))
        if not 0.0 <= dt <= 1.0 + 1e-6:
            raise ValueError(f"이전 프레임 간격 {dt}")
        return dict(P=self.M.proj_mats(self.calib), P_prev=self.M.proj_mats(pc), dt_prev=np.float32(dt))


class OnlineVLM(PromptB2D):
    def __init__(self, device="cuda"):
        import torch
        from transformers import Qwen2VLForConditionalGeneration
        from tools.b2d_v4hs2 import build_geom as BG
        from extract_cache_v4h import decoded_array
        e = os.environ
        self.vlm, self.head_path, self.fold = os.path.realpath(e["PLWAM_VLM"]), os.path.realpath(e["PLWAM_HEAD"]), e["PLWAM_FOLD"]
        if self.fold not in ("A", "B"):
            raise ValueError("PLWAM_FOLD=A|B")
        super().__init__(self.vlm, agent_calib())
        self.torch, self.BG, self.dec_arr = torch, BG, decoded_array
        self.tau = BG.load_tau(e["PLWAM_TAU"])[self.fold]
        self._check_cache(e["PLWAM_CACHE"])
        torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
        M = self.M; t0 = time.time(); self.dev = device
        fm = Qwen2VLForConditionalGeneration.from_pretrained(self.vlm, torch_dtype=torch.float32, attn_implementation="sdpa")
        fm.model.layers = fm.model.layers[:M.LAYER]; fm.lm_head = None
        self.fm = fm.to(device).eval(); self.cap = {}
        fm.model.layers[M.LAYER - 1].register_forward_hook(lambda m, i, o: self.cap.__setitem__("h", o[0]))
        self.head = M.RegHead3D2(); self.head.load_state_dict(torch.load(self.head_path, map_location="cpu", weights_only=True))
        self.head = self.head.to(device).eval()
        for p in list(fm.parameters()) + list(self.head.parameters()):
            p.requires_grad_(False)
        self.cond, self.ms = None, []
        print(f"[PL-WAM] 비전-언어 모델 {self.fold} 적재 {time.time() - t0:.0f} s, τ {self.tau}", flush=True)

    def _check_cache(self, root):
        import extract_teacher_cache_v2 as X
        m = json.load(open(os.path.join(root, "context/_meta.json"))); self.L_ctx = int(m["L"])
        t = m["teachers"][self.fold]; h = hashlib.sha256(open(self.head_path, "rb").read()).hexdigest()
        bad = [k for k, a, b in (("병합 모델", t["checkpoint_sha"], X.checkpoint_sha(self.vlm)), ("회귀 머리", t["head_sha256"], h),
                                 ("system", t["system_sha256"], self.t["system_sha256"]), ("지시문", t["instruction_sha256"], [self.t["instruction_sha256"]])) if a != b]
        if bad or m["dataset"] != "bench2drive":
            raise RuntimeError(f"학습 캐시와 다른 모델·문장: {bad} ({root})")

    def forward(self, enc, g):
        """enc·g → (H_ctx (L,1536), Q (300,256), decoded (300,23))."""
        torch, M = self.torch, self.M
        from torch.nn.attention import SDPBackend, sdpa_kernel
        e = {k: v.to(self.dev) for k, v in enc.items()}; e["pixel_values"] = e["pixel_values"].float(); ids = e["input_ids"]
        t_ = lambda x: torch.as_tensor(x, device=self.dev)[None].float()
        with torch.no_grad(), torch.autocast("cuda", enabled=False), sdpa_kernel([SDPBackend.MATH]):
            self.S.lm_forward(self.fm, e, "mrope"); h = self.cap.pop("h")
            cur, prev = M.frame_feats(h, ids, self.IMG)
            outs = self.head(cur.float(), t_(g["P"]), prev.float(), t_(g["P_prev"]), t_(g["dt_prev"]))
        pos, _ = self.LY.context_positions(ids[0].tolist(), self.IMG, self.VEND, self.IMEND, range(6, 12))
        if len(pos) != self.L_ctx:
            raise RuntimeError(f"context 길이 {len(pos)} != 학습 캐시 {self.L_ctx}")
        dec = self.dec_arr(self.B2.H.decode(outs, 0))
        return h[0][pos], outs[-1]["q"][0], dec

    def __call__(self, sim_t, cams, cams_prev, prev_available, tick_data, ego, ego_line=None, **_):
        torch = self.torch; c = self.cond; self.cond = None
        if c is None or bool(prev_available) != (c["dt"] > 0):
            raise RuntimeError(f"이전 프레임 조건이 없다/어긋난다: {c}, prev_available {prev_available}")
        t0 = time.perf_counter()
        user, line = self.user(self.TB.command_value(tick_data["command"]), self.TB.target_point_from_tick(tick_data), ego, ego_line)
        H, Q, dec = self.forward(self.encode(cams_prev, cams, user), self.geometry(c["T_prev2cur"], c["dt"]))
        if not (bool(torch.isfinite(H).all()) and bool(torch.isfinite(Q).all())):
            raise FloatingPointError("비유한 비전-언어 모델 출력")
        hid = torch.zeros(1, self.L_ctx + RH_LEN, 1536, dtype=torch.bfloat16, device=self.dev)
        hid[0, :self.L_ctx] = H.to(torch.bfloat16); hid[0, self.L_ctx:, :RH_DIM] = Q.to(torch.bfloat16)
        typ = torch.zeros(1, self.L_ctx + RH_LEN, dtype=torch.long, device=self.dev); typ[:, self.L_ctx:] = RH_TYPE
        obj, _, _ = self.BG.rows(dec, self.tau)
        self.ms.append((time.perf_counter() - t0) * 1e3)
        return dict(qwen_hidden=hid, qwen_mask=torch.ones_like(typ, dtype=torch.uint8), qwen_type=typ, ego_line=line,
                    geom=dict(obj=obj, mp=self.BG.empty_map()), t=float(sim_t))


_ONE = None


def build(device="cuda"):
    """LAQ_TEACHER_BUILDER=vlm_online_b2d:build — 경로마다 불려도 같은 객체를 돌려준다."""
    global _ONE
    if _ONE is None:
        _ONE = OnlineVLM(device)
    _ONE.cond = None
    return _ONE


if __name__ == "__main__":
    if sys.argv[1:] != ["--extract_template"]:
        sys.exit(__doc__)
    extract_template()
