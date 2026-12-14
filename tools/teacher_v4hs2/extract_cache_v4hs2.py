# 신규(2026-12-14): 교사 v4HS2 학생 캐시 — tools/teacher_v4hs/extract_cache_v4hs_AB.py(v4HS, 18 층 reghead) 사본을 v4HS2 에 맞춘 새 파일(원본 무수정).
#   바뀐 점: (1) 순전파·context·회귀 머리 모두 20 층(head_v4hs2.LAYER, layers[19] 출력, norm 전 — SFT 의 hidden_states[20] 과 같은 값),
#   (2) 회귀 머리 = RegHead3D2(투영 표집, 현재 + 1.0 s 전 프레임, dt_prev) — 입력은 SFT(sft_v4hs2.joint_loss_v4hs2)와 같은
#       M.frame_feats·sft_v4hs2.geometry(P, P_prev, dt_prev), (3) teacher_version "v4HS2", 출력 폴더 이름에 laq_cache_v4hs2 필수,
#   (4) --assign holdout: 교사 자기 fold 의 train 보류 장면(τ 선택용, 사용자·논문: "τ 는 fold 마다 학습 분할 보류 장면에서 F1 최대")을
#       reghead 만 별도 폴더에 쓴다(context 생략), (5) --device cpu 는 시험(dry-run) 전용.
#   정밀도: fp32, TF32 끔, SDPA math(사용자 규칙 — 기하정보 언어 모델은 fp32). 저장 형식은 학생 로더 규약대로 bf16(LoadTeacherCacheNusc*).
"""v4HS2 학생 캐시 추출(접두 순전파 1 번: 20 층까지, 답 생성 없음).
표본마다(2-fold 교차 배정: 교사 A → train.B + val.B, 교사 B → train.A + val.A — 표본은 그 표본으로 학습하지 않은 fold 모델이 처리):
  context/<token>.pt = {'hidden': (3999, 1536) bf16, 'attn_mask': (3999,) uint8}  현재 프레임 6 캠 영상 토큰 3,072 + user 텍스트 927
  reghead/<token>.pt = {'hidden': (300, 256) bf16, 'attn_mask': (300,) uint8, 'decoded': (300, 23) float32}
  _index/teacher_<T>[.shard<k>of<N>].jsonl  (학생 로더 LoadTeacherCacheNuscLightA 규약)
사용: CUDA_VISIBLE_DEVICES=2 python tools/teacher_v4hs2/extract_cache_v4hs2.py --teacher A --model_fp32 <merged_A_fp32> \
        --head <sft_foldA_last/final_ema/reghead.pt> --out_root data/nuscenes/laq_cache_v4hs2 [--shard k/N] [--max_samples 8] [--assign holdout]"""
import argparse
import datetime
import hashlib
import json
import os
import sys
import time
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
for p in ("tools/vla_teacher", "tools/teacher_v4", "tools/teacher_v4h", "tools/teacher_v4hs"):
    sys.path.insert(0, os.path.join(ROOT, p))
sys.path.insert(0, HERE)
import extract_teacher_cache_v2 as X  # noqa: E402
import laq_cache_layout as LY  # noqa: E402
import sft_common as S  # noqa: E402
import sft_v4 as SV  # noqa: E402
import head_v4h as H  # noqa: E402
import head_v4hs2 as M  # noqa: E402
import sft_v4hs2 as S2  # noqa: E402
from extract_cache_v4h import DECODED_COLS, STRIP, TOK_PER_CAM, decoded_array, V4_DIR  # noqa: E402

TAG = "신규(2026-12-14): 교사 v4HS2 캐시(접두 순전파 1 번: 20 층 context + RegHead3D2 질의 특징)"
OPTION = "inference_light_A"          # 학생 로더 규약(LoadTeacherCacheNuscLightA*) 그대로
CONSTRAINT = "none_prefix_only_A"
TEACHER_VERSION = "v4HS2"
ABSENT = ("detection", "tracking", "motion", "map", "plan", "action")


def sha_file(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", choices=["A", "B"], required=True)
    ap.add_argument("--model_fp32", required=True)
    ap.add_argument("--head", required=True, help="final_ema/reghead.pt (RegHead3D2)")
    ap.add_argument("--out_root", required=True)
    ap.add_argument("--assign", choices=["cross", "holdout"], default="cross")
    ap.add_argument("--shard", default=None, help="k/N 연속 구간(서로소)")
    ap.add_argument("--max_samples", type=int, default=0, help="시험 전용")
    ap.add_argument("--max_vram_gb", type=float, default=60.0)
    ap.add_argument("--batch", type=int, default=1, help="같은 길이 표본만 한 묶음(채움 없음)")
    ap.add_argument("--device", choices=["cuda", "cpu"], default="cuda", help="cpu = 시험(dry-run) 전용")
    ap.add_argument("--test_base", action="store_true",
                    help="시험 전용: 병합 전 출발 모델(fold·화소·v4hs2 meta 검사 생략)로 경로·형상만 확인. --max_samples 와 dryrun 출력 폴더 필수")
    a = ap.parse_args()
    if a.test_base and (not a.max_samples or "dryrun" not in str(Path(a.out_root).resolve())):
        raise SystemExit("[거부] --test_base 는 --max_samples 와 경로에 dryrun 이 든 출력 폴더에서만")
    root = Path(a.out_root).resolve()
    if "laq_cache_v4hs2" not in root.name:
        raise SystemExit(f"[거부] 출력 {root} — 이름에 laq_cache_v4hs2 가 있는 새 폴더만 허용(기존 캐시 덮어쓰기 금지)")
    dev = S.require_gpu_env(allow_cpu=(a.device == "cpu"))
    if a.device == "cpu" and dev != "cpu":
        raise SystemExit("--device cpu 는 CUDA_VISIBLE_DEVICES='' 와 함께")
    import numpy as np
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from transformers import AutoProcessor, Qwen2VLForConditionalGeneration
    if dev != "cpu":
        tot = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, a.max_vram_gb * 2 ** 30 / tot), 0)
    LY.TOKENS_PER_CAM = TOK_PER_CAM

    meta32 = S.load_meta(a.model_fp32)
    fdoc, _ = S.load_fold_split(S.FOLD_FILE)
    f_ = meta32.get("fold") or {}
    if f_.get("fold") != a.teacher or f_.get("fold_sha256") != fdoc["sha256"]:
        raise SystemExit(f"[거부] 병합 모델 meta 가 교사 {a.teacher}·분할과 다르다: {f_}")
    if a.test_base:
        print("[시험] --test_base: 화소·v4hs2 meta 검사 생략(결과 아님)", flush=True)
    elif meta32.get("pixels") != SV.PIXELS:
        raise SystemExit(f"[거부] 병합 모델 화소 {meta32.get('pixels')} != {SV.PIXELS}")
    elif (meta32.get("v4hs2") or {}).get("teacher_version") != TEACHER_VERSION or meta32.get("merged_dtype") != "fp32":
        raise SystemExit(f"[거부] 병합 모델이 v4HS2 fp32 병합본이 아니다: v4hs2={meta32.get('v4hs2')} merged_dtype={meta32.get('merged_dtype')}")
    if a.assign == "cross":
        items, fdoc, _ = X.assigned_records(Path(V4_DIR), S.FOLD_FILE, a.teacher)
    else:   # 교사 자기 fold 의 보류 장면(학습에 안 쓴 train 장면) — τ 선택 전용
        _, ho, *_ = S.fold_select(S.load_records(Path(V4_DIR), "train"), a.teacher, os.path.join(ROOT, S.FOLD_FILE))
        items = [(f"holdout.{a.teacher}", r) for r in ho]
    n_assigned = len(items)
    sk = sn = None
    if a.shard:
        sk, sn = (int(x) for x in a.shard.split("/"))
        if not (0 <= sk < sn):
            raise SystemExit(f"--shard {a.shard}")
        per = -(-len(items) // sn)
        items = items[sk * per:(sk + 1) * per]
    if a.max_samples:
        items = items[:a.max_samples]
    items = [(p, {k: v for k, v in r.items() if k not in STRIP}) for p, r in items]
    if not items:
        print(f"DONE teacher_{a.teacher} 이번 0 (빈 구간)", flush=True)
        return

    proc = AutoProcessor.from_pretrained(a.model_fp32, min_pixels=SV.PIXELS, max_pixels=SV.PIXELS)
    tok = proc.tokenizer
    if len(tok) != meta32["vocab_after"] and not a.test_base:
        raise SystemExit(f"토크나이저 {len(tok)} != 학습 {meta32['vocab_after']}")
    ids_of = tok.convert_tokens_to_ids
    IMG, VEND, IMEND = ids_of("<|image_pad|>"), ids_of("<|vision_end|>"), ids_of("<|im_end|>")

    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    fm = Qwen2VLForConditionalGeneration.from_pretrained(a.model_fp32, torch_dtype=torch.float32, attn_implementation="sdpa")
    LAYER = M.LAYER
    fm.model.layers = fm.model.layers[:LAYER]
    fm.lm_head = None
    fm.to(dev).eval()
    cap = {}
    fm.model.layers[LAYER - 1].register_forward_hook(lambda m, i, o: cap.__setitem__("h", o[0]))   # layers[19] 출력, norm 전 = hidden_states[20]
    head = M.RegHead3D2().to(dev).eval()
    head.load_state_dict(torch.load(a.head, map_location="cpu", weights_only=True))
    for p in list(fm.parameters()) + list(head.parameters()):
        p.requires_grad_(False)
    D = int(fm.config.hidden_size)

    r0 = items[0][1]
    sys0 = S.system_text(r0, "data")
    n_user = len(tok(S.build_user_text(r0), add_special_tokens=False)["input_ids"])
    L_ctx = 6 * TOK_PER_CAM + n_user
    pos_sha = X.sha_text(f"ctx{L_ctx}|prev_first|v4hs2|prefix_only_A|layer{LAYER}")
    instr = sorted({(r.get("prompt_parts") or {}).get("instruction", "") for _, r in items})
    ck_sha, hd_sha = X.checkpoint_sha(a.model_fp32), sha_file(a.head)
    # 수정(2026-12-14): 검토 2 — update_meta 의 교사 체크포인트 일치 검사는 키 checkpoint_sha 를 본다 → 같이 기록(다른 병합본·머리로 만든 구간이 섞이면 거부)
    tinfo = dict(checkpoint_fp32=str(Path(a.model_fp32).resolve()), checkpoint_fp32_sha=ck_sha, checkpoint_sha=ck_sha,
                 head=str(Path(a.head).resolve()), head_sha256=hd_sha,
                 teacher_meta_sha256=X.file_sha256(Path(a.model_fp32) / "teacher_meta.json"),
                 fold=a.teacher, assign=a.assign, n_assigned=n_assigned,
                 generate=(fdoc["assignment"][f"teacher_{a.teacher}"]["generate"] if a.assign == "cross" else f"holdout.{a.teacher}"),
                 fold_sha256=fdoc["sha256"], system_sha256=X.sha_text(sys0), instruction_sha256=[X.sha_text(s) for s in instr],
                 data_dir=V4_DIR, script_sha256=sha_file(__file__), layout_sha256=sha_file(LY.__file__),
                 head_module_sha256=sha_file(M.__file__), prompt_mode=X.PROMPT_MODE,
                 forward=dict(answer_generated=False, hidden_dtype=f"fp32(layers ≤ {LAYER}, sdpa math, TF32 off), head fp32",
                              batch=a.batch, padding="none(same-length batches)", inference_path_same_as_cache=True,
                              image=f"{SV.IMG_W}x{SV.IMG_H} bicubic", frames="[t-1.0s, t]", add_generation_prompt=True,
                              head_inputs="frame_feats(cur, prev) + sft_v4hs2.geometry(P, P_prev, dt_prev)"),
                 started=datetime.datetime.now().isoformat(timespec="seconds"))
    folders = ("context", "reghead") if a.assign == "cross" else ("reghead",)
    common = dict(dtype="bfloat16", positions_sha256=pos_sha, prompt_mode=X.PROMPT_MODE, ego_in_prompt=True,
                  teacher_version=TEACHER_VERSION, created_by=TAG, cache_option=OPTION, constrained_decoding=CONSTRAINT,
                  folders_present=list(folders), answer_folders_absent=list(ABSENT),
                  absent_reason="추론 때 기하정보 언어 모델은 20 층 접두 순전파 1 번만, 답 생성 없음 → 답 폴더는 만들지 않음")
    if "context" in folders:
        X.update_meta(root / "context", dict(folder="context", L=L_ctx, hidden_dim=D, layer=LAYER, **common,
                                             description=f"현재 프레임 6 캠 영상 토큰 {6 * TOK_PER_CAM}(블록 6..11, 448×896) + user 텍스트 {n_user}",
                                             format="{'hidden': (L, D) bf16, 'attn_mask': (L,) uint8}", source="teacher prefix forward (GT 아님)"),
                      a.teacher, tinfo)
    X.update_meta(root / "reghead", dict(folder="reghead", L=300, hidden_dim=256, layer=LAYER, **common,
                                         format="{'hidden': (300, 256) bf16, 'attn_mask': (300,) uint8, 'decoded': (300, 23) float32}",
                                         decoded_cols=DECODED_COLS,
                                         description="v4HS2 3D 회귀 머리(RegHead3D2) 마지막 층 질의 특징 + 해독 값"),
                  a.teacher, tinfo)
    idx_dir = root / "_index"; idx_dir.mkdir(parents=True, exist_ok=True)
    idx_path = idx_dir / (f"teacher_{a.teacher}.jsonl" if sk is None else f"teacher_{a.teacher}.shard{sk}of{sn}.jsonl")
    if idx_path.exists():   # 수정(2026-12-14): 검토 1 — 쓰는 중에 죽어 마지막 줄이 잘렸으면(줄바꿈 없음) 그 줄만 버리고 이어서(그 표본은 다시 계산)
        raw = idx_path.read_bytes()
        if raw and not raw.endswith(b"\n"):
            keep = raw[:raw.rfind(b"\n") + 1]
            print(f"[이어서] {idx_path.name}: 잘린 마지막 줄 {len(raw) - len(keep)} 바이트 버림", flush=True)
            with open(idx_path, "r+b") as fh:
                fh.truncate(len(keep))
    index = X.read_index(idx_path)
    todo = [(p, r) for p, r in items if r["token"] not in index]
    print(f"[v4HS2 cache] teacher_{a.teacher} {a.assign} 배정 {n_assigned} (이번 {len(items)}) 완료 {len(items) - len(todo)} 할 일 {len(todo)} "
          f"| L_ctx {L_ctx} | 층 {LAYER} | {dev} -> {root}", flush=True)
    fidx = open(idx_path, "a")
    t0, done, t_wait = time.time(), 0, 0.0

    def prep(part, r):   # CPU 쪽(영상 읽기·크기 변환·토큰화·보정값) — 다음 묶음을 스레드로 미리 준비(결과 동일)
        if S.system_text(r, "data") != sys0:
            raise RuntimeError(f"{r['token']}: system 문장이 표본마다 다르다")
        n_img = 6 * (len(r["cams_past"]) + 1)
        if n_img != 12:
            raise RuntimeError(f"{r['token']}: 영상 {n_img} != 12")
        text = proc.apply_chat_template(S.build_messages(sys0, S.build_user_text(r), n_img), tokenize=False, add_generation_prompt=True)
        enc = proc(text=[text], images=SV.load_images_v4(r), return_tensors="pt")
        split = part.split(".")[0]
        g = S2.geometry(r, "train" if split == "holdout" else split)
        return enc, g

    S2.frame_meta("train"); S2.frame_meta("val")   # 수정(2026-12-14): 검토 2 — 준비 스레드들이 지연 적재를 동시에 하다 반쯤 찬 사전을 읽지 않게 미리 적재
    from concurrent.futures import ThreadPoolExecutor
    pool = ThreadPoolExecutor(4)
    B = max(1, a.batch)
    chunks = [todo[k:k + B] for k in range(0, len(todo), B)]
    futs = [pool.submit(lambda c: [prep(p, r) for p, r in c], c) for c in chunks[:2]]
    for ci_, ch in enumerate(chunks):
        tw = time.time(); encs = futs[ci_].result(); t_wait += time.time() - tw
        if ci_ + 2 < len(chunks):
            futs.append(pool.submit(lambda c: [prep(p, r) for p, r in c], chunks[ci_ + 2]))
        futs[ci_] = None
        groups = {}
        for j, (e, _) in enumerate(encs):                    # 같은 길이끼리만 묶는다(채움 없음 — 표본 하나 계산과 같은 입력)
            groups.setdefault(int(e["input_ids"].shape[1]), []).append(j)
        res = [None] * len(ch)
        for _, js in groups.items():
            b1 = dict(input_ids=torch.cat([encs[j][0]["input_ids"] for j in js]).to(dev),
                      attention_mask=torch.cat([encs[j][0]["attention_mask"] for j in js]).to(dev),
                      pixel_values=torch.cat([encs[j][0]["pixel_values"] for j in js]).to(dev, torch.float32),
                      image_grid_thw=torch.cat([encs[j][0]["image_grid_thw"] for j in js]).to(dev))
            ids = b1["input_ids"]
            Pc = torch.stack([torch.from_numpy(encs[j][1]["P"]) for j in js]).to(dev)
            Pp = torch.stack([torch.from_numpy(encs[j][1]["P_prev"]) for j in js]).to(dev)
            dtp = torch.tensor([float(encs[j][1]["dt_prev"]) for j in js], dtype=torch.float32, device=dev)
            with torch.no_grad(), sdpa_kernel([SDPBackend.MATH]):
                S.lm_forward(fm, b1, "mrope")
                cur, prev = M.frame_feats(cap["h"], ids, IMG)
                outs = head(cur, Pc, prev, Pp, dtp)          # SFT(sft_v4hs2.joint_loss_v4hs2)와 같은 호출
            for bb, j in enumerate(js):
                r = ch[j][1]
                ctx = None
                if "context" in folders:
                    ctx_pos, (ua, ub) = LY.context_positions(ids[bb].tolist(), IMG, VEND, IMEND, range(6, 12))
                    if len(ctx_pos) != L_ctx:
                        raise RuntimeError(f"{r['token']}: context {len(ctx_pos)} != {L_ctx}")
                    if tok.decode(ids[bb, ua:ub].tolist()) != S.build_user_text(r):
                        raise RuntimeError(f"{r['token']}: context 텍스트 구간이 user 텍스트와 다르다")
                    ctx = cap["h"][bb][ctx_pos].float()
                res[j] = (ctx, decoded_array(H.decode(outs, bb)), outs[-1]["q"][bb])
        for j, (part, r) in enumerate(ch):
            ctx, dec, qf = res[j]
            if not (np.isfinite(dec).all() and bool(torch.isfinite(qf).all()) and (ctx is None or bool(torch.isfinite(ctx).all()))):
                raise FloatingPointError(f"{r['token']}: 비유한 은닉·머리 출력 — 원인 진단 필요(건너뛰지 않음)")
            if ctx is not None:
                v = ctx.to("cpu", torch.bfloat16).contiguous()
                if tuple(v.shape) != (L_ctx, D):
                    raise RuntimeError(f"{r['token']} context: {tuple(v.shape)}")
                X.atomic_torch_save({"hidden": v, "attn_mask": torch.ones(L_ctx, dtype=torch.uint8)}, root / "context" / f"{r['token']}.pt")
            X.atomic_torch_save({"hidden": qf.to("cpu", torch.bfloat16).contiguous(), "attn_mask": torch.ones(300, dtype=torch.uint8),
                                 "decoded": torch.from_numpy(dec)}, root / "reghead" / f"{r['token']}.pt")
            e = dict(token=r["token"], teacher=a.teacher, part=part, scene_token=r["scene_token"], layout_ok=True, context_len=L_ctx,
                     constrained_decoding=CONSTRAINT, cache_option=OPTION, forward_dtype="fp32", teacher_version=TEACHER_VERSION,
                     checkpoint_sha=ck_sha, head_sha256=hd_sha,
                     reghead_n_ge_0p3=int((dec[:, 0] >= 0.3).sum()), reghead_score_max=float(dec[:, 0].max()))
            fidx.write(json.dumps(e, ensure_ascii=False) + "\n"); fidx.flush(); os.fsync(fidx.fileno())
            done += 1
        if done % 40 < B or done == len(todo):
            el = time.time() - t0
            pk = torch.cuda.max_memory_allocated() / 2 ** 30 if dev != "cpu" else 0.0
            print(f"  [{done}/{len(todo)}] {el / done:.2f}s/표본 (CPU 준비 대기 {t_wait / done:.2f}s) peak {pk:.1f} GB "
                  f"ETA {(len(todo) - done) * el / done / 3600:.2f}h", flush=True)
    fidx.close(); pool.shutdown()
    index = X.read_index(idx_path)
    mine = [r["token"] for _, r in items if r["token"] in index]
    summ = dict(n_done=len(mine), finished=datetime.datetime.now().isoformat(timespec="seconds"))
    if sk is not None:
        summ = {f"shard{sk}of{sn}": summ}
    for k in folders:
        L, Dk = (L_ctx, D) if k == "context" else (300, 256)
        X.update_meta(root / k, dict(folder=k, L=L, hidden_dim=Dk, layer=LAYER, **common), a.teacher, {**tinfo, **summ})
    print(f"DONE teacher_{a.teacher} 이번 {done} ({time.time() - t0:.0f}s) | {summ}", flush=True)


if __name__ == "__main__":
    main()
