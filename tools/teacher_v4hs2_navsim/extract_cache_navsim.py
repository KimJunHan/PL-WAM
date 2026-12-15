# 신규(2026-12-15): v4HS2 NAVSIM 학생 캐시 — 파일 형식·색인·meta 키는 nuScenes tools/teacher_v4hs2/extract_cache_v4hs2.py 와 같다(원본은 6 캠·12 장·nuScenes 분할이 고정이라 새로 씀).
"""표본마다 접두 순전파 1 번(20 층, fp32, SDPA math, 답 생성 없음):
  context/<token>.pt = {'hidden': (L, 1536) bf16, 'attn_mask'}  현재 전방 3 캠 1,536 + user 텍스트
  reghead/<token>.pt = {'hidden': (300, 256) bf16, 'attn_mask', 'decoded': (300, 23) f32}
--split navtrain|navtest|navhard = 그 교사가 학습하지 않은 로그(make_cache_inputs.py 배정), holdout = 교사 자기 fold 보류 로그(τ 용, reghead 만).
navtrain·navtest 는 한 폴더(학생 자료), navhard·holdout 은 따로 둔다(학생 캐시의 token 집합 검사가 섞이지 않게).
사용: CUDA_VISIBLE_DEVICES=0 python tools/teacher_v4hs2_navsim/extract_cache_navsim.py --teacher A --split navtrain --model_fp32 <병합본> \
        --head <final_ema/reghead.pt> --out_root data/navsim/laq_cache_v4hs2 --shard 0/8"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common_run as CR  # noqa: E402
import extract_cache_v4hs2 as C2  # noqa: E402  (상수·저장·meta 도우미)

S, SN2, MN, X, LY, H = CR.S, CR.SN2, CR.MN, C2.X, C2.LY, C2.H
ROOTS = dict(navtrain="laq_cache_v4hs2", navtest="laq_cache_v4hs2", navhard="laq_cache_v4hs2_navhard", holdout="laq_cache_v4hs2_holdout")
META_SPLIT = dict(navtrain="train", holdout="train", navtest="navtest", navhard="navhard")


def records(split, teacher):
    if split == "holdout":
        rs = [dict({k: v for k, v in r.items() if k not in C2.STRIP}, part=f"holdout.{teacher}") for r in SN2.read_fold(teacher, "holdout")]
    else:
        rs = []
        for ln in open(os.path.join(SN2.TGT_DIR, "cache_inputs", f"{split}.jsonl")):
            r = json.loads(ln)
            if r["teacher"] == teacher:
                rs.append(SN2.localize(r))
    tr, _, d, _ = SN2.fold_tokens(teacher)
    logs = {r["scene_token"] for r in rs}
    if logs & tr or (split != "holdout" and logs & set(d["train"][teacher]["scenes"])):
        raise SystemExit(f"[거부] 교사 {teacher} 가 학습한 로그가 {split} 에 있다")
    return rs, d


def check_model(meta, teacher, d, test_base):
    f = meta.get("fold") or {}
    if f.get("fold") != teacher or f.get("fold_sha256") != d["sha256"] or meta.get("merged_dtype") != "fp32":
        raise SystemExit(f"[거부] 병합 모델이 NAVSIM 교사 {teacher}·현재 분할·fp32 가 아니다: {f.get('fold')} {meta.get('merged_dtype')}")
    if test_base:
        print("[시험] --test_base: 화소·v4hs2 표식 검사 생략(결과 아님)", flush=True); return
    if meta.get("pixels") != CR.SV.PIXELS or meta.get("num_cams") != SN2.CAM_N or (meta.get("v4hs2") or {}).get("teacher_version") != C2.TEACHER_VERSION:
        raise SystemExit(f"[거부] v4HS2 NAVSIM 병합본이 아니다: pixels {meta.get('pixels')} cams {meta.get('num_cams')} {meta.get('v4hs2')}")


def index_path(root, teacher, split, shard):
    return root / "_index" / f"teacher_{teacher}.{split}.shard{shard.replace('/', 'of')}.jsonl"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", choices=["A", "B"], required=True)
    ap.add_argument("--split", choices=list(ROOTS), required=True)
    ap.add_argument("--model_fp32", required=True)
    ap.add_argument("--head", required=True)
    ap.add_argument("--out_root", required=True)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max_samples", type=int, default=0, help="시험 전용")
    ap.add_argument("--max_vram_gb", type=float, default=60.0)
    ap.add_argument("--device", choices=["cuda", "cpu"], default="cuda", help="cpu = 시험 전용")
    ap.add_argument("--test_base", action="store_true", help="시험 전용: 출발 모델로 경로·모양만. --max_samples 와 dryrun 폴더 필수")
    a = ap.parse_args()
    root = Path(a.out_root).resolve()
    if a.test_base and (not a.max_samples or "dryrun" not in str(root)):
        raise SystemExit("[거부] --test_base 는 --max_samples·dryrun 폴더에서만")
    if root.name != ROOTS[a.split]:
        raise SystemExit(f"[거부] {a.split} 캐시 폴더 이름은 {ROOTS[a.split]} 이어야 한다: {root}")
    dev = S.require_gpu_env(allow_cpu=a.device == "cpu")
    if dev != a.device:
        raise SystemExit(f"--device {a.device} 와 CUDA_VISIBLE_DEVICES 가 맞지 않는다")
    import numpy as np
    import torch
    if dev == "cuda":
        torch.cuda.set_per_process_memory_fraction(min(1.0, a.max_vram_gb * 2 ** 30 / torch.cuda.get_device_properties(0).total_memory), 0)
    LY.TOKENS_PER_CAM = C2.TOK_PER_CAM
    items, d = records(a.split, a.teacher)
    n_assigned = len(items)
    meta = S.load_meta(a.model_fp32); check_model(meta, a.teacher, d, a.test_base)
    k, n = (int(x) for x in a.shard.split("/"))
    if not 0 <= k < n:
        raise SystemExit(f"--shard {a.shard}")
    per = -(-n_assigned // n); items = items[k * per:(k + 1) * per]
    if a.max_samples:
        items = items[:a.max_samples]
    proc, IMG = CR.processor(a.model_fp32); tok = proc.tokenizer
    if len(tok) != meta["vocab_after"]:
        raise SystemExit(f"토크나이저 {len(tok)} != 학습 {meta['vocab_after']}")
    VEND, IMEND = (tok.convert_tokens_to_ids(t) for t in ("<|vision_end|>", "<|im_end|>"))
    n_user = len(tok(S.build_user_text(items[0]), add_special_tokens=False)["input_ids"]); L = MN.N_TOK + n_user
    ck, hd = X.checkpoint_sha(a.model_fp32), C2.sha_file(a.head)
    folders = ("reghead",) if a.split == "holdout" else ("context", "reghead")
    common = dict(dtype="bfloat16", dataset="navsim", positions_sha256=X.sha_text(f"ctx{L}|prev_first|v4hs2|navsim3cam|prefix_only_A|layer{MN.LAYER}"),
                  prompt_mode=X.PROMPT_MODE, ego_in_prompt=True, teacher_version=C2.TEACHER_VERSION, layer=MN.LAYER, cache_option=C2.OPTION,
                  constrained_decoding=C2.CONSTRAINT, folders_present=list(folders), answer_folders_absent=list(C2.ABSENT))
    tinfo = dict(checkpoint=str(Path(a.model_fp32).resolve()), checkpoint_sha=ck, head=str(Path(a.head).resolve()), head_sha256=hd, fold=a.teacher,
                 fold_sha256=d["sha256"], **{f"n_assigned_{a.split}": n_assigned})
    for f in folders:
        dim = (L, 1536) if f == "context" else (300, 256)
        X.update_meta(root / f, dict(folder=f, L=dim[0], hidden_dim=dim[1], **common, **({} if f == "context" else dict(decoded_cols=C2.DECODED_COLS, head_classes=list(MN.CLASSES)))),
                      a.teacher, tinfo)
    ip = index_path(root, a.teacher, a.split, a.shard); ip.parent.mkdir(parents=True, exist_ok=True)
    if ip.exists():                                    # 쓰다 죽어 잘린 마지막 줄만 버린다(그 표본은 다시 계산)
        raw = ip.read_bytes()
        if raw and not raw.endswith(b"\n"):
            with open(ip, "r+b") as fh:
                fh.truncate(raw.rfind(b"\n") + 1)
    index = X.read_index(ip)
    if any(e["checkpoint_sha"] != ck or e["head_sha256"] != hd for e in index.values()):
        raise SystemExit(f"[거부] {ip}: 다른 병합본·머리로 만든 줄이 있다")
    todo = [r for r in items if r["token"] not in index]
    print(f"[v4HS2 navsim cache] 교사 {a.teacher} {a.split} {a.shard}: 배정 {n_assigned}, 이번 {len(items)}, 할 일 {len(todo)} | L {L} → {root}", flush=True)
    if not todo:
        print("DONE 0", flush=True); return
    SN2.install_modules()
    SN2.S2.frame_meta(META_SPLIT[a.split])            # 작업 프로세스들이 나눠 쓰게 먼저 읽는다
    fm, cap = CR.prefix_model(a.model_fp32, dev)
    head = MN.RegHead3D2Nav().to(dev).eval().requires_grad_(False)
    head.load_state_dict(torch.load(a.head, map_location="cpu", weights_only=True))
    t0, done = time.time(), 0
    with open(ip, "a") as fidx:
        for it in CR.loader(CR.PrefixDS(todo, proc, META_SPLIT[a.split]), a.batch, a.workers):
            h, ids = CR.forward(fm, cap, [e for e, _ in it], dev)
            g = [q for _, q in it]
            P, Pp = (torch.stack([torch.from_numpy(q[k]) for q in g]).to(dev) for k in ("P", "P_prev"))
            dt = torch.tensor([float(q["dt_prev"]) for q in g], dtype=torch.float32, device=dev)
            cur, prev = MN.frame_feats(h, ids, IMG)
            with torch.no_grad():
                outs = head(cur, P, prev, Pp, dt)
            for b in range(len(it)):
                r = todo[done]; t = r["token"]
                dec, qf = C2.decoded_array(H.decode(outs, b)), outs[-1]["q"][b]
                ok = np.isfinite(dec).all() and bool(torch.isfinite(qf).all()) and bool(torch.isfinite(h[b]).all())
                if not ok:
                    raise FloatingPointError(f"{t}: 비유한 은닉·머리 출력 — 원인 진단 필요(건너뛰지 않음)")
                if "context" in folders:
                    pos, (ua, ub) = LY.context_positions(ids[b].tolist(), IMG, VEND, IMEND, range(3, 6), n_blocks=6)
                    if len(pos) != L or tok.decode(ids[b, ua:ub].tolist()) != S.build_user_text(r):
                        raise RuntimeError(f"{t}: context {len(pos)} != {L} 또는 텍스트 구간이 user 텍스트와 다르다")
                    X.atomic_torch_save({"hidden": h[b][pos].to("cpu", torch.bfloat16).clone(), "attn_mask": torch.ones(L, dtype=torch.uint8)}, root / "context" / f"{t}.pt")
                X.atomic_torch_save({"hidden": qf.to("cpu", torch.bfloat16).clone(), "attn_mask": torch.ones(300, dtype=torch.uint8),
                                     "decoded": torch.from_numpy(dec)}, root / "reghead" / f"{t}.pt")
                fidx.write(json.dumps(dict(token=t, teacher=a.teacher, part=r["part"], split=a.split, scene_token=r["scene_token"], layout_ok=True, context_len=L,
                                           constrained_decoding=C2.CONSTRAINT, cache_option=C2.OPTION, forward_dtype="fp32", teacher_version=C2.TEACHER_VERSION,
                                           checkpoint_sha=ck, head_sha256=hd, reghead_score_max=float(dec[:, 0].max()))) + "\n")
                done += 1
            fidx.flush(); os.fsync(fidx.fileno())
            if done % 200 < len(it) or done == len(todo):
                el = time.time() - t0
                print(f"  {done}/{len(todo)} {el / done:.3f} s/표본 ETA {(len(todo) - done) * el / done / 3600:.2f} h", flush=True)
    print(f"DONE {done}", flush=True)


if __name__ == "__main__":
    main()
