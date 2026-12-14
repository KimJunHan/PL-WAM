# 교사 경량화 시험 E1: 영상 없이(문장 + 생성된 답만) Qwen 을 18 층까지 돌리면 답 토큰 은닉이 원래(영상 포함)와 얼마나 같은가.
#   입력 = data/teacher_dump/<run>/*.pt (laq_teacher_server_fast 의 LAQ_TEACHER_DUMP 기록: text, row.qwen_hidden/type, row.teacher_info.gen_ids)
#   출력 = 답 폴더별 코사인(토큰 평균·최소), 토큰 수. --device cuda 면 시간도 잰다(고정 앞부분 KV 캐시 재사용 포함).
#   실행: .venvs/teacher/bin/python rl/teacher_lite/textonly_probe.py --dump data/teacher_dump/byp_g4_byp6 --n 20 --device cpu
import argparse
import glob
import json
import os
import sys
import time

TEAM = os.environ.get("LAQ_TEAM_CODE", "/workspace/sv/third_party/PseudoLanguage-WAM/bench2drive/leaderboard/team_code")
sys.path.insert(0, TEAM)
import laq_teacher_builder_b2d as TB  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", required=True)
    ap.add_argument("--model", default="/workspace/sv/laq_ckpts/results/vla_teacher/b2d/b2d_merged_foldA_qa")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default=None)
    ap.add_argument("--save_dir", default=None, help="파일마다 영상 없는 답 은닉(폴더 순서로 이어 붙임, bf16)과 원래 은닉 합(짝 찾기 열쇠) 저장")
    ap.add_argument("--all", action="store_true", help="--n 무시, 폴더의 모든 기록")
    ap.add_argument("--prefix", action="store_true", help="모든 호출이 같은 앞부분(시스템·설명문) KV 를 한 번 계산해 재사용 → 시간은 나머지 토큰만")
    a = ap.parse_args()
    import torch
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "8")))
    T = TB.OnlineTeacherB2D(a.model, "A", device=a.device, dtype="fp32" if a.device == "cpu" else "bf16", attn="sdpa", cache_root="none")
    E, S, tok, L = T.E, T.S, T.tok, T.layer
    lm = T.model.model
    lm.layers = lm.layers[:L]                                   # 18 층까지만(은닉 = 18 번째 층 출력 = HF hidden_states[18])
    cap = {}
    lm.layers[L - 1].register_forward_hook(lambda m, i, o: cap.__setitem__("h", o[0]))
    files = sorted(glob.glob(os.path.join(a.dump, "*.pt")))
    files = files if a.all else files[1::max(1, len(files) // a.n)][:a.n]          # 첫 파일(예열) 제외, 고르게
    folders = list(TB.TEACHER_CACHE_FOLDERS)
    res = {k: [] for k in folders if k != "context"}; ntok = []; ms = []
    pre, kv0 = None, None
    if a.prefix:                                                # 공통 앞부분 = 모든 기록의 프롬프트 토큰 공통 접두
        seqs = []
        for f in files:
            d = torch.load(f, map_location="cpu")
            pr = T.proc.apply_chat_template(S.build_messages(T.sys0, d["text"], 0), tokenize=False, add_generation_prompt=True)
            seqs.append(tok(pr, add_special_tokens=False)["input_ids"])
        n0 = 0
        while all(len(q) > n0 and q[n0] == seqs[0][n0] for q in seqs):
            n0 += 1
        pre = seqs[0][:n0]
        with torch.no_grad():
            from transformers import DynamicCache
            kv0 = DynamicCache()                                # 이 모델 설정은 past 를 돌려주지 않음 → 빈 캐시를 넘겨 채운다
            T.model.model(input_ids=torch.tensor([pre], device=a.device), past_key_values=kv0, use_cache=True)
        print(f"[prefix] 공통 앞부분 {n0} 토큰 캐시", flush=True)
    import copy
    for f in files:
        d = torch.load(f, map_location="cpu")
        row = d["row"]; gen = row["teacher_info"]["gen_ids"]
        prompt = T.proc.apply_chat_template(S.build_messages(T.sys0, d["text"], 0), tokenize=False, add_generation_prompt=True)
        ids = tok(prompt, add_special_tokens=False)["input_ids"]; P = len(ids)
        x = torch.tensor([ids + list(gen)], device=a.device); ntok.append(x.shape[1])
        with torch.no_grad():
            if a.device != "cpu":
                torch.cuda.synchronize()
            t0 = time.time()
            if pre is None:
                T.model.model(input_ids=x, use_cache=False)
            else:                                               # 앞부분 KV 복사(층 18 개 · 실제로는 그래프로 고정 버퍼) + 나머지만 계산
                n0 = len(pre); kv = copy.deepcopy(kv0)
                pos = torch.arange(n0, x.shape[1], device=a.device)[None].expand(3, 1, -1)   # 영상 없으면 mrope 3 축 = 같은 1 차원 위치
                T.model.model(input_ids=x[:, n0:], past_key_values=kv, position_ids=pos, use_cache=True)
            if a.device != "cpu":
                torch.cuda.synchronize()
            ms.append((time.time() - t0) * 1e3)
        H = cap["h"][0].float().cpu()
        if pre is not None:
            H = torch.cat([torch.zeros(len(pre), H.shape[1]), H], 0)
        qh, qt = row["qwen_hidden"][0].float(), row["qwen_type"][0]
        for tid, k in enumerate(folders):
            if k == "context":
                continue
            ref = qh[qt == tid]; new = H[[P + q for q in T.template[k]]]
            c = torch.nn.functional.cosine_similarity(ref, new, dim=-1)
            res[k].append((float(c.mean()), float(c.min()), float((new - ref).norm() / ref.norm())))
        if a.save_dir:
            os.makedirs(a.save_dir, exist_ok=True)
            ans = torch.cat([H[[P + q for q in T.template[k]]] for k in folders if k != "context"], 0).to(torch.bfloat16)
            torch.save(dict(key=float(row["qwen_hidden"].float().sum()), ans=ans, text=d["text"], gen_ids=list(gen)),
                       os.path.join(a.save_dir, os.path.basename(f)))
        print(os.path.basename(f), x.shape[1], f"{ms[-1]:.0f} ms", {k: round(v[-1][0], 4) for k, v in res.items()}, flush=True)
    summ = dict(n=len(files), tokens=sum(ntok) / len(ntok), ms=sum(ms[1:]) / max(1, len(ms) - 1), device=a.device,
                folders={k: dict(cos_mean=sum(v[0] for v in r) / len(r), cos_min=min(v[1] for v in r), rel_err=sum(v[2] for v in r) / len(r),
                                 n_tok=len(T.template[k])) for k, r in res.items()})
    print(json.dumps(summ, indent=1, ensure_ascii=False))
    if a.out:
        json.dump(summ, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
