#!/usr/bin/env python
"""2026-12-14: v4HS2 산출물만 HF 에 계속 올린다(사용자: "v4hs2에 관한 데이터만 업로드", "계속 업데이트해라").

대상(로컬 → HF):
  data/vla_teacher/{v4,v4h,v4hs,v4hs2}   → dataset kimjunhan/PL-WAM-v4hs2-data : v4hs2/data/<이름>/   (학습 데이터·정답·DA 깊이·분모)
  data/nuscenes/laq_cache_v4hs2          → dataset kimjunhan/PL-WAM-v4hs2-data : v4hs2/cache/          (캐시 토큰 4,299 행)
  results/teacher_v4hs2                  → model   kimjunhan/PL-WAM-v4hs2 : v4hs2/               (헤드 사전 학습·SFT 체크포인트·병합 모델)
규칙:
  * 쓰는 중인 파일을 올리지 않도록 마지막 수정 후 --settle 초(기본 900) 지난 파일만 올린다.
  * 이미 올린 파일은 (경로, 크기, 수정 시각) 기록(.hf_sync_v4hs2_state.json)으로 건너뛴다. 같은 경로가 다시 바뀌면 다시 올린다.
  * 임시 파일(.tmp, .incomplete, __pycache__, .lock)은 올리지 않는다.
  * 한 커밋은 파일 400 개·20 GB 이하로 나눈다. 토큰은 hf 로그인 캐시를 쓰며 로그에 쓰지 않는다.
사용: python tools/hf_sync_v4hs2.py [--once] [--interval 1200]
"""
import argparse, json, os, sys, time
from huggingface_hub import HfApi, CommitOperationAdd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# 수정(2026-12-14): HF 는 kimjunhan 계정만 사용(사용자 — SelfDriving-VLA 는 쓰지 않음)
DS, MD = "kimjunhan/PL-WAM-v4hs2-data", "kimjunhan/PL-WAM-v4hs2"
MAP = [(f"data/vla_teacher/{n}", DS, "dataset", f"v4hs2/data/{n}") for n in ("v4", "v4h", "v4hs", "v4hs2")] + [
    # 수정(2026-12-15): 캐시(약 0.45 TB)는 올리지 않는다 — HF 비공개 한도 100 GB 가 차서 10:23 부터 모든 업로드가 실패했다. 캐시는 모델에서 다시 만들 수 있다.
    ("results/teacher_v4hs2", MD, "model", "v4hs2"),
]
# 수정(2026-12-15): 재개용 latest 는 뺀다(40 분마다 바뀌어 옛 판이 저장 공간에 쌓인다). best·final·병합본은 생기는 대로 올린다(모델 저장소는 12-15 공개로 전환).
SKIP_PARTS = ("latest", ".tmp", ".incomplete", "__pycache__", ".lock", ".cache")
STATE = os.path.join(ROOT, "results", ".hf_sync_v4hs2_state.json")
MAX_FILES, MAX_BYTES = 400, 20 * 1024 ** 3


def log(*a):
    print(time.strftime("[%Y-%m-%d %H:%M:%S]"), *a, flush=True)


def scan(settle, state):
    now, todo = time.time(), {}
    for local, repo, rtype, prefix in MAP:
        base = os.path.join(ROOT, local)
        if not os.path.isdir(base):
            continue
        for dp, dns, fns in os.walk(base, followlinks=True):
            dns[:] = [d for d in dns if not any(s in d for s in SKIP_PARTS)]
            for fn in fns:
                if any(s in fn for s in SKIP_PARTS):
                    continue
                p = os.path.join(dp, fn)
                try:
                    st = os.stat(p)
                except OSError:
                    continue
                if now - st.st_mtime < settle:
                    continue
                rp = f"{prefix}/{os.path.relpath(p, base)}"
                key = f"{repo}:{rp}"
                sig = [st.st_size, int(st.st_mtime)]
                if state.get(key) == sig:
                    continue
                todo.setdefault((repo, rtype), []).append((p, rp, key, sig))
    return todo


def push(api, todo, state):
    n_up = 0
    for (repo, rtype), items in todo.items():
        items.sort(key=lambda x: x[1])
        batches, cur, size = [], [], 0
        for it in items:
            if cur and (len(cur) >= MAX_FILES or size + it[3][0] > MAX_BYTES):
                batches.append((cur, size)); cur, size = [], 0
            cur.append(it); size += it[3][0]
        if cur:
            batches.append((cur, size))
        for batch, size in batches:
            ops = [CommitOperationAdd(path_in_repo=rp, path_or_fileobj=p) for p, rp, _, _ in batch]
            api.create_commit(repo_id=repo, repo_type=rtype, operations=ops,
                              commit_message=f"v4hs2 sync: {len(batch)} files, {size / 1e9:.2f} GB")
            for _, _, key, sig in batch:
                state[key] = sig
            json.dump(state, open(STATE + ".tmp", "w")); os.replace(STATE + ".tmp", STATE)
            log(f"올림 {repo} {len(batch)} 파일 {size / 1e9:.2f} GB (예: {batch[0][1]})")
            n_up += len(batch)
    return n_up


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--interval", type=int, default=1200)
    ap.add_argument("--settle", type=int, default=900)
    a = ap.parse_args()
    api = HfApi()
    state = json.load(open(STATE)) if os.path.exists(STATE) else {}
    while True:
        try:
            todo = scan(a.settle, state)
            n = sum(len(v) for v in todo.values())
            if n:
                log(f"새로 올릴 파일 {n} 개")
            if n:
                push(api, todo, state)
        except Exception as e:  # 네트워크·429 등: 다음 주기에 다시 시도(기록된 파일은 건너뜀)
            log("오류, 다음 주기에 재시도:", type(e).__name__, str(e)[:300])
        if a.once:
            break
        time.sleep(a.interval)


if __name__ == "__main__":
    sys.exit(main())
