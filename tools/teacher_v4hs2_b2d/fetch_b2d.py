# 신규(2026-12-15): v4HS2 B2D — 유도 자료(정보 파일·교사 정답·QA)와 출발 병합 모델을 Hugging Face 에서 읽기 전용으로 받고 크기·sha256 을 대조한 뒤 경로를 잇는다.
"""토큰은 ~/.config/laq/tokens.env 의 HF_TOKEN_SELFDRIVING_VLA 를 이 프로세스 안에서만 쓴다(로그인 상태를 바꾸지 않고, 출력하지 않는다). 올리기 없음.
사용: python tools/teacher_v4hs2_b2d/fetch_b2d.py            # 받기 → 검사 → 링크(있는 파일은 다시 받지 않음)
      python tools/teacher_v4hs2_b2d/fetch_b2d.py --verify   # 크기·sha256 대조만"""
import argparse
import concurrent.futures as cf
import hashlib
import json
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
VOL = "/home1/irteam/data-vol1"
HP = os.path.join(VOL, "hfprivate")
SETS = [("SelfDriving-VLA/PL-WAM-bench2drive-v2", "dataset", "", os.path.join(HP, "bench2drive-v2")),
        ("SelfDriving-VLA/PL-WAM-cloud-v2", "model", "results/vla_teacher/b2d/b2d_merged_fold", os.path.join(HP, "cloud-v2"))]
DS, CL = SETS[0][3], SETS[1][3]
LINKS = {"data/bench2drive": os.path.join(VOL, "datasets/bench2drive"),
         "data/infos/b2d_infos_train.pkl": f"{DS}/infos/b2d_infos_train.pkl", "data/infos/b2d_infos_val.pkl": f"{DS}/infos/b2d_infos_val.pkl",
         "data/infos/b2d_map_infos.pkl": f"{DS}/infos/b2d_map_infos.pkl", "data/vla_teacher/b2d": f"{DS}/teacher",
         "results/vla_teacher/b2d/b2d_merged_foldA_qa": f"{CL}/results/vla_teacher/b2d/b2d_merged_foldA_qa",
         "results/vla_teacher/b2d/b2d_merged_foldB_qa": f"{CL}/results/vla_teacher/b2d/b2d_merged_foldB_qa"}


def token():
    for line in open(os.path.expanduser("~/.config/laq/tokens.env")):
        m = re.match(r"\s*(?:export\s+)?HF_TOKEN_SELFDRIVING_VLA=(.*)", line)
        if m:
            return m.group(1).strip().strip("\"'")
    raise SystemExit("HF_TOKEN_SELFDRIVING_VLA 없음")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--verify", action="store_true"); a = ap.parse_args()
    from huggingface_hub import HfApi, snapshot_download
    tk = token(); api = HfApi(token=tk); rep = {}
    for rid, ty, pre, dst in SETS:
        info = api.repo_info(rid, repo_type=ty, files_metadata=True)
        fs = [s for s in info.siblings if s.rfilename.startswith(pre) and s.rfilename != ".gitattributes"]
        if not a.verify:
            snapshot_download(rid, repo_type=ty, revision=info.sha, allow_patterns=[s.rfilename for s in fs], local_dir=dst, token=tk, max_workers=6)

        def chk(s):
            p = os.path.join(dst, s.rfilename)
            if not os.path.exists(p) or os.path.getsize(p) != s.size:
                return f"{s.rfilename}: 크기 다름·없음"
            return f"{s.rfilename}: sha256 다름" if s.lfs and sha(p) != s.lfs.sha256 else None
        with cf.ThreadPoolExecutor(6) as ex:
            bad = [x for x in ex.map(chk, fs) if x]
        rep[rid] = dict(revision=info.sha, files=len(fs), lfs_sha256_checked=sum(bool(s.lfs) for s in fs), bytes=sum(s.size for s in fs), bad=bad)
        print(json.dumps({rid: rep[rid]}, ensure_ascii=False), flush=True)
    if any(r["bad"] for r in rep.values()):
        raise SystemExit("받은 파일이 원본과 다르다")
    json.dump(rep, open(os.path.join(DS, "_fetch_verify.json"), "w"), indent=1, ensure_ascii=False)
    for ln, tgt in LINKS.items():
        p = os.path.join(ROOT, ln); os.makedirs(os.path.dirname(p), exist_ok=True)
        if not os.path.exists(tgt):
            raise SystemExit(f"대상 없음 {tgt}")
        if not os.path.lexists(p):
            os.symlink(tgt, p)
        elif os.path.realpath(p) != os.path.realpath(tgt):
            raise SystemExit(f"[거부] {ln} 가 이미 다른 곳을 가리킨다")
        print("link", ln, "->", tgt, flush=True)


if __name__ == "__main__":
    main()
