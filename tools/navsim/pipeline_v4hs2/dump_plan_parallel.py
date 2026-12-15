# 신규(2026-12-15): navtrain 계획 모드 덤프를 장면 구간별로 나눠 동시에 돌리고 합친다. 추론·기록·검사 = tools/navsim/c2_final/dump_plan_modes_navsim_c2.py 그대로
#   (그 모듈의 scene_shards 만 '이 구간의 샤드'를 돌려주게 바꾼다). 장면이 바뀌면 시간 뱅크가 초기화되고(detector._last_scene_token) 추론 잡음은 고정 시드라
#   장면 경계에서 나눠도 순차 덤프와 같은 계산이다.
#   run  : ... dump_plan_parallel.py run <p> <n> <config> <ckpt> --out <OUT> [--workers 4 --scenes_per_shard 500]  → OUT/part_<p>/
#   merge: ... dump_plan_parallel.py merge <n> <OUT>  → OUT/shard_XXXX.npz(링크) + manifest.json(모두 있고 색인이 이어지는지 확인)
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "c2_final"))


def portion(n_shards, p, n):
    """연속 구간 [lo, hi). 샤드 수가 n 보다 적으면 멈춘다."""
    if not 0 <= p < n <= n_shards:
        raise SystemExit(f"구간 {p}/{n}, 샤드 {n_shards}")
    return n_shards * p // n, n_shards * (p + 1) // n


def run():
    p, n = int(sys.argv[2]), int(sys.argv[3]); argv = sys.argv[4:]
    if any(x.startswith("--smoke") for x in argv):
        raise SystemExit("스모크는 원래 도구로")
    i = argv.index("--out") + 1; argv[i] = os.path.join(argv[i], f"part_{p}")
    import dump_plan_modes_navsim_c2 as DP
    full = DP.scene_shards

    def part(infos, spp):
        s = full(infos, spp); lo, hi = portion(len(s), p, n)
        print(f"[구간 {p}/{n}] 샤드 {lo}..{hi - 1} / {len(s)}", flush=True)
        return s[lo:hi]
    DP.scene_shards = part
    sys.argv = [DP.__file__] + argv
    DP.main()


def merge():
    n, out = int(sys.argv[2]), sys.argv[3]
    import dump_plan_modes_navsim_c2 as DP
    mans = [json.load(open(os.path.join(out, f"part_{p}", "manifest.json"))) for p in range(n)]
    for m in mans:
        if m["smoke"] or any(m[k] != mans[0][k] for k in ("config", "checkpoint", "ann_file", "num_samples")):
            raise SystemExit("구간끼리 manifest 가 다르다")
    sh, src = [], []
    for p, m in enumerate(mans):
        sh += m["shards"]; src += [DP.shard_path(os.path.join(out, f"part_{p}"), k) for k in range(len(m["shards"]))]
    if sh[0][0] != 0 or sh[-1][1] != mans[0]["num_samples"] or any(a[1] != b[0] for a, b in zip(sh, sh[1:])):
        raise SystemExit(f"샤드가 이어지지 않는다: {sh[:2]} .. {sh[-1]}")
    for k, s in enumerate(src):
        d = DP.shard_path(out, k)
        if not os.path.exists(s):
            raise SystemExit(f"샤드 없음 {s}")
        if not os.path.exists(d):
            os.link(s, d)
    man = dict(mans[0], shards=sh, parts=n, gpu=[m["gpu"] for m in mans], merged_by="tools/navsim/pipeline_v4hs2/dump_plan_parallel.py")
    with open(os.path.join(out, "manifest.json.tmp"), "w") as f:
        json.dump(man, f, indent=1, ensure_ascii=False)
    os.replace(os.path.join(out, "manifest.json.tmp"), os.path.join(out, "manifest.json"))
    d = DP.load_dump(out)                                  # 완전성·색인 0..N-1 연속 확인
    print(f"MERGE_OK 프레임 {len(d['idx'])} 샤드 {len(sh)}")


if __name__ == "__main__":
    dict(run=run, merge=merge)[sys.argv[1]]()
