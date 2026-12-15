# 신규(2026-12-15): 사전 점검 전용 작은 학습 자료 — train clip 몇 개만 든 info 와 그것을 읽는 config. MCMC·GRPO 명령을 진짜 캐시로 짧게 끝까지 돌려 본다.
#   목표 파일은 여기서 만들지 않는다: 이 작은 자료를 덤프해 진짜 절차(gen_mcmc_targets_b2d.py)로 만든다 → <out>/mcmc/targets_mcmc.npz
#   clip 은 이름 해시 순으로 고르고, 모든 속도 구간(0.5, 3, 6, 9 m/s)에 미래 3 초가 있는 프레임이 --min_bin 개 이상 들 때까지 더한다.
#   사용: PYTHONPATH=. python tools/b2d_v4hs2/make_preflight.py --out <새 폴더> [--clips 12 --min_bin 40] [--only <clip,...> --frames N(시험 전용)]
import argparse
import hashlib
import os
import pickle
import textwrap

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
EDGES, FUT = (0.5, 3, 6, 9), 30          # gen_mcmc_targets_b2d.py 기본 속도 경계, 3 초 = 30 프레임


def bins(infos):
    v = np.array([abs(float(x["ego_vel"][0])) for x in infos[: max(0, len(infos) - FUT)]])
    return np.bincount(np.digitize(v, EDGES), minlength=len(EDGES) + 1)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--clips", type=int, default=12); ap.add_argument("--min_bin", type=int, default=40)
    ap.add_argument("--only", default=""); ap.add_argument("--frames", type=int, default=0); a = ap.parse_args()
    by = {}
    for x in pickle.load(open(os.path.join(ROOT, "data/infos/b2d_infos_train.pkl"), "rb")):      # 프로젝트 자체 산출
        by.setdefault(x["folder"], []).append(x)
    order = sorted(by, key=lambda f: hashlib.sha256(f.encode()).hexdigest()); pick, n = [], np.zeros(len(EDGES) + 1, int)
    if a.only:
        pick = [f for f in order if os.path.basename(f) in a.only.split(",")]
    else:
        for f in order:
            if len(pick) >= a.clips and n.min() >= a.min_bin:
                break
            pick.append(f); n += bins(by[f])
        if n.min() < a.min_bin or len(pick) > 4 * a.clips:
            raise SystemExit(f"clip {len(pick)} 개, 속도 구간별 {n.tolist()} — --clips·--min_bin 을 확인")
    pick = sorted(pick); infos = [x for f in pick for x in (by[f][: a.frames] if a.frames else by[f])]
    out = os.path.abspath(a.out); os.makedirs(out, exist_ok=True); p = f"{out}/b2d_infos_preflight_train.pkl"
    pickle.dump(infos, open(p, "wb"))
    for name, extra in (("test", ""), ("sft_mcmc", f', plan_sft_target_file="{out}/mcmc/targets_mcmc.npz"'), ("sft_mcmc_ddp4", f', plan_sft_target_file="{out}/mcmc/targets_mcmc.npz"')):
        with open(f"{out}/pf_{name}.py", "w") as fh:
            fh.write(textwrap.dedent(f'''\
                # 사전 점검 전용(tools/b2d_v4hs2/make_preflight.py 생성)
                _base_ = ["{ROOT}/configs/b2d/c2_final_v4hs2/{name}.py"]
                data = dict(train=dict(ann_file="{p}"{extra}))
                '''))
    print(f"PREFLIGHT_SET_OK clip {len(pick)}, 프레임 {len(infos)}, 속도 구간별 {n.tolist()}")


if __name__ == "__main__":
    main()
