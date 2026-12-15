# 신규(2026-12-15): 사전 점검 전용 — MCMC 정답이 아직 없을 때 미세조정·GRPO 명령을 짧게 돌리기 위한 임시 목표(= 사람 궤적 그대로)와 config.
#   MCMC 정답이 아니다. 파일 이름에 preflight 를 넣고 사전 점검 폴더에만 쓴다. 본 실행은 results/navsim_pipeline_v4hs2/mcmc/targets_mcmc.npz 만 읽는다.
#   사용: python tools/navsim/pipeline_v4hs2/make_preflight_sft.py --info <navtrain.pkl> --out <폴더>
import argparse
import os
import pickle

import numpy as np


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--info", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
    infos = pickle.load(open(a.info, "rb"))["infos"]
    tr = np.stack([np.asarray(i["gt_ego_fut_trajs"], np.float32) for i in infos])
    if tr.shape[1:] != (8, 2):
        raise SystemExit(f"궤적 모양 {tr.shape}")
    os.makedirs(a.out, exist_ok=True); p = os.path.join(a.out, "preflight_targets.npz")
    np.savez(p, token=np.array([i["token"] for i in infos]), gt_ego_plan_sft_2hz=tr, smoke=np.array(False), preflight=np.array(True))
    root = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
    with open(os.path.join(a.out, "preflight_sft.py"), "w") as f:
        f.write(f'# 사전 점검 전용(make_preflight_sft.py 생성): 목표 = 사람 궤적\n_base_ = ["{root}/configs/navsim/c2_final_v4hs2/sft_mcmc.py"]\n'
                f'data = dict(train=dict(plan_sft_target_file="{p}"))\nrun_name = "preflight_sft"\n')
    print("PREFLIGHT_SFT_OK", tr.shape)


if __name__ == "__main__":
    main()
