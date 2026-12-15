# 신규(2026-12-15): 주행 모델 학습 전 자료 준비(CPU, 다시 실행해도 안전).
#   (1) data/kmeans/b2d_*.npy 링크(내려받은 앵커 → config 가 읽는 자리. 이미 있으면 같은 파일인지만 확인)
#   (2) 자차 입력 표: 새 비전-언어 모델 정답의 프롬프트 자차 줄 → data/infos/b2d_v4hs2_20261215/b2d_ego_input_{train,val}.pkl (tools/b2d/build_b2d_ego_input.py 그대로 사용)
#   사용: CUDA_VISIBLE_DEVICES="" PYTHONPATH=. python tools/b2d_v4hs2/prep_data.py
import os
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
HF = "/home1/irteam/data-vol1/hfprivate/bench2drive-v2"
KM = ["b2d_det_900.npy", "b2d_map_100.npy", "b2d_motion_6.npy", "b2d_plan_spat_6x8_2m.npy", "b2d_plan_spat_6x8_5m.npy"]
EGO = "data/infos/b2d_v4hs2_20261215"


def main():
    os.chdir(ROOT)
    for f in KM:
        src, dst = f"{HF}/kmeans/{f}", f"data/kmeans/{f}"
        if not os.path.isfile(src):
            sys.exit(f"앵커 없음 {src}")
        if not os.path.lexists(dst):
            os.symlink(src, dst); print("링크", dst)
        elif os.path.realpath(dst) != os.path.realpath(src) and open(dst, "rb").read() != open(src, "rb").read():
            sys.exit(f"{dst} 가 이미 있고 {src} 와 다르다")
    os.makedirs(EGO, exist_ok=True)
    for s in ("train", "val"):
        out = f"{EGO}/b2d_ego_input_{s}.pkl"
        if not os.path.isfile(out):
            subprocess.run([sys.executable, "-I", "tools/b2d/build_b2d_ego_input.py", "build", f"data/vla_teacher/v4h_b2d/teacher_gt_b2d_{s}.jsonl",
                            f"data/infos/b2d_infos_{s}.pkl", "data/vla_teacher/b2d/gt_v2_sensor_b2d/b2d_conventions_train.json", out], check=True)
    need = ["ckpts/cascade_mask_rcnn_r50_fpn_coco-20e_20e_nuim_20201009_124951-40963960.pth", "data/infos/b2d_infos_train.pkl",
            "data/infos/b2d_infos_val.pkl", "data/infos/b2d_map_infos.pkl"]
    miss = [p for p in need if not os.path.isfile(p)]
    if miss:
        sys.exit(f"자료 없음 {miss}")
    print("PREP_OK")


if __name__ == "__main__":
    main()
