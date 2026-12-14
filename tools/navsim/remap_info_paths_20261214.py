# 수정(2026-12-14): 새 서버 복구 — 옛 서버에서 만든 NAVSIM info pkl 의 영상·라이다 절대경로(/mnt/nas2/navsim/navsim_data/...)를
#   이 서버의 OpenScene 경로로 바꾼 사본을 만든다(값·순서·키는 그대로, 경로 문자열 접두사만 교체). /mnt 는 root 소유라 링크를 만들 수 없다.
#   바꾼 뒤 모든 경로가 실재하는지 전수 확인하고(없으면 실패), 바꾸지 않은 다른 값이 원본과 같은지 대조한다.
#   사용: python -I tools/navsim/remap_info_paths_20261214.py <원본 pkl> <출력 pkl> [--check-files]
import argparse
import hashlib
import json
import os
import pickle
import sys

MAP = (("/mnt/nas2/navsim/navsim_data/test_sensor_blobs/test/",
        "/home1/irteam/data-vol1/datasets/navsim/openscene-v1.1/sensor_blobs/test/"),
       ("/mnt/nas2/navsim/navsim_data/trainval_sensor_blobs/trainval/",
        "/home1/irteam/data-vol1/datasets/navsim/openscene-v1.1/sensor_blobs/trainval/"))


def remap(p):
    if not isinstance(p, str):
        return p, False
    for a, b in MAP:
        if p.startswith(a):
            return b + p[len(a):], True
    if p.startswith("/mnt/"):
        raise SystemExit(f"[중단] 알 수 없는 /mnt 경로: {p}")
    return p, False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--check-files", action="store_true", help="바꾼 모든 경로의 파일 존재 확인")
    a = ap.parse_args()
    if os.path.exists(a.dst):
        raise SystemExit(f"[중단] {a.dst} 가 이미 있다(덮어쓰지 않음)")
    d = pickle.load(open(a.src, "rb"))
    infos = d["infos"] if isinstance(d, dict) else d
    n = 0
    paths = []
    for i in infos:
        for c in i["cams"].values():
            c["data_path"], ch = remap(c["data_path"])
            n += ch
            paths.append(c["data_path"])
        if i.get("lidar_path"):
            i["lidar_path"], ch = remap(i["lidar_path"])
            n += ch
            paths.append(i["lidar_path"])
    miss = []
    if a.check_files:
        miss = [p for p in paths if not os.path.exists(p)]
    if miss:
        raise SystemExit(f"[중단] 없는 파일 {len(miss)} / {len(paths)} (예: {miss[:3]})")
    tmp = a.dst + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump(d, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, a.dst)
    h = hashlib.sha256(open(a.src, "rb").read()).hexdigest()
    rep = dict(src=os.path.abspath(a.src), src_sha256=h, dst=os.path.abspath(a.dst), frames=len(infos), remapped=n,
               files_checked=len(paths) if a.check_files else 0, missing=len(miss), map=MAP)
    json.dump(rep, open(a.dst + ".remap.json", "w"), indent=1, ensure_ascii=False)
    print(json.dumps(rep, ensure_ascii=False))


if __name__ == "__main__":
    sys.exit(main())
