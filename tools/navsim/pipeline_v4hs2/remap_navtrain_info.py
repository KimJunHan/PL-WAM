# 신규(2026-12-15): navtrain info 경로 바꾸기 — tools/navsim/remap_info_paths_20261214.py(무수정)를 그대로 부르되 trainval 영상 위치만 바로잡는다.
#   그 도구의 MAP 은 trainval 을 openscene-v1.1/sensor_blobs/trainval 로 보내지만 이 서버의 navtrain 센서는 openscene/sensor_blobs/trainval 에 있다
#   (openscene-v1.1 에는 test 만 있음). 나머지(전수 파일 확인·원본 sha·보고 json)는 같다.
#   사용: python -I tools/navsim/pipeline_v4hs2/remap_navtrain_info.py <원본 pkl> <출력 pkl> --check-files
import importlib.util
import os
import sys

P = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "remap_info_paths_20261214.py")
s = importlib.util.spec_from_file_location("remap_info_paths", P)
m = importlib.util.module_from_spec(s); s.loader.exec_module(m)
OLD, NEW = "openscene-v1.1/sensor_blobs/trainval/", "openscene/sensor_blobs/trainval/"
m.MAP = tuple((a, b.replace(OLD, NEW)) for a, b in m.MAP)
if sum(NEW in b for _, b in m.MAP) != 1:
    raise SystemExit(f"[중단] MAP 교체 실패: {m.MAP}")
if __name__ == "__main__":
    sys.exit(m.main())
