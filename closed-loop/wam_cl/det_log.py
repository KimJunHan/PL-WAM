# 폐쇄루프 검출 품질 기록(진단 전용, WAM_DET_LOG=1): 학생 추론 틱마다 검출 박스(점수>0.1)와 실제 차량·보행자(CARLA)를 B2D 라이다 좌표로 저장.
#   실제 위치는 기록만 하고 제어에는 절대 쓰지 않는다. 출력: $SAVE_PATH/det_<경로>.pkl (틱별 dict 목록)
import math
import os
import pickle

import numpy as np


def _gt(ego):
    """주변 60 m 차량·보행자: [x 오른쪽, y 전방, 길이, 폭, 상대 yaw(전방 기준, 오른쪽 +), vx, vy, 보행자 여부]."""
    from srunner.scenariomanager.carla_data_provider import CarlaDataProvider
    t = ego.get_transform(); yaw = math.radians(t.rotation.yaw); c, s = math.cos(yaw), math.sin(yaw)
    ox, oy = t.location.x - 0.39 * c, t.location.y - 0.39 * s
    out = []
    acts = CarlaDataProvider.get_world().get_actors()
    for flt, ped in (("*vehicle*", 0), ("*walker.pedestrian*", 1)):
        for a in acts.filter(flt):
            if a.id == ego.id:
                continue
            q = a.get_transform(); dx, dy = q.location.x - ox, q.location.y - oy
            if dx * dx + dy * dy > 3600 or abs(q.location.z - t.location.z) > 5:
                continue
            v, e = a.get_velocity(), a.bounding_box.extent
            out.append([-dx * s + dy * c, dx * c + dy * s, 2 * e.x, 2 * e.y, math.radians(q.rotation.yaw) - yaw, -v.x * s + v.y * c, v.x * c + v.y * s, ped])
    return np.array(out, np.float32).reshape(-1, 8)


def log(agent, spat, temp, v, merge, sh_br):
    from srunner.scenariomanager.carla_data_provider import CarlaDataProvider
    bb = agent._last_bbox
    m = bb["scores_3d"].numpy() > 0.1
    agent._det_log.append(dict(step=agent.step, v=v, merge=merge, sh_br=sh_br, spat=spat, temp=temp, temp_raw=getattr(agent, "temp_raw", None), yg=getattr(agent, "yg", None), rs=(agent.rs.near, agent.rs.creep, agent.rs.t), box=bb["boxes_3d"].numpy()[m].astype(np.float32),
                               score=bb["scores_3d"].numpy()[m].astype(np.float32), label=bb["labels_3d"].numpy()[m].astype(np.int8),
                               gt=_gt(CarlaDataProvider.get_hero_actor())))


def save(agent):
    out = os.path.join(os.environ.get("SAVE_PATH", "."), f"det_{os.path.basename(str(agent.save_path))}.pkl")
    pickle.dump(agent._det_log, open(out, "wb"))
    print(f"[det-log] {len(agent._det_log)} 틱 → {out}", flush=True)
