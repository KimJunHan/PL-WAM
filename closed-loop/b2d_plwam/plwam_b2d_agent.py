# 신규(2026-12-15): 현재 PL-WAM 의 Bench2Drive 폐쇄 루프 에이전트. 센서·경로·PID·기록은 기존 에이전트(무수정)를 상속하고, 바뀐 입력만 더한다:
#   (1) 이전 프레임 = 1.0 s 전(0.5 s 갱신 틱의 영상만 보관. 1.0 s 전이 없으면 남아 있는 가장 이른 과거, 첫 갱신은 현재 복제 — 학습 cams_past 규칙)
#   (2) 비전-언어 모델 = vlm_online_b2d(프로세스에 하나), 0.5 s 마다 실행, 사이 틱은 재사용(학습 캐시의 2 Hz 키프레임 규칙)
#   (3) 학생 metas 에 teacher_key·teacher_l2i·ego_status, 디코더에 온라인 기하 사전(키프레임 라이다 → 현재 라이다 보정 포함)
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hipad_b2d_agent import CAMERA, LIDAR2IMG  # noqa: E402
from hipad_b2d_laq_teacher_fixlog_fast_agent_20261201 import _PROXY, LaQTeacherFixLogFastAgent  # noqa: E402
from pose_track import PoseTrack  # noqa: E402

KEY = "online"


def get_entry_point():
    return 'PLWAMB2DAgent'


class _Keep:
    """inference_only_pipeline 에 들어가는 자차 상태 6 값을 남긴다(기반 run_step 은 만들기만 하고 모델에 넘기지 않는다)."""

    def __init__(self, pipe, agent):
        self.pipe, self.agent = pipe, agent

    def __call__(self, inputs):
        self.agent._status = np.asarray(inputs["custom_status"], np.float32).copy()
        return self.pipe(inputs)


class _Inject:
    def __init__(self, inner, agent):
        self._inner, self._agent = inner, agent

    def __call__(self, *args, **kw):
        ag = self._agent; m = kw["img_metas"]
        if not (isinstance(m, list) and len(m) == 1 and isinstance(m[0], dict)):
            raise RuntimeError(f"img_metas 형식 {type(m)}")
        g = ag._teacher_cur["geom"]; l2w = np.asarray(m[0]["T_global"], np.float64) @ ag.track_pose.rel(ag._kf_step, ag.step)
        ag._dec.set_online_geometry(KEY, g["obj"], g["mp"], l2w, ag._geom_calib)
        m[0]["teacher_key"], m[0]["token"] = KEY, f"tick_{ag.step:06d}"          # token 은 디코더가 있는지만 검사한다
        kw["teacher_l2i"] = ag._l2i
        kw["ego_status"] = torch.from_numpy(ag._status).view(1, 6).to(ag.device)
        return self._inner(*args, **kw)

    def __getattr__(self, n):
        return getattr(self._inner, n)


class PLWAMB2DAgent(LaQTeacherFixLogFastAgent):
    def setup(self, path_to_conf_file):
        self.metric_info = {}                        # 상위 setup 이 읽지만 기반 클래스는 init()(첫 틱)에서야 만든다
        super().setup(path_to_conf_file)
        from tools.b2d_v4hs2.loading_b2d_rh import teacher_l2i
        self._dec = self.model.head.onedecoder_head
        if not hasattr(self._dec, "set_online_geometry") or not self._e2_on:
            raise RuntimeError("현재 PL-WAM B2D 디코더(2 단계, 자차 입력)가 아니다 — config 확인")
        with open(self._dec.c2r_calib) as f:
            self._geom_calib = json.load(f)["calib"]
        self._l2i = torch.from_numpy(teacher_l2i({c: LIDAR2IMG[c] for c in CAMERA}))[None].to(self.device)
        self.track_pose, self._kf_step, self._status = PoseTrack(1.0 / self.frame_rate), None, None
        self.inference_only_pipeline = _Keep(self.inference_only_pipeline, self)
        self.model = _Inject(self.model, self)

    def init(self):
        _PROXY._defer.pop(id(self.metric_info), None)
        super().init()                               # metric_info 를 새 dict 로 바꾼다 → 나눠 쓰기 등록도 새 dict 로
        _PROXY._defer[id(self.metric_info)] = self

    def _prev_cams(self, t, cams):
        """갱신 틱에서만 저장·선택한다. 돌려주는 값 = (영상, 과거 영상인가)."""
        step = self.step
        if self.teacher_sched.scene_id == self._route_id and not self.teacher_sched._due(t):
            return cams, False                                                        # 사이 틱: 쓰이지 않는다
        while self._cam_hist and self._cam_hist[0][0] < step - self.frame_rate:       # 1.0 s 보다 오래된 것은 버린다
            self._cam_hist.popleft()
        ps, pc = self._cam_hist[0] if self._cam_hist else (step, cams)
        self._cam_hist.append((step, cams)); self._kf_step = step
        self.teacher_sched.teacher_fn.cond = dict(T_prev2cur=self.track_pose.rel(ps, step), dt=(step - ps) / self.frame_rate)
        return pc, ps != step

    def tick(self, input_data):
        self.track_pose.push(self.step + 1, float(input_data['SPEED'][1]['speed']), float(input_data['IMU'][1][-1]))
        return super().tick(input_data)

    def destroy(self):
        fn = getattr(getattr(self, "teacher_sched", None), "teacher_fn", None)
        if fn is not None and getattr(fn, "ms", None):
            print(f"[PL-WAM] 비전-언어 모델 {len(fn.ms)} 회, 중앙 {np.median(fn.ms):.0f} ms", flush=True); fn.ms = []
        super().destroy()
