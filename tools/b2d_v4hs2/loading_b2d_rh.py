# 신규(2026-12-15): B2D 새 캐시(context + reghead, 답 생성 없음) 로더와 교사 카메라 저장 단계.
#   검사·출력 형식 = LoadTeacherCacheNuscLightARH(nuScenes 현재 모델), 키프레임 조회 = LoadTeacherCacheB2D(같은 clip 에서 kf ≤ f 인 가장 큰 키프레임, 나이 ≤ 0.4 s).
#   LoadTeacherCacheB2D 는 옛 색인(answer_grammar_v1)을 요구해 새 캐시를 읽지 못하므로 두 규칙을 여기서 합친다.
import numpy as np
import torch
from mmcv.parallel import DataContainer as DC
from mmdet.datasets.builder import PIPELINES

from tools.b2d_v4hs2 import plugin_base

_LB = plugin_base("models.encoder.vl_tokens_cache.loading_b2d")
_LA = plugin_base("models.encoder.vl_tokens_cache.loading_light_a")
_TC = plugin_base("models.encoder.vl_tokens_cache.teacher_cam")
CAM_ORDER, SRC_W, SRC_H, IMG_W, IMG_H = _TC.CAM_ORDER, _TC.SRC_W, _TC.SRC_H, _TC.IMG_W, _TC.IMG_H


def teacher_l2i(lidar2img_by_cam):
    """{카메라 이름: 원본 1600×900 lidar2img (4,4)} → (6, 4, 4) float32, 교사 영상 896×448 축척, 순서 CAM_ORDER. 학습·폐쇄루프 공용."""
    S = np.diag([IMG_W / SRC_W, IMG_H / SRC_H, 1.0, 1.0])
    return np.stack([S @ np.asarray(lidar2img_by_cam[c], np.float64) for c in CAM_ORDER]).astype(np.float32)


@PIPELINES.register_module()
class StashTeacherCamB2D(object):
    """학생 증강(ResizeCropFlipImage) 전에 교사 축척 lidar2img 를 저장한다. 카메라 이름은 데이터셋의 camera_names 로 찾는다(B2D 폴더 이름은 rgb_front 등)."""

    def __call__(self, results):
        names = list(results["camera_names"])
        if sorted(names) != sorted(CAM_ORDER) or len(results["lidar2img"]) != 6:
            raise RuntimeError(f"{results.get('token')}: 카메라 이름 {names}")
        bad = [im.shape[:2] for im in results.get("img", []) if tuple(im.shape[:2]) != (SRC_H, SRC_W)]
        if bad:
            raise RuntimeError(f"{results.get('token')}: 원본 영상 크기 {bad} != {(SRC_H, SRC_W)}(증강 전에 놓아야 한다)")
        results["teacher_l2i"] = DC(torch.from_numpy(teacher_l2i(dict(zip(names, results["lidar2img"])))), stack=True)
        return results


@PIPELINES.register_module()
class LoadTeacherCacheB2DLightARH(_LA.LoadTeacherCacheNuscLightARH):
    """출력 = LoadTeacherCacheNuscLightARH 와 같은 qwen_hidden/qwen_mask/qwen_type + teacher_key·teacher_age(디코더의 기하 사전 조회용)."""

    def __init__(self, *args, keyframe_stride=_LB.KEYFRAME_STRIDE, **kwargs):
        super().__init__(*args, **kwargs)
        self.keyframe_stride = int(keyframe_stride)
        kfs = {}
        for tok in self.index_a:
            clip, _, kf = tok.rpartition("/")
            if not clip or len(kf) != 5 or not kf.isdigit():
                raise ValueError(f"색인 token 형식 {tok!r} (기대 '<clip>/<kf:05d>')")
            kfs.setdefault(clip, []).append(int(kf))
        self.clip_keyframes = {c: sorted(v) for c, v in kfs.items()}

    def __call__(self, input_dict):
        clip, f = _LB.b2d_clip_name(input_dict["folder"]), int(input_dict["frame_idx"])
        kfs = self.clip_keyframes.get(clip)
        if kfs is None:
            raise RuntimeError(f"교사 캐시 색인에 클립 {clip} 이 없다 — {self.cache_root}/_index")
        kf = _LB.b2d_keyframe_for(kfs, f, self.keyframe_stride)
        if kf is None:
            raise RuntimeError(f"교사 캐시: {clip} frame {f} 에 쓸 키프레임이 색인에 없다({kfs[:3]}…{kfs[-3:]})")
        key, orig = f"{clip}/{kf:05d}", input_dict.get("token")
        input_dict["token"] = key                      # 부모의 색인·경로 조회가 이 키를 쓴다
        try:
            out = super().__call__(input_dict)
        finally:
            input_dict["token"] = orig                 # 평가·기록이 쓰는 원래 token 복원(out 은 같은 dict)
        out["token"] = orig
        out["teacher_key"], out["teacher_age"] = key, (f - kf) / 10.0
        return out
