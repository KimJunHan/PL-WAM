# 수정(2026-12-14): HUGSIM 폐쇄루프 AD 클라이언트 — 현재 PL-WAM(v4HS2 비전-언어 모델 + 주행 모델). 새 파일(옛 hugsim_client.py 는 참고용으로 그대로).
"""obs_pipe 에서 (obs, info) 를 받아 계획 6×2(라이다 좌표 +x 오른쪽 +y 앞, 0.5 s 간격 누적 위치)를 plan_pipe 로 보낸다
(HUGSIM 공식 FIFO·pickle 계약, closed_loop.py / UniAD_SIM 과 같음).

틱마다(HUGSIM dt = 0.25 s, 4 Hz):
  1) 기하: E = 전방 카메라 기준 자차 자세(info ego_rot/ego_pos), rect = cam_rect, 카메라 i 의 렌더 c2w_i = E · v2c_F · v2c_i⁻¹ · rect
     (hug_sim._get_obs 와 같은 식). 라이다 자세 L = c2w_F · l2c_F (l2c 는 라이다→카메라: 수치 확인 — 전방 카메라 원점 = 라이다 (0, 0.75, −0.31) m).
     카메라→라이다 s2l_i = L⁻¹ · c2w_i, K = HUGSIM 내부값 × 2(800×450 렌더 → 1600×900 학습 화소 단위, UniAD_SIM 과 같은 축척).
  2) 이전 프레임 = 4 틱 전(1.0 s) 렌더. 에피소드 첫 1 s 는 가장 이른 프레임(0 틱)을 쓰고 dt_prev = 실제 간격(학습 생성기 규칙과 같음;
     0 틱에서는 자기 자신, dt 0). P_prev = 이전 카메라 → 현재 라이다(L_cur⁻¹ · L_prev · s2l_prev, targets_v4hs2.prev_calib 와 같은 식).
  3) 비전-언어 모델(plwam_vlm_online.PLWAMVLMOnline): 20 층 접두 순전파 + 회귀 머리 → H_ctx, Q_reg → [H_ctx; Q_reg] 주행 입력.
  4) 계획: --planner drive = 주행 모델(mmcv 설정·체크포인트), --planner const = 모양·시간·FIFO 확인용 등속 직진(드라이런).
--selftest N: 시뮬레이터 없이(GPU 없이도) HUGSIM 과 같은 키의 (obs, info) 를 만들어 같은 처리 함수를 N 틱 돌린다(기하·버퍼·모양 검사)."""
import argparse
import collections
import json
import math
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))

Z_UP = np.array([[1.0, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1]])   # 수정(2026-12-15): HUGSIM 세계(x 오른쪽, y 아래, z 앞) → nuScenes 처럼 z 위
STEP_S = 0.25          # HUGSIM configs/sim/kinematic.yaml dt
PREV_S = 1.0           # 학습 이전 프레임 간격
DRIVE_CAMS = ("CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_FRONT_LEFT", "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT")  # nuScenes info 카메라 순서


def rt2pose(r, t, degrees=False):
    from scipy.spatial.transform import Rotation as SCR
    P = np.eye(4)
    P[:3, :3] = SCR.from_euler("XYZ", r, degrees=degrees).as_matrix()
    P[:3, 3] = t
    return P


def K_full(intr, scale=2.0):
    """HUGSIM create_cam 과 같은 K(fov → 초점), 학습 원본 화소(1600×900)로 축척."""
    fx = intr["W"] / (2 * math.tan(intr["fovx"] / 2))
    fy = intr["H"] / (2 * math.tan(intr["fovy"] / 2))
    return np.array([[fx * scale, 0, intr["cx"] * scale], [0, fy * scale, intr["cy"] * scale], [0, 0, 1.0]])


def frame_geometry(info):
    """→ dict(L 라이다→월드 4×4, s2l {cam: 4×4}, K {cam: 3×3 (1600×900)}, l2c_dev 렌더 기하 vs yaml l2c 차이(m, 카메라 대응 검사))."""
    cp = info["cam_params"]
    rect = np.asarray(info["cam_rect"], np.float64)
    E = rt2pose(info["ego_rot"], info["ego_pos"])
    v2f = np.asarray(cp["CAM_FRONT"]["v2c"])
    c2w = {c: E @ v2f @ np.linalg.inv(np.asarray(cp[c]["v2c"])) @ rect for c in cp}
    L = c2w["CAM_FRONT"] @ np.asarray(cp["CAM_FRONT"]["l2c"])
    Li = np.linalg.inv(L)
    s2l = {c: Li @ c2w[c] for c in cp}
    K = {c: K_full(cp[c]["intrinsic"]) for c in cp}
    dev = {c: float(np.linalg.norm(s2l[c][:3, 3] - np.linalg.inv(np.asarray(cp[c]["l2c"]))[:3, 3])) for c in cp}
    return dict(L=L, s2l=s2l, K=K, l2c_dev=dev)


def calib_of(geo, L_ref=None):
    """head_v4hs2.proj_mats 입력 {cam: (R s2l, t s2l, K)}. L_ref 를 주면 그 라이다 좌표로 옮긴다(이전 프레임 → 현재)."""
    T = np.eye(4) if L_ref is None else np.linalg.inv(L_ref) @ geo["L"]
    out = {}
    for c, S in geo["s2l"].items():
        M = T @ S
        out[c] = (M[:3, :3].astype(np.float32), M[:3, 3].astype(np.float32), geo["K"][c].astype(np.float32))
    return out


class DrivingModel:
    """mmcv 설정의 test pipeline 중 영상·투영·교사 입력 변환만 써서 렌더 프레임을 주행 모델 입력으로 만든다(GT·파일 적재 단계는 뺀다)."""
    SKIP = ("LoadMultiViewImageFromFiles", "BEVObjectRangeFilter", "InstanceNameFilter", "LoadPointsFromFile",
            "LoadTeacherCacheNusc", "LoadTeacherCacheNuscLightA", "LoadTeacherCacheNuscLightARH")

    def __init__(self, config, ckpt, plan_key, cfg_options=None):
        import importlib
        import torch
        from mmcv import Config
        from mmcv.parallel import MMDataParallel
        from mmcv.runner import load_checkpoint, wrap_fp16_model
        from mmcv.utils import build_from_cfg
        from mmdet.datasets.builder import PIPELINES
        from mmdet.models import build_detector
        os.chdir(REPO)
        cfg = Config.fromfile(config)
        if cfg_options:
            cfg.merge_from_dict(cfg_options)
        if cfg.get("plugin", False):
            d = os.path.dirname(cfg.plugin_dir) if hasattr(cfg, "plugin_dir") else os.path.dirname(config)
            importlib.import_module(".".join(d.split("/")))
        cfg.model.pretrained = None
        cfg.model.train_cfg = None
        model = build_detector(cfg.model, test_cfg=cfg.get("test_cfg"))
        if cfg.get("fp16", None) is not None:
            wrap_fp16_model(model)
        self.ckpt = ckpt
        if ckpt and ckpt != "random":
            load_checkpoint(model, ckpt, map_location="cpu")
        self.model = MMDataParallel(model, device_ids=[0]).eval()
        self.plan_key = plan_key
        self.steps = []
        for t in cfg.data.test.pipeline:
            if t["type"] in self.SKIP:
                continue
            t = dict(t)
            if t["type"] == "Collect":
                t["keys"] = [k for k in t["keys"] if not k.startswith("gt_bboxes") and not k.startswith("gt_labels")]
            self.steps.append((t["type"], build_from_cfg(t, PIPELINES)))
        a = cfg.data.test.data_aug_conf
        H, W = a["H"], a["W"]
        fH, fW = a["final_dim"]
        resize = max(fH / H, fW / W)
        newW, newH = int(W * resize), int(H * resize)
        crop_h = int((1 - np.mean(a["bot_pct_lim"])) * newH) - fH
        crop_w = int(max(0, newW - fW) / 2)
        self.aug = dict(resize=resize, resize_dims=(newW, newH), crop=(crop_w, crop_h, crop_w + fW, crop_h + fH),
                        flip=False, rotate=0.0, rotate_3d=0.0)
        self.torch = torch

    def build_input(self, obs, info, geo, step, qwen, ego_status):
        import cv2
        from mmcv.parallel import DataContainer as DC, collate
        imgs, l2i, intr, names = [], [], [], []
        for cam in DRIVE_CAMS:
            im = cv2.resize(obs["rgb"][cam], (1600, 900), interpolation=cv2.INTER_LINEAR)   # 장면은 nuScenes 영상 2 배 축소로 재구성됨
            imgs.append(cv2.cvtColor(im, cv2.COLOR_RGB2BGR).astype(np.float32))           # mmcv.imread 와 같은 BGR
            K4 = np.eye(4); K4[:3, :3] = geo["K"][cam]
            l2i.append(K4 @ np.linalg.inv(geo["s2l"][cam]))
            intr.append(K4.copy())
            names.append(f"hugsim/{cam}/{step:05d}.jpg")                                    # StashTeacherCamNusc 가 폴더 이름으로 카메라를 찾는다
        cmd = np.zeros(3, np.float32); cmd[int(info["command"])] = 1.0
        d = dict(token=f"hugsim_{step:05d}", frame_token=f"hugsim_{step:05d}", scene_token="hugsim", sample_idx=step,
                 timestamp=float(info["timestamp"]), lidar2global=Z_UP @ geo["L"], img=imgs, img_filename=names,
                 img_shape=(900, 1600, 3, 6), ori_shape=(900, 1600, 3, 6), pad_shape=(900, 1600, 3, 6), scale_factor=1.0,
                 lidar2img=l2i, cam_intrinsic=intr, aug_config=self.aug, ego_status=ego_status,
                 ego_status_mask=np.isfinite(ego_status).astype(np.float32), gt_ego_fut_cmd=cmd)
        h, m, t = qwen
        for name, tr in self.steps:
            if name == "NuScenesSparse4DAdaptor":   # 캐시 로더 자리(정규화 뒤, 어댑터 앞)에 온라인 [H_ctx; Q_reg] 를 넣는다
                d["qwen_hidden"] = DC(h, stack=True, pad_dims=None)
                d["qwen_mask"] = DC(m, stack=True, pad_dims=None)
                d["qwen_type"] = DC(t, stack=True, pad_dims=None)
            d = tr(d)
        return collate([d], samples_per_gpu=1)

    def plan(self, data):
        with self.torch.no_grad():
            res = self.model(return_loss=False, rescale=True, **data)
        b = res[0]["img_bbox"]
        return np.asarray(b[self.plan_key].cpu().numpy(), np.float64).reshape(6, 2)


STEER_RATIO = 14.81   # 수정(2026-12-15): nuScenes train(속도 > 3 m/s) 핸들각 = 14.81 × arctan(2.7·요레이트/속도), 상관 0.998


def nusc_ego_status(v, a, w, steer):
    """nuScenes info ego_status 10 값(nuscenes_converter.get_ego_status: 가속 xyz, 각속도 xyz, 속도 xyz, 핸들각)을 HUGSIM 상태로. 자차 x 앞, 왼쪽 +.
    횡가속 = v·w. 핸들각 = STEER_RATIO × 바퀴각(HUGSIM 바퀴각은 오른쪽 + 라 부호를 바꾼다). 수정(2026-12-15): 전에는 핸들각을 NaN 으로 넣었는데,
    자차 궤적 생성(c2rp_decoder._cond)이 마스크 없이 10 값을 그대로 읽어 계획 전체가 NaN 이 됐다."""
    return np.array([a, v * w, 9.8, 0.0, 0.0, w, v, 0.0, 0.0, -STEER_RATIO * steer], np.float32)


class Client:
    def __init__(self, a):
        from plwam_vlm_online import PLWAMVLMOnline, ego_values, to_driving_input
        import torch
        self.a, self.torch = a, torch
        self.ego_values, self.to_driving_input = ego_values, to_driving_input
        t0 = time.time()
        self.vlm = PLWAMVLMOnline(a.vlm_path, a.head_ckpt, a.template, device=a.device)
        self.drive = None
        if a.planner == "drive":
            self.drive = DrivingModel(a.drive_config, a.drive_ckpt, a.plan_key, json.loads(a.drive_opts) if a.drive_opts else None)
            import online_geom_nusc as OG   # 수정(2026-12-15): 주행 모델의 기하 사전을 실시간 계산
            self.OG = OG; self.geom = OG.OnlineGeom(a.geom_model, a.cond, a.city); self.feed = OG.GeomFeed(self.drive.model.module, a.geom_calib)
            self.tau = a.tau if a.tau is not None else float(json.load(open(a.tau_json))["tau"])
        self.load_s = time.time() - t0
        self.hist = collections.OrderedDict()   # 틱 → (rgb, geo, t)
        self.k_prev = int(round(PREV_S / STEP_S))   # 4

    def handle(self, obs, info, step):
        torch = self.torch
        tm = dict(step=step, sim_t=float(info["timestamp"]))
        t0 = time.perf_counter()
        geo = frame_geometry(info)
        self.hist[step] = (obs["rgb"], geo, float(info["timestamp"]))
        ps = step - self.k_prev if step - self.k_prev in self.hist else min(self.hist)
        while len(self.hist) > self.k_prev + 1:
            self.hist.popitem(last=False)
        rgb_p, geo_p, t_p = self.hist[ps]
        dt_prev = float(info["timestamp"]) - t_p
        import head_v4hs2 as M
        P = M.proj_mats(calib_of(geo))
        P_prev = M.proj_mats(calib_of(geo_p, L_ref=geo["L"]))
        v, acc, w = self.ego_values(info, self.a.wheelbase)
        tm.update(prev_step=ps, dt_prev=dt_prev, ego=[round(v, 3), round(acc, 3), round(w, 4)], cmd=int(info["command"]),
                  l2c_dev_max_m=round(max(geo["l2c_dev"].values()), 4))
        if v < 0:   # nuScenes 학습에는 후진이 없다(속도 0 이상) — 기록하고 0 으로 쓴다
            tm["neg_speed"] = v
        tm["geom_ms"] = (time.perf_counter() - t0) * 1e3
        H_ctx, Q_reg, vt = self.vlm(rgb_p, obs["rgb"], P, P_prev, dt_prev, info["command"], (max(v, 0.0), acc, w))
        tm["vlm"] = vt
        t1 = time.perf_counter()
        qwen = self.to_driving_input(H_ctx, Q_reg)
        tm["drive_in_shape"] = [list(x.shape) for x in qwen]
        if self.drive is not None:
            Lz = Z_UP @ geo["L"]; es = nusc_ego_status(max(v, 0.0), acc, w, float(info["ego_steer"]))
            if Lz[2, 2] < 0.9:
                raise RuntimeError(f"라이다 z 축이 위가 아니다 {Lz[2, :3]}")
            o, ok, c10, _, vel = self.OG.BG.select(self.vlm.decoded, self.tau)
            g = self.geom.step(o, ok, c10, vel, Lz[:3, :3], Lz[:3, 3], round(tm["sim_t"] * 1e6), float(np.linalg.norm(es[6:8])), phase=step % 2)
            self.feed.put(f"hugsim_{step:05d}", g)
            tm.update(n_geom=int(ok.sum()), geom_conf=np.round(g["obj_conf"][0], 3).tolist(), geom_prior_ms=(time.perf_counter() - t1) * 1e3)
            data = self.drive.build_input(obs, info, geo, step, qwen, es)
            t2 = time.perf_counter()
            traj = self.drive.plan(data)
            if self.vlm.dev.type == "cuda":
                torch.cuda.synchronize()
            tm.update(drive_prep_ms=(t2 - t1) * 1e3, drive_fwd_ms=(time.perf_counter() - t2) * 1e3)
        else:
            traj = np.stack([np.zeros(6), self.a.const_speed * 0.5 * np.arange(1, 7)], 1)
        if not np.isfinite(traj).all():
            raise FloatingPointError(f"계획이 유한하지 않다(틱 {step})")   # 조용히 넘기지 않는다
        tm["client_total_ms"] = (time.perf_counter() - t0) * 1e3
        if self.vlm.dev.type == "cuda":
            tm["gpu_max_alloc_gb"] = torch.cuda.max_memory_allocated() / 2 ** 30
        tm["plan"] = np.round(traj, 3).tolist()
        return traj, tm


def fake_obs_info(step, cam_yaml, rect_yaml):
    """--selftest: HUGSIM 과 같은 키. 자차는 앞으로 3 m/s, 오른쪽으로 천천히 돈다(이전 프레임 운동 보정 검사용)."""
    import yaml   # 클라이언트 환경(hipad_bw)에는 omegaconf 가 없다 — 같은 yaml 을 그대로 읽는다(보간 문법 없음)
    cfg = yaml.safe_load(open(cam_yaml))
    cp = {}
    for c, cam in cfg["cams"].items():
        intr = dict(cam["intrinsics"]); intr["fovx"] = intr["fovx"] / 180 * np.pi; intr["fovy"] = intr["fovy"] / 180 * np.pi
        e = cam["extrinsics"]
        cp[c] = dict(intrinsic=intr, v2c=rt2pose(e["v2c_rot"], e["v2c_trans"], True), l2c=rt2pose(e["l2c_rot"], e["l2c_trans"], True))
    rect = rt2pose(cfg["cam_rect"]["rot"], cfg["cam_rect"]["trans"], True)   # sim_utils.load_camera_cfg 와 같은 식
    t = step * STEP_S
    yaw = 0.05 * t                                   # HUGSIM 세계(x 오른쪽, z 앞): ego_rot[1] = θ
    pos = [3.0 * t * math.sin(yaw), 0.0, 3.0 * t * math.cos(yaw)]
    rng = np.random.default_rng(step)
    obs = dict(rgb={c: rng.integers(0, 255, (cp[c]["intrinsic"]["H"], cp[c]["intrinsic"]["W"], 3), dtype=np.uint8) for c in cp})
    info = dict(ego_pos=pos, ego_rot=[0.0, yaw, 0.0], ego_velo=3.0, ego_steer=0.02, accelerate=0.1, steer_rate=0.0,
                timestamp=t, command=2, cam_params=cp, cam_rect=rect)
    return obs, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", required=True)
    ap.add_argument("--vlm_path", required=True, help="fp32 병합 비전-언어 모델 폴더(최종: SFT 병합본, 드라이런: merged_fold?_qa)")
    ap.add_argument("--head_ckpt", default=None, help="회귀 머리 state_dict(최종: SFT final_ema/reghead.pt). 없으면 무작위 초기화(드라이런)")
    ap.add_argument("--template", default=str(HERE / "configs" / "plwam_prompt_v4.json"))
    ap.add_argument("--planner", choices=["drive", "const"], default="drive")
    ap.add_argument("--drive_config", default=None, help="주행 모델 mmcv 설정(.py)")
    ap.add_argument("--drive_ckpt", default=None, help="주행 모델 체크포인트, 'random' = 무작위 가중치(배관 검사)")
    ap.add_argument("--drive_opts", default=None, help="cfg_options JSON")
    ap.add_argument("--geom_model", help="online_geom_nusc.py fit 출력"); ap.add_argument("--geom_calib", help="calib_teacher_geom_nusc.json")
    ap.add_argument("--tau_json", help="fold 의 tau_v4HS2_?.json"); ap.add_argument("--tau", type=float, default=None, help="배관 시험 전용")
    ap.add_argument("--cond", choices=["day", "rain", "night"]); ap.add_argument("--city", choices=["boston", "singapore"])
    ap.add_argument("--plan_key", default="plan_temp_2hz")
    ap.add_argument("--const_speed", type=float, default=3.0)
    ap.add_argument("--wheelbase", type=float, default=2.7, help="HUGSIM kinematic.yaml Lr + Lf")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--selftest", type=int, default=0, help="N > 0: 시뮬레이터 없이 가짜 (obs, info) N 틱")
    ap.add_argument("--hugsim_root", default=os.environ.get("HUGSIM_ROOT", "/home1/irteam/data-vol1/github/ext/HUGSIM"))
    a = ap.parse_args()
    if a.planner == "drive" and not (a.drive_config and a.drive_ckpt):
        raise SystemExit("--planner drive 는 --drive_config 와 --drive_ckpt 가 필요하다")
    if a.planner == "drive" and not (a.geom_model and a.geom_calib and (a.tau_json or a.tau is not None) and a.cond and a.city):
        raise SystemExit("--planner drive 는 --geom_model --geom_calib --tau_json --cond --city 가 필요하다")
    out = Path(a.output); out.mkdir(parents=True, exist_ok=True)
    log = open(out / "client_timing.jsonl", "w")
    cl = Client(a)
    print(f"[plwam] load {cl.load_s:.1f}s vlm={a.vlm_path} head={cl.vlm.head_src} planner={a.planner} device={a.device}", flush=True)
    if a.selftest:
        cam_yaml = os.path.join(a.hugsim_root, "configs/sim/nuscenes_camera.yaml")
        for step in range(a.selftest):
            obs, info = fake_obs_info(step, cam_yaml, None)
            traj, tm = cl.handle(obs, info, step)
            log.write(json.dumps(tm) + "\n"); log.flush()
            print(f"[plwam selftest] step {step} prev={tm['prev_step']} dt={tm['dt_prev']:.2f} vlm prefix {tm['vlm']['prefix_ms']:.0f}ms "
                  f"head {tm['vlm']['head_ms']:.0f}ms seq {tm['vlm']['seq_len']} user {tm['vlm']['user_tokens']} in {tm['drive_in_shape']}", flush=True)
        return
    obs_pipe, plan_pipe = out / "obs_pipe", out / "plan_pipe"
    for p in (obs_pipe, plan_pipe):
        if not p.exists():
            os.mkfifo(p)
    print("Ready for recieving", flush=True)
    step = 0
    while True:
        w0 = time.perf_counter()
        with open(obs_pipe, "rb") as f:
            raw = f.read()
        w1 = time.perf_counter()
        msg = pickle.loads(raw)   # HUGSIM 공식 FIFO 계약(같은 기계의 우리 러너 run_hugsim_scene.py 가 쓰는 로컬 FIFO)
        if isinstance(msg, str) and msg == "Done":
            break
        obs, info = msg
        traj, tm = cl.handle(obs, info, step)
        with open(plan_pipe, "wb") as f:
            f.write(pickle.dumps(traj))
        tm.update(recv_wait_ms=(w1 - w0) * 1e3, bytes=len(raw), ego_velo=float(info["ego_velo"]))
        log.write(json.dumps(tm) + "\n"); log.flush()
        print(f"[plwam] step {step} t={info['timestamp']:.2f} prev={tm['prev_step']} vlm {tm['vlm']['prefix_ms'] + tm['vlm']['head_ms']:.0f}ms "
              f"total {tm['client_total_ms']:.0f}ms v={info['ego_velo']:.2f} cmd={info['command']} end=({traj[-1, 0]:.1f},{traj[-1, 1]:.1f})", flush=True)
        step += 1
    print(f"[plwam] done {step} steps", flush=True)


if __name__ == "__main__":
    main()
