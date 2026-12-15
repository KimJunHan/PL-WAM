# 신규(2026-12-15): 폐쇄 루프 에이전트 CPU 시험(CARLA 서버·GPU 없음). 기록된 val clip 을 20 Hz 틱으로 넣고 학습 자료 경로와 입력을 대조한다.
"""(1) 짧은 구간 자세 이어붙이기 오차(여러 clip, 1.0 s·0.4 s)  (2) 문장·영상 전처리·투영 행렬 = 학습(캐시 추출) 경로
(3) 에이전트 전체: 경로 준비 → 갱신 규칙 → 학생 순전파(무작위 가중치) → PID. 학생 입력을 같은 프레임의 데이터셋 표본과 비교
비전-언어 모델 순전파만 가짜(난수 은닉 + 그 프레임 GT 상자)다 — 진짜 모델은 GPU 시험에서 확인해야 한다.
사용: source env.sh; CUDA_VISIBLE_DEVICES="" $PY test_agent_cpu.py --work <새 폴더> --fake <가짜 캐시> --geom <npz> --calib <json>"""
import argparse
import gzip
import json
import math
import os
import pickle
import sys
import time

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import cv2
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE)); os.chdir(ROOT); sys.path.insert(0, ROOT)
torch.nn.Module.cuda = lambda self, *a, **k: self
torch.Tensor.pin_memory = lambda self, *a, **k: self
import tools.verify_v2.test_sensor_tokens_cpu as sens  # noqa: E402  CPU 기준 연산
import carla  # noqa: E402
from agents.navigation.local_planner import RoadOption  # noqa: E402
from mmcv import Config  # noqa: E402
import vlm_online_b2d as V  # noqa: E402
from pose_track import PoseTrack  # noqa: E402

FAIL = []
CAMS = {"CAM_FRONT": "rgb_front", "CAM_FRONT_LEFT": "rgb_front_left", "CAM_FRONT_RIGHT": "rgb_front_right", "CAM_BACK": "rgb_back",
        "CAM_BACK_LEFT": "rgb_back_left", "CAM_BACK_RIGHT": "rgb_back_right"}
R = 6378137.0


def check(n, ok, d=""):
    print(f"  [{'OK' if ok else 'FAIL'}] {n}{' — ' + str(d) if d != '' else ''}", flush=True)
    if not ok:
        FAIL.append(n)


def anno(folder, f):
    return json.load(gzip.open(f"data/bench2drive/{folder}/anno/{f:05d}.json.gz"))


def t_pose(by):
    print("(1) 속도계·나침반 자세 이어붙이기(1.0 s, 0.4 s)", flush=True)
    E = {10: [], 4: []}; N = []; rng = np.random.default_rng(0); turn = []
    for folder, fr in list(by.items())[::3]:
        fs = sorted(fr)[:150]; tr = PoseTrack(0.1); L = {}
        for f in fs:
            i = fr[f]; tr.push(f, float(i["ego_vel"][0]), math.pi / 2 - i["theta"], keep=20); L[f] = i["l2w"]
            for d in E:
                if f - d in tr.hist and f - d in L:
                    T = np.linalg.inv(L[f]) @ L[f - d]; e = np.linalg.norm((tr.rel(f - d, f) - T)[:2, 3]); E[d].append(e)
                    if d == 10 and abs(math.atan2(T[1, 0], T[0, 0])) > 0.2:
                        turn.append(e)
            if f - 10 in L:                                     # GPS 잡음 5e-6° 두 번이 1.0 s 상대 위치에 주는 오차
                N.append(np.linalg.norm((rng.normal(0, 5e-6, 2) - rng.normal(0, 5e-6, 2)) * math.pi / 180 * R))
    q = lambda x: f"중앙 {np.median(x):.3f} m, 95% {np.percentile(x, 95):.3f} m, n {len(x)}"
    check("1.0 s 오차가 GPS 잡음보다 작다", np.median(E[10]) < np.median(N), f"자세 이어붙이기 {q(E[10])} / 회전 중 {q(turn) if turn else '없음'} / GPS {q(N)}")
    print("     0.4 s", q(E[4]), flush=True)


class FakeVLM(V.OnlineVLM):
    """적재·순전파만 가짜. 나머지 함수는 OnlineVLM 그대로."""

    def __init__(self, gt):
        from tools.b2d_v4hs2 import build_geom as BG
        V.PromptB2D.__init__(self, "results/vla_teacher/b2d/b2d_merged_foldA_qa", V.agent_calib())
        self.torch, self.BG, self.tau, self.L_ctx, self.dev, self.cond, self.ms, self.gt, self.seen = torch, BG, 0.3, 4056, "cpu", None, [], gt, []
        self.rng = np.random.default_rng(0)

    def forward(self, enc, g):
        from tools.b2d_v4hs2.make_fake_cache import decoded_from_gt
        pos, _ = self.LY.context_positions(enc["input_ids"][0].tolist(), self.IMG, self.VEND, self.IMEND, range(6, 12))
        assert len(pos) == self.L_ctx, len(pos)
        self.seen.append((enc, g)); gg = torch.Generator().manual_seed(len(self.seen))
        return torch.randn(self.L_ctx, 1536, generator=gg), torch.randn(300, 256, generator=gg), decoded_from_gt(self.gt[self.key], self.rng)


def main():
    ap = argparse.ArgumentParser()
    for k in ("work", "fake", "geom", "calib"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--ticks", type=int, default=31)
    a = ap.parse_args(); os.makedirs(a.work)
    infos = pickle.load(open("data/infos/b2d_infos_val.pkl", "rb")); by = {}                     # 프로젝트 자체 산출
    for i in infos:
        by.setdefault(i["folder"], {})[i["frame_idx"]] = dict(i, l2w=np.linalg.inv(i["sensors"]["LIDAR_TOP"]["world2lidar"]), theta=None)
    for fr in by.values():
        for i in fr.values():
            w = i["l2w"]; i["theta"] = math.atan2(w[1, 1], w[0, 1])                                # 라이다 y 축 = 앞 방향
    t_pose(by)
    keys = [json.loads(x)["token"] for T in "AB" for x in open(f"{a.fake}/_index/teacher_{T}.jsonl")]
    fol = next(f for f in by if f"{f.split('/')[-1]}/00000" in keys); clip = fol.split("/")[-1]
    GT = pickle.load(open("data/vla_teacher/v4h_b2d/head_gt_val.pkl", "rb"))
    recs = {}
    for ln in open("data/vla_teacher/v4h_b2d/teacher_gt_b2d_val.jsonl"):
        if f'"token": "{clip}/' in ln[:200]:
            r = json.loads(ln); recs[r["frame_idx"]] = r
    vlm = FakeVLM(GT); V._ONE = vlm

    print(f"(2) 학습 경로 대조 — {clip}", flush=True)
    from PIL import Image
    for f in (0, 5, 10, 15):
        r = recs[f]; tp = r["target_point"]; e = r["ego_status"]
        u, _ = vlm.user(r["command"]["raw"], np.asarray(tp, np.float32), (e["speed"], e["accel_long"], e["yaw_rate"]))
        ref = vlm.proc(text=[vlm.proc.apply_chat_template(vlm.S.build_messages(vlm.S.system_text(r, "data"), vlm.S.build_user_text(r), 12), tokenize=False,
                                                         add_generation_prompt=True)], images=vlm.SV.load_images_v4(r), return_tensors="pt")
        enc = vlm.encode([Image.open(p).convert("RGB") for p in r["cams_past"][-1]], [Image.open(p).convert("RGB") for p in r["cams"]], u)
        same = all(torch.equal(ref[k], enc[k]) for k in ref)
        pf = int(os.path.basename(r["cams_past"][-1][0])[:5]); g0 = vlm.B2.geometry(r, "val")
        T = np.linalg.inv(by[fol][f]["l2w"]) @ by[fol][pf]["l2w"]; g = vlm.geometry(T, (f - pf) / 10)
        dP = max(np.abs(g0[k] - g[k]).max() / np.abs(g0[k]).max() for k in ("P", "P_prev"))
        check(f"프레임 {f}(이전 {pf}) 토큰·영상 값 완전 일치, 투영 행렬", same and dP < 1e-3 and g["dt_prev"] == g0["dt_prev"], f"상대 차 {dP:.1e}, 간격 {g['dt_prev']:.1f} s")

    print("(3) 에이전트 전체", flush=True)
    cfgp = os.path.join(a.work, "cfg.py")
    open(cfgp, "w").write(f'''_base_ = ["{ROOT}/configs/b2d/c2_final_v4hs2/test.py"]
fp16 = None
model = dict(qwen_cache_dir="{a.fake}", head=dict(onedecoder_head=dict(c2r=dict(geom="{os.path.abspath(a.geom)}", calib="{os.path.abspath(a.calib)}"))))
''')
    from mmdet.models import build_detector
    c = Config.fromfile(cfgp); torch.manual_seed(0); det = build_detector(c.model); det.init_weights()
    torch.save(dict(state_dict=det.state_dict()), os.path.join(a.work, "student.pth")); del det
    os.environ.update(ROUTES=os.path.join(a.work, "r0.xml"), SAVE_PATH=a.work)
    import plwam_b2d_agent as AG

    class Agent(AG.PLWAMB2DAgent):
        device = property(lambda s: "cpu", lambda s, v: None)

        def get_hero(self):
            self.hero_actor = None
    ag = Agent("127.0.0.1", 0); ag.setup(f"{cfgp}+{a.work}/student.pth+replay"); ag.get_metric_info = lambda: {}
    check("센서 = 카메라 6 + IMU·GPS·속도계", sorted(s["id"] for s in ag.sensors()) == sorted(list(CAMS) + ["IMU", "GPS", "SPEED"]))
    rec = []; real = ag.model._inner._model

    def spy(*x, **k):
        rec.append(dict(k, l2w=ag._dec._t_np["l2w"][0].copy())); return real(*x, **k)
    ag.model._inner._model = spy
    A = [anno(fol, f) for f in range(a.ticks // 2 + 2)]
    ll = lambda x, y: (360 / math.pi * math.atan(math.exp(-y / R)) - 90, x * 180 / (math.pi * R))
    pts = [(A[0]["x"] + 8 * k, A[0]["y"]) for k in range(6)]
    ag._global_plan = [(dict(lat=ll(*p)[0], lon=ll(*p)[1], z=0.0), RoadOption.LANEFOLLOW) for p in pts]
    ag._global_plan_world_coord = [(carla.Transform(carla.Location(x=float(x), y=float(y), z=0.0)), RoadOption.LANEFOLLOW) for x, y in pts]
    ag.init(); cur = {}                                          # 경로점도 에이전트와 같은 GPS 기준으로 바꾼다(실제 경로 계획기와 같음)
    ag._route_planner.run_step = lambda pos: [(None, cur["a"]["command_near"])] + [(ag.gps_to_location(ll(cur["a"]["x_command_far"], cur["a"]["y_command_far"])), cur["a"]["command_far"])] * 2
    t0 = time.time(); ctl = []
    for k in range(a.ticks):
        f = k // 2; x, y = A[f], A[f + 1] if k % 2 else A[f]; mid = lambda n: (np.asarray(x[n], float) + np.asarray(y[n], float)) / 2
        cur["a"] = x; vlm.key = f"{clip}/{f:05d}"; inp = {"IMU": (k, np.concatenate([mid("acceleration"), mid("angular_velocity"), [mid("theta")]])),
                                                       "GPS": (k, np.array([*ll(mid("x"), mid("y")), 0.0])), "SPEED": (k, {"speed": np.float64(mid("speed"))})}
        for cid, d in CAMS.items():
            im = cv2.imread(f"data/bench2drive/{fol}/camera/{d}/{f:05d}.jpg"); inp[cid] = (k, np.dstack([im, np.full(im.shape[:2], 255, np.uint8)]))
        u = ag.run_step(inp, k / 20); ctl.append((u.steer, u.throttle, u.brake))
    print(f"     {a.ticks} 틱 {time.time() - t0:.0f} s(CPU)", flush=True)
    n_ref = (a.ticks - 1) // 10 + 1
    check("갱신 0.5 s 마다", len(vlm.seen) == n_ref, len(vlm.seen)); check("제어 유한", np.isfinite(ctl).all())
    for j, (enc, g) in enumerate(vlm.seen):
        r = recs[5 * j]; pf = int(os.path.basename(r["cams_past"][-1][0])[:5]); g0 = vlm.B2.geometry(r, "val")
        ref = vlm.proc(text=[vlm.proc.apply_chat_template(vlm.S.build_messages(vlm.S.system_text(r, "data"), vlm.S.build_user_text(r), 12), tokenize=False,
                                                         add_generation_prompt=True)], images=vlm.SV.load_images_v4(r), return_tensors="pt")
        txt = torch.equal(ref["input_ids"], enc["input_ids"]); px = float((ref["pixel_values"] - enc["pixel_values"]).abs().mean())
        # 이전 카메라 행렬 차를 화소로: 앞 20 m 지면 점(뒤 카메라는 뒤 20 m)
        P = np.array([[0, 20, -1.84, 1]]).T; d0, d1 = g0["P_prev"][0] @ P, g["P_prev"][0] @ P; dpx = float(np.abs(d0[:2] / d0[2] - d1[:2] / d1[2]).max() * 50)
        if not txt:
            q = lambda e: vlm.proc.tokenizer.decode(e["input_ids"][0]).split("<_>.\n")[-1][-260:]
            print("     문장 차이:", q(ref), "|||", q(enc), flush=True)
        check(f"갱신 {j}: 문장 토큰 일치, 이전 프레임 {pf}", txt and abs(float(g["dt_prev"]) - float(g0["dt_prev"])) < 1e-6,
              f"영상 값 평균 차 {px:.3f}(정규화 단위, JPEG 한 번 더), 이전 카메라 투영 차 {dpx:.2f} 화소(1600 폭)")
    c = Config.fromfile(cfgp); dd = c.data.test.copy()
    for p in dd.pipeline:
        if p["type"] == "LoadTeacherCacheB2DLightARH":
            p["cache_root"] = a.fake
    from mmcv.parallel import DataContainer, collate
    from mmdet.datasets import build_dataset
    ds = build_dataset(dd); pos = {(i["folder"], i["frame_idx"]): n for n, i in enumerate(ds.data_infos)}; un = lambda v: v[0] if isinstance(v, list) and len(v) == 1 else v
    print("     학생 입력 ↔ 데이터셋 표본(짝수 틱, 최대 차)", flush=True); M = {}
    for k in range(0, a.ticks, 2):
        d = {n: un(v) for n, v in sens.unwrap(collate([ds[pos[(fol, k // 2)]]], samples_per_gpu=1)).items()}; r = rec[k]; dm = un(d["img_metas"]); rm = r["img_metas"][0]
        for n in ("projection_mat", "image_wh", "teacher_l2i", "gt_ego_fut_cmd", "target_point", "ego_input"):
            M.setdefault(n, []).append(float((d[n].float().reshape(-1) - r[n].float().reshape(-1)).abs().max()))
        M.setdefault("ego_status[0:5]", []).append(float((d["ego_status"].reshape(-1)[:5] - r["ego_status"].reshape(-1)[:5]).abs().max()))
        M.setdefault("img 평균 차", []).append(float((d["img"].reshape(-1) - r["img"].reshape(-1)).abs().mean()))
        kf = by[fol][k // 2 // 5 * 5]["l2w"]; T = np.linalg.inv(by[fol][k // 2]["l2w"]) @ kf; T1 = np.asarray(rm["T_global_inv"]) @ r["l2w"]
        M.setdefault("키프레임→현재 위치 m", []).append(float(np.linalg.norm((T - T1)[:2, 3])))
        assert r["qwen_hidden"].shape[-2:] == d["qwen_hidden"].shape[-2:] and torch.equal(r["qwen_type"].reshape(-1), d["qwen_type"].reshape(-1))
    lim = {"projection_mat": 0.5, "image_wh": 0, "teacher_l2i": 0.5, "gt_ego_fut_cmd": 0, "target_point": 0.05, "ego_input": 1e-6, "ego_status[0:5]": 1e-3,
           "img 평균 차": 0.1, "키프레임→현재 위치 m": 0.1}
    for n, v in M.items():
        check(n, max(v) <= lim[n], f"{max(v):.4g} (한도 {lim[n]})")
    ag.destroy()
    print("ALL PASS" if not FAIL else f"FAILED {FAIL}"); sys.exit(bool(FAIL))


if __name__ == "__main__":
    main()
