# 신규(2026-12-15): B2D 주행 모델 CPU 시험(GPU 없음). 실제 val 프레임 + 가짜 교사 캐시(make_fake_cache.py).
#   (1) config: 부모와 같아야 할 값, 에폭에서 계산된 값, 지도 클래스  (2) 로더: 키프레임·나이·token 복원, reghead 자리·유형, 교사 카메라
#   (3) 1·2 단계 forward_train + 역전파(연속 두 프레임), 지도 사전 손실·기울기  (4) 평가 순전파: npz 조회 = 온라인 기하 주입(set_online_geometry)
#   flash-attn·deformable aggregation 은 CUDA 전용이라 기존 시험의 torch 기준 구현(tools/verify_v2/test_sensor_tokens_cpu.py)으로 바꿔 돌린다.
#   사용: CUDA_VISIBLE_DEVICES="" PYTHONPATH=. python tools/b2d_v4hs2/test_cpu.py --fake <make_fake_cache --out> --geom <npz> --calib <json>
import argparse
import copy
import json
import os
import sys
import time

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np
import torch

import tools.verify_v2.test_sensor_tokens_cpu as sens  # noqa: E402  (torch.load 호환 + CPU 기준 연산 치환)
from mmcv import Config  # noqa: E402
from mmcv.parallel import collate  # noqa: E402
from mmdet.datasets import build_dataset  # noqa: E402
from mmdet.models import build_detector  # noqa: E402

FAIL = []
CF, PA = "configs/b2d/c2_final_v4hs2", "configs/b2d/c2_final_20261206"


def check(n, ok, d=""):
    print(f"  [{'OK' if ok else 'FAIL'}] {n}{' — ' + str(d) if d != '' else ''}", flush=True)
    if not ok:
        FAIL.append(n)


def point(c, a):
    """모든 교사 경로를 가짜 캐시로 바꾼다."""
    c = copy.deepcopy(c); c.model.qwen_cache_dir = a.fake
    r = c.model.head.onedecoder_head.c2r; r.geom, r.calib = os.path.abspath(a.geom), os.path.abspath(a.calib)
    for s in ("train", "val", "test"):
        for p in c.data[s].pipeline:
            if p["type"] == "LoadTeacherCacheB2DLightARH":
                p["cache_root"] = a.fake
    return c


def t_cfg(C):
    print("(1) config", flush=True)
    import tools.b2d_v4hs2.lang_map_b2d as LM
    from tools.b2d_v4hs2 import make_configs as MC
    s = json.load(open(MC.SCHED))
    for k, f, e, bs in (("1", "stage1_train_ddp4.py", s["stage1_epochs"], 16), ("2", "stage2_train_ddp4.py", s["stage2_epochs"], 8)):
        c, p = C[k], Config.fromfile(f"{PA}/stage{k}_train_ddp1.py", import_custom_modules=False)
        same = [x for x in ("optimizer", "fp16", "total_batch_size", "input_shape") if c.get(x) != p.get(x)]
        check(f"{k} 단계 부모와 같은 optimizer·fp16", not same, same)
        pc, cc = p.optimizer_config.cumulative_iters * p.data.samples_per_gpu, c.optimizer_config.cumulative_iters * c.data.samples_per_gpu * 4
        check(f"{k} 단계 step 당 표본", pc == cc, f"{pc} / {cc}")
        check(f"{k} 단계 반복 수", c.runner.max_iters == 234769 // (4 * bs) * e, f"{c.runner.max_iters} (에폭 {e})")
        lr_same = {x: v for x, v in c.lr_config.items() if x != "warmup_iters"} == {x: v for x, v in p.lr_config.items() if x != "warmup_iters"}
        check(f"{k} 단계 lr 곡선·예열", lr_same and c.lr_config.warmup_iters == p.lr_config.warmup_iters // p.optimizer_config.cumulative_iters,
              f"예열 {c.lr_config.warmup_iters} / 부모 {p.lr_config.warmup_iters}(누적 {p.optimizer_config.cumulative_iters})")
        n = [x["type"] for x in c.custom_hooks]; check(f"{k} 단계 EMA 훅 하나", n.count("EMASidecarHook") == 1, c.custom_hooks)
    check("지도 클래스", tuple(C["1"].map_class_names) == LM.MAP_CLASSES, C["1"].map_class_names)
    n = Config.fromfile("configs/nuscenes/dn_final/c2_final_v4hs2/stage2_train_ddp1.py", import_custom_modules=False).model.head.onedecoder_head
    b = C["2"].model.head.onedecoder_head
    check("nuScenes 현재 모델과 같은 지도 사전·쿼리 입력", dict(n.lang_map) == dict(b.lang_map) and n.qwen_token_attn.type == b.qwen_token_attn.type
          and (n.qwen_token_attn.rh_dim, n.qwen_token_attn.rh_len) == (b.qwen_token_attn.rh_dim, b.qwen_token_attn.rh_len))


def ds_of(c, split="train"):
    d = copy.deepcopy(c.data[split]); d.ann_file = "data/infos/b2d_infos_val.pkl"
    if "ego_input_file" in d:
        d.ego_input_file = d.ego_input_file.replace("_train.pkl", "_val.pkl")
    return build_dataset(d)


def batch(item):
    d = sens.unwrap(collate([item], samples_per_gpu=1)); return d.pop("img"), d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fake", required=True); ap.add_argument("--geom", required=True); ap.add_argument("--calib", required=True)
    ap.add_argument("--eval_only", action="store_true", help="(4) 만")
    a = ap.parse_args(); t0 = time.time(); torch.manual_seed(0); np.random.seed(0)
    torch.Tensor.pin_memory = lambda self, *x, **k: self
    C = {k: Config.fromfile(f"{CF}/{f}") for k, f in (("1", "stage1_train_ddp4.py"), ("2", "stage2_train_ddp4.py"), ("t", "test.py"))}
    t_cfg(C)
    keys = {json.loads(x)["token"] for T in "AB" for x in open(f"{a.fake}/_index/teacher_{T}.jsonl")}
    from tools.b2d_v4hs2.loading_b2d_rh import _LB

    def frame23(ds):                        # 데이터셋이 자기 순서로 정렬하므로 그 목록에서 찾는다
        at = {(x["folder"], x["frame_idx"]): i for i, x in enumerate(ds.data_infos)}
        for (fo, f), i in at.items():
            if f == 23 and f"{_LB.b2d_clip_name(fo)}/00020" in keys:
                return i, at[(fo, 28)]
        raise SystemExit("가짜 캐시에 val clip 이 없다")
    for k in () if a.eval_only else ("1", "2"):
        print(f"({'2' if k == '1' else '3'}) {k} 단계 학습 순전파·역전파", flush=True)
        c = point(C[k], a); ds = ds_of(c); i0, i1 = frame23(ds); det = build_detector(c.model); det.init_weights(); det.train(); det.use_grid_mask = False
        lm = det.head.onedecoder_head.lang_map
        check("지도 사전 출력 6 채널(4 류 + 방향 2)", lm.head[-1].out_channels == 6)
        for n, i in enumerate((i0, i1)):
            t1 = time.time(); item = ds[dict(idx=i, aug_config=ds.get_augmentation(), stream_group=0)]; img, d = batch(item)
            m = d["img_metas"][0]
            if k == "1" and n == 0:
                q, ty = d["qwen_hidden"], d["qwen_type"].reshape(-1); L = q.shape[-2]
                clip, kf = m["teacher_key"].rsplit("/", 1)
                rh = torch.load(f"{a.fake}/reghead/{m['teacher_key']}.pt")["hidden"]
                check("입력 모양·유형", L == 4356 and (ty[:4056] == 0).all() and (ty[4056:] == 7).all(), tuple(q.shape))
                check("reghead 자리", torch.equal(q.reshape(L, -1)[4056:, :256].float(), rh.float()) and float(q.reshape(L, -1)[4056:, 256:].abs().max()) == 0)
                check("키프레임 = 0.3 s 전, token 복원", int(kf) == 20 and m["token"] != m["teacher_key"], (m["teacher_key"], m["token"]))
                check("교사 카메라", tuple(d["teacher_l2i"].shape) == (1, 6, 4, 4) and torch.isfinite(d["teacher_l2i"]).all())
                print("     지도 정답 라벨", np.unique(np.concatenate([np.asarray(x).reshape(-1) for x in d["gt_map_labels"]])).tolist(), flush=True)
            losses = det.forward_train(img, **d)
            tot = sum(v for q_, v in losses.items() if "loss" in q_ and torch.is_tensor(v)); tot.backward()
            bad = [q_ for q_, v in losses.items() if torch.is_tensor(v) and not torch.isfinite(v).all()]
            g = float(lm.head[-1].weight.grad.abs().sum())
            check(f"프레임 {i} 손실 유한·역전파", not bad and {"lm_loss_occ", "lm_loss_dir"} <= set(losses) and g > 0,
                  f"합 {float(tot):.2f}, 손실 {len(losses)} 개, 지도 {float(losses['lm_loss_occ']):.3f}/{float(losses['lm_loss_dir']):.3f}, {time.time() - t1:.0f} s")
            det.zero_grad()
        if k == "2":
            sd = det.state_dict()
    print("(4) 평가 순전파", flush=True)
    c = point(C["t"], a); c.model.head.evaluate_bench2dive = False; ds = ds_of(c, "test"); i0 = frame23(ds)[0]; det = build_detector(c.model)
    if a.eval_only:
        det.init_weights(); sd = det.state_dict()
    r = det.load_state_dict(sd, strict=False); check("2 단계 → 평가 모델 가중치", not r.missing_keys and not r.unexpected_keys, (r.missing_keys[:3], r.unexpected_keys[:3]))
    det.eval(); dec = det.head.onedecoder_head; scene = []
    dec.g_tprior.data.fill_(1.0)              # 처음 값 0 이면 기하 사전이 출력에 닿지 않아 비교가 무의미하다
    sc0 = dec._scene; dec._scene = lambda *x: (scene.append(sc0(*x).detach().clone()), scene[-1])[1]
    img, d = batch(ds[i0]); d = {k: (v[0] if isinstance(v, list) and k != "img_metas" and len(v) == 1 else v) for k, v in d.items()}
    img = img[0] if isinstance(img, list) else img

    def run():
        for n in ("det_instance_bank", "map_instance_bank", "ego_instance_bank", "plan_instance_bank"):
            for b in list(getattr(dec, n + "_list", []) or []) + [getattr(dec, n, None)]:
                if b is not None:
                    b.reset()
        torch.manual_seed(0)
        with torch.no_grad():
            return det.simple_test(img, **copy.deepcopy(d))[0]["img_bbox"]

    def flat(x, p=""):
        if torch.is_tensor(x):
            return {p: x.detach().float()}
        if isinstance(x, dict):
            return {a_: b for k_, v in x.items() for a_, b in flat(v, f"{p}/{k_}").items()}
        return {}
    A = flat(run()); check("출력 유한", bool(A) and all(torch.isfinite(v).all() for v in A.values()), {k_: tuple(v.shape) for k_, v in A.items()})
    key = d["img_metas"][0]["teacher_key"]; i = dec._t_index[key]; z = {k_: v[i].copy() for k_, v in dec._t_np.items()}
    dec.set_online_geometry(key, z["obj"], z["mp"], z["l2w"], dec._t_calib); B = flat(run())
    check("npz 조회 = 온라인 기하 주입", torch.equal(scene[0], scene[1]) and all(torch.equal(A[k_], B[k_]) for k_ in A))
    o = z["obj"].copy(); o[:, 0] = 0; dec.set_online_geometry(key, o, z["mp"], z["l2w"], dec._t_calib); run()
    df = float((scene[0] - scene[2]).abs().max()); check("물체를 지우면 장면 특징이 바뀐다(사전이 실제로 쓰임)", df > 0, f"최대 차 {df:.3g}")
    print(f"{'ALL PASS' if not FAIL else 'FAILED ' + str(FAIL)} ({time.time() - t0:.0f} s)")
    sys.exit(bool(FAIL))


if __name__ == "__main__":
    main()
