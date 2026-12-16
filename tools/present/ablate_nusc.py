# 신규(2026-12-16): 21일 발표용 nuScenes 추론 절제. 원본 코드는 고치지 않고 tools/test.py 의 평가 경로에 덧씌우기만 한다(같은 체크포인트, 새 학습 없음, val 로 고르는 값 없음).
"""사용
  infer: CUDA_VISIBLE_DEVICES=g HIPAD_DAF_DETERMINISTIC=1 PYTHONPATH=. python tools/present/ablate_nusc.py infer --variant ref --ckpt X.pth --out DIR [--cfg test_seq.py]
         → DIR/results.pkl, record.pt(16 후보·재채점 입력), flog.jsonl(미래 점유 오차), scene_npz/(--dump_scenes), INFER_DONE
  eval : CUDA_VISIBLE_DEVICES="" ... eval --variant X --ckpt X.pth --out DIR  → devkit 검출·추적·지도·모션 지표(eval_*.log, metrics_summary.json). CPU.
절제(논문 절제 표의 정의)
  ref        기준. 파이프라인의 최종 평가와 같은 설정(결과가 같아야 한다 — 도구 검증)
  off        A1 기하정보 비전-언어 모델 끔: 융합 게이트 × 0 (검출·지도·계획 구간 모두)
  off_all    참고: off + 장면 모듈의 기하 사전도 끔(기하정보가 전혀 들어가지 않음)
  shuffle    A2 섞기: 장면 단위 고정점 없는 순열. 길이가 같은 장면끼리 바꿔 1:1 대응(정의 def:shuffle). 토큰 특징과 기하 사전을 함께 섞는다
  off_det / off_map / off_plan   A4 과제별 융합 끔(해당 구간 게이트 × 0)
  k_off      B-O 장면 키 K 더하기 끔(검출·지도·계획 쿼리)
  no_prior   B-P 기하 사전 O_T 제거(깊이 사전 세기 0)
  no_future  B-F K 에서 미래 점유 제거(현재 장면만; 재채점의 미래 점유는 그대로)
"""
import argparse
import json
import os
import pickle
import sys
from collections import OrderedDict, defaultdict

import numpy as np

sys.path.insert(0, ".")
VARIANTS = ("ref", "off", "off_all", "shuffle", "off_det", "off_map", "off_plan", "k_off", "no_prior", "no_future")
CFG = "configs/nuscenes/dn_final/c2_final_v4hs2/test_seq.py"
SCORE_THRESH = 0.15


def check_keys(model, sd, stage1):
    """가중치가 빠짐없이 들어갔는지 검사. 1 단계 체크포인트(점유 오차 전용)는 뒤 단계에서 생기는 모듈만 빠질 수 있다."""
    import torch
    m = {k: tuple(v.shape) for k, v in model.state_dict().items()}; c = {k: tuple(v.shape) for k, v in sd.items()}
    miss = sorted(set(m) - set(c)); extra = sorted(set(c) - set(m)); shp = [k for k in set(m) & set(c) if m[k] != c[k]]
    # 수정(2026-12-16): 학습 체크포인트에는 저장하지 않는 상수 버퍼(d_bins, qxy, 확산 계수 등)도 들어 있다 — 모델이 config 로 만든 값과 같을 때만 허용
    buf = dict(model.named_buffers())
    const = [k for k in extra if k in buf and buf[k].shape == sd[k].shape and torch.allclose(buf[k].detach().cpu().float(), sd[k].float(), rtol=1e-5, atol=1e-6)]
    extra = [k for k in extra if k not in const]
    late = ("motion", "plan_diffusion", "mfe", "k_plan", ".layers.", "gate_sep")
    bad = [k for k in miss if not (stage1 and any(t in k for t in late))]
    if bad or extra or shp:
        raise RuntimeError(f"체크포인트 불일치: 빠짐 {len(bad)} {bad[:5]}, 남음 {len(extra)} {extra[:5]}, 모양 {shp[:5]}")
    print(f"[가중치] {len(c)} 개 일치, 허용된 빠짐 {len(miss)}", flush=True)


def shuffle_map(infos, log_of, seed=20261216):
    """장면 순열(같은 길이끼리, 반드시 다른 로그의 장면) → {표본: 바꿔 읽을 표본}. 전단사임을 검사한다."""
    from scipy.optimize import linear_sum_assignment
    sc = OrderedDict()
    for x in infos:
        sc.setdefault(x["scene_token"], []).append((x["timestamp"], x["token"]))
    groups = defaultdict(list)
    for s, v in sc.items():
        v.sort(); groups[len(v)].append(s)
    rng = np.random.default_rng(seed)
    out, same_log = {}, 0
    for n, ss in sorted(groups.items()):
        if len(ss) < 2:
            raise RuntimeError(f"길이 {n} 인 장면이 하나뿐이라 1:1 로 섞을 수 없다")
        bad = np.array([[log_of[x] == log_of[y] for y in ss] for x in ss])       # 같은 장면도 같은 로그에 든다
        p = linear_sum_assignment(rng.random(bad.shape) + 1e3 * bad)[1]
        same_log += int(bad[np.arange(len(ss)), p].sum())
        for i, s in enumerate(ss):
            for a, b in zip(sc[s], sc[ss[p[i]]]):
                out[a[1]] = b[1]
    if same_log:
        raise RuntimeError(f"같은 로그로 간 장면 {same_log}")
    if len(out) != len(infos) or set(out.values()) != set(out):
        raise RuntimeError("섞기가 1:1 대응이 아니다")
    return out, same_log, len(sc)


def gates_off(dec, segs):
    q = dec.qwen_token_attn
    for s in segs:
        q.gate.data[:, s] = 0
        if s in q.sep_gate_segs:
            q.gate_sep.data[:, q.sep_gate_segs.index(s)] = 0


def apply_variant(dec, variant, smap):
    import torch
    if variant in ("off", "off_all"):
        gates_off(dec, (0, 1, 2))
    if variant.startswith("off_") and variant != "off_all":
        gates_off(dec, ({"det": 0, "map": 1, "plan": 2}[variant[4:]],))
    if variant in ("off_all", "no_prior"):
        dec.g_tprior.data.zero_()
    if variant == "k_off":
        for m in (dec.k_det, dec.k_map, dec.k_plan):
            m.register_forward_hook(lambda mod, i, o: torch.zeros_like(o))
    if variant == "no_future":                      # 재채점용 원본(_cap_kin)이 먼저 보관된 뒤에 적용된다(등록 순서)
        def drop(mod, inp):
            x = inp[0].clone(); x[:, -3:] = 0
            return (x,)
        dec.k_conv.register_forward_pre_hook(drop)
    if variant == "shuffle":
        import types
        cls_fn = type(dec)._teacher_occ
        dec._teacher_occ = types.MethodType(lambda self, tokens, dev: cls_fn(self, [smap[t] for t in tokens], dev), dec)


def patch_loader(cfg, smap):
    """섞기: 교사 특징 로더가 다른 표본의 파일을 읽게 한다(그 밖의 입력·표본 이름은 그대로)."""
    from mmdet.datasets.builder import PIPELINES
    C = PIPELINES.get("LoadTeacherCacheNuscLightARH")
    orig = C.__call__

    def call(self, d):
        t = d["token"]; d["token"] = smap[t]
        try:
            out = orig(self, d)
        finally:
            d["token"] = t
        out["token"] = t
        return out
    C.__call__ = call


class Recorder:
    """계획 선택 직전의 16 후보·재채점 입력(tools/val_splat_record.py 와 같은 항목) + 미래 점유 재채점 전 점수 + 장면 npz."""

    def __init__(self, dec, scenes, npz_dir):
        import torch
        self.samples, self.cur, self.raw, self.tok = [], {}, None, None
        pd = dec.plan_decoder; gi = [tuple(t) for t in pd.anchor_types].index(("temp", "2hz"))
        sel, occ, self.dec = pd.select, dec._rescore_occ, dec

        def rescore_occ(plan_output):
            self.raw = plan_output["classification"][-1].detach().float().clone()
            return occ(plan_output)

        def select(ego, det, mot, cls_preds, reg_preds, data):
            if cls_preds[gi].shape[0] != 1 or self.raw is None:
                raise RuntimeError("기록: 배치 1 과 미래 점유 재채점이 필요하다")
            cmd = int(data["gt_ego_fut_cmd"].argmax(-1)[0]); conf = det["classification"][-1].sigmoid().max(-1).values[0].float(); k = conf >= SCORE_THRESH
            c = lambda x: x.detach().float().cpu().clone()
            self.samples.append(dict(cls=c(cls_preds[gi][0, cmd]), raw=c(self.raw.reshape(1, pd.ego_fut_cmd, -1)[0, cmd]), reg=c(reg_preds[gi][0, cmd]), conf=c(conf[k]),
                                     anchors=c(det["prediction"][-1][0][k]), mcls=c(mot["classification"][-1].sigmoid()[0][k]),
                                     mreg=c(mot["prediction"][-1].cumsum(-2)[0][k][..., :pd.ego_fut_ts, :]), token=self.tok))
            self.raw = None
            ret = sel(ego, det, mot, cls_preds, reg_preds, data)
            self.samples[-1]["plan"] = c(ret[1][gi][0])
            return ret
        pd.select = select; dec._rescore_occ = rescore_occ
        scene_fn, splat_fn, st = dec._scene, dec._splat, {}

        def scene(fm, metas, tokens):
            self.tok = tokens[0]; self.sc = metas["img_metas"][0]["scene_token"]
            return scene_fn(fm, metas, tokens)

        def splat(xy, alpha, sig, f):
            if self.sc in scenes:
                st["p"] = (xy[0].detach(), alpha[0].detach())
            return splat_fn(xy, alpha, sig, f)

        def dump(mod, inp):
            if self.sc not in scenes:
                return
            x, e = inp[0][0].detach().float(), dec._emap[0].detach().float(); xy, al = st.pop("p")
            cell = torch.floor((xy + 51.2) / 0.8).long(); ok = ((cell >= 0) & (cell < 128)).all(-1) & (al > 0.05)
            xy, al, cell = xy[ok], al[ok], cell[ok]
            E, V = e[0][cell[:, 1], cell[:, 0]] * float(np.log(3)), e[1][cell[:, 1], cell[:, 0]] > 0
            xy, al, E = xy[V], al[V], E[V]
            if len(al) > 6000:
                i = al.topk(6000).indices; xy, E = xy[i], E[i]
            os.makedirs(npz_dir, exist_ok=True)
            np.savez_compressed(os.path.join(npz_dir, self.tok + ".npz"), occ=x[-3:].cpu().numpy().astype(np.float16), cur=x[0].cpu().numpy().astype(np.float16),
                                gauss_xy=xy.cpu().numpy().astype(np.float32), gauss_E=E.cpu().numpy().astype(np.float32))
        dec._scene = scene; dec._splat = splat
        dec.k_conv.register_forward_pre_hook(dump)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["infer", "eval"]); ap.add_argument("--variant", required=True, choices=VARIANTS)
    ap.add_argument("--ckpt", required=True); ap.add_argument("--out", required=True); ap.add_argument("--cfg", default=CFG)
    ap.add_argument("--dump_scenes", default="", help="scene-0796,scene-0906"); ap.add_argument("--no_record", action="store_true", help="1 단계 체크포인트처럼 미래 점유 오차만 볼 때")
    ap.add_argument("--max_samples", type=int, default=0, help="도구 시험 전용")
    a = ap.parse_args()
    if a.cmd == "infer" and os.environ.get("HIPAD_DAF_DETERMINISTIC") != "1":
        raise SystemExit("HIPAD_DAF_DETERMINISTIC=1 필요(파이프라인 평가와 같은 커널)")
    os.makedirs(a.out, exist_ok=True)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import functools
    import torch
    import tools.test as T
    from mmcv import Config
    res = os.path.join(a.out, "results.pkl")
    if a.cmd == "eval":                            # 결과 pkl 의 GPU 텐서를 CPU 로 읽는다
        if not os.path.exists(os.path.join(a.out, "INFER_DONE")):
            raise SystemExit("INFER_DONE 없음")
        torch.load = functools.partial(torch.load, map_location="cpu")
        sys.argv = ["test.py", a.cfg, a.ckpt, "--result_file", res, "--eval", "bbox", "--cfg-options", f"evaluation.jsonfile_prefix={a.out}", f"work_dir={a.out}/work", "cudnn_benchmark=False"]
        return T.main()
    want = dict(variant=a.variant, checkpoint=os.path.realpath(a.ckpt), config=a.cfg, smoke=a.max_samples)
    if os.path.exists(os.path.join(a.out, "INFER_DONE")):
        got = json.load(open(os.path.join(a.out, "INFER_DONE")))
        if got != want:
            raise SystemExit(f"이 폴더의 결과는 다른 실행의 것이다: {got} != {want}")
        print("이미 끝남", a.out); return
    torch.use_deterministic_algorithms(True, warn_only=True)   # 장면 모듈의 scatter_add(칸별 합산)가 GPU 에서 실행마다 달라지는 것을 막는다
    cfg = Config.fromfile(a.cfg)
    root = cfg.data.test.data_root; infos = pickle.load(open(cfg.data.test.ann_file, "rb"))["infos"]   # 프로젝트 자체 파일
    S = json.load(open(os.path.join(root, "v1.0-trainval/scene.json")))
    smap = None
    if a.variant == "shuffle":
        smap, same, n = shuffle_map(infos, {s["token"]: s["log_token"] for s in S})
        print(f"[섞기] 장면 {n}, 표본 {len(smap)} 1:1, 같은 로그로 간 장면 {same}", flush=True)
        json.dump(dict(map=smap, same_log_scenes=same, n_scenes=n), open(os.path.join(a.out, "shuffle_map.json"), "w"))
    name2 = {s["name"]: s["token"] for s in S}
    scenes = {name2[n] for n in a.dump_scenes.split(",") if n}
    flog = os.path.join(a.out, "flog.jsonl")
    if os.path.exists(flog):
        os.remove(flog)
    os.environ["C2R_FLOG"] = flog
    hold = {}
    load0, test0, dl0 = T.load_checkpoint, T.single_gpu_test, T.build_dataloader_origin

    def load(model, f, **kw):
        c = load0(model, f, **kw); check_keys(model, c["state_dict"], a.no_record); dec = model.head.onedecoder_head
        if smap is not None:
            patch_loader(cfg, smap)
        apply_variant(dec, a.variant, smap)
        if not a.no_record:
            hold["r"] = Recorder(dec, scenes, os.path.join(a.out, "scene_npz"))
        g = dec.qwen_token_attn
        print(f"[절제] {a.variant}: |gate| det {g.gate[:, 0].abs().mean():.4f} map {g.gate[:, 1].abs().mean():.4f} plan {g.gate_sep.abs().mean():.4f} g_tprior {float(dec.g_tprior):.4f}", flush=True)
        return c

    def build_dl(ds, **kw):
        if a.max_samples:
            kw["workers_per_gpu"] = 4
            ds = torch.utils.data.Subset(ds, range(a.max_samples))
        return dl0(ds, **kw)


    def test(model, loader, *x, **kw):
        out = test0(model, loader, *x, **kw)
        r = hold.get("r")
        if r is not None:
            if len(r.samples) != len(out):
                raise RuntimeError(f"기록 {len(r.samples)} != 결과 {len(out)}")
            if [s["token"] for s in r.samples] != [i["token"] for i in infos[:len(out)]]:
                raise RuntimeError("기록 표본 순서가 infos 와 다르다")
            torch.save(dict(samples=r.samples, variant=a.variant, checkpoint=os.path.realpath(a.ckpt), config=a.cfg), os.path.join(a.out, "record.pt"))
        return out
    T.load_checkpoint, T.single_gpu_test, T.build_dataloader_origin = load, test, build_dl
    sys.argv = ["test.py", a.cfg, a.ckpt, "--out", res, "--cfg-options", f"work_dir={a.out}/work", "cudnn_benchmark=False"]
    T.main()
    json.dump(want, open(os.path.join(a.out, "INFER_DONE"), "w"))
    print("[끝]", a.out, flush=True)


if __name__ == "__main__":
    import torch
    torch.multiprocessing.set_start_method("fork")
    main()
