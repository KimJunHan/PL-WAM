# New (2026-12-18): Qwen3.5-397B-A17B (official FP8) before any SFT, zero-shot on the nuScenes validation split, for table tab:vlm_vs_sensor.
"""Same input as the geometry vision-language model (system text, 12 images = 6 cameras x [t-1.0 s, t] at 448x896, command and ego state),
but the answer format is replaced by a JSON object list, because a model without SFT cannot write the fixed-width token answer.
Matching and metrics follow tools/present/geom_accuracy.py: ground truth = 10 classes, at least one LiDAR or radar point, within 50 m;
same-class BEV-centre greedy matching with a 2 m gate; distance = hypot(x, y) of the predicted centre; moving = ground-truth speed >= 0.5 m/s.

  infer : envs/vllm python, 4 GPUs (tensor parallel). Writes <out>/answers.jsonl, resumes from it.
    /home1/irteam/data-vol1/envs/vllm/bin/python tools/present/qwen_zeroshot_geom.py infer --model <dir> --out <dir>
  eval  : CPU. Writes <out>/metrics.json (own matched set, and the set matched by both Qwen and the geometry VLM).
    PYTHONPATH=. python tools/present/qwen_zeroshot_geom.py eval --out <dir>
  check : CPU. Builds prompts and parses the stored ground-truth-like test strings, no model."""
import argparse
import json
import os
import re
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for p in ("tools/vla_teacher", "tools/vla_teacher_v3", "tools/teacher_v4", "tools/teacher_v4h", "tools/teacher_v4hs2"):
    sys.path.insert(0, os.path.join(ROOT, p))
CL = ["car", "truck", "construction_vehicle", "bus", "trailer", "barrier", "motorcycle", "bicycle", "pedestrian", "traffic_cone"]
ALIAS = {"construction vehicle": "construction_vehicle", "cv": "construction_vehicle", "ped": "pedestrian", "person": "pedestrian",
         "moto": "motorcycle", "motorbike": "motorcycle", "bike": "bicycle", "cyclist": "bicycle", "cone": "traffic_cone", "traffic cone": "traffic_cone",
         "van": "car", "suv": "car"}
BINS = [(0, 10), (10, 20), (20, 30), (30, 50.001)]
JSON_SPEC = (
    "Answer with a JSON list only, no other text. List every object of the classes car, truck, construction_vehicle, bus, trailer, barrier, "
    "motorcycle, bicycle, pedestrian, traffic_cone that is visible in the current frame within 50 m of the ego vehicle. "
    "Each element is {\"class\": <one of the classes>, \"x\": <metres, + = right of the ego>, \"y\": <metres, + = ahead of the ego>, "
    "\"vx\": <m/s, + = moving right>, \"vy\": <m/s, + = moving ahead>}, with x, y the centre of the object on the ground in the frame of the ego "
    "LiDAR at the current time and vx, vy its velocity over the ground (use the earlier frame to judge motion; 0 for a static object).")


def records():
    import sft_common as S
    from pathlib import Path
    return S, S.load_records(Path(os.path.join(ROOT, "data/vla_teacher/v4")), "val")


def prompt(S, r):
    u = S.build_user_text(r)
    inputs = u.split("\n")[0]
    assert inputs.startswith("Inputs:"), inputs[:80]
    tail = [ln for ln in u.split("\n") if ln.startswith(("Command:", "Ego state:"))]
    return S.system_text(r, "data"), "\n".join([inputs, JSON_SPEC] + tail)


def parse(text):
    t = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    m = re.search(r"\[.*\]", t, flags=re.S)
    if not m:
        return None
    try:
        arr = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    out = []
    for o in arr if isinstance(arr, list) else []:
        if not isinstance(o, dict):
            continue
        c = str(o.get("class", "")).strip().lower().replace("-", "_")
        c = ALIAS.get(c, ALIAS.get(c.replace("_", " "), c))
        try:
            v = [float(o.get(k, 0.0) if k in ("vx", "vy") else o[k]) for k in ("x", "y", "vx", "vy")]
        except (KeyError, TypeError, ValueError):
            continue
        if c in CL and all(np.isfinite(v)):
            out.append([CL.index(c)] + v)
    return out


def infer(a):
    from vllm import LLM, SamplingParams
    import sft_v4 as SV
    S, recs = records()
    if a.max_samples:
        recs = recs[:a.max_samples]
    os.makedirs(a.out, exist_ok=True)
    fn = os.path.join(a.out, "answers.jsonl")
    done = set()
    if os.path.exists(fn):
        for ln in open(fn):
            try:
                done.add(json.loads(ln)["token"])
            except (json.JSONDecodeError, KeyError):
                pass
    todo = [r for r in recs if r["token"] not in done]
    print(f"[qwen zero-shot] {len(recs)} samples, to do {len(todo)}", flush=True)
    if not todo:
        return
    llm = LLM(model=a.model, tensor_parallel_size=a.tp, max_model_len=a.max_len, limit_mm_per_prompt={"image": 12},
              gpu_memory_utilization=0.90, max_num_seqs=a.max_seqs, seed=0, trust_remote_code=False)
    sp = SamplingParams(temperature=0.0, max_tokens=a.max_tokens, seed=0)
    with open(fn, "a") as f:
        for i in range(0, len(todo), a.chunk):
            batch = todo[i:i + a.chunk]; msgs = []
            for r in batch:
                sy, us = prompt(S, r)
                msgs.append([{"role": "system", "content": sy},
                             {"role": "user", "content": [{"type": "image_pil", "image_pil": im} for im in SV.load_images_v4(r)] + [{"type": "text", "text": us}]}])
            outs = llm.chat(msgs, sp, use_tqdm=False, chat_template_kwargs={"enable_thinking": False})
            for r, o in zip(batch, outs):
                f.write(json.dumps({"token": r["token"], "text": o.outputs[0].text, "finish": o.outputs[0].finish_reason}) + "\n")
            f.flush(); os.fsync(f.fileno())
            print(f"  {min(i + a.chunk, len(todo))}/{len(todo)}", flush=True)
    print("DONE", flush=True)


def evaluate(a):
    import pickle
    sys.path.insert(0, os.path.join(ROOT, "tools/ablation_teacher_2fold")); sys.path.insert(0, os.path.join(ROOT, "tools/present"))
    from exist_geom import greedy_cls
    import geom_accuracy as GA
    import glob
    infos = pickle.load(open(os.path.join(ROOT, "data/infos/nuscenes_infos_val.pkl"), "rb"))["infos"]
    ans = {}
    for ln in open(os.path.join(a.out, "answers.jsonl")):
        e = json.loads(ln); ans[e["token"]] = e
    te = {}
    for f in sorted(glob.glob(os.path.join(a.cache, "_index", "teacher_*.jsonl"))):
        for ln in open(f):
            if ln.strip():
                e = json.loads(ln); te[e["token"]] = e["teacher"]
    tau = {f: float(json.load(open(os.path.join(a.tau_dir, f"tau_v4HS2_{f}.json")))["tau"]) for f in "AB"}
    GA.G.update(cache=a.cache, teacher=te, tau=tau)
    n_bad = n_trunc = n_gt = n_pred = n_tp = 0; own, com, scenes_own, scenes_com = [], [], [], []
    for x in infos:
        e = ans.get(x["token"])
        if e is None:
            raise SystemExit(f"answer missing for {x['token']}")
        n_trunc += e["finish"] == "length"
        q = parse(e["text"])
        if q is None:
            n_bad += 1; q = []
        q = np.asarray(q, float).reshape(-1, 5); q = q[np.hypot(q[:, 1], q[:, 2]) <= 54]
        b, n, v = np.asarray(x["gt_boxes"], float), np.asarray(x["gt_names"]), np.asarray(x["gt_velocity"], float)
        r = np.hypot(b[:, 0], b[:, 1]) if len(b) else np.zeros(0)
        c = np.where(np.isin(n, CL) & ((np.asarray(x["num_lidar_pts"]) + np.asarray(x["num_radar_pts"])) >= 1) & (r <= 50))[0] if len(b) else np.zeros(0, int)
        gp, gn = (b[c, :2], n[c]) if len(c) else (np.zeros((0, 2)), n[:0])
        Pq = {j: i for i, j in greedy_cls(q[:, 1:3], [CL[int(k)] for k in q[:, 0]], gp, gn, 2.0).items()}
        d = GA.vlm(x["token"])
        Pv = {j: i for i, j in greedy_cls(d[:, 2:4], [CL[int(k)] for k in d[:, 1]], gp, gn, 2.0).items()}
        n_gt += len(c); n_pred += len(q); n_tp += len(Pq)
        for j, i in Pq.items():
            g = c[j]; ok = np.isfinite(v[g]).all()
            row = [r[g], np.hypot(*v[g]) if ok else np.nan, abs(np.hypot(*q[i, 1:3]) - r[g]), np.linalg.norm(q[i, 3:5] - v[g]) if ok else np.nan]
            own.append(row); scenes_own.append(x["scene_token"])
            if j in Pv:
                k = Pv[j]; com.append(row + [abs(np.hypot(*d[k, 2:4]) - r[g]), np.linalg.norm(d[k, 12:14] - v[g]) if ok else np.nan]); scenes_com.append(x["scene_token"])
    rng = np.random.default_rng(20261218)

    def ci(vals, sc):
        vals, sc = np.asarray(vals, float), np.asarray(sc)
        ok = np.isfinite(vals); vals, sc = vals[ok], sc[ok]
        if not len(vals):
            return None
        u = np.unique(sc); idx = {s: np.where(sc == s)[0] for s in u}; bs = []
        for _ in range(1000):
            pick = np.concatenate([idx[s] for s in rng.choice(u, len(u))]); bs.append(vals[pick].mean())
        return [float(vals.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), int(len(vals))]

    def block(E, sc, dc, vc):
        E, sc = np.asarray(E, float), np.asarray(sc)
        if not len(E):
            return None
        mv, st = E[:, 1] >= 0.5, E[:, 1] < 0.5
        return dict(n=int(len(E)), dist_all=ci(E[:, dc], sc), dist_bins={f"{l}-{int(h)}": ci(E[(E[:, 0] >= l) & (E[:, 0] < h), dc], sc[(E[:, 0] >= l) & (E[:, 0] < h)]) for l, h in BINS},
                    dist_moving=ci(E[mv, dc], sc[mv]), dist_static=ci(E[st, dc], sc[st]), vel_all=ci(E[:, vc], sc), vel_moving=ci(E[mv, vc], sc[mv]), vel_static=ci(E[st, vc], sc[st]))
    out = dict(model=a.model_name, n_frames=len(infos), n_unparsed=n_bad, n_truncated=int(n_trunc), n_gt=n_gt, n_pred=n_pred, n_tp=n_tp,
               recall=n_tp / max(n_gt, 1), precision=n_tp / max(n_pred, 1), per_frame=n_pred / len(infos),
               own_matched=block(own, scenes_own, 2, 3),
               common_with_geometry_vlm=dict(qwen=block(com, scenes_com, 2, 3), geometry_vlm=block(com, scenes_com, 4, 5)) if com else None,
               note="mean, bootstrap 95% CI over scenes (1000), count. Distance error = |hypot(pred) - hypot(gt)|. moving: gt speed >= 0.5 m/s.")
    json.dump(out, open(os.path.join(a.out, "metrics.json"), "w"), indent=1)
    print(json.dumps({k: out[k] for k in ("n_frames", "n_unparsed", "n_truncated", "recall", "precision", "per_frame")}))


def check(a):
    S, recs = records()
    sy, us = prompt(S, recs[0]); print(sy[:200]); print(us)
    t = '```json\n[{"class": "car", "x": -1.9, "y": -5.7, "vx": 0, "vy": 0.1}, {"class": "Traffic cone", "x": 6.1, "y": 12.6}, {"class": "tree", "x": 1, "y": 2}]\n```'
    print(parse(t)); assert parse(t) == [[0, -1.9, -5.7, 0.0, 0.1], [9, 6.1, 12.6, 0.0, 0.0]]; assert parse("no list") is None
    print("CHECK_OK")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("mode", choices=["infer", "eval", "check"])
    ap.add_argument("--model", default="/home1/irteam/data-vol1/src/HiP-AD/ckpts/qwen3.5-397b-a17b-fp8")
    ap.add_argument("--model_name", default="Qwen3.5-397B-A17B-FP8 (before SFT, zero-shot)")
    ap.add_argument("--out", default=os.path.join(ROOT, "results/present/qwen35_397b_zeroshot"))
    ap.add_argument("--cache", default="data/nuscenes/laq_cache_v4hs2"); ap.add_argument("--tau_dir", default="results/teacher_v4hs2/tau")
    ap.add_argument("--tp", type=int, default=4); ap.add_argument("--max_len", type=int, default=16384); ap.add_argument("--max_tokens", type=int, default=3072)
    ap.add_argument("--max_seqs", type=int, default=64); ap.add_argument("--chunk", type=int, default=256); ap.add_argument("--max_samples", type=int, default=0)
    a = ap.parse_args()
    {"infer": infer, "eval": evaluate, "check": check}[a.mode](a)
