# 신규(2026-12-14): 주행 모델 사전 점검(preflight) 입력 — CPU 전용, 결과 아님(경로·형상·도구 호출 시험용).
"""만드는 것(모두 <out> 아래):
  - train 부분집합 pkl: tools/nusc_trainsub_eval.ensure_subset(stride) 그대로(장면 stride 번째마다, 원 순서). 1·2 단계·MCMC 시험 학습과 부분집합 평가가 같이 쓴다.
  - 가짜 교사 캐시 <out>/laq_cache_v4hs2: 부분집합 표본마다 context (3999, 1536)·reghead (300, 256) bf16 정규 난수 + decoded (300, 23)(점수 0),
    _meta.json(실제 추출기와 같은 키: teacher_version v4HS2·layer 20·선택 A), 색인 teacher_<T>.jsonl(2-fold 교차 배정 그대로).
  - 시험 config: configs/nuscenes/dn_final/c2_final_v4hs2/*.py 의 사본에서 캐시·기하 사전·ann_file·이전 단계 경로만 바꿈(_base_ 는 절대 경로).
사용: python scripts/nusc_pipeline/make_preflight_inputs.py --out results/nusc_pipeline/dryrun/preflight --geom_dir results/nusc_pipeline/dryrun/geom"""
import argparse
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools/vla_teacher"))
CFG = ROOT / "configs/nuscenes/dn_final/c2_final_v4hs2"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--geom_dir", required=True, help="geom_v4hs2.sh 산출 폴더(dry: geom_calib/dry_teacher_geom_calib.npz)")
    ap.add_argument("--stride", type=int, default=100)
    a = ap.parse_args()
    os.chdir(ROOT)
    import torch
    import extract_teacher_cache_v2 as X
    import sft_common as S
    from tools.nusc_trainsub_eval import ensure_subset
    out = Path(a.out).resolve(); out.mkdir(parents=True, exist_ok=True)
    pkl, names = ensure_subset(a.stride)
    # 수정(2026-12-14): 검토 1 — dump_plan_feats.py 는 ann_file 이름이 _train.pkl 로 끝나야 한다 → 같은 파일을 그 이름의 링크로 학습·덤프 config 에 쓴다
    #   (부분집합 평가 nusc_trainsub_eval 은 자기 규칙대로 _train_s<S>.pkl 원 경로를 쓴다).
    lk = out / f"nuscenes_infos_preflight_s{a.stride}_train.pkl"
    if not lk.exists():
        lk.symlink_to(Path(pkl).resolve())
    import pickle  # 프로젝트 자체 info pkl(신뢰 자료)
    toks = [i["token"] for i in pickle.load(open(pkl, "rb"))["infos"]]
    assign = {}
    for T in "AB":
        items, _, _ = X.assigned_records(Path("data/vla_teacher/v4"), S.FOLD_FILE, T)
        assign.update({r["token"]: (T, p, r["scene_token"]) for p, r in items})
    cr = out / "laq_cache_v4hs2"
    for f in ("context", "reghead", "_index"):
        (cr / f).mkdir(parents=True, exist_ok=True)
    common = dict(dtype="bfloat16", prompt_mode="B", ego_in_prompt=True, teacher_version="v4HS2", cache_option="inference_light_A",
                  constrained_decoding="none_prefix_only_A", created_by="preflight 가짜 캐시(결과 아님)", positions_sha256="preflight")
    json.dump(dict(folder="context", L=3999, hidden_dim=1536, layer=20, **common), open(cr / "context/_meta.json", "w"))
    json.dump(dict(folder="reghead", L=300, hidden_dim=256, layer=20, **common), open(cr / "reghead/_meta.json", "w"))
    g = torch.Generator().manual_seed(0)
    idx = {"A": [], "B": []}
    for t in toks:
        T, p, sc = assign[t]
        if not (cr / "context" / f"{t}.pt").exists():
            torch.save({"hidden": torch.randn(3999, 1536, generator=g).to(torch.bfloat16), "attn_mask": torch.ones(3999, dtype=torch.uint8)},
                       cr / "context" / f"{t}.pt")
            dec = torch.zeros(300, 23); dec[:, 5:8] = 1.0
            torch.save({"hidden": torch.randn(300, 256, generator=g).to(torch.bfloat16), "attn_mask": torch.ones(300, dtype=torch.uint8),
                        "decoded": dec}, cr / "reghead" / f"{t}.pt")
        idx[T].append(dict(token=t, teacher=T, part=p, scene_token=sc, layout_ok=True, context_len=3999,
                           constrained_decoding="none_prefix_only_A", cache_option="inference_light_A", teacher_version="v4HS2"))
    for T, es in idx.items():
        with open(cr / "_index" / f"teacher_{T}.jsonl", "w") as fh:
            fh.writelines(json.dumps(e) + "\n" for e in es)
    geom = Path(a.geom_dir).resolve()
    gnpz = geom / "geom_calib/dry_teacher_geom_calib.npz"
    if not gnpz.exists():
        gnpz = geom / "teacher_geom_calib_v4hs2.npz"
    cal = geom / "calib_teacher_geom_nusc.json"
    for p in (gnpz, cal):
        if not p.exists():
            raise SystemExit(f"기하 사전 없음 {p}")
    cdir = out / "configs"; cdir.mkdir(exist_ok=True)
    rep = [("data/nuscenes/laq_cache_v4hs2", str(cr)),
           ("results/nusc_pipeline/geom/teacher_geom_calib_v4hs2.npz", str(gnpz)),
           ("results/nusc_pipeline/geom/calib_teacher_geom_nusc.json", str(cal)),
           ("data/infos/nuscenes_infos_train.pkl", str(lk)),
           ("./results/hipad_nusc_c2final_v4hs2_stage1_final_ema.pth", str(out / "stage1_final_ema.pth")),
           ("./results/hipad_nusc_c2final_v4hs2_stage2_final_ema.pth", str(out / "stage2_final_ema.pth")),
           ("results/mcmc_sft/c2final_v4hs2_v23/targets_mcmc.npz", str(out / "mcmc_targets/targets_mcmc.npz"))]
    for f in ("stage1_train_ddp3", "stage1_train_ddp4", "stage2_train_ddp2", "sft_mcmc", "test_seq"):   # 수정(2026-12-15): ddp4(./ddp3 상속 → 같은 폴더의 사본을 상속)
        s = (CFG / f"{f}.py").read_text()
        s = re.sub(r'_base_ = \["\.\./', f'_base_ = ["{ROOT}/configs/nuscenes/dn_final/', s)
        for k, v in rep:
            s = s.replace(k, v)
        s = s.replace("hipad_nusc_c2final_v4hs2_", "preflight_v4hs2_")
        (cdir / f"{f}.py").write_text("# 사전 점검 전용 사본(결과 아님) — make_preflight_inputs.py 가 만든 파일\n" + s)
    json.dump(dict(subset_pkl=str(lk), subset_src=pkl, n=len(toks), n_scenes=len(names), stride=a.stride, cache=str(cr), geom=str(gnpz), calib=str(cal)),
              open(out / "inputs.json", "w"), indent=1)
    print(f"[preflight 입력] 표본 {len(toks)} / 장면 {len(names)} → {out}", flush=True)


if __name__ == "__main__":
    main()
