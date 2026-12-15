"""신규(2026-12-15): 폐쇄 루프용 nuScenes 기하 사전 실시간 계산. 오프라인 경로(build_geom_reghead.select → build_slots → geom_calib/final.py)와 같은 함수로
지금 프레임의 물체 칸(점수 ≥ τ 상위 8)·확신도 obj_conf·위치 obj_xy_cal 을 만든다. 디코더(ggs_field.teacher_field)가 읽는 열은 이것뿐이고 모두 과거 프레임만 쓴다.
  적합:  V4H_TGC_OUT=<geom_calib> python online_geom_nusc.py fit --out <pkl>      train 전체 적합(final.py 의 val 쪽 모델과 같은 자료·설정)
  대조:  ... python online_geom_nusc.py verify --model <pkl> --npz <보정 npz>      오프라인 npz 의 val 장면과 같은지(--dry: final.py TGC_DRY 와 같은 나눔)
추적은 학습과 같은 0.5 s 간격 프레임끼리 잇는다. HUGSIM 은 0.25 s 마다 부르므로 짝수·홀수 틱의 이력을 따로 둔다."""
import argparse
import os
import pickle
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
GC = REPO / "tools/c2_final_v4h/geom"
for p in (GC, GC / "geom_calib"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
import build_geom_reghead as BG  # noqa: E402
import methods as M  # noqa: E402
import tgc_common as G  # noqa: E402
import tracks as TR  # noqa: E402


def tables(dry):
    S = pd.read_pickle(G.SLOTS).reset_index(drop=True); F = pd.read_pickle(G.FRAMES)   # 이 저장소 build_slots.py 가 만든 표
    if dry:
        S = S[S.split == "train"].reset_index(drop=True); F = F[F.split == "train"].reset_index(drop=True)
        S["split"] = np.where(S.fold == 1, "val", "train"); F["split"] = np.where(F.fold == 1, "val", "train")
    return S, F


def fit(out, dry):
    import json
    sys.argv = [sys.argv[0]]
    import final as FN
    sel = json.load(open(os.path.join(G.OUT, "selection.json")))
    S, F = tables(dry); tr = (S.split == "train").to_numpy(); L = sel["A_link"]
    prev, cost = TR.link(S, F, L["gate"], L["pred"])
    T = TR.track_fit(S, F, prev, 3, True); T["prev_cost"] = np.where(prev >= 0, cost, -1.0)
    tag = sel["A1"].split("_")
    X, cols = M.features(S, T) if tag[0] == "temp" else M.features(S)
    clf = M.make_clf(tag[1], dict(FN.sel_hp(sel["A1"]))); clf.fit(X[tr], S.m2.to_numpy(float)[tr])
    sm = T["n_pts"] >= 3
    bx = np.where(sm, T["sx"], S.x) if sel["A2"] in ("P2", "P3") else S.x.to_numpy(float)
    by = np.where(sm, T["sy"], S.y) if sel["A2"] in ("P2", "P3") else S.y.to_numpy(float)
    bias = M.fit_bias(S[tr], bx[tr], by[tr]) if sel["A2"] in ("P1", "P3") else None
    d = dict(sel=sel, clf=clf, bias=bias, temporal=tag[0] == "temp", cols=cols, dry=dry, n_fit=int(tr.sum()))
    pickle.dump(d, open(str(out) + ".tmp", "wb")); os.replace(str(out) + ".tmp", out)
    print("적합 끝", sel["A1"], sel["A2"], "위치 보정 적용", sel["A2_apply"], "칸", d["n_fit"])


class OnlineGeom:
    """step(...) → teacher_field 가 읽는 열(표본 1 개). 이력은 phase 마다 최근 4 프레임."""

    def __init__(self, model_pkl, cond, city):
        self.m = pickle.load(open(model_pkl, "rb"))   # 위 fit 이 만든 파일
        self.cond, self.city, self.hist, self.n = cond, city, {}, 0

    def step(self, o, v, c10, vel, R, t, ts_us, ego_speed, phase=0):
        """o (8,13), v (8,), c10 (8,), vel (8,2) = BG.select 출력. R, t = 라이다 → 세계, ts_us 마이크로초."""
        self.n += 1; tok = f"f{self.n}"
        idx = np.where(v)[0]; names = [BG.CLASSES[int(c10[s])] for s in idx]; xy = o[idx, :2].astype(float); rows = []
        for i, s in enumerate(idx):      # build_slots.py 의 열과 같은 값
            same = [j for j in range(len(idx)) if j != i and names[j] == names[i]]; q = o[s]; sp = float(q[6])
            rows.append(dict(token=tok, slot=i, name=names[i], x=float(q[0]), y=float(q[1]), l=float(q[2]), w=float(q[3]), has_head=names[i] != "traffic_cone",
                             motion="moving" if sp >= G.MOVE_TH else "static", speed=sp, tvx=float(vel[s, 0]), tvy=float(vel[s, 1]),
                             **{f"f{k}{a}": float(q[5 + 2 * k + b]) for k in (1, 2, 3) for b, a in enumerate("xy")}, ttc="na",
                             dup_dist=float(np.min(np.linalg.norm(xy[same] - xy[i], axis=1))) if same else 99.0, ts=int(ts_us), cond=self.cond, city=self.city,
                             ego_speed=float(ego_speed), n_slots=len(idx), agree=0.0))
        h = self.hist.setdefault(phase, [])
        h.append((rows, dict(token=tok, scene="s", k=self.n, R=np.asarray(R, float), t=np.asarray(t, float)))); del h[:-4]
        g = dict(tokens=np.array(["0"]), obj=o[None].astype(np.float32), obj_valid=v[None].astype(bool), obj_conf=np.zeros((1, 8), np.float32),
                 obj_xy_cal=np.zeros((1, 8, 2), np.float32), obj_vel_text=np.full((1, 8, 2), np.nan, np.float32), obj_cls=np.full((1, 8), -1, np.int8),
                 map=np.zeros((1, 16), np.float32), map_valid=np.zeros((1, 16), bool))
        if len(idx) == 0:
            return g
        assert (idx == np.arange(len(idx))).all()
        S = pd.DataFrame([r for rr, _ in h for r in rr]); F = pd.DataFrame([f for _, f in h]); L = self.m["sel"]["A_link"]
        prev, cost = TR.link(S, F, L["gate"], L["pred"])
        T = TR.track_fit(S, F, prev, 3, True); T["prev_cost"] = np.where(prev >= 0, cost, -1.0)
        X, cols = M.features(S, T) if self.m["temporal"] else M.features(S)
        assert cols == self.m["cols"]
        c = (S.token == tok).to_numpy(); n = len(idx)
        g["obj_conf"][0, :n] = self.m["clf"].predict_proba(X[c])[:, 1]
        x, y = S.x.to_numpy(float), S.y.to_numpy(float)
        if self.m["sel"]["A2_apply"]:
            if self.m["sel"]["A2"] in ("P2", "P3"):
                sm = T["n_pts"] >= 3; x, y = np.where(sm, T["sx"], x), np.where(sm, T["sy"], y)
            if self.m["bias"] is not None:
                x, y = M.apply_bias(S, x, y, self.m["bias"])
        g["obj_xy_cal"][0, :n] = np.stack([x[c], y[c]], 1)
        g["obj_vel_text"][0, :n] = vel[:n]; g["obj_cls"][0, :n] = [G.DET.index(a) for a in names]
        return g


class GeomFeed:
    """디코더의 npz 경로를 프레임마다 쓰는 임시 npz 로 바꿔, 디코더가 오프라인과 같은 코드(_teacher_occ → teacher_field)로 읽게 한다."""

    def __init__(self, model, calib_json=None):
        d = [m for m in model.modules() if hasattr(m, "c2r_geom")]
        if len(d) != 1:
            raise RuntimeError(f"기하 사전을 쓰는 디코더 {len(d)} 개(1 개여야 함)")
        self.dec = d[0]; self.tmp = tempfile.TemporaryDirectory(dir="/dev/shm", prefix="hugsim_geom_"); self.p = os.path.join(self.tmp.name, "g.npz")
        self.dec.c2r_geom = self.p
        if calib_json:
            self.dec.c2r_calib = str(calib_json)

    def put(self, token, g):
        np.savez(self.p, **dict(g, tokens=np.array([token]))); self.dec._t_index = None; self.dec._t_np = None


def verify(model, npz, dry, n_scene):
    S, F = tables(dry); z = np.load(npz); z = {k: z[k] for k in ("tokens", "obj", "obj_valid", "obj_conf", "obj_xy_cal", "obj_vel_text", "obj_cls")}
    raw = np.load(G.GEOM_IN); rt = {t: i for i, t in enumerate(raw["tokens"])}; rv, rc, rvh = raw["obj_valid"], raw["obj_cls10"], raw["obj_vel_head"]
    ti = {t: i for i, t in enumerate(z["tokens"])}; D = {k: 0.0 for k in ("obj_conf", "obj_xy_cal", "obj_vel_text")}; nf = ns = 0
    V = F[F.split == "val"]; sc = sorted(V.scene.unique()); sc = [sc[i] for i in np.linspace(0, len(sc) - 1, n_scene).astype(int)]
    for s in sc:
        f = V[V.scene == s].sort_values("k"); G_ = OnlineGeom(model, f.cond.iloc[0], f.city.iloc[0])
        for r in f.itertuples():
            i, j = ti[r.token], rt[r.token]
            g = G_.step(z["obj"][i], rv[j], rc[j], rvh[j], r.R, r.t, r.ts, r.ego_speed); ok = z["obj_valid"][i]
            assert (g["obj_cls"][0] == z["obj_cls"][i]).all()
            for k in D:
                if ok.any(): D[k] = max(D[k], float(np.abs(g[k][0][ok] - z[k][i][ok]).max()))
            nf += 1; ns += int(ok.sum())
    print("장면", len(sc), "프레임", nf, "칸", ns, "최대 차이", D)
    if max(D.values()) > 1e-4: raise SystemExit("VERIFY_FAIL")
    print("VERIFY_OK")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["fit", "verify"]); ap.add_argument("--out"); ap.add_argument("--model"); ap.add_argument("--npz")
    ap.add_argument("--dry", action="store_true"); ap.add_argument("--n_scene", type=int, default=6); a = ap.parse_args()
    fit(a.out, a.dry) if a.cmd == "fit" else verify(a.model, a.npz, a.dry, a.n_scene)
