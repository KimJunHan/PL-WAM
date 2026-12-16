# 신규(2026-12-16): 발표용 nuScenes 장면 영상(정답 | PL-WAM). presentation/videos/render_nusc_compare.py 의 읽기·투영·짝짓기를 그대로 쓰고 색·화면 배치만 새로 정함.
"""python tools/present/render_nusc_plwam.py --scene scene-0268 --pred "PL-WAM=results.pkl" [--pred_first "장면 키 끔=..."] [--npz DIR] --out x.mp4 --poster x.png --subtitle "..."
색: 정답 남색, PL-WAM 파랑(비교 구성은 자홍), 미래 점유 보라 세 단계(진함 0.5 s → 옅음 2 s), 분홍 16 후보, 빨강 최종 궤적, 검은 점선 정답 자차 궤적. 초록·갈색·회색 상자는 쓰지 않는다."""
import argparse
import functools
import json
import os
import pickle
import sys

import numpy as np

sys.path.insert(0, "/home1/irteam/data-vol1/presentation/videos")
import render_nusc_compare as C  # noqa: E402
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../ablation_teacher_2fold")); sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../teacher_geometry_sensors"))
from exist_geom import greedy_cls  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Polygon  # noqa: E402

NAVY, BLUE, VIO, RED, PINK, SKY, INK = "#14213D", "#1D4ED8", "#6D28D9", "#D00020", "#F48FB1", "#8FB3E8", "#111111"
CMP, OCC = "#B5179E", ("#4C1D95", "#8B5CF6", "#C4B5FD")
MAP = ["#7C9BD6", "#B9CDEE", "#A78BDB"]


def load(p):
    import torch
    tl = torch.load; torch.load = functools.partial(tl, map_location="cpu", weights_only=False)
    try:
        return pickle.load(open(p, "rb"))            # 이 저장소의 평가가 만든 결과 파일만 읽는다
    finally:
        torch.load = tl


def panel(fig, rect, title, sub, boxes, color, vel, polys, labs, gt_plan=None, plan=None, modes=None, z=None, yr=(-14.0, 44.0)):
    ax = fig.add_axes(rect); W, H = rect[2] * 1920, rect[3] * 1080
    h = yr[1] - yr[0]; w = h * W / H
    ax.set_xlim(-w / 2, w / 2); ax.set_ylim(*yr); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color(SKY)
    if z is not None:
        from matplotlib.colors import LinearSegmentedColormap as L
        for t, c in reversed(list(enumerate(OCC))):       # 2 s 를 먼저, 0.5 s 를 맨 위에
            ax.imshow(np.ma.masked_less(z["occ"][t].astype(np.float32), 0.2), extent=C.OCC_EXT, origin="lower", cmap=L.from_list("c", ["#FFFFFF", c]), alpha=0.55, vmin=0, vmax=1, zorder=1)
        ax.scatter(z["gauss_xy"][:, 0], z["gauss_xy"][:, 1], c=z["gauss_E"], cmap=L.from_list("e", [BLUE, VIO, RED]), s=3, alpha=0.45, vmin=0, vmax=np.log(3), zorder=0, linewidths=0)
        ax.set_xlim(-w / 2, w / 2); ax.set_ylim(*yr)
    for p, l in zip(polys, labs):
        p = np.asarray(p); ax.plot(p[:, 0], p[:, 1], color=MAP[int(l) % 3], lw=1.5, zorder=2)
    for i, b in enumerate(boxes):
        ax.add_patch(Polygon(C.corners_bev(b), closed=True, fc=color + "22", ec=color, lw=1.8, zorder=4))
        if vel is not None and np.linalg.norm(vel[i]) > 0.5:
            ax.arrow(b[0], b[1], vel[i][0], vel[i][1], color=color, width=0.14, head_width=0.8, length_includes_head=True, zorder=5)
    if modes is not None:
        for m in modes:
            ax.plot(np.r_[0, m[:, 0]], np.r_[0, m[:, 1]], color=PINK, lw=1.4, alpha=0.85, zorder=6)
    if plan is not None:
        ax.plot(np.r_[0, plan[:, 0]], np.r_[0, plan[:, 1]], color=RED, lw=3.6, zorder=7)
    if gt_plan is not None:
        ax.plot(np.r_[0, gt_plan[:, 0]], np.r_[0, gt_plan[:, 1]], color=INK, lw=2.4, ls=(0, (4, 3)), zorder=8)
    ax.add_patch(Polygon(C.corners_bev([0, 0, 0, 4.08, 1.85, 0, np.pi / 2]), closed=True, fc=NAVY, ec=NAVY, zorder=9))
    fig.text(rect[0] + 0.004, rect[1] + rect[3] + 0.030, title, fontsize=19, color=color, va="bottom", weight="bold")
    if sub:
        fig.text(rect[0] + 0.004, rect[1] + rect[3] + 0.006, sub, fontsize=14, color=NAVY, va="bottom")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--infos", default="data/infos/nuscenes_infos_val.pkl"); ap.add_argument("--nusc_root", default="data/nuscenes")
    ap.add_argument("--scene", required=True); ap.add_argument("--pred", action="append", required=True, help="이름=results.pkl, 마지막이 PL-WAM")
    ap.add_argument("--npz", default="", help="미래 점유·Gaussian npz 폴더(마지막 패널)"); ap.add_argument("--subtitle", default="")
    ap.add_argument("--legend", default="box,plan"); ap.add_argument("--thr", type=float, default=0.35); ap.add_argument("--frames", type=int, default=0, help="시험: 앞 N 장")
    ap.add_argument("--out", required=True); ap.add_argument("--poster", default=""); a = ap.parse_args()
    infos = pickle.load(open(a.infos, "rb"))["infos"]
    tok = {s["name"]: s["token"] for s in json.load(open(os.path.join(a.nusc_root, "v1.0-trainval/scene.json")))}[a.scene]
    idx = sorted((i for i, x in enumerate(infos) if x["scene_token"] == tok), key=lambda i: infos[i]["timestamp"])
    if not idx:
        raise SystemExit(f"{a.scene} 는 검증 분할에 없다")
    P = []
    for s in a.pred:
        n, p = s.split("=", 1); R = load(p)
        if len(R) != len(infos):
            raise SystemExit(f"{n}: 결과 {len(R)} != infos {len(infos)}")
        P.append((n, {i: R[i]["img_bbox"] for i in idx})); del R
    import imageio.v2 as iio
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    tmp = a.out + ".tmp.mp4"
    wr = iio.get_writer(tmp, fps=2, codec="libx264", quality=None, macro_block_size=8, ffmpeg_params=["-crf", "26", "-preset", "slow", "-pix_fmt", "yuv420p", "-movflags", "+faststart"])
    if a.frames:
        idx = idx[:a.frames]
    np_ = 1 + len(P); G = 0.008; W = (1 - G * (np_ + 1)) / np_; BH = 0.485
    for fi, i in enumerate(idx):
        x = infos[i]; gt, gn = np.asarray(x["gt_boxes"]), np.asarray(x["gt_names"])
        k = np.isin(gn, C.CLASSES) & ((np.asarray(x["num_lidar_pts"]) + np.asarray(x["num_radar_pts"])) >= 1) & (np.linalg.norm(gt[:, :2], axis=1) < 50); gt, gn, gv = gt[k], gn[k], np.asarray(x["gt_velocity"])[k]
        ok = int(np.cumprod(np.asarray(x["gt_ego_fut_masks"])[:6] == 1).sum()); gp = np.cumsum(np.asarray(x["gt_ego_fut_trajs"]), 0)[:ok, :2]
        gm = [(q, l) for l in sorted(x["map_annos"]) for q in x["map_annos"][l]]
        fig = plt.figure(figsize=(19.2, 10.8), dpi=100); fig.patch.set_facecolor("white")
        fig.text(G, 0.985, a.subtitle or a.scene, fontsize=19, color=NAVY, va="top", weight="bold"); fig.text(1 - G, 0.985, f"아래 수치: 프레임별 평균 오차(궤적은 6 시점 평균)    {fi + 1} / {len(idx)}", fontsize=15, color=NAVY, va="top", ha="right")
        last = P[-1][1][i]; pb = C.preds_of({"img_bbox": last}, a.thr)[0]; cw = (1 - 4 * G) / 3
        for c, cam in enumerate(("CAM_FRONT_LEFT", "CAM_FRONT", "CAM_FRONT_RIGHT")):
            im = C.cam_image(x, cam, a.nusc_root)
            if im is None:
                raise FileNotFoundError(x["cams"][cam]["data_path"])
            ax = fig.add_axes([G + c * (cw + G), 0.605, cw, 0.335]); ax.axis("off"); ax.imshow(im[170:900], extent=(0, 1600, 900, 170), aspect="auto")
            for b in pb:
                uv = C.project(x, cam, C.corners_3d(b))
                if uv is not None:
                    for e0, e1 in C.EDGES:
                        ax.plot(uv[[e0, e1], 0], uv[[e0, e1], 1], color="#3B82F6", lw=1.6)
            ax.set_xlim(0, 1600); ax.set_ylim(900, 170)
        panel(fig, [G, 0.055, W, BH], "정답", f"물체 {len(gt)} 개", gt, NAVY, gv, [q for q, _ in gm], [l for _, l in gm], gt_plan=gp if len(gp) else None)
        for j, (n, R) in enumerate(P):
            o = R[i]; b, s, l, _ = C.preds_of({"img_bbox": o}, a.thr); v = b[:, 7:9]; pr = [(g, q) for q, g in greedy_cls(b[:, :2], [C.CLASSES[int(c)] for c in l], gt[:, :2], gn, 2.0).items()]; t = f"재현 {len(pr)}/{len(gt)}"
            if pr:
                de = np.mean([abs(np.linalg.norm(gt[g, :2]) - np.linalg.norm(b[q, :2])) for g, q in pr]); ve = np.nanmean([np.linalg.norm(gv[g] - v[q]) for g, q in pr])
                t += f" · 거리 {de:.2f} m · 속도 {ve:.2f} m/s"
            plan = np.asarray(o["plan_temp_2hz"], np.float32)[:6, :2]
            if ok == 6:
                t += f" · 궤적 {np.linalg.norm(plan - gp, axis=1).mean():.2f} m"
            z = None
            if a.npz and j == len(P) - 1:
                f = os.path.join(a.npz, x["token"] + ".npz")
                if not os.path.exists(f):
                    raise FileNotFoundError(f)
                z = np.load(f)
            mp = [(np.asarray(q), c) for q, c, sc in zip(o["vectors"], o["labels"], o["scores"]) if sc > 0.4]
            panel(fig, [G + (j + 1) * (W + G), 0.055, W, BH], n, t, b, BLUE if j == len(P) - 1 else CMP, v, [q for q, _ in mp], [c for _, c in mp], gt_plan=gp if len(gp) else None,
                  plan=plan, modes=np.asarray(o["plan_modes"], np.float32), z=z)
        L = [(NAVY, "정답 상자"), *([(CMP, P[0][0])] if len(P) > 1 else []), (BLUE, "PL-WAM 상자"), (PINK, "16 후보"), (RED, "최종 궤적"), (INK, "점선: 정답 궤적")] + ([(OCC[0], "0.5 s"), (OCC[1], "1 s"), (OCC[2], "2 s 미래 점유"), (RED, "점: Gaussian(파랑→빨강 고유엔트로피)")] if a.npz else [])
        X = G
        for c, t in L:
            fig.text(X, 0.018, "■", fontsize=15, color=c); fig.text(X + 0.012, 0.018, t, fontsize=14, color=NAVY); X += 0.028 + 0.0082 * len(t)
        fig.canvas.draw(); fr = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy(); wr.append_data(fr); plt.close(fig)
        if a.poster and fi == len(idx) // 2:
            iio.imwrite(a.poster, fr)
    wr.close(); os.replace(tmp, a.out); print("wrote", a.out, len(idx))


if __name__ == "__main__":
    main()
