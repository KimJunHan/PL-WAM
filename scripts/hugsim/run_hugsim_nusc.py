"""신규(2026-12-15): HUGSIM nuScenes 시나리오 88 개 폐쇄 루프 평가 묶음 실행기(표준 라이브러리만).
장면마다 그 장면을 학습하지 않은 fold 의 비전-언어 모델(configs/hugsim_nusc_folds.json)을 쓴다. 작업자 하나 = 시뮬레이터 + 모델 클라이언트(같은 GPU).
기본 동작: GPU 잠금 results/.gpu_chain.lock 을 먼저 쥐고 results/NUSC_EVAL_DONE 을 기다린다 → NAVSIM 체인은 이 평가가 끝나야 시작한다(사용자 순서 nuScenes → HUGSIM → NAVSIM).
시험: 처음 GPU 수만큼을 먼저 돌려 모두 실패하면 FAIL 을 쓰고 잠금을 놓는다. --max_hours 를 넘으면 새 시나리오를 시작하지 않고 잠금을 놓는다(다시 실행하면 남은 것만).
끝난 것 = run_summary.json 의 점수가 유한하고 클라이언트가 정상 종료. 실패는 한 번 더 돌리고, 그래도 실패하면 점수에 넣지 않고 summary 에 적는다(모두 끝나야 DONE).
중지: touch <out>/STOP (진행 중인 시나리오는 마친다)."""
import argparse, fcntl, json, math, os, queue, signal, subprocess, sys, threading, time
from pathlib import Path
R = Path(__file__).resolve().parents[2]; A = R / "tools/hugsim_adapter"
D = Path("/home1/irteam/data-vol1/datasets/hugsim"); HS = Path("/home1/irteam/data-vol1/github/ext/HUGSIM")
KEYS = ("hdscore", "rc", "pdms", "nc", "dac", "ttc", "c")
ap = argparse.ArgumentParser()
ap.add_argument("--tag", default="plwam_v4hs2"); ap.add_argument("--gpus", default="0,1,2,3"); ap.add_argument("--wpg", type=int, default=2)
ap.add_argument("--wait_file", default="results/NUSC_EVAL_DONE"); ap.add_argument("--no_lock", action="store_true")
ap.add_argument("--max_hours", type=float, default=12); ap.add_argument("--timeout_min", type=float, default=60)
ap.add_argument("--max_steps", type=int, default=400); ap.add_argument("--only", default="", help="쉼표로 나눈 시나리오 이름")
ap.add_argument("--vlm", default="results/teacher_v4hs2/merged_fold{f}_fp32"); ap.add_argument("--head", default="results/teacher_v4hs2/sft_fold{f}_last/final_ema/reghead.pt")
ap.add_argument("--planner", default="drive"); ap.add_argument("--drive_config", default="configs/nuscenes/dn_final/c2_final_v4hs2/test_seq.py")
ap.add_argument("--drive_ckpt", default="results/hipad_nusc_c2final_v4hs2_stage3_sft_mcmc_s0/iter_7032_ema.pth")
ap.add_argument("--geom_dir", default="results/nusc_pipeline/geom"); ap.add_argument("--tau_json", default="results/teacher_v4hs2/tau/tau_v4HS2_{f}.json")
ap.add_argument("--geom_model", default="", help="배관 시험 전용(비면 적합·대조를 직접 한다)"); ap.add_argument("--tau", default="", help="배관 시험 전용")
a = ap.parse_args()
OUT = D / "runs" / a.tag; OUT.mkdir(parents=True, exist_ok=True); LK = threading.Lock(); ABORT = threading.Event(); PROCS = set()
own = open(OUT / ".lock", "w"); fcntl.flock(own, fcntl.LOCK_EX | fcntl.LOCK_NB)


def log(m):
    with LK:
        s = f"[{time.strftime('%F %T')}] {m}"; print(s, flush=True); open(OUT / "run.log", "a").write(s + "\n")


def die(m):
    log("[중단] " + m); (OUT / "FAIL").write_text(m + "\n"); sys.exit(1)


def term(*_):
    ABORT.set()
    for p in list(PROCS): kill(p)
    os._exit(143)


def kill(p):
    for s in (signal.SIGTERM, signal.SIGKILL):
        try: os.killpg(p.pid, s)
        except ProcessLookupError: return
        time.sleep(3)


signal.signal(signal.SIGTERM, term); signal.signal(signal.SIGINT, term)
if (OUT / "FAIL").exists(): print("FAIL 있음 — 원인을 고치고 치운 뒤 다시 실행"); sys.exit(1)
folds = json.load(open(A / "configs/hugsim_nusc_folds.json"))
jobs = sorted(p.stem for p in (D / "scenarios/nuscenes").glob("*.yaml"))
if a.only:
    w = a.only.split(","); assert set(w) <= set(jobs), w; jobs = w
elif len(jobs) != 88: die(f"시나리오 {len(jobs)} != 88")


def yml(n, k):
    return next(l.split(":", 1)[1].strip() for l in open(D / "scenarios/nuscenes" / f"{n}.yaml") if l.startswith(k + ":"))


def odir(n): return OUT / f"{yml(n, 'scene_name')}_{yml(n, 'mode')}"


assert len({odir(n) for n in jobs}) == len(jobs), "출력 폴더 이름이 겹친다"


def result(n):
    try: r = json.load(open(odir(n) / "run_summary.json"))
    except (OSError, ValueError): return None
    v = r.get("results") or {}
    return r if r.get("client_returncode") == 0 and all(isinstance(v.get(k), (int, float)) and math.isfinite(v[k]) for k in ("hdscore", "rc", "pdms")) else None


def one(n, g):
    fo = folds[yml(n, "scene_name")]; f = fo["fold"]; o = odir(n)
    if o.exists(): o.rename(OUT / f".old_{o.name}_{time.time_ns()}")   # 끝나지 않은 앞 시도(파이프 포함)를 치운다
    q = lambda p: p if p in ("random", "none") or os.path.isabs(p) else str(R / p)
    c = f"unset LD_LIBRARY_PATH LIBRARY_PATH CUDA_HOME CC CXX; source /home1/irteam/data-vol1/hipad_env.sh >/dev/null 2>&1; export PYTHONPATH={R} HIPAD_ALLOW_GPU0=1 HIPAD_DAF_DETERMINISTIC=1 CUDA_VISIBLE_DEVICES={g}; " \
        f"exec /home1/irteam/data-vol1/anaconda3/envs/hipad_bw/bin/python {A}/hugsim_client_plwam.py --output {{out}} --vlm_path {q(a.vlm.format(f=f))} --planner {a.planner}"
    if a.head != "none": c += f" --head_ckpt {q(a.head.format(f=f))}"
    if a.planner == "drive": c += f" --drive_config {q(a.drive_config)} --drive_ckpt {q(a.drive_ckpt)} --geom_model {GM} --geom_calib {R / a.geom_dir}/calib_teacher_geom_nusc.json " \
        f"--cond {fo['cond']} --city {fo['city']} " + (f"--tau {a.tau}" if a.tau else f"--tau_json {q(a.tau_json.format(f=f))}")
    run = [str(A / "run_hugsim_scene.py"), "--scenario_path", str(D / "scenarios/nuscenes" / f"{n}.yaml"), "--base_path", str(A / "configs/nuscenes_base_ws2.yaml"),
           "--camera_path", str(HS / "configs/sim/nuscenes_camera.yaml"), "--kinematic_path", str(HS / "configs/sim/kinematic.yaml"),
           "--tag", a.tag, "--max_steps", str(a.max_steps), "--client_cmd", c]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g), CUDA_DEVICE_ORDER="PCI_BUS_ID", OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4")
    t = time.time(); (OUT / "logs").mkdir(exist_ok=True)
    with open(OUT / "logs" / f"{n}.log", "a") as lf:
        p = subprocess.Popen(["bash", "-c", f'source {A}/hugsim_env.sh; exec python "$@"', "x", *run], stdout=lf, stderr=subprocess.STDOUT, env=env, start_new_session=True)
        PROCS.add(p)
        # 클라이언트가 적재 중에 죽으면 시뮬레이터는 파이프 열기에서 영원히 기다린다 → 파이프가 생긴 뒤 자식 bash/python 이 없으면 끝낸다
        while p.poll() is None and time.time() - t < a.timeout_min * 60:
            time.sleep(5)
            kids = subprocess.run(["ps", "-o", "stat=", "--ppid", str(p.pid)], capture_output=True, text=True).stdout.split()
            if (o / "client_stdout.txt").exists() and not (o / "data.pkl").exists() and time.time() - t > 30 and not any(not k.startswith("Z") for k in kids):
                log(f"{n}: 클라이언트가 먼저 끝남 → {o}/client_stdout.txt"); break
        kill(p); p.wait(); PROCS.discard(p)
    return time.time() - t


def work(todo, g, t0, bad):
    while not ABORT.is_set() and not (OUT / "STOP").exists() and time.time() - t0 < a.max_hours * 3600:
        try: n, k = todo.get_nowait()
        except queue.Empty: return
        s = one(n, g); r = result(n)
        if r: log(f"{n} GPU{g} {s / 60:.1f}분 단계 {r['steps']} HD {r['results']['hdscore']:.4f} RC {r['results']['rc']:.4f} ({r['end_reason']})")
        elif k == 0: log(f"{n} GPU{g} 실패({s / 60:.1f}분) → 다시"); todo.put((n, 1))
        else: log(f"{n} 두 번 실패"); bad.append(n)


def summary():
    rows = [dict(name=n, diff=yml(n, "mode").split("_")[0], **folds[yml(n, "scene_name")], steps=r["steps"], end=r["end_reason"], **{k: r["results"].get(k) for k in KEYS}) for n in jobs if (r := result(n))]
    mean = lambda x: {"n": len(x), **{k: sum(i[k] for i in x) / len(x) for k in KEYS if x and all(i[k] is not None for i in x)}}
    s = dict(expected=len(jobs), all=mean(rows), **{d: mean([i for i in rows if i["diff"] == d]) for d in ("easy", "medium", "hard", "extreme")},
             **{f"{p}_scenes": mean([i for i in rows if i["split"] == p]) for p in ("train", "val")}, drive_ckpt=a.drive_ckpt, missing=[n for n in jobs if not result(n)], rows=rows)
    (OUT / "summary.json").write_text(json.dumps(s, indent=1, ensure_ascii=False)); return s


GM = os.path.abspath(a.geom_model) if a.geom_model else str(OUT / "geom_model.pkl")


def prep_geom():
    """기하 사전의 확신도·위치 보정을 train 으로 적합하고, 오프라인 npz 의 val 장면과 같은지 대조한다(다르면 멈춤)."""
    g = R / a.geom_dir; e = f"source /home1/irteam/data-vol1/hipad_env.sh >/dev/null 2>&1; cd {R}; export PYTHONPATH=. CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 " \
        f"V4H_TGC_OUT={g}/geom_calib V4H_GEOM_IN={g}/teacher_geom_reghead.npz; P=/home1/irteam/data-vol1/anaconda3/envs/hipad_bw/bin/python; T={A}/online_geom_nusc.py; " \
        f"$P $T fit --out {GM} && $P $T verify --model {GM} --npz {g}/teacher_geom_calib_v4hs2.npz --n_scene 10"
    r = subprocess.run(["bash", "-c", e], capture_output=True, text=True); (OUT / "geom_prep.log").write_text(r.stdout + r.stderr)
    if r.returncode or "VERIFY_OK" not in r.stdout: die(f"기하 사전 적합·대조 실패 — {OUT}/geom_prep.log")
    log("기하 사전 적합·대조 통과: " + r.stdout.strip().splitlines()[-2])


def main():
    gp = [int(x) for x in a.gpus.split(",")]
    if not a.no_lock:
        lk = open(R / "results/.gpu_chain.lock", "a"); t = 0   # 자식은 이 fd 를 물려받지 않는다(파이썬 기본)
        while True:
            try: fcntl.flock(lk, fcntl.LOCK_EX | fcntl.LOCK_NB); break
            except BlockingIOError:
                if time.time() - t > 1800: log("GPU 잠금 대기"); t = time.time()
                if (OUT / "STOP").exists(): sys.exit(3)
                time.sleep(10)
        log("GPU 잠금 얻음")
    if a.wait_file:
        log(f"{a.wait_file} 대기")
        while not (R / a.wait_file).exists():
            if (OUT / "STOP").exists(): log("STOP"); sys.exit(3)
            time.sleep(30)
    for f in "AB":
        for p in (a.vlm.format(f=f), a.head.format(f=f)):
            if p != "none" and not (R / p).exists(): die(f"입력 없음 {p}")
    if a.planner == "drive" and a.drive_ckpt != "random" and not (R / a.drive_ckpt).exists(): die(f"입력 없음 {a.drive_ckpt}")
    if a.planner == "drive" and not a.geom_model: prep_geom()
    t0 = time.time(); left = [n for n in jobs if not result(n)]; log(f"시작: 남은 시나리오 {len(left)}/{len(jobs)}, GPU {gp} × {a.wpg}")
    def go(names, slots, bad):
        q = queue.Queue(); [q.put((n, 0)) for n in names]
        th = [threading.Thread(target=work, args=(q, g, t0, bad), daemon=True) for g in slots]
        for x in th: x.start(); time.sleep(3)
        while any(x.is_alive() for x in th): time.sleep(1)
    first, rest, bad = left[:len(gp)], left[len(gp):], []
    go(first, gp, bad)
    if first and not any(result(n) for n in first): summary(); die("첫 시험 시나리오가 모두 실패 — logs/ 확인")
    go(rest, gp * a.wpg, bad); s = summary()
    log(f"요약 {s['all']} 남은 것 {len(s['missing'])} 걸린 시간 {(time.time() - t0) / 3600:.2f}h → {OUT}/summary.json")
    if s["missing"]: log(f"[주의] 미완료 {s['missing']}"); sys.exit(2)
    (OUT / "DONE").write_text(time.strftime("%F %T") + "\n")


main()
