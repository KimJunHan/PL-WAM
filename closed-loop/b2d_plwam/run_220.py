# 신규(2026-12-15): Bench2Drive 220 경로 폐쇄 루프 실행기(GPU 여러 장, 작업자마다 CARLA 서버 1 개, 이어 실행).
"""경로를 원래 순서대로 CHUNK 개씩 작업으로 묶고, GPU 마다 WPG 명의 작업자가 남은 작업을 차례로 가져간다. 작업마다 checkpoint json 이 따로 있어
다시 실행하면 끝난 경로 뒤부터 이어진다. 기존 b2d_ckpt_tool.py 가 환경 문제(시뮬레이터·에이전트 오류)로 실패한 경로를 다시 돌 자리로 되돌린다.
  멈춤   <out>/STOP 이 생기면 지금 시도를 정리하고 끝낸다(rc 3). 같은 경로가 환경 문제로 이어서 2 번(에이전트)·3 번(시뮬레이터) 실패하거나
         진전 없는 재시작이 3 번 넘으면 <out>/FAIL 을 쓰고 다른 작업자의 시도도 정리한 뒤 끝낸다(rc 1, 진행 중이던 경로만 처음부터 다시). 점수는 220 경로가 모두 끝나야 낸다.
  감시   CARLA 가 죽거나 평가기 기록이 STALL_S 초 동안 바뀌지 않으면 그 시도를 끝내고 다시 띄운다. 자기가 띄운 프로세스 그룹만 끈다.
사용: source env.sh; PLWAM_* 환경 변수(vlm_online_b2d.py)를 정하고
  $PY run_220.py --ckpt <주행 모델> --out <결과 폴더> [--gpus 0,1,2,3] [--wpg 1] [--chunk 5] [--routes <xml>] [--check]"""
import argparse
import ctypes
import json
import os
import queue
import signal
import socket
import subprocess
import sys
import threading
import time
import xml.etree.ElementTree as ET

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
XML = os.path.join(ROOT, "closed-loop/b2d_official_routes_55831bf/bench2drive220.xml")
CFG = os.path.join(ROOT, "configs/b2d/c2_final_v4hs2/test.py")
TOOL = os.path.join(ROOT, "bench2drive/leaderboard/scripts/b2d_ckpt_tool.py")
E = os.environ.get
START, EVAL = E("B2D_START_CARLA", os.path.join(HERE, "start_carla.sh")), E("B2D_EVALUATOR", os.path.join(HERE, "run_evaluator.py"))   # 바꾸는 것은 시험 전용
STALL_S, PORT_S, POLL, MAP_S = int(E("B2D_STALL_S", 2400)), int(E("B2D_PORT_WAIT_S", 300)), float(E("B2D_POLL_S", 5)), float(E("B2D_MAP_WAIT_S", 30))
LIM = dict(sim=3, agent=2); MAX_NOPROG = 3
LK = threading.Lock(); HALT = threading.Event()


def log(out, m):
    with LK:
        s = f"[{time.strftime('%F %T')}] {m}"; print(s, flush=True); open(os.path.join(out, "run.log"), "a").write(s + "\n")


def vulkan_ok():
    try:
        ctypes.CDLL("libvulkan.so.1"); return True
    except OSError:
        return False


def split(xml, out, chunk, expect):
    root = ET.parse(xml).getroot(); rs = list(root.iter("route")); ids = [r.get("id") for r in rs]
    if len(set(ids)) != len(ids) or (expect and len(ids) != expect):
        raise SystemExit(f"{xml}: 경로 {len(ids)}(기대 {expect}) 또는 id 중복")
    d = os.path.join(out, "routes"); os.makedirs(d, exist_ok=True); jobs = []
    for k in range(0, len(rs), chunk):
        new = ET.Element(root.tag, root.attrib); new.extend(rs[k:k + chunk]); t = ET.tostring(new, encoding="unicode"); n = f"r{k:03d}"; p = f"{d}/{n}.xml"
        if os.path.exists(p) and open(p).read() != t:
            raise SystemExit(f"{p} 내용이 다르다 — --chunk·--routes 를 바꿨으면 새 --out 을 쓴다")
        if not os.path.exists(p):
            open(p + ".tmp", "w").write(t); os.replace(p + ".tmp", p)
        jobs.append(n)
    extra = [f for f in os.listdir(d) if f[:-4] not in jobs]
    if extra:
        raise SystemExit(f"{d} 에 다른 분할의 파일이 있다 {extra[:3]} — 새 --out 을 쓴다")
    return jobs, len(ids)


def tool(*a):
    r = subprocess.run([sys.executable, TOOL, *a], capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(f"checkpoint 도구 {a}: {r.stdout}{r.stderr}")
    return r.stdout.strip()


def free_port(p, n=3):
    while True:
        try:
            for q in range(p, p + n):
                with socket.socket() as s:
                    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1); s.bind(("0.0.0.0", q))
            return p
        except OSError:
            p += 10


def kill_group(p, t=30):
    """p 가 만든 프로세스 그룹만 끈다(우리가 start_new_session 으로 띄운 것)."""
    if p is None:
        return
    for sig, w in ((signal.SIGTERM, t), (signal.SIGKILL, 10)):
        try:
            os.killpg(p.pid, sig)
        except ProcessLookupError:
            break
        t0 = time.time()
        while time.time() - t0 < w:
            p.poll()
            try:
                os.killpg(p.pid, 0)
            except ProcessLookupError:
                break
            time.sleep(0.5)
        else:
            continue
        break
    p.wait()


def stopped(a):
    return HALT.is_set() or os.path.exists(f"{a.out}/STOP") or os.path.exists(f"{a.out}/FAIL")


def attempt(a, job, gpu, slot, n):
    """한 번 시도. → 끝난 까닭."""
    L = f"{a.out}/logs/{job}"; ck = f"{a.out}/ckpt/{job}.json"; xml = f"{a.out}/routes/{job}.xml"; carla = ev = None
    port, tm = free_port(a.port + 200 * slot), free_port(a.port + 20000 + 200 * slot, 1)
    try:
        carla = subprocess.Popen(["bash", START, str(gpu), str(port)], stdout=open(f"{L}.carla{n}.log", "w"), stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
        t0 = time.time()
        while True:
            if carla.poll() is not None:
                return f"CARLA 가 바로 끝남 rc {carla.returncode}"
            try:
                socket.create_connection(("127.0.0.1", port), 2).close(); break
            except OSError:
                pass
            if stopped(a):
                return "STOP"
            if time.time() - t0 > PORT_S:
                return "CARLA 포트가 열리지 않음"
            time.sleep(min(POLL, 2))
        time.sleep(MAP_S)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), ROUTES=xml, SAVE_PATH=f"{a.out}/save", CHECKPOINT_ENDPOINT=ck, ROUTES_SUBSET=job)
        lg = f"{L}.eval.log"
        ev = subprocess.Popen([sys.executable, "-W", "ignore", EVAL, f"--routes={xml}", "--repetitions=1", "--track=SENSORS", f"--checkpoint={ck}", f"--debug-checkpoint={L}.live.txt",
                               f"--agent={HERE}/plwam_b2d_agent.py", f"--agent-config={a.cfg}+{a.ckpt}+plwam", "--resume=True", f"--port={port}",
                               f"--traffic-manager-port={tm}", f"--gpu-rank={gpu}"], env=env, cwd=ROOT, stdout=open(lg, "a"), stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
        seen, t_seen = None, time.time()
        while ev.poll() is None:
            if stopped(a):
                return "STOP"
            if carla.poll() is not None:
                return "평가 중 CARLA 가 죽음"
            now = tuple(os.path.getsize(p) if os.path.exists(p) else 0 for p in (lg, ck)) + tuple(os.path.getmtime(p) if os.path.exists(p) else 0 for p in (f"{L}.live.txt", ck))
            if now != seen:
                seen, t_seen = now, time.time()
            elif time.time() - t_seen > STALL_S:
                return f"{STALL_S} s 동안 기록 변화 없음"
            time.sleep(POLL)
        return f"평가기 rc {ev.returncode}"
    finally:
        kill_group(ev); kill_group(carla)


def run_job(a, job, gpu, slot):
    ck = f"{a.out}/ckpt/{job}.json"; L = f"{a.out}/logs/{job}"; streak, noprog = {}, 0
    n = sum(f.startswith(job + ".ckpt_before") or f.startswith(job + ".carla") for f in os.listdir(f"{a.out}/logs"))
    while True:
        if tool("state", ck) == "done":
            return True
        if stopped(a):
            return False
        n += 1; bk, pp = f"{L}.ckpt_before{n}.json", f"{L}.ckpt_prepped{n}.json"
        open(f"{L}.resume.log", "a").write(tool("prep", ck, bk) + "\n")
        if os.path.exists(ck):
            open(pp, "wb").write(open(ck, "rb").read())
        ok0 = int(tool("ok", ck)); t0 = time.time(); why = attempt(a, job, gpu, slot, n); ok1 = int(tool("ok", ck))
        log(a.out, f"{job} GPU{gpu} 시도 {n}: {why}, 끝난 경로 {ok0} → {ok1}, {(time.time() - t0) / 60:.1f} 분")
        if why == "STOP":
            return False
        cur = {}
        for ln in tool("fails", pp, ck).splitlines():
            rid, kind = ln.split(); cur[rid, kind] = streak.get((rid, kind), 0) + 1
            if cur[rid, kind] >= LIM[kind]:
                raise RuntimeError(f"{job}: {rid} 가 환경 문제({kind})로 {cur[rid, kind]} 번 이어서 실패 — {L}.eval.log")
        streak = cur; noprog = 0 if ok1 > ok0 else noprog + 1
        if tool("state", ck) != "done" and noprog > MAX_NOPROG:
            raise RuntimeError(f"{job}: 진전 없는 재시작 {noprog} 번({why}) — {L}.eval.log, {L}.carla{n}.log")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True); ap.add_argument("--out", required=True); ap.add_argument("--cfg", default=CFG); ap.add_argument("--routes", default=XML)
    ap.add_argument("--gpus", default="0,1,2,3"); ap.add_argument("--wpg", type=int, default=1, help="GPU 마다 작업자 수"); ap.add_argument("--chunk", type=int, default=5)
    ap.add_argument("--expect", type=int, default=220); ap.add_argument("--port", type=int, default=30000); ap.add_argument("--check", action="store_true", help="점검만")
    a = ap.parse_args(); a.out, a.ckpt, a.cfg = (os.path.abspath(x) for x in (a.out, a.ckpt, a.cfg))
    for d in ("ckpt", "logs", "save"):
        os.makedirs(os.path.join(a.out, d), exist_ok=True)
    import fcntl
    lock = open(f"{a.out}/.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        raise SystemExit("같은 결과 폴더에서 이미 실행 중")
    bad = [x for x in (a.ckpt, a.cfg, START, EVAL) if not os.path.isfile(x) or "+" in x]
    if "B2D_START_CARLA" not in os.environ:
        if not vulkan_ok():
            bad.append("libvulkan.so.1(Vulkan 로더) — CARLA 가 뜨지 않는다. 설치는 사용자 결정")
        bad += [f"환경 변수 {k}" for k in ("PLWAM_VLM", "PLWAM_HEAD", "PLWAM_FOLD", "PLWAM_TAU", "PLWAM_CACHE") if not os.environ.get(k)]
    if bad:
        raise SystemExit(f"[준비 안 됨] {bad}")
    jobs, nr = split(a.routes, a.out, a.chunk, a.expect)
    sig = dict(ckpt=os.path.realpath(a.ckpt), cfg=a.cfg, fold=os.environ.get("PLWAM_FOLD"), vlm=os.environ.get("PLWAM_VLM"), head=os.environ.get("PLWAM_HEAD"), routes=a.routes)
    p = f"{a.out}/run.json"
    if os.path.exists(p) and json.load(open(p)) != sig:
        raise SystemExit(f"{p} 와 설정이 다르다 — 다른 모델의 결과를 섞지 않는다. 새 --out 을 쓴다")
    json.dump(sig, open(p, "w"), indent=1)
    if a.check:
        print(f"CHECK_OK 작업 {len(jobs)} 개, 경로 {nr}"); return
    if os.path.exists(f"{a.out}/FAIL"):
        raise SystemExit(f"FAIL 있음 — 원인을 고친 뒤 지우고 다시 실행: {open(a.out + '/FAIL').read()}")
    for s in (signal.SIGTERM, signal.SIGINT):
        signal.signal(s, lambda *_: HALT.set())
    q = queue.Queue(); [q.put(j) for j in jobs]; gp = a.gpus.split(","); log(a.out, f"시작: 경로 {nr}, 작업 {len(jobs)}, GPU {a.gpus} × {a.wpg}")

    def work(slot):
        time.sleep(slot * min(MAP_S, 20))
        while not stopped(a):
            try:
                j = q.get_nowait()
            except queue.Empty:
                return
            try:
                run_job(a, j, gp[slot % len(gp)], slot)
            except Exception as e:
                log(a.out, f"[중단] {e}"); open(f"{a.out}/FAIL", "a").write(f"{time.strftime('%F %T')} {e}\n"); return
    th = [threading.Thread(target=work, args=(s,)) for s in range(len(gp) * a.wpg)]
    [t.start() for t in th]; [t.join() for t in th]
    left = [j for j in jobs if tool("state", f"{a.out}/ckpt/{j}.json") != "done"]
    if os.path.exists(f"{a.out}/FAIL"):
        sys.exit(1)
    if left:
        log(a.out, f"멈춤: 남은 작업 {len(left)} — 같은 명령으로 이어진다"); sys.exit(3)
    open(f"{a.out}/ROUTES_DONE", "w").write(time.strftime("%F %T")); log(a.out, "모든 경로 끝")


if __name__ == "__main__":
    main()
