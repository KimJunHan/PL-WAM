# 신규(2026-12-15): NAVSIM 현재 모델 GRPO 진입점 — 기존 도구(dump_rollout.py, train_loop_navsim.py)는 고치지 않고 RL 배치 키에 teacher_l2i 만 더한다.
"""학습 지도 사전(LangMapPriorNavsim)은 카메라 투영 행렬 teacher_l2i 를 배치에서 읽는다. 기존 GRPO 롤아웃은 Collect 키를 rollout.RL_KEYS 로
바꿔 이 키를 버리므로, 같은 모듈의 목록에 키를 더한 뒤 원래 스크립트를 그대로 실행한다.
train 은 채점 서버 소켓을 실행마다 새 이름(score_<pid>.sock)으로 만들고, 시작할 때 같은 작업 폴더를 쓰던 앞 실행의 채점 서버가 남아 있으면 끝낸다
(학습이 SIGKILL 로 죽으면 서버가 고아로 남아 같은 이름의 소켓을 쥐고 있어 다시 시작하지 못했다).
사용: python tools/navsim/pipeline_v4hs2/grpo_entry.py <dump|train> <원래 스크립트의 인자...>"""
import glob
import importlib.util
import os
import runpy
import signal
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
TARGET = dict(dump="tools/navsim/grpo/dump_rollout.py", train="tools/grpo_unified/train_loop_navsim.py")


def add_key():
    sys.path.insert(0, os.path.join(ROOT, "tools/navsim/grpo"))
    import rollout
    if "teacher_l2i" not in rollout.RL_KEYS:
        rollout.RL_KEYS.append("teacher_l2i")
    return rollout


def orphans(work):
    """work 폴더의 소켓으로 떠 있는 채점 서버 PID(내 프로세스, 같은 저장소, 명령줄의 --socket 이 work 안)."""
    out = []
    for d in glob.glob("/proc/[0-9]*"):
        try:
            if os.stat(d).st_uid != os.getuid() or os.path.realpath(os.readlink(d + "/cwd")) != os.path.realpath(ROOT):
                continue
            c = open(d + "/cmdline", "rb").read().decode(errors="replace").split("\0")
        except OSError:          # 그사이 끝난 프로세스
            continue
        srv = "tools/navsim/grpo/score_server.py"
        if c[:2] == ["bash", "-c"] and len(c) > 2 and c[2].startswith("source scripts/navsim/navsim_env.sh && ") and srv in c[2]:
            c = c[2].split()                     # 아직 exec 하지 않은 기동 셸(train_loop Server 의 명령)
        elif not os.path.basename(c[0]).startswith("python"):
            continue
        if srv in c and "--socket" in c and os.path.realpath(os.path.join(ROOT, os.path.dirname(c[c.index("--socket") + 1]))) == os.path.realpath(work):
            out.append(int(d[6:]))
    return out


def stop_orphans(work, wait=30):
    for sig in (signal.SIGTERM, signal.SIGKILL):
        ps = orphans(work)
        for p in ps:
            print(f"[정리] 앞 실행의 채점 서버 pid {p} 에 {sig.name}", flush=True)
            try:
                os.kill(p, sig)
            except ProcessLookupError:
                pass
        t = time.time()
        while orphans(work):
            if time.time() - t > wait:
                break
            time.sleep(0.5)
        else:
            break
    if orphans(work):
        raise SystemExit(f"앞 실행의 채점 서버가 끝나지 않는다: {orphans(work)}")
    for f in glob.glob(os.path.join(work, "score*.sock*")):
        os.unlink(f)


def run_train(path):
    """원래 스크립트를 모듈로 읽어 Server 만 '실행별 소켓 이름'으로 감싸고 main() 을 부른다."""
    spec = importlib.util.spec_from_file_location("grpo_train_loop_navsim", path)
    m = importlib.util.module_from_spec(spec); sys.modules[spec.name] = m; spec.loader.exec_module(m)
    base = m.Server

    class Server(base):
        def __init__(self, sock, *a, **k):
            d = os.path.dirname(sock); stop_orphans(os.path.join(ROOT, d))
            super().__init__(os.path.join(d, f"score_{os.getpid()}.sock"), *a, **k)
    m.Server = Server
    m.main()


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in TARGET:
        raise SystemExit(__doc__)
    what = sys.argv.pop(1); path = os.path.join(ROOT, TARGET[what])
    add_key()
    sys.argv[0] = path
    if what == "train":
        run_train(path)
    else:
        runpy.run_path(path, run_name="__main__")
