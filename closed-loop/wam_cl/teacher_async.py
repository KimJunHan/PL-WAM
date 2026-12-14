# 교사 비동기화(재학습 없음): 교사 갱신 틱(0.5 s 마다, 입력·스케줄 그대로)에 교사 요청을 뒷 스레드로 보내고 바로 돌아온다.
#   학생은 갱신 틱이 아니라 그 D 틱 뒤부터 P 틱마다 추론(student_graph.install 의 위상 이동) → 교사 계산이 그 사이 CARLA 스텝·건너뛰기 틱과 겹친다.
#   학생이 보는 교사 나이: 4 Hz(P 5)·D 3 → 0.15·0.40 s (학습 키프레임 규칙의 나이 0–0.4 s 안), 동기 판은 0·0.25 s.
#   시뮬레이션은 동기 모드라 결과(주행)는 벽시계와 무관: 같은 D 면 교사 계산이 늦어도 같은 출력(늦으면 학생 틱이 기다릴 뿐).
#   경로 첫 갱신(이전 출력 없음)은 동기. 환경변수 WAM_TEACHER_ASYNC=D (0 = 끔).
import threading
from concurrent.futures import ThreadPoolExecutor

KEYS = ("qwen_hidden", "qwen_mask", "qwen_type")


class Lazy:
    """교사 출력 한 항목의 자리표시. resolve() 에서만 기다린다(학생 추론 틱)."""
    __slots__ = ("out", "key")

    def __init__(self, out, key):
        self.out, self.key = out, key

    def resolve(self):
        return self.out.result()[self.key]


class LazyOut(dict):
    """스케줄러·_TeacherInjectingModel 이 dict 처럼 다루는 교사 출력. ego_line 은 넘긴 값(기다리지 않음), qwen_* 는 Lazy."""

    def __init__(self, fut, ego_line):
        super().__init__()
        self.fut, self.ego_line, self._res, self._lock = fut, ego_line, None, threading.Lock()

    def result(self):
        with self._lock:
            if self._res is None:
                r = self.fut.result()
                if r is None:
                    raise RuntimeError("교사 출력이 None (비동기)")
                used = r.get("ego_line") if isinstance(r, dict) else None
                if self.ego_line is not None and used is not None and used != self.ego_line:
                    raise RuntimeError(f"교사 자차 줄 {used!r} != 넘긴 줄 {self.ego_line!r}")
                self._res = r
            return self._res

    def __contains__(self, k):
        return k in KEYS or k == "ego_line"

    def __getitem__(self, k):
        if k == "ego_line":
            return self.ego_line
        if k in KEYS:
            return Lazy(self, k)
        return self.result()[k]

    def get(self, k, d=None):
        return self[k] if k in self else d


def resolve_kwargs(kw):
    for k, v in list(kw.items()):
        if isinstance(v, Lazy):
            kw[k] = v.resolve()
    return kw


def install(agent, D):
    sch = agent.teacher_sched
    orig = sch.teacher_fn
    pool = ThreadPoolExecutor(1, thread_name_prefix="teacher-async")
    state = dict(last=None)

    def fn(t, **inputs):
        if state["last"] is not None:                           # 직전 요청이 끝나야 다음(클라이언트 한 연결)
            state["last"].result()
        if sch.out is None:                                     # 경로 첫 갱신: 동기
            state["last"] = None
            return orig(t, **inputs)
        lo = LazyOut(pool.submit(orig, t, **inputs), inputs.get("ego_line"))
        state["last"] = lo
        return lo
    sch.teacher_fn = fn
    agent._teacher_async_D = D
    print(f"[teacher-async] 교사 비동기, 학생 위상 +{D} 틱", flush=True)
