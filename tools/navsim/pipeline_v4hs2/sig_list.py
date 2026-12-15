# 신규(2026-12-15): 단계 입력의 서명 목록을 한 줄에 하나씩 출력한다(사슬의 need/finish 가 비교). mmcv 를 쓰지 않는다.
#   항목 꼴: 파일 | t:<파일>(수정 시각까지) | =<글자 그대로> | 폴더(안의 *.py 모두. Bench2Drive 전용 파일은 이 모델이 읽지 않으므로 뺀다) | cfg:<config>(_base_ 로 이어지는 부모까지) | @<단계>(그 단계를 끝낸 기록의 번호 — 다시 하면 바뀐다)
#   4 MB 이하 파일은 내용 해시(다시 만들어도 같으면 같은 입력), 큰 파일은 실제 경로·크기·수정 시각(ns).
#   사용: python sig_list.py <표식 폴더> <항목>...
import ast
import hashlib
import os
import sys


def one(f):
    r = os.path.realpath(f)
    if not os.path.isfile(r):
        return f"없음 {f}"
    s = os.stat(r)
    if s.st_size <= 4 << 20:
        return f"{hashlib.sha256(open(r, 'rb').read()).hexdigest()[:24]} {f}"
    return f"{s.st_size}:{s.st_mtime_ns} {f} {r}"


def bases(f, seen):
    f = os.path.normpath(f)
    if f in seen:
        return
    seen.append(f)
    for n in ast.parse(open(f).read()).body:
        if isinstance(n, ast.Assign) and any(getattr(t, "id", "") == "_base_" for t in n.targets):
            b = ast.literal_eval(n.value)
            for x in [b] if isinstance(b, str) else b:
                bases(os.path.join(os.path.dirname(f), x), seen)


def main():
    mk, out = sys.argv[1], []
    for it in sys.argv[2:]:
        if it.startswith("@"):
            p = os.path.join(mk, it[1:] + ".done")
            i = [x for x in open(p).read().splitlines() if x.startswith("# id ")] if os.path.exists(p) else []
            out.append(f"{i[0][5:] if i else '없음'} {it}")
        elif it.startswith("="):
            out.append(f"글자 {it}")
        elif it.startswith("t:"):
            out.append(one(it[2:]) + (f" {os.stat(it[2:]).st_mtime_ns}" if os.path.exists(it[2:]) else ""))
        elif it.startswith("cfg:"):
            if not os.path.exists(it[4:]):
                out.append(f"없음 {it}"); continue
            s = []; bases(it[4:], s); out += [one(x) for x in s]
        elif os.path.isdir(it):
            fs = sorted(q for d, _, xs in os.walk(it, followlinks=True) for x in xs for q in [os.path.join(d, x)] if x.endswith(".py") and "b2d" not in q)
            out += [one(x) for x in fs]
        else:
            out.append(one(it))
    print("\n".join(dict.fromkeys(out)))


if __name__ == "__main__":
    main()
