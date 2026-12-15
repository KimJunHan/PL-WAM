# 신규(2026-12-15): 단계 입력의 서명 목록을 한 줄에 하나씩 출력한다(사슬의 need/finish 가 비교). tools/navsim/pipeline_v4hs2/sig_list.py 의 B2D 판:
#   그쪽은 폴더에서 b2d 파일을 빼므로 그대로 쓸 수 없다. 여기서는 navsim 파일과 시험 파일(test_*)을 뺀다. mmcv 를 쓰지 않는다.
#   항목 꼴: 파일 | t:<파일>(수정 시각까지) | =<글자 그대로> | 폴더(안의 *.py *.sh *.json 모두) | cfg:<config>(_base_ 부모까지) | @<단계>(그 단계를 끝낸 기록의 번호 — 다시 하면 바뀐다)
#   4 MB 이하 파일은 내용 해시, 큰 파일은 실제 경로·크기·수정 시각(ns).   사용: python sig_list.py <표식 폴더> <항목>...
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
                bases(x if os.path.isabs(x) else os.path.join(os.path.dirname(f), x), seen)


def folder(d):
    for p, ds, fs in os.walk(d, followlinks=True):
        ds[:] = [x for x in ds if x != "__pycache__" and "navsim" not in x]
        for x in fs:
            if x.endswith((".py", ".sh", ".json")) and "navsim" not in x and not x.startswith("test_"):
                yield os.path.join(p, x)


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
            f = it[2:]; out.append(one(f) + (f" {os.stat(f).st_mtime_ns}" if os.path.exists(f) else ""))
        elif it.startswith("cfg:"):
            if not os.path.exists(it[4:]):
                out.append(f"없음 {it}"); continue
            s = []; bases(it[4:], s); out += [one(x) for x in s]
        elif os.path.isdir(it):
            out += [one(x) for x in sorted(folder(it))]
        else:
            out.append(one(it))
    print("\n".join(dict.fromkeys(out)))


if __name__ == "__main__":
    main()
