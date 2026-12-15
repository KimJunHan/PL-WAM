# 신규(2026-12-15): 공용 특징 함수(mapfeat92.run_dir, agfeat.compute_dir)는 덤프 폴더에 npz 를 바로 쓴다 — 도중에 끊기면 깨진 파일이 남는다.
#   같은 함수를 임시 폴더(modes.npz 링크)에서 돌린 뒤 이름을 바꿔 옮긴다. 이미 있으면 그대로 읽는다.
import os
import shutil

import numpy as np


def _make(dd, name, fn):
    q = os.path.join(dd, name)
    if not os.path.exists(q):
        t = os.path.join(dd, f".tmp_{name}_{os.getpid()}"); os.makedirs(t)
        try:
            os.symlink(os.path.abspath(os.path.join(dd, "modes.npz")), os.path.join(t, "modes.npz"))
            fn(t); os.replace(os.path.join(t, name), q)
        finally:
            shutil.rmtree(t, ignore_errors=True)
    return np.load(q)


def feats(dd, MF, AG):
    """→ (mf, af). token 순서가 modes.npz 와 같은지 확인한다."""
    tok = np.load(os.path.join(dd, "modes.npz"))["tokens"]
    z, x = _make(dd, "mapfeat.npz", MF.run_dir), _make(dd, "agfeat.npz", AG.compute_dir)
    if not (np.array_equal(z["tokens"], tok) and np.array_equal(x["tokens"], tok)):
        raise RuntimeError(f"{dd}: 특징 파일의 token 이 덤프와 다르다")
    return z["mf"], x["af"]


def ec_tables(SL, d, path):
    """switch_lib.ec_tables 와 같은 값. 파일만 임시 이름에 쓴 뒤 바꾼다."""
    if os.path.exists(path):
        return SL.ec_tables(d, path)
    t = path[:-4] + f".tmp{os.getpid()}.npz"
    EC = SL.ec_tables(d, t); os.replace(t, path)
    return EC
