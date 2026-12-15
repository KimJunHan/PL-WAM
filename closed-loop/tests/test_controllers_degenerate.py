# 한 점으로 겹친/거의 정지한 계획에서도 모든 제어기가 유한한 명령을 내야 한다
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../rl/pid_track"))
import controllers as C


def test_degenerate():
    z = np.zeros((6, 2)); same = np.tile([[0.3, 2.0]], (6, 1)); near = np.c_[np.zeros(6), np.linspace(2, 2.1, 6)]
    for name in ("b2d", "cascade", "mpc"):
        for temp in (z, same, near):
            for spat in (z, same, near):
                for v in (0.0, 8.0):
                    c = C.make(name)
                    for _ in range(5):
                        assert np.all(np.isfinite(c(temp, spat, v)[:3])), (name, v)


if __name__ == "__main__":
    test_degenerate(); print("ok")
