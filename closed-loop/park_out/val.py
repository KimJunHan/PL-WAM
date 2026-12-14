import os, sys, importlib, numpy as np
E = importlib.import_module(os.environ.get("RL_ENV", "park_env"))
if __name__ == "__main__":
    a, b = map(int, sys.argv[1].split("-"))
    for p in sys.argv[2:]:
        s, r = E.evaluate(None if p == "base" else p, np.arange(a, b), 8); print(p, {k: round(float(v), 2) for k, v in s.items()}, flush=True)
