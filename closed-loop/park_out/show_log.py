import numpy as np, glob, sys
np.set_printoptions(precision=2, suppress=True, linewidth=200)
for f in sorted(glob.glob(sys.argv[1])):
    l = np.load(f)["log"]; print(f.split("RouteScenario_")[1][:22], l.shape); print("t v e psi | u_d u_v a0 a1 clear move n_ok"); print(l[::max(len(l) // int(sys.argv[2]), 1)])
