import sys, numpy as np, bypass_env as BE
np.set_printoptions(precision=2, suppress=True, linewidth=200)
for s in map(int, sys.argv[1:]):
    e = BE.Env(); o, _ = e.reset(seed=s); print("== seed", s, "state", e.bp.state, "side", getattr(e.bp, "side", None), "off", getattr(e.bp, "off", None), "end", getattr(e.bp, "end", None), "ob_end", e.ob_end)
    print(" 정지물", e.st[:, :4]); print(" 흐름", e.fv[:, [0, 1, 5]])
    k = 0
    while True:
        u = e.u; o, r, d, tr, i = e.step(np.zeros(2)); k += 1
        if k % 5 == 0 or d or tr:
            inf = u[2] if u else {}
            print(f" t {e.t:5.1f} x {e.x:6.2f} y {e.y:5.2f} psi {e.psi:5.2f} v {e.v:4.2f} | cmd {u[0] if u else 0:5.2f} {u[1] if u else 0:4.2f} ph {inf.get('phase')} nok {inf.get('n_ok')} clr {inf.get('clear', 0):.2f} mv {inf.get('move', 0):.2f} end {inf.get('end', 0):.1f} dbg {inf.get('dbg')}")
        if d or tr: print(" →", i); break
