"""Usage:  python3 run.py ITERATIONS p,q,M,K,seg [p,q,M,K,seg ...]      (add "exact" for the round start, p = 1)

Regularised Newton iteration for the critical points of the discretised action. The table row at the
end is the iterate with the smallest residual |grad L| among those printed.
"""
import sys
import time
import warnings

import numpy as np
import pypardiso
import scipy.sparse as sp

from regge import Problem
from start import best_start, round_sphere

warnings.filterwarnings("ignore")
_solver = pypardiso.PyPardisoSolver(mtype=11)


def solve_twist(P, x):
    """Solve the (linear) equation for Y with the other fields fixed."""
    H, g = P.hess(x), P.grad(x)[P.free]
    ix = np.where(P.free >= P.nE + P.nP)[0]
    x = x.copy()
    x[P.free[ix]] += _solver.solve(H[ix][:, ix].tocsr(), -g[ix])
    return x


def regularised_step(H, g, lam):
    """Minimiser y of |H y + g|^2 + lam^2 |y|^2."""
    n = H.shape[0]
    one = sp.identity(n, format="csr")
    A = sp.bmat([[one, H], [H, -lam**2 * one]], format="csr")
    return _solver.solve(A, np.concatenate([-g, np.zeros(n)]))[n:]


def newton(P, x, iterations, lam=0.1, cap=0.3, every=10):
    rows, t0 = [], time.time()
    g = P.grad(x)[P.free]
    for k in range(iterations + 1):
        res = np.linalg.norm(g)
        if k % every == 0:
            rows.append((res, P.volume_from_action(x), P.volume(x), k))
            print("  step %3d  residual %.3f  volume (action) %.4f  volume (direct) %.4f  %4.0f s"
                  % (k, res, rows[-1][1], rows[-1][2], time.time() - t0), flush=True)
        if k == iterations:
            break
        H = P.hess(x)
        d = 1 / np.sqrt(np.maximum(np.sqrt(np.array(H.multiply(H).sum(1)).ravel()), 1e-3))
        S = sp.diags(d)
        Hs, gs = (S @ H @ S).tocsr(), d * g
        for _ in range(12):
            y = d * regularised_step(Hs, gs, lam)
            y *= min(1, cap / np.abs(y).max())
            x2 = x.copy()
            x2[P.free] += y
            if P.ok(x2):
                g2 = P.grad(x2)[P.free]
                ratio = np.linalg.norm(d * g2) / np.linalg.norm(gs)
                if ratio < 1:
                    break
            lam = min(3 * lam, 1e3)
        else:
            print("  no further progress")
            break
        x, g = x2, g2
        lam = max(1e-7, lam * (0.15 if ratio < 0.3 else 0.4 if ratio < 0.8 else 1))
    return min(rows)


if __name__ == "__main__":
    exact = "exact" in sys.argv
    args = [a for a in sys.argv[1:] if a != "exact"]
    for case in args[1:]:
        P = Problem(*map(int, case.split(",")))
        print("case", case, "unknowns", len(P.free), flush=True)
        x = solve_twist(P, round_sphere(P)) if exact else best_start(P)
        res, act, vol, k = newton(P, x, int(args[0]))
        print("ROW %-14s residual %.3f  volume (action) %.4f  volume (direct) %.4f  at step %d" % (case, res, act, vol, k),
              flush=True)
