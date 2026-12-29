"""Numerical tests of the formulas used in the proof of Theorem 1. Needs numpy and sympy.

These tests cannot replace the proofs. They are meant to catch wrong signs and constants.
"""
import numpy as np
import sympy as sp

rng = np.random.default_rng(1)
ok = lambda name, cond: print(("ok    " if cond else "FAIL  ") + name) or cond
results = []


def tracefree(n):
    a = rng.normal(size=(n, 3, 3))
    a = a + a.transpose(0, 2, 1)
    return a - np.trace(a, axis1=1, axis2=2)[:, None, None] * np.eye(3) / 3


# Lemma 2.1: algebra of trace-free symmetric 3 x 3 matrices
W, X = tracefree(200000), tracefree(200000)
nW, nX = np.linalg.norm(W, axis=(1, 2)), np.linalg.norm(X, axis=(1, 2))
det, ev = np.linalg.det(W), np.linalg.eigvalsh(W)
results.append(ok("det W <= |W|^3 / (3 sqrt 6)", np.all(det <= nW**3 / (3 * 6**0.5) * (1 + 1e-9))))
t = np.einsum("nij,njk,nki->n", W, X, X)
results.append(ok("|tr(W X^2)| <= |W| |X|^2 / sqrt 6", np.all(abs(t) <= nW * nX**2 / 6**0.5 * (1 + 1e-9))))
phi = 3 * 6**0.5 * det / nW**3
dist2 = nW**2 + 6 - 6 * ev[:, 2]
results.append(ok("dist^2 <= (|W| - sqrt 6)^2 + (sqrt 6 / 2) |W| (1 - phi)",
                  np.all(dist2 <= (nW - 6**0.5) ** 2 + 6**0.5 / 2 * nW * (1 - phi) + 1e-9)))
Q, _ = np.linalg.qr(rng.normal(size=(2000, 3, 3)))
orbit = np.einsum("nij,j,nkj->nik", Q, [-1.0, -1.0, 2.0], Q)
near = np.array([np.min(np.sum((orbit - w) ** 2, axis=(1, 2))) for w in W[:300]])
results.append(ok("formula for dist^2 agrees with a search over the orbit",
                  np.all(near >= dist2[:300] - 1e-9) and np.max(near - dist2[:300]) < 0.35))

# Lemma 2.3: the curvature term in the Bochner formula, built from 2-forms and matrices
e = np.eye(4)
wedge = lambda i, j: np.outer(e[i], e[j]) - np.outer(e[j], e[i])
omega = [wedge(0, 1) + wedge(2, 3), wedge(0, 2) - wedge(1, 3), wedge(0, 3) + wedge(1, 2)]


def on_forms(A):
    """Matrix of the infinitesimal rotation A of R^4 acting on Lambda^+."""
    return np.array([[np.sum((A @ w - w @ A) * v) / 4 for w in omega] for v in omega])


rot = [on_forms(wedge(0, 1)), on_forms(wedge(0, 2)), on_forms(wedge(0, 3))]
results.append(ok("a rotation of a coordinate plane turns Lambda^+ with speed 1",
                  all(np.allclose(np.linalg.eigvals(r).imag.max(), 1) for r in rot)))
basis = [np.diag([1, -1, 0]) / 2**0.5, np.diag([1, 1, -2]) / 6**0.5]
for i, j in ((0, 1), (0, 2), (1, 2)):
    m = np.zeros((3, 3))
    m[i, j] = m[j, i] = 2**-0.5
    basis.append(m)
spin2 = [np.array([[np.sum((r @ b - b @ r) * c) for b in basis] for c in basis]) for r in rot]
term = lambda lam: sum(l * np.kron(w, t) for l, w, t in zip(lam, omega, spin2))
norm = lambda lam: np.linalg.norm(term(lam), 2)
circle = [np.cos(s) * np.array([1, -1, 0]) / 2**0.5 + np.sin(s) * np.array([1, 1, -2]) / 6**0.5
          for s in np.linspace(0, 2 * np.pi, 721)]
worst = 2 * max(norm(c) for c in circle)
results.append(ok("2 |sum lambda_i I_i (x) T_i| <= 4.51 |lambda|   (largest value %.4f)" % worst, worst <= 4.51))
results.append(ok("2 |sum I_i (x) T_i| = 6", abs(2 * norm([1, 1, 1]) - 6) < 1e-9))

# Lemmas 2.2 and 2.3 on the Riemannian Schwarzschild-de Sitter metric (Ric = 3 g, W+ not parallel)
r, m = sp.symbols("r m", positive=True)
f = 1 - 2 * m / r - r**2
lap = lambda F: sp.diff(r**2 * f * sp.diff(F, r), r) / r**2
psi = m / r**3  # W+ = psi diag(-1, -1, 2)
u2, dt = 6 * psi**2, 2 * psi**3
grad2 = sp.simplify(lap(u2) / 2 - 6 * u2 + 18 * dt)
kato = sp.simplify(grad2 / (f * sp.diff(sp.sqrt(6) * psi, r) ** 2))
results.append(ok("Schwarzschild-de Sitter: |DW|^2 = (5/3) |d|W||^2", kato == sp.Rational(5, 3)))
alpha = 2 * 6**0.5 + 4.51
slack = sp.lambdify((r, m), (lap(grad2) / 2 - f * sp.diff(grad2, r) ** 2 / (4 * grad2)
                             - (3 - alpha * sp.sqrt(6) * psi) * grad2) / grad2)
low = np.inf
for mm in (0.001, 0.01, 0.05, 0.1, 0.15, 0.19):
    rs = np.linspace(1e-3, 1, 100001)
    rs = rs[1 - 2 * mm / rs - rs**2 > 1e-9]
    low = min(low, slack(rs, mm).min())
results.append(ok("Schwarzschild-de Sitter: Bochner inequality for |DW|^2", low >= 0))

# Section 2.4: caps of the round sphere
s = np.linspace(0, 1.5, 150001)
ds = s[1]
integral = lambda y: np.concatenate([[0], np.cumsum((y[1:] + y[:-1]) / 2) * ds])
vol = integral(0.75 * np.sin(s) ** 3)
L = -np.log(np.cos(s))
results.append(ok("volume of caps", np.allclose(vol, (1 - np.cos(s)) ** 2 * (2 + np.cos(s)) / 4, atol=1e-9)))
i = L <= 0.5
results.append(ok("v(r) >= (3/4) L^2 (1 - 4L/3)", np.all(vol[i] >= 0.75 * L[i] ** 2 * (1 - 4 * L[i] / 3) - 1e-9)))
inner = np.zeros_like(s)
inner[1:] = vol[1:] / (0.75 * np.sin(s[1:]) ** 3)
theta = integral(0.75 * np.sin(s) ** 3 * integral(inner))
results.append(ok("mean value constant: Theta(r) <= v(r) L / 6", np.all(theta <= vol * L / 6 + 1e-9)))
prof = 0.75 * np.sin(s) ** 3
j = (vol > 0) & (vol <= 0.5)
results.append(ok("isoperimetric profile: I^4 >= (81/32) m^3", np.all(prof[j] ** 4 >= 81 / 32 * vol[j] ** 3 * (1 - 1e-6))))
for M in (1.0, 5.0, 31.0, 200.0):
    G = M**0.5
    x = np.linspace(0, 3 / 2**0.5 / G, 200001)
    y = (3 / 2**0.5 - G * x) ** 2 * 0.75 * np.sin(x) ** 3
    val = np.sum((y[1:] + y[:-1]) / 2) * x[1]
    results.append(ok("lower bound for int dist^2, M = %g" % M, val >= 729 / (640 * M**2) * (1 - 45 / (56 * M)) - 1e-12))

# Section 3: the manipulations of integrals, on random functions on a finite probability space
bad = 0
for trial in range(3000):
    n = rng.integers(2, 40)
    p = rng.random(n) + 1e-3
    p /= p.sum()
    f = np.abs(1 + rng.normal(size=n) * rng.choice([1e-3, 0.03, 0.3, 1.0]))
    f[rng.random(n) < 0.1] = 0
    phi = 1 - rng.random(n) * rng.choice([0, 1e-3, 0.1, 2.0])
    phi = np.clip(phi, -1, 1)
    # scale f so that (3.1) holds with equality: int phi f^5 = sqrt 6 |f^2|
    if p @ (phi * f**5) <= 0:
        continue
    f = f * (6**0.5 * (p @ f**4) ** 0.5 / (p @ (phi * f**5))) ** (1 / 3)
    u, A = f**3, (p @ f**4) ** 0.5
    eta = (p @ u**2) ** 0.5 / 6**0.5 - 1
    c = (p @ f**6) ** 0.5 / A
    psi = f / c
    Q, H = (p @ psi**4) ** 0.5, p @ psi**2
    x, m = p[psi <= 0.6].sum(), p[psi > 0.9].sum()
    mu, S = p @ psi**3 / Q, p @ (u - 6**0.5) ** 2
    U, tol = u.max(), 1e-9 * (1 + 1 / Q)
    lay = p[(psi > 0.6) & (psi <= 0.9)].sum()
    kap = 0.006561
    split = 1.1**4 * (m + 2 * eta * Q**2 / kap) + 2 * eta * Q**2 / 0.16 + 2 * eta * Q**2 / 0.01
    # a matrix with |W| = u and det W = phi u^3 / (3 sqrt 6) has this distance from the orbit
    d2 = u**2 + 6 - 2 * 6**0.5 * u * np.cos(np.arccos(phi) / 3)
    tests = [
        eta >= -tol,
        abs(p @ psi**6 - Q**2) <= tol * (1 + Q**2),
        p @ (psi**4 * (1 - psi) ** 2) <= 2 * eta * Q**2 + tol,
        lay <= 2 * eta * Q**2 / kap + tol,
        Q**2 <= split + tol,
        abs((Q - 1) ** 2 + 2 * (Q - H) - p @ (psi**2 - 1) ** 2) <= tol * (1 + Q**2),
        p @ (psi**2 - 1) ** 2 <= 3200 / 81 * eta * Q**2 + x + tol,
        abs((Q - 1) ** 2 + 2 * Q * (1 - mu) - p @ (psi**3 - 1) ** 2) <= tol * (1 + Q**2),
        p @ (psi**3 - 1) ** 2 <= 4802 / 81 * eta * Q**2 + x + tol,
        abs(S - 6 * eta**2 - 12 * (1 + eta) * (1 - mu)) <= tol * (1 + S),
        S <= 6 * eta**2 + 6 * (1 + eta) / Q * (4802 / 81 * eta * Q**2 + x) + tol * (1 + S),
        6**0.5 * p @ (u**2 * (u - 6**0.5)) <= 6**0.5 * U * S + 3 * S + 36 * eta + 18 * eta**2 + tol * (1 + U * S),
        p @ d2 <= S + 25 / 3 * eta * Q + 162 / 125 * (1 + eta) * x / Q + tol * (1 + S),
    ]
    bad += not all(tests)
    if not all(tests) and bad < 4:
        print("      failing:", [i for i, t in enumerate(tests) if not t])
results.append(ok("integral identities and inequalities of Section 3 on random data", bad == 0))

# Section 4: eta invariants of S^3/Gamma, Gamma in SU(2), from the rotation angles
dihedral = lambda n: [np.pi * k / n for k in range(1, 2 * n)] + [np.pi / 2] * (2 * n)
icosa = ([np.pi] + [np.pi / 5] * 12 + [2 * np.pi / 5] * 12 + [3 * np.pi / 5] * 12 + [4 * np.pi / 5] * 12
         + [np.pi / 3] * 20 + [2 * np.pi / 3] * 20 + [np.pi / 2] * 30)
for name, ang, rank in [("Q%d" % (4 * n), dihedral(n), n + 2) for n in range(2, 13, 2)] + [("I*", icosa, 8)]:
    order = len(ang) + 1
    eta = sum(1 / np.tan(a / 2) ** 2 for a in ang) / order
    results.append(ok("%s: 3|eta| = r - 2 + 2/|Gamma| = %.4f exceeds 2(1 - 1/|Gamma|) = %.4f"
                      % (name, 3 * eta, 2 - 2 / order),
                      abs(3 * eta - (rank - 2 + 2 / order)) < 1e-9 and 3 * eta > 2 - 2 / order))

print("\n%d of %d tests passed" % (sum(results), len(results)))
raise SystemExit(0 if all(results) else 1)
