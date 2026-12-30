"""Exact checks for Lemma 4.3 (Page and Chen-LeBrun-Weber metrics). Needs numpy, scipy and sympy.

For a toric Kaehler surface with moment polygon P, the normalised Calabi energy is at least
(1/2) int_P A^2, where A is the affine function with int_P A h = int_dP h for all affine h.
"""
import numpy as np
import sympy as sp
from scipy.optimize import minimize_scalar

t = sp.symbols("t")
R = sp.Rational
results = []


def ok(name, cond):
    results.append(bool(cond))
    print(("ok    " if cond else "FAIL  ") + name)


def moment(T, i, j):
    """Integral of x^i y^j (i + j <= 2) over the triangle T."""
    (x0, y0), (x1, y1), (x2, y2) = T
    area = ((x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)) * R(1, 2)
    xs, ys = (x0, x1, x2), (y0, y1, y2)
    if i + j == 0:
        return area
    if i + j == 1:
        return area * sum(xs if i else ys) * R(1, 3)
    u, v = {(2, 0): (xs, xs), (1, 1): (xs, ys), (0, 2): (ys, ys)}[i, j]
    return area * R(1, 12) * (sum(u) * sum(v) + sum(a * b for a, b in zip(u, v)))


def energy(triangles, edges):
    """triangles: list of (sign, triangle); edges: list of (lattice length, end point, end point)."""
    m = lambda i, j: sp.expand(sum(s * moment(T, i, j) for s, T in triangles))
    G = sp.Matrix([[m(0, 0), m(1, 0), m(0, 1)], [m(1, 0), m(2, 0), m(1, 1)], [m(0, 1), m(1, 1), m(0, 2)]])
    h = sp.Matrix([sum(l for l, _, _ in edges)]
                  + [sum(l * (a[k] + b[k]) * R(1, 2) for l, a, b in edges) for k in (0, 1)]).applyfunc(sp.expand)
    return sp.factor(sp.cancel(sp.expand((h.T * G.adjugate() * h)[0]) / sp.expand(2 * G.det(method="berkowitz"))))


full = [(0, 0), (1, 0), (0, 1)]
square = [(1, [(0, 0), (1, 0), (1, 1)]), (1, [(0, 0), (1, 1), (0, 1)])]
ok("CP^2: energy 9 = c_1^2", energy([(1, full)], [(1, full[i], full[(i + 1) % 3]) for i in range(3)]) == 9)
corners = [(0, 0), (1, 0), (1, 1), (0, 1)]
ok("CP^1 x CP^1: energy 8 = c_1^2", energy(square, [(1, corners[i], corners[(i + 1) % 4]) for i in range(4)]) == 8)

# CP^2 # -CP^2, class H - t E: one corner of size t is cut off
one = energy([(1, full), (-1, [(0, 0), (t, 0), (0, t)])],
             [(1 - t, (t, 0), (1, 0)), (1, (1, 0), (0, 1)), (1 - t, (0, 1), (0, t)), (t, (0, t), (t, 0))])
formula = 3 * (3 + 7 * t - 9 * t**2 + 3 * t**3) / ((1 - t) * (1 + 4 * t + t**2))
ok("CP^2 # -CP^2: formula (4.6)", sp.cancel(one - formula) == 0)

# CP^2 # -2 CP^2, class H - t (E_1 + E_2): two corners of size t are cut off
two = energy([(1, full), (-1, [(1 - t, 0), (1, 0), (1 - t, t)]), (-1, [(0, 1 - t), (t, 1 - t), (0, 1)])],
             [(1 - t, (0, 0), (1 - t, 0)), (t, (1 - t, 0), (1 - t, t)), (1 - 2 * t, (1 - t, t), (t, 1 - t)),
              (t, (t, 1 - t), (0, 1 - t)), (1 - t, (0, 1 - t), (0, 0))])
formula = (3 * (3 - 4 * t - 8 * t**2 + 24 * t**3 - 34 * t**4 + 24 * t**5 - 8 * t**6)
           / (1 - 6 * t**2 + 8 * t**3 - 6 * t**4 + 4 * t**6))
ok("CP^2 # -2 CP^2: formula (4.7)", sp.cancel(two - formula) == 0)

for name, f, top, bound, c in (("CP^2 # -CP^2", one, 1, R(81, 10), 8), ("CP^2 # -2 CP^2", two, R(1, 2), R(141, 20), 7)):
    num, den = sp.fraction(sp.together(f - bound))
    roots = [r for r in sp.Poly(num, t).real_roots() if 0 < r < top] + [r for r in sp.Poly(den, t).real_roots() if 0 < r < top]
    ok("%s: energy > %s for 0 < t < %s (exact, no real roots)" % (name, bound, top), not roots and f.subs(t, top / 3) > bound)
    low = minimize_scalar(sp.lambdify(t, f), bounds=(1e-3, float(top) - 1e-3), method="bounded")
    ratio = low.fun / (3 * c - 2 * low.fun)
    print("      minimum %.4f at t = %.4f, ratio in Gursky's inequality %.4f" % (low.fun, low.x, ratio))
    if c == 8:
        # the mean of |W+|^2 on the Page metric, integrated directly in bochner_checks.py, is 6.4207
        ok("Page metric: agrees with the direct integration of |W+|^2 (%.4f)" % (6 * ratio), abs(6 * ratio - 6.4207) < 1e-4)

print("\n%d of %d tests passed" % (sum(results), len(results)))
raise SystemExit(0 if all(results) else 1)
