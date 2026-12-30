"""The constants in Table 1, checked with exact fractions. Needs only the standard library.

For each d = 2 chi + 3 tau from 1 to 12, the table lists bounds that follow from eta <= (3d - 1) 10^-7.
The same inequalities are proved in lean/EinsteinS4/Gap.lean (false_of_constants).
"""
from fractions import Fraction as F
from math import ceil, floor, log10, sqrt

s6 = F(24495, 10000)  # an upper bound of sqrt 6


def up(x, digits):  # round up to the given number of significant digits
    e = floor(log10(x)) - digits + 1
    return F(ceil(x / 10.0**e - 1e-12)) * (F(10) ** e)


def down(x, digits):  # round down
    e = floor(log10(x)) - digits + 1
    return F(floor(x / 10.0**e)) * (F(10) ** e)


def least_x(K, y):  # about the largest x with x^3 <= K (y + x)^2
    a, b = 1e-9, 1.0
    for _ in range(200):
        m = sqrt(a * b)
        a, b = (a, m) if K * (y + m) ** 2 <= m**3 else (m, b)
    return b


gain = lambda e, Q: F(320000, 6561) * (F(2000000, 6561) * e * Q**2) ** 2
Q1 = F(10255, 10000)
e0, Q0, y0, x0 = F(4, 10**6), F(12125, 10000), F(243, 10**6), F(403, 10**6)
assert e0 * (2 * Q0 + F(3200, 81) * Q0**2) <= y0 and gain(e0, Q0) * (y0 + x0) ** 2 <= x0**3 and y0 + x0 <= (Q1 - 1) ** 2

print(" d  eta     x         |Q-1|   S         max|W|  int|DW|^2  k      L       max|DW|^2  lower     upper")
for d in range(1, 13):
    e = F(3 * d - 1, 10**7)
    n = (12 + 17 * e) / d
    y = up(e * (2 * Q1 + F(3200, 81) * Q1**2), 3)
    x = up(least_x(float(gain(e, Q1)), float(y)), 3)
    q = up(sqrt(y + x), 2)
    S = up(6 * e**2 + 6 * (1 + e) * (F(4802, 81) * e * (1 + q) + x / (1 - q)), 3)
    rho = F(ceil(sqrt(F(32, 9) * S * n**2 / (1 - F(d, 18))) * 1e5 + 1e-6), 10**5)
    U = up(float(s6 / (1 - rho)) + 1e-9, 4)
    I = up(s6 * U * S + 3 * S + 36 * e + 18 * e**2, 3)
    k = up(2 * ((2 * s6 + F(451, 100)) * U - 3), 4)
    factor = lambda L: F(3, 4) * L**2 * (1 - 4 * L / 3) * (1 - n * k * L / 6)
    L = max((F(i, 10**4) for i in range(5, 5000)), key=lambda L: float(factor(L)))
    Z = up(I / factor(L), 3)
    upper = up(S + F(25, 3) * e * (1 + q) + F(162, 125) * (1 + e) * x / (1 - q), 3)
    lower = down(F(729, 640) / Z**2 * (1 - F(45, 56) / Z), 3)
    assert e * (2 * Q1 + F(3200, 81) * Q1**2) <= y and gain(e, Q1) * (y + x) ** 2 <= x**3 and y + x <= q**2
    assert F(32, 9) * S * n**2 <= rho**2 * (1 - F(d, 18)) and s6 <= (1 - rho) * U
    assert 2 * ((2 * s6 + F(451, 100)) * U - 3) <= k and I <= factor(L) * Z and Z >= 1 and upper < lower
    print("%2d  %.1e %.2e  %.4f  %.2e  %.3f   %.2e   %.2f  %.4f  %5.1f      %.2e  %.2e"
          % tuple(map(float, (d, e, x, q, S, U, I, k, L, Z, lower, upper))))
print("\nall inequalities hold")
