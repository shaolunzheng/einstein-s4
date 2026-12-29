"""Starting points: two Einstein caps with a Kerr piece at the joint, or the exact round 4-sphere."""
from math import pi, sqrt

import numpy as np


def caps(T):
    """The Einstein metric dt^2 + sum a_i^2 dx_i^2 with a_i = c_i sin^(1/3)(3t) tan^(alpha_i)(3t/2)."""
    tan = lambda t: np.tan(1.5 * t)
    c1 = 2 * pi * 2 ** (2 / 3) / 3
    ell = c1 * np.sin(3 * T) ** (1 / 3) * tan(T) ** (2 / 3)
    closing = lambda t: c1 * np.maximum(np.sin(3 * t), 0) ** (1 / 3) * np.maximum(tan(t), 0) ** (2 / 3)

    def other(t):
        s = np.maximum(t, 1e-12)
        ratio = np.where(t > 1e-12, np.sin(3 * s) / tan(s), 2.0)
        return (ratio / (np.sin(3 * T) / tan(T))) ** (1 / 3)

    return ell, closing, other


def guess(P, T, m, cut):
    """T: half thickness, m: Kerr mass, cut: radius where the Kerr factors are switched off."""
    M, K, p, q = P.M, P.K, P.p, P.q
    ell, f1, f2 = caps(T)
    d = min(2 * m / sqrt(3), 0.85 * T)
    m = d * sqrt(3) / 2
    a = m / sqrt(3)
    I, J, k = (c.astype(float) for c in P.coords)
    n = np.interp(k, [0, K / 2 - P.seg, K / 2 + P.seg, K], [-T, -d, d, T])
    centres = np.array([(r / p, (r * q % p) / p) for r in range(p)])

    def fields(x1, x2, n):
        t, u, left = np.maximum(n + T, 0), np.maximum(T - n, 0), n <= 0
        A1, A2 = np.where(left, f1(t), ell * f2(u)), np.where(left, ell * f2(t), f1(u))
        N0 = np.where(left, f2(t), f2(u))
        best, X, Y = np.full(x1.shape, 1e9), np.zeros(x1.shape), np.zeros(x1.shape)
        for c in centres:
            u1, u2 = x1 - c[0], x2 - c[1]
            u1, u2 = u1 - np.round(u1), u2 - np.round(u2)
            r = u1**2 + u2**2
            b = r < best
            best, X, Y = np.where(b, r, best), np.where(b, u1, X), np.where(b, u2, Y)
        X, Y = X * ell, Y * ell
        rho2 = X * X + Y * Y
        Rp, Rm = np.sqrt(rho2 + (n + d) ** 2), np.sqrt(rho2 + (n - d) ** 2)
        rm, ct = (Rp + Rm) / 2, (Rp - Rm) / 2 / d
        r = rm + m
        Sigma = r * r - a * a * ct * ct
        f = np.maximum((Sigma - 2 * m * r) / Sigma, 1e-14)
        Ef = Sigma / np.maximum(rm**2 - d * d * ct * ct, 1e-14)
        w = np.exp(-(((rho2 + n * n) / cut**2) ** 2))
        return A1, A2, N0, X, Y, rho2, f**w, Ef**w, 2 * m * a * ct / Sigma * w

    x = np.zeros(P.nx)
    count = np.bincount(P.po, minlength=P.nP)
    A1, A2, N0, X, Y, rho2, f, Ef, twist = fields(I / M, J / M, n)
    logN = np.log(N0) + 0.5 * np.log(f)
    x[P.nE:P.nE + P.nP] = np.bincount(P.po, np.where(P.nut, 0, logN), minlength=P.nP) / count
    x[P.nE + P.nP:] = np.bincount(P.po, twist * P.sign, minlength=P.nP) / count

    ea, eb = P.ea, P.eb

    def diff(u, v, skip):
        z = (v - u) / M
        return np.where(skip, 0, z - np.round(z))

    c1a, c1b, c2a, c2b = k[ea] == 0, k[eb] == 0, k[ea] == K, k[eb] == K
    d1, d2 = diff(I[ea], I[eb], c1a | c1b), diff(J[ea], J[eb], c2a | c2b)
    x1, x2 = np.where(c1a, I[eb], I[ea]) / M, np.where(c2a, J[eb], J[ea]) / M
    dn, length = n[eb] - n[ea], 0
    for g, wt in zip([0.5 - 0.5 * sqrt(0.6), 0.5, 0.5 + 0.5 * sqrt(0.6)], [5 / 18, 8 / 18, 5 / 18]):
        A1, A2, N0, X, Y, rho2, f, Ef, _ = fields(x1 + g * d1, x2 + g * d2, n[ea] + g * dn)
        v1, v2 = A1 * d1, A2 * d2
        total, vr = v1**2 + v2**2, (X * v1 + Y * v2) / np.sqrt(np.maximum(rho2, 1e-18))
        sq = np.where(rho2 > 1e-16, Ef * (vr**2 + dn**2) + (total - vr**2) / f, Ef * (total + dn**2))
        length = length + wt * np.sqrt(sq)
    x[:P.nE] = np.bincount(P.eo, np.log(length), minlength=P.nE) / np.bincount(P.eo, minlength=P.nE)
    return x


def terms(P, x):
    """Curvature part, twist part, int N and flux part of the action."""
    from regge import V0
    y = x.copy()
    y[P.nE + P.nP:] = 0
    W = P.volume(x) * V0 / P.norm
    L0, F = P.L(y), P.flux @ x
    return L0 + 6 * W, 2 * (P.L(x) - L0 - F), W, F


def rescale(P, x):
    """Rescale lengths, N and Y so that the action is critical for these three scalings."""
    C, Mx, W, F = terms(P, x)
    if not (C > 0 and Mx > 0):
        return None
    lam = np.sqrt(C / (15 * W))
    nu = np.sqrt(C * C / (75 * W) * 2 * Mx / F**2)
    y = x.copy()
    y[:P.nE] += np.log(lam)
    y[P.nE:P.nE + P.nP] += np.log(nu)
    y[P.nE + P.nP:] *= -F * nu**3 / (Mx * lam)
    return y


def best_start(P):
    """Scan the family of glued metrics for the smallest residual."""
    best = None
    for T in (0.45, 0.55, 0.65, 0.8, 0.9, 1.0):
        for m in (0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6):
            for cut in (0.3, 0.5, 0.8, 1.2, 2):
                x = guess(P, T, m, cut)
                if not P.ok(x):
                    continue
                y = rescale(P, x)
                if y is None or not P.ok(y):
                    continue
                r = np.linalg.norm(P.grad(y)[P.free]) / np.sqrt(P.volume(y))
                if best is None or r < best[0]:
                    best = r, y
    return best[1]


def round_sphere(P):
    """The round 4-sphere with the circle action (z1, z2, t) -> (e^{is} z1, e^{2is} z2, t); needs p = 1."""
    assert P.p == 1
    M, K = P.M, P.K
    I, J, k = P.coords
    ph = np.pi / 2 * k / K
    Z1, Z2 = np.sin(ph) * np.exp(2j * np.pi * I / M), np.cos(ph) * np.exp(2j * np.pi * J / M)
    w, v = (Z1.real + 1j * Z2.real) * np.exp(-0.25j * np.pi), Z1.imag + 1j * Z2.imag
    phs = np.pi / 2 * P.seg / K
    a = -np.cos(phs) / (1 + np.sin(phs))  # disc automorphism that puts the nuts at +-i
    D = (w + a) / (1 + a * w)
    t = np.clip(D.imag, -1, 1)
    r = np.sqrt(np.maximum(1 - t * t, 0))
    c2 = np.clip(D.real / np.where(r > 1e-9, r, 1), -1, 1)
    z1, z2 = r * np.sqrt((1 + c2) / 2), r * np.sqrt((1 - c2) / 2) * np.exp(-2j * np.angle(v))
    N = np.sqrt(z1**2 + 4 * np.abs(z2) ** 2)
    A, B = P.ea, P.eb

    def cosine(s):  # cosine of the distance after moving B along its orbit
        return ((z1[A] * z1[B] * np.exp(-1j * s)).real
                + (z2[A] * np.conj(z2[B]) * np.exp(-2j * s)).real + t[A] * t[B])

    best, arg = np.full(len(A), -2.0), np.zeros(len(A))
    grid = np.linspace(0, 2 * np.pi, 721)[:-1]
    for s in grid:
        val = cosine(s)
        up = val > best
        best[up], arg[up] = val[up], s
    h = grid[1]
    for _ in range(60):
        h *= 0.6
        for sg in (1, -1):
            val = cosine(arg + sg * h)
            up = val > best
            best[up], arg[up] = val[up], (arg + sg * h)[up]
    x = np.zeros(P.nx)
    x[:P.nE] = np.bincount(P.eo, np.log(np.arccos(np.clip(best, -1, 1)))) / np.bincount(P.eo)
    x[P.nE:P.nE + P.nP] = np.bincount(P.po, np.log(np.where(P.nut, 1, N))) / np.bincount(P.po)
    return x
