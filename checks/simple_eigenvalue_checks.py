"""Test of the identity in Lemma 4.1 by automatic differentiation. Needs numpy and jax.

The test metrics are dt^2 + sum a_i(t)^2 dx_i^2 with Ric = 3 g and three different eigenvalues of W+.
Both squares on the right side of the identity are different from zero there.
"""
import jax
import jax.numpy as jnp
import numpy as np

from bochner_checks import Geometry, torus_metric

results = []


def ok(name, cond):
    results.append(bool(cond))
    print(("ok    " if cond else "FAIL  ") + name, flush=True)


def self_dual_basis(geo, x):
    """omega_1, omega_2, omega_3 with |omega_i|^2 = 2, as covariant tensors."""
    E = jnp.linalg.inv(jnp.linalg.cholesky(geo.g(x))).T
    e = np.eye(4)
    wedge = lambda i, j: np.outer(e[i], e[j]) - np.outer(e[j], e[i])
    s = jnp.sign(jnp.linalg.det(E))
    B = jnp.array([wedge(0, 1) + s * wedge(2, 3), wedge(0, 2) - s * wedge(1, 3), wedge(0, 3) + s * wedge(1, 2)])
    F = jnp.linalg.inv(E)
    return jnp.einsum("aij,ik,jl->akl", B, F, F)


def check(name, geo, x):
    def matrix(y):
        gi = geo.inv(y)
        B = jnp.einsum("aij,ik,jl->akl", self_dual_basis(geo, y), gi, gi)
        return 0.125 * jnp.einsum("aij,ijkl,bkl->ab", B, geo.weyl_plus(y), B)

    eigen = lambda y: jnp.linalg.eigh(matrix(y))
    ref = eigen(x)[1]

    def form(i):  # eigenform with a locally constant choice of sign
        def omega(y):
            v = eigen(y)[1][:, i]
            return jnp.einsum("a,aij->ij", v * jnp.sign(v @ ref[:, i]), self_dual_basis(geo, y))
        return omega

    top, w1 = lambda y: eigen(y)[0][2], form(2)
    gamma, beta, alpha = eigen(x)[0]
    gi = geo.inv(x)
    dot = lambda p, q: p @ gi @ q
    rotate = lambda p, w: jnp.einsum("i,ij,jk->k", p, gi, w)  # I p for the form w
    codiff = lambda y: -jnp.einsum("ij,ijk->k", geo.inv(y), geo.nabla(w1)(y))
    V = lambda y: jnp.einsum("ij,jk,k->i", w1(y), geo.inv(y), codiff(y))
    div = lambda X, y: jnp.einsum("ij,ij->", geo.inv(y), geo.nabla(X)(y))
    D = geo.nabla(w1)(x)
    xi = [jnp.einsum("mij,ik,jl,kl->m", D, gi, gi, form(i)(x)) / 4 for i in (1, 0)]
    a, c = rotate(xi[0], form(1)(x)), rotate(xi[1], form(0)(x))
    d_alpha = jax.jacfwd(top)
    p, q = alpha - beta, alpha - gamma
    e1 = abs(d_alpha(x) - rotate(p * a + q * c, w1(x))).max()
    e2 = abs(geo.laplace(top, x) - (6 * alpha - 3 * alpha**2 + (beta - gamma) ** 2 + 2 * p * dot(a, a) + 2 * q * dot(c, c)))
    e3 = abs(div(V, x) - (dot(a, a) + dot(c, c) - dot(a + c, a + c) + 4 - 2 * alpha))
    X = lambda y: top(y) ** (-1 / 3) * d_alpha(y) - 1.5 * top(y) ** (2 / 3) * V(y)
    first, second = p * q / (3 * alpha ** (4 / 3)) * dot(a - c, a - c), alpha ** (-1 / 3) * (beta - gamma) ** 2
    e4 = abs(div(X, x) - first - second)
    print("      %s: eigenvalues %.3f, %.3f, %.3f; squares %.3f and %.3f" % (name, alpha, beta, gamma, first, second))
    ok("%s: (4.1), (4.2), (4.3) (errors %.0e, %.0e, %.0e)" % (name, e1, e2, e3), max(e1, e2, e3) < 1e-8)
    ok("%s: identity (4.4) (error %.0e)" % (name, e4), e4 < 1e-8)


if __name__ == "__main__":
    for angle in (0.7, 0.25, 2.9):
        exponents = [2 / 3 * np.cos(angle + 2 * np.pi * k / 3) for k in range(3)]
        for time in (0.35, 0.8):
            check("angle %.2f, t = %.2f" % (angle, time), Geometry(torus_metric(exponents)), jnp.array([time, 0.0, 0.0, 0.0]))
    print("\n%d of %d tests passed" % (sum(results), len(results)))
    raise SystemExit(0 if all(results) else 1)
