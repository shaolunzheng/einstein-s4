"""Tests of the identities in Section 2.3 on explicit Einstein metrics. Needs numpy and jax.

The curvature and its covariant derivatives are computed by automatic differentiation. The test
metrics have Ric = 3 g and a Weyl curvature that is not parallel:
  * dt^2 + sum a_i(t)^2 dx_i^2 with three different exponents (W+ has three different eigenvalues),
  * Kerr-de Sitter with Euclidean signature,
  * the Page metric on CP^2 # -CP^2, a closed manifold, which also tests Lemma 2.2 and (2.6).
"""
import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)
results = []


def ok(name, cond):
    results.append(bool(cond))
    print(("ok    " if cond else "FAIL  ") + name, flush=True)


def permutation_symbol():
    e = np.zeros((4,) * 4)
    import itertools
    for p in itertools.permutations(range(4)):
        e[p] = np.linalg.det(np.eye(4)[list(p)])
    return jnp.array(e)


EPS = permutation_symbol()


class Geometry:
    """Curvature of a metric x -> (4 x 4 matrix), all tensors with lower indices."""

    def __init__(self, metric):
        self.g = metric

    def inv(self, x):
        return jnp.linalg.inv(self.g(x))

    def gamma(self, x):  # Gamma^i_jk
        d = jax.jacfwd(self.g)(x)  # d[a, b, c] = d_c g_ab
        low = 0.5 * (jnp.einsum("lkj->ljk", d) + jnp.einsum("ljk->ljk", d) - jnp.einsum("jkl->ljk", d))
        return jnp.einsum("il,ljk->ijk", self.inv(x), low)

    def riemann(self, x):  # R_ijkl = g_ik g_jl - g_il g_jk on the unit sphere
        G, dG = self.gamma(x), jax.jacfwd(self.gamma)(x)
        up = (jnp.einsum("iljk->ijkl", dG) - jnp.einsum("ikjl->ijkl", dG)
              + jnp.einsum("ikm,mlj->ijkl", G, G) - jnp.einsum("ilm,mkj->ijkl", G, G))
        return jnp.einsum("ip,pjkl->ijkl", self.g(x), up)

    def ricci(self, x):
        return jnp.einsum("ik,ijkl->jl", self.inv(x), self.riemann(x))

    def unit(self, x):
        g = self.g(x)
        return jnp.einsum("ik,jl->ijkl", g, g) - jnp.einsum("il,jk->ijkl", g, g)

    def eps(self, x):
        return EPS * jnp.sqrt(jnp.linalg.det(self.g(x)))

    def weyl_plus(self, x):  # uses Ric = 3 g
        W, gi = self.riemann(x) - self.unit(x), self.inv(x)
        star = 0.5 * jnp.einsum("ijab,ap,bq,pqkl->ijkl", self.eps(x), gi, gi, W)
        return 0.5 * (W + star)

    def nabla(self, T):  # (nabla T)_{m ...} for a covariant tensor field T
        def D(x):
            val, G = T(x), self.gamma(x)
            out = jnp.moveaxis(jax.jacfwd(T)(x), -1, 0)
            for a in range(val.ndim):
                out = out - jnp.moveaxis(jnp.tensordot(G, jnp.moveaxis(val, a, 0), axes=([0], [0])), 1, a + 1)
            return out
        return D

    def laplace(self, f, x):
        H, d = jax.jacfwd(jax.jacfwd(f))(x), jax.jacfwd(f)(x)
        return jnp.einsum("ij,ij->", self.inv(x), H - jnp.einsum("kij,k->ij", self.gamma(x), d))


def frame(T, E):
    """Components in an orthonormal frame E (columns)."""
    for a in range(T.ndim):
        T = jnp.moveaxis(jnp.tensordot(T, E, axes=([a], [0])), -1, a)
    return T


def analyse(geo, x):
    E = jnp.linalg.inv(jnp.linalg.cholesky(geo.g(x))).T
    W = geo.weyl_plus
    DW = geo.nabla(W)
    DDW = geo.nabla(DW)

    def w_of(y):
        F = jnp.linalg.inv(jnp.linalg.cholesky(geo.g(y))).T
        return 0.25 * jnp.sum(frame(DW(y), F) ** 2)

    def u2_of(y):
        F = jnp.linalg.inv(jnp.linalg.cholesky(geo.g(y))).T
        return 0.25 * jnp.sum(frame(W(y), F) ** 2)

    r = {}
    R, w0, w1, w2 = (frame(t(x), E) for t in (geo.riemann, W, DW, DDW))
    r["ricci"] = frame(geo.ricci(x), E)
    # W+ as a 3 x 3 matrix on Lambda^+
    e = np.eye(4)
    wd = lambda i, j: np.outer(e[i], e[j]) - np.outer(e[j], e[i])
    s = float(jnp.sign(jnp.linalg.det(E)))
    B = [(wd(0, 1) + s * wd(2, 3)) / 2, (wd(0, 2) - s * wd(1, 3)) / 2, (wd(0, 3) + s * wd(1, 2)) / 2]
    B = jnp.array([b * 2**0.5 for b in B])  # |b|^2 = 1 as a 2-form
    r["matrix"] = 0.25 * jnp.einsum("aij,ijkl,bkl->ab", B, w0, B)
    u2 = 0.25 * jnp.sum(w0**2)
    square = lambda S, T: 0.5 * jnp.einsum("ijpq,pqkl->ijkl", S, T)
    d = jnp.eye(4)
    one = 0.5 * (jnp.einsum("ik,jl->ijkl", d, d) - jnp.einsum("il,jk->ijkl", d, d) + s * EPS)
    r["laplace_W"] = jnp.einsum("nnijkl->ijkl", w2)
    r["reaction"] = 6 * w0 - 6 * square(w0, w0) + 2 * u2 * one
    w = 0.25 * jnp.sum(w1**2)
    r["w"], r["u"], r["det"] = w, jnp.sqrt(u2), jnp.linalg.det(r["matrix"])
    r["half_laplace_u2"] = 0.5 * geo.laplace(u2_of, x)
    r["half_laplace_w"] = 0.5 * geo.laplace(w_of, x)
    # nabla (Delta W) from the reaction term; only its product with nabla W is needed
    react = 6 * w - 6 * 0.25 * sum(jnp.sum(w1[m] * (square(w1[m], w0) + square(w0, w1[m]))) for m in range(4))
    # curvature acting on the four indices of W
    act = 0.0
    for a in range(4):
        for b in range(4):
            T, Rab = w1[a], R[:, :, a, b]  # R_{p i a b}
            FT = -sum(jnp.moveaxis(jnp.tensordot(Rab, T, axes=([0], [k])), 0, k) for k in range(4))
            act = act + 0.25 * jnp.sum(w1[b] * FT)
    r["curvature_term"] = 2 * act
    r["bochner"] = 0.25 * jnp.sum(w2**2) + react + 3 * w + 2 * act
    u_of = lambda y: jnp.sqrt(u2_of(y))
    du = jax.jacfwd(u_of)(x) @ E
    r["du2"] = jnp.sum(du**2)
    return {k: np.array(v) for k, v in r.items()}


def torus_metric(alpha):
    def g(x):
        t = x[0]
        a = [jnp.sin(3 * t) ** (1 / 3) * jnp.tan(1.5 * t) ** al for al in alpha]
        return jnp.diag(jnp.array([1.0] + [b * b for b in a]))
    return g


def kerr_de_sitter(m, a):
    def g(x):  # coordinates (tau, r, theta, phi); Lorentzian a, t replaced by i a, i tau
        _, r, th, _ = x
        c, s = jnp.cos(th), jnp.sin(th)
        rho2 = r * r - a * a * c * c
        Dr = (r * r - a * a) * (1 - r * r) - 2 * m * r
        Dt = 1 - a * a * c * c
        Xi = 1 - a * a
        e0 = jnp.array([1.0, 0, 0, -a * s * s]) / Xi
        e3 = jnp.array([a, 0, 0, r * r - a * a]) / Xi
        G = Dr / rho2 * jnp.outer(e0, e0) + Dt * s * s / rho2 * jnp.outer(e3, e3)
        return G + jnp.diag(jnp.array([0, rho2 / Dr, rho2 / Dt, 0]))
    return g


NU = max(r.real for r in np.roots([1, 4, -6, 12, -3]) if abs(r.imag) < 1e-12 and r.real > 0)


def page(x):  # coordinates (chi, psi, theta, phi), psi has period 4 pi
    chi, _, th, _ = x
    n2, c2 = NU**2, jnp.cos(chi) ** 2
    A, C = 1 - n2 * c2, 3 - n2 - n2 * (1 + n2) * c2
    e = jnp.array([0, 1.0, 0, -jnp.cos(th)])
    G = C / (4 * (3 + n2) ** 2 * A) * jnp.sin(chi) ** 2 * jnp.outer(e, e)
    B = A / (3 + 6 * n2 - n2**2)
    return (1 + n2) * (G + jnp.diag(jnp.array([A / C, 0, B, B * jnp.sin(th) ** 2])))


def test(name, metric, points):
    geo = Geometry(metric)
    worst = dict(ricci=0, lap=0, u2=0, boch=0)
    kato = lower = np.inf
    size = 0
    for x in points:
        r = analyse(geo, jnp.array(x))
        scale = max(1.0, float(r["w"]))
        worst["ricci"] = max(worst["ricci"], abs(r["ricci"] - 3 * np.eye(4)).max())
        worst["lap"] = max(worst["lap"], abs(r["laplace_W"] - r["reaction"]).max())
        worst["u2"] = max(worst["u2"], abs(r["half_laplace_u2"] - (r["w"] + 6 * r["u"] ** 2 - 18 * r["det"])))
        worst["boch"] = max(worst["boch"], abs(r["half_laplace_w"] - r["bochner"]) / scale)
        size = max(size, abs(float(r["half_laplace_w"])) / scale)
        kato = min(kato, float(r["w"] - 5 / 3 * r["du2"]) / scale)
        lower = min(lower, float(r["curvature_term"] + (6 + 4.51 * r["u"]) * r["w"]) / scale)
        lower = min(lower, float(r["half_laplace_w"] - (3 - (2 * 6**0.5 + 4.51) * r["u"]) * r["w"]) / scale)
        ev = np.linalg.eigvalsh(r["matrix"])
    ok("%s: Ric = 3 g (error %.0e)" % (name, worst["ricci"]), worst["ricci"] < 1e-7)
    ok("%s: Delta W = 6 W - 6 W^2 + 2 |W|^2 (error %.0e); eigenvalues at the last point %s"
       % (name, worst["lap"], np.round(ev, 3)), worst["lap"] < 1e-5)
    ok("%s: (1/2) Delta |W|^2 formula (error %.0e)" % (name, worst["u2"]), worst["u2"] < 1e-5)
    ok("%s: refined Kato inequality" % name, kato > -1e-6)
    ok("%s: Bochner identity for |DW|^2 (relative error %.0e, size %.1f)" % (name, worst["boch"], size),
       worst["boch"] < 1e-4 * max(1, size))
    ok("%s: bounds in Lemma 2.3" % name, lower > -1e-6)


if __name__ == "__main__":
    s = (2 / 3) ** 0.5
    ang = 0.7
    alpha = [s * (2 / 3) ** 0.5 * np.cos(ang + 2 * np.pi * k / 3) for k in range(3)]  # sum 0, square sum 2/3
    test("torus metric", torus_metric(alpha), [(t, 0.0, 0.0, 0.0) for t in (0.3, 0.5, 0.8)])
    test("Kerr-de Sitter", kerr_de_sitter(0.05, 0.1), [(0.0, 0.4, 0.8, 0.0), (0.0, 0.6, 1.3, 0.0)])
    test("Page metric", page, [(c, 0.0, 1.0, 0.0) for c in (0.4, 1.1, 2.0)])

    # Page metric: integral identities on a closed manifold (W+ has a double lower eigenvalue)
    geo = Geometry(page)

    def scalars(chi):
        x = jnp.array([chi, 0.0, 1.0, 0.0])
        E = jnp.linalg.inv(jnp.linalg.cholesky(geo.g(x))).T
        return jnp.sqrt(0.25 * jnp.sum(frame(geo.weyl_plus(x), E) ** 2)), jnp.sqrt(jnp.linalg.det(geo.g(x))), geo.g(x)[0, 0]

    f = jax.jit(jax.vmap(lambda c: (scalars(c), jax.jacfwd(lambda t: scalars(t)[0] ** (1 / 3))(c))))
    nodes, weights = np.polynomial.legendre.leggauss(60)
    chi = (nodes + 1) * np.pi / 2
    (u, dv, gcc), df = f(jnp.array(chi))
    mu = np.array(weights * dv)
    mu = mu / mu.sum()
    F, u = np.array(u) ** (1 / 3), np.array(u)
    grad = np.array(df) ** 2 / np.array(gcc)
    lhs, rhs = mu @ (grad + 2 * F**2), 6**0.5 / 3 * mu @ F**5
    ok("Page metric: Lemma 2.2 with equality (%.8f, %.8f)" % (lhs, rhs), abs(lhs - rhs) < 1e-6)
    ok("Page metric: Sobolev inequality (2.6)", (mu @ F**4) ** 0.5 <= mu @ (grad / 2 + F**2))
    ok("Page metric: Gursky's inequality, mean of |W+|^2 = %.4f >= 6" % (mu @ u**2), mu @ u**2 >= 6)
    volume = np.sum(weights * np.array(dv)) * np.pi / 2 / np.sin(1.0) * 2 * (2 * np.pi) * (4 * np.pi)
    euler = volume * (2 * (mu @ u**2) + 6) / (8 * np.pi**2)  # |W-| has the same mean as |W+|
    ok("Page metric: Gauss-Bonnet formula gives the Euler characteristic 4 (%.8f)" % euler, abs(euler - 4) < 1e-6)

    print("\n%d of %d tests passed" % (sum(results), len(results)))
    raise SystemExit(0 if all(results) else 1)
