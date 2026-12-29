"""Circle-invariant Einstein metrics (Ric = 3g) on 4-manifolds, discretised on the 3-dimensional orbit space.

Write g = h + N^2 (d tau + omega)^2, where tau has period 2 pi. After dualising omega to a twist
potential Y, the Einstein metrics are the critical points of

    L = int N R_h + (1/2) N^-3 |dY|^2 - 6 N  +  flux * (Y(n1) - Y(n2)),

and L = 6 int N at a critical point. Here n1, n2 are the two fixed points ("nuts"), where N = 0.
R_h is discretised by angle deficits (Regge calculus), N and Y are piecewise linear.

The mesh lives on S^3 = [0,1] x T^2 with one circle collapsed at each end. It is invariant under a
group Z_p, under x -> -x on the torus, and under a swap of the two ends. All unknowns are orbits of
this group. The orbit space of the 4-manifold is S^3 / (Z_p x {+-1}).
"""
import itertools

import jax
import jax.numpy as jnp
import numpy as np
import scipy.sparse as sp

jax.config.update("jax_enable_x64", True)

V0 = 8 * np.pi**2 / 3  # volume of the round 4-sphere
PAIRS = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
OPPOSITE = [(2, 3), (1, 3), (1, 2), (0, 3), (0, 2), (0, 1)]

# Quadrature for N^-3 on a tetrahedron. The value 0.124 gives the exact radial energy on a
# tetrahedron that touches a nut, where N grows linearly from 0.
BETA = 0.124
POINTS = jnp.full((4, 4), BETA) + jnp.eye(4) * (1 - 4 * BETA)


def gram(l2):
    """Gram determinant and inverse metric in barycentric coordinates from squared edge lengths."""
    g = jnp.array([
        [l2[0], (l2[0] + l2[1] - l2[3]) / 2, (l2[0] + l2[2] - l2[4]) / 2],
        [0, l2[1], (l2[1] + l2[2] - l2[5]) / 2],
        [0, 0, l2[2]]])
    g = g + jnp.triu(g, 1).T
    a, b, c, d, e, f = g[0, 0], g[0, 1], g[0, 2], g[1, 1], g[1, 2], g[2, 2]
    c11, c12, c13 = d * f - e**2, c * e - b * f, b * e - c * d
    c22, c23, c33 = a * f - c**2, b * c - a * e, a * d - b**2
    det = a * c11 + b * c12 + c * c13
    inv = jnp.array([[c11, c12, c13], [c12, c22, c23], [c13, c23, c33]]) / det
    s = -inv.sum(0)
    return det, jnp.block([[jnp.array([[-s.sum()]]), s[None, :]], [s[:, None], inv]])


def lapse(x, nut):
    return jnp.where(nut, 0.0, jnp.exp(jnp.where(nut, 0.0, x[6:10])))


def tet_action(x, nut):
    """Contribution of one tetrahedron; x = (6 log lengths, 4 log N, 4 Y)."""
    length, n, y = jnp.exp(x[:6]), lapse(x, nut), x[10:14]
    det, gi = gram(length**2)
    vol = jnp.sqrt(det) / 6
    curv = 0.0
    for e, (a, b) in enumerate(PAIRS):
        c, d = OPPOSITE[e]
        angle = jnp.arccos(-gi[c, d] / jnp.sqrt(gi[c, c] * gi[d, d]))
        curv -= (n[a] + n[b]) * length[e] * angle
    twist = 0.5 * vol * (y @ gi @ y) * jnp.mean((POINTS @ n) ** -3)
    return curv + twist - 6 * n.mean() * vol


def tet_volume(x, nut):
    det, _ = gram(jnp.exp(2 * x[:6]))
    return jnp.sqrt(det) / 6 * lapse(x, nut).mean(), det


action_v = jax.jit(jax.vmap(tet_action))
grad_v = jax.jit(jax.vmap(jax.grad(tet_action)))
hess_v = jax.jit(jax.vmap(jax.hessian(tet_action)))
volume_v = jax.jit(jax.vmap(tet_volume))


def orbits(n, perms):
    row = np.concatenate([np.arange(n)] * len(perms))
    graph = sp.coo_matrix((np.ones(len(row)), (row, np.concatenate(perms))), shape=(n, n))
    return sp.csgraph.connected_components(graph, False)


class Problem:
    """p, q: the case; M: points per torus circle; K: layers; seg: half the number of layers between the nuts."""

    def __init__(self, p, q, M, K, seg):
        assert M % 2 == 0 and M % p == 0 and (M // p) % 2 == 0 and K % 2 == 0
        self.p, self.q, self.M, self.K, self.seg = p, q, M, K, seg
        self.tot = tot = M * M * (K + 1)

        def vid(i, j, k):
            i, j = i % M, j % M
            i, j = np.where(k == 0, 0, i), np.where(k == K, 0, j)
            return i * M * (K + 1) + j * (K + 1) + k

        # tetrahedra: barycentric subdivision of cubes of side 2
        odd = np.arange(1, M, 2)
        centre = np.stack([a.ravel() for a in np.meshgrid(odd, odd, np.arange(1, K, 2), indexing="ij")])
        tets = []
        for axes in itertools.permutations(range(3)):
            for signs in itertools.product((1, -1), repeat=3):
                c, chain = centre, [vid(*centre)]
                for ax in axes:
                    c = c.copy()
                    c[ax] += signs[ax]
                    chain.append(vid(*c))
                tets.append(np.stack(chain, 1))
        T = np.concatenate(tets)
        T = T[(np.diff(np.sort(T, 1), axis=1) > 0).all(1)]  # drop collapsed ones

        ijk = [a.ravel() for a in np.meshgrid(range(M), range(M), range(K + 1), indexing="ij")]
        self.coords = ijk

        def perm(f):
            P = np.arange(tot)
            P[vid(*ijk)] = vid(*f(*ijk))
            return P

        gens = [(perm(lambda i, j, k: (-i, -j, k)), 1)]
        if p > 1:
            gens.append((perm(lambda i, j, k: (i + M // p, j + q * M // p, k)), 1))
        # the swap reverses the sign of Y
        if (q * q - 1) % p == 0:
            gens.append((perm(lambda i, j, k: (j, i, K - k)), -1))
        elif (q * q + 1) % p == 0:
            gens.append((perm(lambda i, j, k: (-j, i, K - k)), -1))
        else:
            raise ValueError("q^2 must be 1 or -1 modulo p")
        perms = [P for P, _ in gens]

        # edges
        E = np.sort(np.concatenate([T[:, list(e)] for e in PAIRS]), 1)
        keys, inv = np.unique(E[:, 0] * tot + E[:, 1], return_inverse=True)
        tet_edges = inv.reshape(6, -1).T
        ea, eb = keys // tot, keys % tot

        def edge_index(a, b):
            k = np.minimum(a, b) * tot + np.maximum(a, b)
            z = np.searchsorted(keys, k)
            assert np.all(keys[z] == k)
            return z

        self.nE, eo = orbits(len(keys), [edge_index(P[ea], P[eb]) for P in perms])
        self.nP, po = orbits(tot, perms)

        # sign of Y on each point of an orbit (0 if the symmetry forces Y = 0)
        _, dbl = orbits(2 * tot, [
            np.concatenate([P + (0 if s > 0 else tot), P + (tot if s > 0 else 0)]) for P, s in gens])
        first = np.full(self.nP, -1)
        order = np.arange(tot)[::-1]
        first[po[order]] = order
        sign = np.where(dbl[:tot] == dbl[first[po]], 1.0, -1.0)
        sign[dbl[:tot] == dbl[tot:]] = 0

        point = lambda k: int(vid(np.array([0]), np.array([0]), np.array([k]))[0])
        self.n1, self.n2 = point(K // 2 - seg), point(K // 2 + seg)
        self.nut = np.isin(po, [po[self.n1], po[self.n2]])

        # cone angles in the cover: 4 pi between the nuts, 2 pi elsewhere
        theta = np.full(len(keys), 2 * np.pi)
        for k in range(K // 2 - seg, K // 2 + seg):
            theta[eo == eo[edge_index(point(k), point(k + 1))]] = 4 * np.pi

        self.theta, self.ea, self.eb, self.eo, self.po, self.sign = theta, ea, eb, eo, po, sign
        nE, nP = self.nE, self.nP
        self.nx = nE + 2 * nP
        idx = np.concatenate([eo[tet_edges], nE + po[T], nE + nP + po[T]], 1)
        sg = np.concatenate([np.ones((len(T), 10)), sign[T]], 1)

        # one tetrahedron per orbit, with multiplicity
        view = lambda t: np.ascontiguousarray(np.sort(t, 1)).view([("", T.dtype)] * 4).ravel()
        tv = view(T)
        o = np.argsort(tv)
        images = []
        for P in perms:
            z = np.searchsorted(tv[o], view(P[T]))
            assert np.all(tv[o][z] == view(P[T]))
            images.append(o[z])
        _, to = orbits(len(T), images)
        _, rep = np.unique(to, return_index=True)
        self.weight = np.bincount(to).astype(float)
        self.idx, self.sg, self.tet_nut = idx[rep], sg[rep], self.nut[T][rep]

        free = np.zeros(self.nx, bool)
        free[:nE] = True
        used = np.unique(po[np.unique(T)])
        free[nE + used] = True
        free[nE + np.unique(po[self.nut])] = False
        has_y = np.zeros(nP)
        np.maximum.at(has_y, po, np.abs(sign))
        free[nE + nP + used] = has_y[used] > 0
        self.free = np.where(free)[0]

        self.eN = (nE + po[ea], nE + po[eb])
        self.eMask = (~self.nut[ea]).astype(float), (~self.nut[eb]).astype(float)
        self.flux = np.zeros(self.nx)
        for pt, s in ((self.n1, 1), (self.n2, -1)):
            self.flux[nE + nP + po[pt]] += 2 * np.pi * p * s * sign[pt]
        self.norm = 2 * np.pi / (2 * p)

    def local(self, x):
        return x[self.idx] * self.sg

    def _edge_terms(self, x):
        n, length = np.exp(x), np.exp(x[self.eo])
        return (n[self.eN[0]] * self.eMask[0] * length * self.theta,
                n[self.eN[1]] * self.eMask[1] * length * self.theta)

    def L(self, x):
        A, B = self._edge_terms(x)
        return float(self.weight @ np.array(action_v(self.local(x), self.tet_nut)) + (A + B).sum() + self.flux @ x)

    def grad(self, x):
        A, B = self._edge_terms(x)
        g = self.flux.copy()
        np.add.at(g, self.eo, A + B)
        np.add.at(g, self.eN[0], A)
        np.add.at(g, self.eN[1], B)
        np.add.at(g, self.idx, np.array(grad_v(self.local(x), self.tet_nut)) * self.sg * self.weight[:, None])
        return g

    def hess(self, x):
        A, B = self._edge_terms(x)
        e, (n0, n1) = self.eo, self.eN
        parts = [(e, e, A + B), (n0, n0, A), (n1, n1, B), (e, n0, A), (n0, e, A), (e, n1, B), (n1, e, B)]
        H = np.array(hess_v(self.local(x), self.tet_nut))
        H = H * self.sg[:, :, None] * self.sg[:, None, :] * self.weight[:, None, None]
        parts.append((np.repeat(self.idx, 14, 1).ravel(), np.tile(self.idx, (1, 14)).ravel(), H.ravel()))
        r, c, v = (np.concatenate(z) for z in zip(*parts))
        return sp.csr_matrix((v, (r, c)), shape=(self.nx, self.nx))[self.free][:, self.free]

    def ok(self, x):
        """All tetrahedra are non-degenerate."""
        _, det = volume_v(self.local(x), self.tet_nut)
        return bool(np.all(np.array(det) > 0) and np.all(np.isfinite(np.array(action_v(self.local(x), self.tet_nut)))))

    def volume(self, x):
        """Volume of the 4-manifold divided by the volume of the round sphere."""
        return self.norm * float(self.weight @ np.array(volume_v(self.local(x), self.tet_nut)[0])) / V0

    def volume_from_action(self, x):
        """L/6, which equals the volume at a critical point and is less sensitive to errors of x."""
        return self.L(x) / 6 * self.norm / V0
