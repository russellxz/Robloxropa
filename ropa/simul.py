"""Simulación de tela (XPBD) sobre el maniquí: estiramiento, cizalla, flexión,
choque con el cuerpo, rozamiento y choque de la tela consigo misma."""
import numba as nb
import numpy as np


@nb.njit(cache=True)
def _colorear(C, n):
    usado = np.zeros((n, 2), np.uint64)
    col = np.empty(len(C), np.int32)
    for i in range(len(C)):
        a, b = C[i]
        for w in range(2):
            u = usado[a, w] | usado[b, w]
            for k in range(64):
                m = np.uint64(1) << np.uint64(k)
                if not (u & m):
                    col[i] = w * 64 + k
                    usado[a, w] |= m
                    usado[b, w] |= m
                    break
            else:
                continue
            break
    return col


@nb.njit(parallel=True, fastmath=True, cache=True)
def _resolver(p, w, C, L, alfa, comp, ini):
    for c in range(len(ini) - 1):
        for i in nb.prange(ini[c], ini[c + 1]):
            a, b = C[i, 0], C[i, 1]
            s = w[a] + w[b]
            if s == 0:
                continue
            dx, dy, dz = p[a, 0] - p[b, 0], p[a, 1] - p[b, 1], p[a, 2] - p[b, 2]
            d = np.sqrt(dx * dx + dy * dy + dz * dz) + 1e-12
            e = d - L[i]
            k = 1. / (s + alfa[i])
            if e < 0:
                k *= comp[i]
            k *= e / d
            p[a, 0] -= w[a] * k * dx
            p[a, 1] -= w[a] * k * dy
            p[a, 2] -= w[a] * k * dz
            p[b, 0] += w[b] * k * dx
            p[b, 1] += w[b] * k * dy
            p[b, 2] += w[b] * k * dz


@nb.njit(fastmath=True, inline="always")
def _campo(D, o, h, x, y, z):
    fx, fy, fz = (x - o[0]) / h, (y - o[1]) / h, (z - o[2]) / h
    i, j, k = int(fx), int(fy), int(fz)
    if fx < 0 or fy < 0 or fz < 0 or i >= D.shape[0] - 1 or j >= D.shape[1] - 1 or k >= D.shape[2] - 1:
        return 9., 0., 1., 0.
    u, v, w = fx - i, fy - j, fz - k
    a, b, c, d = D[i, j, k], D[i, j, k + 1], D[i, j + 1, k], D[i, j + 1, k + 1]
    e, f, g, q = D[i + 1, j, k], D[i + 1, j, k + 1], D[i + 1, j + 1, k], D[i + 1, j + 1, k + 1]
    x0 = (a * (1 - w) + b * w) * (1 - v) + (c * (1 - w) + d * w) * v
    x1 = (e * (1 - w) + f * w) * (1 - v) + (g * (1 - w) + q * w) * v
    y0 = (a * (1 - w) + b * w) * (1 - u) + (e * (1 - w) + f * w) * u
    y1 = (c * (1 - w) + d * w) * (1 - u) + (g * (1 - w) + q * w) * u
    z0 = (a * (1 - v) + c * v) * (1 - u) + (e * (1 - v) + g * v) * u
    z1 = (b * (1 - v) + d * v) * (1 - u) + (f * (1 - v) + q * v) * u
    gx, gy, gz = x1 - x0, y1 - y0, z1 - z0
    m = np.sqrt(gx * gx + gy * gy + gz * gz) + 1e-9
    return x0 * (1 - u) + x1 * u, gx / m, gy / m, gz / m


@nb.njit(parallel=True, fastmath=True, cache=True)
def distancia(D, o, h, P):
    d, g = np.empty(len(P)), np.empty((len(P), 3))
    for i in nb.prange(len(P)):
        d[i], g[i, 0], g[i, 1], g[i, 2] = _campo(D, o, h, P[i, 0], P[i, 1], P[i, 2])
    return d, g


@nb.njit(parallel=True, fastmath=True, cache=True)
def _cuerpo(p, x, off, roce, lado, w, D, o, h, medio=.010):
    for i in nb.prange(len(p)):
        if w[i] == 0:
            continue
        d, gx, gy, gz = _campo(D, o, h, p[i, 0], p[i, 1], p[i, 2])
        q = off[i] - d
        if q > 0:
            q = min(q, .05)
            p[i, 0] += q * gx
            p[i, 1] += q * gy
            p[i, 2] += q * gz
            tx, ty, tz = p[i, 0] - x[i, 0], p[i, 1] - x[i, 1], p[i, 2] - x[i, 2]
            n = tx * gx + ty * gy + tz * gz
            tx, ty, tz = tx - n * gx, ty - n * gy, tz - n * gz
            m = np.sqrt(tx * tx + ty * ty + tz * tz) + 1e-12
            f = min(1., roce[i] * q / m + .02)
            p[i, 0] -= f * tx
            p[i, 1] -= f * ty
            p[i, 2] -= f * tz
        if lado[i] != 0 and p[i, 0] * lado[i] < medio:
            p[i, 0] = medio * lado[i]


@nb.njit(cache=True)
def _celdas(p, r, nh):
    n = len(p)
    h = np.empty(n, np.int64)
    cta = np.zeros(nh + 1, np.int32)
    for i in range(n):
        a, b, c = np.int64(np.floor(p[i, 0] / r)), np.int64(np.floor(p[i, 1] / r)), np.int64(np.floor(p[i, 2] / r))
        h[i] = ((a * 73856093) ^ (b * 19349663) ^ (c * 83492791)) % nh
        cta[h[i] + 1] += 1
    cta = np.cumsum(cta)
    pos, orden = cta.copy(), np.empty(n, np.int32)
    for i in range(n):
        orden[pos[h[i]]] = i
        pos[h[i]] += 1
    return cta, orden


@nb.njit(parallel=True, fastmath=True, cache=True)
def _vecinos(p, p0, r, rr, cta, orden, nh, mx):
    n = len(p)
    V, m = np.empty((n, mx), np.int32), np.zeros(n, np.int32)
    lim = (1.7 * rr) ** 2
    for i in nb.prange(n):
        a, b, c = np.int64(np.floor(p[i, 0] / r)), np.int64(np.floor(p[i, 1] / r)), np.int64(np.floor(p[i, 2] / r))
        for x in range(a - 1, a + 2):
            for y in range(b - 1, b + 2):
                for z in range(c - 1, c + 2):
                    h = ((x * 73856093) ^ (y * 19349663) ^ (z * 83492791)) % nh
                    for q in range(cta[h], cta[h + 1]):
                        j = orden[q]
                        if j == i or m[i] >= mx:
                            continue
                        if (p[i, 0] - p[j, 0]) ** 2 + (p[i, 1] - p[j, 1]) ** 2 + (p[i, 2] - p[j, 2]) ** 2 > r * r:
                            continue
                        if (p0[i, 0] - p0[j, 0]) ** 2 + (p0[i, 1] - p0[j, 1]) ** 2 + (p0[i, 2] - p0[j, 2]) ** 2 < lim:
                            continue
                        dup = False
                        for s in range(m[i]):
                            if V[i, s] == j:
                                dup = True
                        if not dup:
                            V[i, m[i]] = j
                            m[i] += 1
    return V, m


@nb.njit(parallel=True, fastmath=True, cache=True)
def _propia(p, w, V, m, rr):
    d = np.zeros_like(p)
    for i in nb.prange(len(p)):
        c = 0
        for s in range(m[i]):
            j = V[i, s]
            x, y, z = p[i, 0] - p[j, 0], p[i, 1] - p[j, 1], p[i, 2] - p[j, 2]
            q = np.sqrt(x * x + y * y + z * z) + 1e-9
            if q < rr and w[i] > 0:
                f = .5 * (rr - q) / q
                d[i, 0] += f * x
                d[i, 1] += f * y
                d[i, 2] += f * z
                c += 1
        if c > 1:
            d[i] /= c
    for i in nb.prange(len(p)):
        p[i, 0] += d[i, 0]
        p[i, 1] += d[i, 1]
        p[i, 2] += d[i, 2]


@nb.njit(parallel=True, fastmath=True, cache=True)
def _integrar(x, v, p, w, dt, g, freno, presion, N, ancla, fuerza):
    for i in nb.prange(len(x)):
        for a in range(3):
            if w[i] == 0:
                p[i, a] = x[i, a]
                continue
            v[i, a] = v[i, a] * freno + dt * (N[i, a] * presion[i] + (g if a == 1 else 0.))
            p[i, a] = x[i, a] + dt * v[i, a]
            if fuerza[i] > 0:
                p[i, a] += (ancla[i, a] - p[i, a]) * fuerza[i]


@nb.njit(parallel=True, fastmath=True, cache=True)
def _velocidad(x, v, p, dt, vmax):
    for i in nb.prange(len(x)):
        s = 0.
        for a in range(3):
            v[i, a] = (p[i, a] - x[i, a]) / dt
            s += v[i, a] ** 2
        s = np.sqrt(s)
        for a in range(3):
            if s > vmax:
                v[i, a] *= vmax / s
            x[i, a] = p[i, a]


class Tela:
    """rigidez: 0 = seda muy suelta … 1 = tela gruesa que hace pliegues grandes."""

    def __init__(self, alta, x0, cuerpo, offset, fijo, lado, rigidez=.5, roce=.45, grosor=.03,
                 semilla=1, comprension=1., presion=0., vueltas=2, medio=.010):
        self.vueltas = vueltas
        self.a, self.c = alta, cuerpo
        self.x = np.ascontiguousarray(x0, np.float64).copy()
        self.x0 = self.x.copy()
        rng = np.random.default_rng(semilla)
        from .malla import suavizar
        r = suavizar(rng.normal(size=self.x.shape), alta.E, .5, 6)
        self.x += r / r.std() * .0035
        self.v = np.zeros_like(self.x)
        n = len(self.x)
        self.w = np.where(fijo >= 1, 0., 1.)
        self.fuerza = np.where(fijo < 1, fijo, 0.)
        self.ancla = self.x0.copy()
        self.off, self.lado, self.grosor, self.medio = offset.astype(float), lado, grosor, medio
        self.roce = np.full(n, float(roce))
        self.presion = np.broadcast_to(np.asarray(presion, float), (n,)).copy()
        esc = float(np.median(alta.L))
        flex = 10 ** (1.9 - 3.0 * rigidez) * (esc / .02) ** 0
        C = [alta.E, alta.D, alta.B, alta.B2]
        L = [alta.L, alta.DL, alta.BL, alta.B2L]
        A = [np.full(len(alta.E), 0.), np.full(len(alta.D), 2.5), np.full(len(alta.B), flex), np.full(len(alta.B2), flex * .7)]
        K = [np.full(len(alta.E), float(comprension)), np.full(len(alta.D), .6), np.ones(len(alta.B)), np.ones(len(alta.B2))]
        C, L, A, K = np.vstack(C).astype(np.int32), np.concatenate(L), np.concatenate(A), np.concatenate(K)
        col = _colorear(C, n)
        o = np.argsort(col, kind="stable")
        self.C, self.L, self.A, self.K = C[o], L[o], A[o], K[o]
        self.ini = np.r_[0, np.cumsum(np.bincount(col))].astype(np.int64)

    def correr(self, pasos, dt=1 / 600, g=-14., freno=.995, cada=0, aviso=None, propia=True):
        from .gl import normales
        p = self.x.copy()
        B = self.c
        nh = 2 * len(p) + 1
        V = None
        N = np.zeros_like(p)
        for s in range(pasos):
            if s % 8 == 0:
                if self.presion.any():
                    N = normales(self.x, self.a.F)
                if propia:
                    r = self.grosor * 1.5
                    cta, orden = _celdas(self.x, r, nh)
                    V, m = _vecinos(self.x, self.x0, r, self.grosor, cta, orden, nh, 24)
            _integrar(self.x, self.v, p, self.w, dt, g, freno, self.presion, N, self.ancla, self.fuerza)
            for _ in range(self.vueltas):
                _resolver(p, self.w, self.C, self.L, self.A, self.K, self.ini)
            if propia and s % 2 == 0:
                _propia(p, self.w, V, m, self.grosor)
            _cuerpo(p, self.x, self.off, self.roce, self.lado, self.w, B.sdf, B.org, B.PASO, self.medio)
            _velocidad(self.x, self.v, p, dt, 6.)
            if cada and aviso and s % cada == cada - 1:
                aviso(self.x, (s + 1) / pasos)
        if not np.isfinite(self.x).all():
            raise FloatingPointError("La simulación se volvió inestable")
        return self.x
