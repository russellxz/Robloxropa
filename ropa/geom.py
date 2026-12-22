"""Utilidades geométricas aceleradas: cercanía, cruces de triángulos y reducción de mallas."""
import heapq

import numba as nb
import numpy as np

from .cuerpo import punto_tri


@nb.njit(parallel=True, fastmath=True, cache=True)
def cercano(P, V, F, gp, gf):
    """Punto más cercano de la malla (V,F) a cada P; solo compara grupos iguales si gp>=0."""
    n = len(P)
    q, cual, dist = np.empty((n, 3)), np.empty(n, np.int32), np.empty(n)
    c = np.empty((len(F), 3))
    r = np.empty(len(F))
    for t in range(len(F)):
        c[t] = (V[F[t, 0]] + V[F[t, 1]] + V[F[t, 2]]) / 3
        r[t] = 0
        for k in range(3):
            r[t] = max(r[t], np.sqrt(((V[F[t, k]] - c[t]) ** 2).sum()))
    # triángulos ordenados por altura: desde la del punto se busca hacia arriba y hacia abajo hasta que ya no puede haber otro más cerca
    o = np.argsort(c[:, 1])
    cx, cy, cz, ro = c[o, 0], c[o, 1], c[o, 2], r[o]
    rm, nt = r.max(), len(F)
    for i in nb.prange(n):
        px, py, pz = P[i, 0], P[i, 1], P[i, 2]
        b, cual[i] = 1e18, -1
        k1 = np.searchsorted(cy, py)
        k0 = k1 - 1
        while True:
            d0 = py - cy[k0] if k0 >= 0 else 1e18
            d1 = cy[k1] - py if k1 < nt else 1e18
            if min(d0, d1) >= min(b + rm, 1e17):
                break
            if d0 <= d1:
                j = k0
                k0 -= 1
            else:
                j = k1
                k1 += 1
            t = o[j]
            if gp[i] >= 0 and gf[t] != gp[i]:
                continue
            if (cx[j] - px) ** 2 + (cy[j] - py) ** 2 + (cz[j] - pz) ** 2 > (b + ro[j]) ** 2 * (1 + 1e-9):
                continue
            x = punto_tri(P[i], V[F[t, 0]], V[F[t, 1]], V[F[t, 2]])
            d = np.sqrt((x[0] - px) ** 2 + (x[1] - py) ** 2 + (x[2] - pz) ** 2)
            if d < b or (d == b and t < cual[i]):      # empates (arista compartida): siempre el de menor número
                b, cual[i] = d, t
                q[i] = x
        dist[i] = b
    return q, cual, dist


@nb.njit(fastmath=True)
def _corta(p, q, a, b, c):
    """¿El segmento pq atraviesa el triángulo abc?"""
    e1, e2, d = b - a, c - a, q - p
    h = np.cross(d, e2)
    det = (e1 * h).sum()
    if abs(det) < 1e-14:
        return False
    s = p - a
    u = (s * h).sum() / det
    if u <= 1e-6 or u >= 1 - 1e-6:
        return False
    k = np.cross(s, e1)
    v = (d * k).sum() / det
    if v <= 1e-6 or u + v >= 1 - 1e-6:
        return False
    t = (e2 * k).sum() / det
    return 1e-6 < t < 1 - 1e-6


@nb.njit(parallel=True, cache=True)
def cruces(V, F):
    """Triángulos que atraviesan a otro de la misma malla (sin contar vecinos)."""
    n = len(F)
    lo, hi = np.empty((n, 3)), np.empty((n, 3))
    for t in range(n):
        for a in range(3):
            x, y, z = V[F[t, 0], a], V[F[t, 1], a], V[F[t, 2], a]
            lo[t, a], hi[t, a] = min(x, y, z), max(x, y, z)
    malo = np.zeros(n, nb.boolean)
    for i in nb.prange(n):
        for j in range(n):
            if j == i or lo[i, 0] > hi[j, 0] or lo[j, 0] > hi[i, 0] or lo[i, 1] > hi[j, 1] or lo[j, 1] > hi[i, 1] or lo[i, 2] > hi[j, 2] or lo[j, 2] > hi[i, 2]:
                continue
            comp = False
            for a in range(3):
                for b in range(3):
                    if F[i, a] == F[j, b]:
                        comp = True
            if comp:
                continue
            for k in range(3):
                if _corta(V[F[i, k]], V[F[i, (k + 1) % 3]], V[F[j, 0]], V[F[j, 1]], V[F[j, 2]]) or \
                   _corta(V[F[j, k]], V[F[j, (k + 1) % 3]], V[F[i, 0]], V[F[i, 1]], V[F[i, 2]]):
                    malo[i] = True
                    break
            if malo[i]:
                break
    return malo


def aristas_borde(F):
    """Aristas dirigidas que solo tiene un triángulo."""
    e = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    n = int(F.max()) + 1
    k = e[:, 0].astype(np.int64) * n + e[:, 1]
    r = e[:, 1].astype(np.int64) * n + e[:, 0]
    return e[~np.isin(k, r)]


def reducir(V, F, objetivo, fijo):
    """Colapsa aristas (error cuádrico) sin tocar los vértices fijos hasta dejar `objetivo` triángulos."""
    V = V.copy()
    F = [tuple(map(int, f)) for f in F]
    vivo = [True] * len(F)
    de = [set() for _ in V]
    Q = np.zeros((len(V), 4, 4))
    for t, f in enumerate(F):
        a, b, c = V[f[0]], V[f[1]], V[f[2]]
        n = np.cross(b - a, c - a)
        ar = np.linalg.norm(n)
        n = n / max(ar, 1e-12)
        p = np.r_[n, -n @ a]
        for v in f:
            de[v].add(t)
            Q[v] += np.outer(p, p) * ar
    ver = [0] * len(V)

    def vecinos(v):
        return {w for t in de[v] for w in F[t]} - {v}

    def coste(a, b):
        q = Q[a] + Q[b]
        ops = [V[a]] if fijo[a] else [V[b]] if fijo[b] else [(V[a] + V[b]) / 2, V[a], V[b]]
        best = min(((np.r_[p, 1] @ q @ np.r_[p, 1]) + 2e-3 * ((V[a] - V[b]) ** 2).sum(), i) for i, p in enumerate(ops))
        return best[0], ops[best[1]]

    cola = []

    def meter(a, b):
        if not (fijo[a] and fijo[b]):
            c, p = coste(a, b)
            heapq.heappush(cola, (float(c), a, b, ver[a], ver[b], tuple(p)))

    for a in range(len(V)):
        for b in vecinos(a):
            if a < b:
                meter(a, b)
    n = len(F)
    while n > objetivo and cola:
        _, a, b, va, vb, p = heapq.heappop(cola)
        if ver[a] != va or ver[b] != vb or not de[a] or not de[b]:
            continue
        com = de[a] & de[b]
        if len(com) != 2 or len(vecinos(a) & vecinos(b)) != 2:
            continue
        p = np.array(p)
        ok = True
        for v, o in ((a, b), (b, a)):
            for t in de[v] - com:
                f = F[t]
                n0 = np.cross(V[f[1]] - V[f[0]], V[f[2]] - V[f[0]])
                g = [p if w == v else V[w] for w in f]
                n1 = np.cross(g[1] - g[0], g[2] - g[0])
                l1 = np.linalg.norm(n1)
                if l1 < 1e-7 or n0 @ n1 < .35 * np.linalg.norm(n0) * l1:
                    ok = False
                    break
            if not ok:
                break
        if not ok:
            continue
        if fijo[b]:
            a, b = b, a
        V[a] = p
        Q[a] += Q[b]
        for t in com:
            vivo[t] = False
            for w in F[t]:
                de[w].discard(t)
        for t in list(de[b]):
            F[t] = tuple(a if w == b else w for w in F[t])
            de[a].add(t)
        de[b] = set()
        n -= 2
        ver[a] += 1
        ver[b] += 1
        for w in vecinos(a):
            meter(min(a, w), max(a, w))
    return V, np.array([f for f, v in zip(F, vivo) if v], np.int32)


def baricentricas(q, T):
    """Coordenadas baricéntricas de los puntos q en sus triángulos T (n×3×3)."""
    a, b, c = T[:, 0], T[:, 1], T[:, 2]
    u, v, w = b - a, c - a, q - a
    uu, uv, vv, wu, wv = (u * u).sum(1), (u * v).sum(1), (v * v).sum(1), (w * u).sum(1), (w * v).sum(1)
    D = np.maximum(uu * vv - uv * uv, 1e-14)
    s, t = (vv * wu - uv * wv) / D, (uu * wv - uv * wu) / D
    r = np.clip(np.stack([1 - s - t, s, t], 1), 0, 1)
    return r / np.maximum(r.sum(1, keepdims=True), 1e-9)
