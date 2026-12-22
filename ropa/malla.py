"""Patrones de costura como rejillas de cuadriláteros cosidas entre sí.

Cada prenda es un conjunto de paneles (delantero, espalda, mangas, cuello...).
La malla BAJA son los nudos de esos paneles y es la que se exporta; la ALTA es
la misma rejilla subdividida k veces y es la que se simula.  Como comparten
parametrización, pasar las arrugas finas al mapa de normales es exacto."""
import numpy as np


class Panel:
    def __init__(self, nombre, idx, eu=1., ev=1., **info):
        self.nombre = nombre
        self.idx = np.asarray(idx, np.int32)          # (filas+1, columnas+1) -> vértice bajo
        self.nv, self.nu = self.idx.shape[0] - 1, self.idx.shape[1] - 1
        self.eu = np.broadcast_to(np.asarray(eu, float), (self.nv + 1, self.nu)).copy()   # tela de más, a lo ancho
        self.ev = np.broadcast_to(np.asarray(ev, float), (self.nv, self.nu + 1)).copy()   # tela de más, a lo largo
        self.info = info

    def quads(self):
        i = self.idx
        return np.stack([i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]], -1).reshape(-1, 4)


class Patron:
    def __init__(self):
        self.P, self.paneles = [], []
        self.offset, self.fijo, self.lado, self.zona = [], [], [], []

    def punto(self, p, offset=.03, fijo=0., lado=0, zona=0):
        """lado: +1/-1 obliga a quedarse a la izquierda/derecha del plano central (perneras)."""
        self.P.append(np.asarray(p, float))
        for l, v in ((self.offset, offset), (self.fijo, fijo), (self.lado, lado), (self.zona, zona)):
            l.append(v)
        return len(self.P) - 1

    def panel(self, *a, **k):
        self.paneles.append(Panel(*a, **k))
        return self.paneles[-1]

    def __getitem__(self, n):
        return next(p for p in self.paneles if p.nombre == n)

    def cerrar(self):
        self.P = np.array(self.P)
        self.offset, self.fijo = np.array(self.offset, float), np.array(self.fijo, float)
        self.lado, self.zona = np.array(self.lado, np.int8), np.array(self.zona, np.int32)
        self.Q = np.vstack([p.quads() for p in self.paneles])
        self.qp = np.concatenate([np.full(p.nu * p.nv, k) for k, p in enumerate(self.paneles)])
        return self

    def longitudes(self, P=None):
        """Longitud en reposo de cada arista baja, promediada en las costuras."""
        P = self.P if P is None else P
        ac = {}
        for p in self.paneles:
            i = p.idx
            for a, b, e in ((i[:, :-1], i[:, 1:], p.eu), (i[:-1], i[1:], p.ev)):
                l = np.linalg.norm(P[b] - P[a], axis=-1) * e
                for x, y, z in zip(a.ravel(), b.ravel(), l.ravel()):
                    ac.setdefault((min(x, y), max(x, y)), []).append(z)
        ac = {k: float(np.mean(v)) for k, v in ac.items()}
        for p in self.paneles:
            i = p.idx
            f = np.vectorize(lambda x, y: ac[min(x, y), max(x, y)], otypes=[float])
            p.Lu, p.Lv = f(i[:, :-1], i[:, 1:]), f(i[:-1], i[1:])


def suavizar(P, E, w, n):
    """Suavizado laplaciano de P sobre aristas E, con peso por vértice."""
    g = np.bincount(E.ravel(), minlength=len(P)).astype(float)
    for _ in range(n):
        s = np.zeros_like(P)
        for a in range(P.shape[1]):
            s[:, a] = np.bincount(E[:, 0], P[E[:, 1], a], len(P)) + np.bincount(E[:, 1], P[E[:, 0], a], len(P))
        P = P + w * (s / np.maximum(g, 1)[:, None] - P)
    return P


def aristas_quads(Q):
    e = np.sort(np.vstack([Q[:, [0, 1]], Q[:, [1, 2]], Q[:, [2, 3]], Q[:, [3, 0]]]), 1)
    return np.unique(e, axis=0)


class Alta:
    """Rejilla fina: vértices soldados en las costuras, aristas, diagonales y flexión."""

    def __init__(self, pat, k):
        self.k = k
        n = len(pat.P)
        W, llave = [((i, 1.),) for i in range(n)], {}
        fr = np.arange(k + 1) / k

        def arista(a, b):
            """Vértices finos sobre la arista a→b."""
            c = (min(a, b), max(a, b))
            if c not in llave:
                llave[c] = [len(W) + j for j in range(k - 1)]
                W.extend(((c[0], 1 - t), (c[1], t)) for t in fr[1:-1])
            m = llave[c]
            return [a, *(m if a == c[0] else m[::-1]), b]

        self.rej = []
        for p in pat.paneles:
            G = np.empty((p.nv * k + 1, p.nu * k + 1), np.int32)
            for j in range(p.nv + 1):
                for i in range(p.nu):
                    G[j * k, i * k:(i + 1) * k + 1] = arista(p.idx[j, i], p.idx[j, i + 1])
            for j in range(p.nv):
                for i in range(p.nu + 1):
                    G[j * k:(j + 1) * k + 1, i * k] = arista(p.idx[j, i], p.idx[j + 1, i])
                for i in range(p.nu):
                    a, b, c, d = p.idx[j, i], p.idx[j, i + 1], p.idx[j + 1, i + 1], p.idx[j + 1, i]
                    for y in range(1, k):
                        for x in range(1, k):
                            s, t = fr[x], fr[y]
                            G[j * k + y, i * k + x] = len(W)
                            W.append(((a, (1 - s) * (1 - t)), (b, s * (1 - t)), (c, s * t), (d, (1 - s) * t)))
            self.rej.append(G)
        self.n = len(W)
        from scipy.sparse import csr_matrix
        f = np.repeat(np.arange(self.n), [len(w) for w in W])
        c, v = zip(*[x for w in W for x in w])
        self.M = csr_matrix((v, (f, c)), (self.n, n))
        self._restricciones(pat)
        self.Q = np.vstack([np.stack([G[:-1, :-1], G[:-1, 1:], G[1:, 1:], G[1:, :-1]], -1).reshape(-1, 4) for G in self.rej])
        self.F = np.vstack([self.Q[:, [0, 1, 2]], self.Q[:, [0, 2, 3]]])

    def _restricciones(self, pat):
        k, E, L, D, DL = self.k, [], [], [], []
        t = (np.arange(k) / k)[None, :, None]
        for p, G in zip(pat.paneles, self.rej):
            u = ((1 - t) * p.Lu[:-1, None] + t * p.Lu[1:, None]).reshape(-1, p.nu)
            u = np.repeat(np.vstack([u, p.Lu[-1:]]), k, 1) / k
            tt = (np.arange(k) / k)[None, None, :]
            v = ((1 - tt) * p.Lv[:, :-1, None] + tt * p.Lv[:, 1:, None]).reshape(p.nv, -1)
            v = np.repeat(np.hstack([v, p.Lv[:, -1:]]), k, 0) / k
            p.lu, p.lv = u, v
            for a, b, l in ((G[:, :-1], G[:, 1:], u), (G[:-1], G[1:], v)):
                E.append(np.stack([a, b], -1).reshape(-1, 2))
                L.append(l.ravel())
            d = np.hypot((u[:-1] + u[1:]) / 2, (v[:, :-1] + v[:, 1:]) / 2)
            for a, b in ((G[:-1, :-1], G[1:, 1:]), (G[:-1, 1:], G[1:, :-1])):
                D.append(np.stack([a, b], -1).reshape(-1, 2))
                DL.append(d.ravel())
        E, L = np.sort(np.vstack(E), 1), np.concatenate(L)
        self.E, i = np.unique(E, axis=0, return_index=True)
        self.L = L[i]
        self.D, self.DL = np.vstack(D), np.concatenate(DL)
        # flexión: vecinos opuestos en cada vértice de valencia 4, también a través de costuras
        cara = {}
        for G in self.rej:
            for q in np.stack([G[:-1, :-1], G[:-1, 1:], G[1:, 1:], G[1:, :-1]], -1).reshape(-1, 4).tolist():
                for s in range(4):
                    cara.setdefault(q[s], []).append((q[s - 1], q[(s + 1) % 4]))
        B, BL = [], []
        lon = {(a, b): l for (a, b), l in zip(self.E.tolist(), self.L.tolist())}
        self.borde = np.zeros(self.n, bool)
        cuenta = np.zeros(self.n, int)
        for v, prs in cara.items():
            vec = {}
            for a, b in prs:
                vec.setdefault(a, set()).add(b)
                vec.setdefault(b, set()).add(a)
            cuenta[v] = len(vec)
            if any(len(s) == 1 for s in vec.values()):
                self.borde[v] = True
            nn, listo = list(vec), set()
            for a in nn:
                op = [b for b in nn if b != a and b not in vec[a]]
                if len(op) == 1 and a not in listo and (len(nn) == 4 or (len(nn) == 3 and len(prs) == 2)):
                    B.append((a, op[0]))
                    BL.append(lon[min(a, v), max(a, v)] + lon[min(op[0], v), max(op[0], v)])
                    listo |= {a, op[0]}
        self.B, self.BL = np.array(B, np.int32), np.array(BL)
        # flexión de largo alcance (saltando 4 nudos): da cuerpo a telas gruesas
        B2, B2L = [], []
        for p, G in zip(pat.paneles, self.rej):
            m = max(2, round(self.k * .8))
            for a, b, l in ((G[:, :-m], G[:, m:], p.lu), (G[:-m], G[m:], p.lv)):
                ax = 1 if l is p.lu else 0
                c = np.insert(np.cumsum(l, ax), 0, 0, ax)
                r = c[:, m:] - c[:, :-m] if ax else c[m:] - c[:-m]
                B2.append(np.stack([a, b], -1).reshape(-1, 2))
                B2L.append(r.ravel())
        self.B2, self.B2L = np.vstack(B2).astype(np.int32), np.concatenate(B2L)
