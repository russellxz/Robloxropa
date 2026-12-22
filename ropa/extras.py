"""Piezas pequeñas cerradas que se cosen sobre la prenda: tirador de cremallera, cordones, botones."""
import numpy as np

from .solido import aplanar


def _marco(d, aprox):
    d = d / np.linalg.norm(d)
    n = aprox - d * (d @ aprox)
    n /= np.linalg.norm(n)
    return d, n, np.cross(d, n)


def tubo(C, r, lados=6, normal=(0, 0, 1)):
    """Tubo cerrado con tapas a lo largo de la curva C."""
    C = np.asarray(C, float)
    n = len(C)
    r = np.broadcast_to(np.asarray(r, float), (n,))
    T = np.gradient(C, axis=0)
    V, nn = [], np.asarray(normal, float)
    a = np.arange(lados) * 2 * np.pi / lados
    for i in range(n):
        _, nn, b = _marco(T[i], nn)
        V.append(C[i] + r[i] * (np.cos(a)[:, None] * nn + np.sin(a)[:, None] * b))
    V = np.vstack(V + [C[:1], C[-1:]])
    F, FU = [], []
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]
    w = 2 * np.pi * r.max()
    uv = [(j / lados * w, s[i]) for i in range(n) for j in range(lados + 1)]
    q = lambda i, j: i * (lados + 1) + j
    for i in range(n - 1):
        for j in range(lados):
            k = (j + 1) % lados
            A, B, D, E = i * lados + j, i * lados + k, (i + 1) * lados + k, (i + 1) * lados + j
            F += [(A, B, D), (A, D, E)]
            FU += [(q(i, j), q(i, j + 1), q(i + 1, j + 1)), (q(i, j), q(i + 1, j + 1), q(i + 1, j))]
    m = len(uv)
    uv += [(w * .5, 0.), (w * .5, s[-1])]
    for j in range(lados):
        k = (j + 1) % lados
        F += [(k, j, n * lados), ((n - 1) * lados + j, (n - 1) * lados + k, n * lados + 1)]
        # las tapas usan un triángulo pequeño dentro del recorte para no tener área nula
        m2 = len(uv)
        uv += [(w * .2, s[-1] * .4), (w * .6, s[-1] * .4), (w * .4, s[-1] * .6)]
        FU += [(m2, m2 + 1, m2 + 2)] * 2
    F = np.array(F, np.int32)
    x = V[F]
    if np.einsum("ij,ij->", x[:, 0], np.cross(x[:, 1], x[:, 2])) < 0:
        F, FU = F[:, ::-1], np.array(FU)[:, ::-1]
    return dict(V=V, F=F, uv=np.array(uv), FU=np.array(FU, np.int32), caja=(w, float(s[-1])))


def caja(cen, ejes, tam, bisel=.25):
    """Bloque cerrado orientado con cantos biselados."""
    tx, ty, tz = np.asarray(tam) / 2
    b = min(tx, ty) * bisel * 2
    P = [(-tx + b, -ty), (tx - b, -ty), (tx, -ty + b), (tx, ty - b), (tx - b, ty), (-tx + b, ty), (-tx, ty - b), (-tx, -ty + b)]
    V = np.array([(x, y, -tz) for x, y in P] + [(x * .86, y * .9, tz) for x, y in P])
    n = len(P)
    F, FU, uv = [], [], [((v[0] + tx) * 1., (v[1] + ty) * 1.) for v in V]
    for i in range(n):
        k = (i + 1) % n
        F += [(i, k, n + k), (i, n + k, n + i)]
        m = len(uv)
        uv += [(.1 * tx, .1 * ty), (.9 * tx, .1 * ty), (.9 * tx, .5 * ty), (.1 * tx, .5 * ty)]
        FU += [(m, m + 1, m + 2), (m, m + 2, m + 3)]
    for i in range(1, n - 1):
        F += [(n, n + i, n + i + 1), (0, i + 1, i)]
        FU += [(n, n + i, n + i + 1), (0, i + 1, i)]
    E = np.array(ejes, float)
    F = np.array(F, np.int32)
    W = V @ E + cen
    if np.linalg.det(E) < 0:
        F, FU = F[:, ::-1], np.array(FU)[:, ::-1]
    return dict(V=W, F=F, uv=np.array(uv), FU=np.array(FU, np.int32), caja=(2 * tx, 2 * ty))


class Sitio:
    """Localiza puntos de la tela simulada por panel y coordenadas en studs."""

    def __init__(self, pat, alta, x):
        from .gl import normales
        self.pat, self.alta, self.x, self.N = pat, alta, x, normales(x, alta.F)

    def __call__(self, panel, xc, yb, desde_arriba=False):
        i = next(k for k, p in enumerate(self.pat.paneles) if p.nombre == panel)
        p, G = self.pat.paneles[i], self.alta.rej[i]
        db = np.insert(np.cumsum(p.lv, 0), 0, 0, 0)
        j = np.abs((db[-1:] - db if desde_arriba else db)[:, G.shape[1] // 2] - yb).argmin()
        dl = np.r_[0, np.cumsum(p.lu[j])]
        k = np.abs(dl - dl[-1] / 2 - xc).argmin()
        v = G[j, k]
        return self.x[v], self.N[v]


def crear(e, pat, alta, x):
    out = []
    S = Sitio(pat, alta, x)
    nombres = [p.nombre for p in pat.paneles]
    if e.get("cierre") == "cremallera" and "delantero" in nombres:
        # baja hasta donde el pecho ya mira al frente: así el tirador cuelga apoyado y no en el aire
        y0 = e.get("tirador", .27)
        while y0 < .7:
            N = np.mean([S("delantero", x_, y0 + d_, True)[1] for d_ in (.02, .06, .10) for x_ in (-.05, 0, .05)], 0)
            if N[2] > .85 * np.linalg.norm(N):
                break
            y0 += .03
        P, _ = S("delantero", 0, y0, True)
        P2, _ = S("delantero", 0, y0 + .12, True)
        y, z, xx = _marco(P - P2, N)
        c = caja(P + z * .008, (np.cross(y, z), y, z), (.052, .062, .030))
        out.append(dict(c, clave="metal", metal=1., rugosidad=.30, ancla=P))
        c = caja(P + z * .022 - y * .075, (np.cross(y, z), y, z), (.034, .115, .013))
        out.append(dict(c, clave="metal", metal=1., rugosidad=.34, ancla=P))
    if e.get("cordones") and "delantero" in nombres:
        for s in (-1, 1):
            C, largo = [], e.get("cordon_largo", .55)
            for t in np.linspace(.02, largo, 7):
                p, n = S("delantero", s * (.15 + .02 * np.sin(t * 9 + s)), t, True)
                C.append(p + n * .022)
            C = np.array(C)
            C[1:-1] = (C[:-2] + 2 * C[1:-1] + C[2:]) / 4
            out.append(dict(tubo(C, .017, 6), clave="cordon", rugosidad=.85, trenzado=True, ancla=C[2]))
            d = C[-1] - C[-2]
            d /= np.linalg.norm(d)
            out.append(dict(tubo([C[-1] - d * .01, C[-1] + d * .035, C[-1] + d * .075], [.021, .022, .019], 6), clave="metal", metal=1., rugosidad=.32, ancla=C[2]))
    return out
