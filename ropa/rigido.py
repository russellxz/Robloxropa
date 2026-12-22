"""Accesorios rígidos (gorros, mochilas, cadenas…): superficies cerradas, sin huesos ni jaulas."""
import copy

import numpy as np

from . import simul, telas
from .cuerpo import cuerpo
from .gl import normales
from .malla import suavizar
from .solido import empacar, tangentes
from .textura import Lienzo, _aplicar_bolsillo, _estampado, _grafico, _raster, _s, color, componer

# punto de anclaje del cuerpo Classic, sobre la superficie del maniquí
ANCLAS = {"HatAttachment": (0, 2.60, 0), "HairAttachment": (0, 2.60, 0), "FaceFrontAttachment": (0, 2.02, .55), "FaceCenterAttachment": (0, 2.02, 0),
          "NeckAttachment": (0, 1.42, -.03), "BodyFrontAttachment": (0, .75, .42), "BodyBackAttachment": (0, .75, -.34),
          "WaistFrontAttachment": (0, .02, .37), "WaistCenterAttachment": (0, .02, 0), "WaistBackAttachment": (0, .02, -.33)}
CABEZA = np.array([0, 2.03, -.01])


def _dist(P):
    B = cuerpo()
    s = P.shape
    d, g = simul.distancia(B.sdf, B.org, B.PASO, P.reshape(-1, 3))
    return d.reshape(s[:-1]), g.reshape(s)


def rayo(dirs, sep, cen=CABEZA, lejos=1.25):
    """Último punto de cada rayo que está a la distancia pedida del cuerpo."""
    t = np.linspace(.1, lejos, 90)
    d, _ = _dist(cen + dirs[..., None, :] * t[:, None])
    d = d - np.broadcast_to(np.asarray(sep, float), dirs.shape[:-1])[..., None]
    i = np.clip(len(t) - 1 - (d[..., ::-1] < 0).argmax(-1), 0, len(t) - 2)
    a, b = np.take_along_axis(d, i[..., None], -1)[..., 0], np.take_along_axis(d, i[..., None] + 1, -1)[..., 0]
    r = t[i] + (t[1] - t[0]) * np.clip(-a / np.where(np.abs(b - a) < 1e-9, 1, b - a), 0, 1)
    return cen + dirs * r[..., None]


def pegar(C, sep, n=25):
    """Lleva una curva a la distancia indicada de la superficie del cuerpo."""
    C = np.array(C, float)
    for _ in range(n):
        d, g = _dist(C)
        C += g * (sep - d)[..., None] * .7
    return C


def curva(P, n, cerrada=False):
    """Catmull-Rom con puntos repartidos por longitud."""
    P = np.asarray(P, float)
    Q = np.vstack([P[-1:], P, P[:2]]) if cerrada else np.vstack([2 * P[:1] - P[1:2], P, 2 * P[-1:] - P[-2:-1]])
    m = len(P) if cerrada else len(P) - 1
    t = np.linspace(0, m, 60 * m + 1)
    i = np.minimum(t.astype(int), m - 1)
    f = (t - i)[:, None]
    a, b, c, d = Q[i], Q[i + 1], Q[i + 2], Q[i + 3]
    C = .5 * (2 * b + (c - a) * f + (2 * a - 5 * b + 4 * c - d) * f ** 2 + (3 * b - a - 3 * c + d) * f ** 3)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]
    q = np.linspace(0, s[-1], n)
    return np.stack([np.interp(q, s, C[:, k]) for k in range(3)], 1)


class Pieza:
    """Rejilla fina (nv*k+1, nu*k+1, 3) que da la vuelta en u; en v acaba en polos o también da la vuelta."""

    def __init__(self, G, nu, nv, k, aro=False, pinta=None, gemela=None, arruga=0., semilla=1, liso=None, **mat):
        self.nu, self.nv, self.k, self.aro, self.pinta, self.gemela, self.mat = nu, nv, k, aro, pinta, gemela, mat
        G = np.array(G, float)
        G[:, -1] = G[:, 0]
        if aro:
            G[-1] = G[0]
        self.lu = np.linalg.norm(np.diff(G, axis=1), axis=2)
        self.lv = np.linalg.norm(np.diff(G, axis=0), axis=2).mean(1)
        self.ancho, self.alto = float(np.percentile(self.lu.sum(1), 90)), float(self.lv.sum())
        self.X, self.Y = np.meshgrid(np.linspace(0, self.ancho, G.shape[1]), np.r_[0, np.cumsum(self.lv)], indexing="xy")
        if arruga:
            n = self.normal(G)
            x, y = self.X.ravel(), self.Y.ravel()
            w = lambda f, h, s: telas.ruido(x * f + 7, y * h + 7, semilla + s, 3).reshape(self.X.shape) - .5
            r = w(1.6, 3.2, 1) * 1.2 + (1 - np.abs(w(2.2, 5.5, 2)) * 4).clip(0, 1) ** 2 * .6 - .2
            pes = np.minimum(self.X, self.ancho - self.X) / (.12 * self.ancho)   # casa en la unión
            m = np.clip(pes, 0, 1) * (1 if liso is None else liso(self.X, self.Y))
            if not aro:
                m = m * np.clip(np.minimum(self.Y, self.alto - self.Y) / .12, 0, 1)
            G = G + n * (np.maximum(r, -.25) * arruga * m)[..., None]
            G[:, -1] = G[:, 0]
        self.G = G

    def normal(self, G):
        a = np.roll(G[:, :-1], -1, 1) - np.roll(G[:, :-1], 1, 1)
        b = np.gradient(G, axis=0)[:, :-1]
        if self.aro:
            b[0] = b[-1] = G[1, :-1] - G[-2, :-1]
        n = np.cross(a, b)
        l = np.linalg.norm(n, axis=-1, keepdims=True)
        n = n / np.maximum(l, 1e-12)
        if not self.aro:
            for q, r in ((0, 1), (-1, -2)):
                m = n[r].mean(0)
                n[q] = m / max(np.linalg.norm(m), 1e-9)
        n = np.concatenate([n, n[:, :1]], 1)
        cen = G[:, :-1].mean((0, 1)) if not self.aro else G[:, :-1].mean(1, keepdims=True)
        return n if ((G - cen) * n).sum(-1).mean() > 0 else -n

    def malla(self, k):
        """Vértices y triángulos soldados tomando uno de cada k puntos; FU indexa la rejilla sin soldar."""
        G = self.G[::k, ::k]
        nv, nu = G.shape[0] - 1, G.shape[1] - 1
        I = np.arange((nv + 1) * (nu + 1)).reshape(nv + 1, nu + 1)
        w = I.copy()
        w[:, -1] = w[:, 0]
        if self.aro:
            w[-1] = w[0]
        else:
            w[0], w[-1] = w[0, 0], w[-1, 0]
        q = np.stack([I[:-1, :-1], I[:-1, 1:], I[1:, 1:], I[1:, :-1]], -1).reshape(-1, 4)
        T = np.vstack([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
        f = w.ravel()[T]
        T = T[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 2] != f[:, 0])]
        us, inv = np.unique(w, return_inverse=True)
        inv = inv.reshape(w.shape)
        V, F = G.reshape(-1, 3)[us], inv.ravel()[T]
        x = V[F]
        if np.einsum("ij,ij->", x[:, 0], np.cross(x[:, 1], x[:, 2])) < 0:
            F, T = F[:, ::-1], T[:, ::-1]
        return V, F.astype(np.int32), T.astype(np.int32), inv


# -------------------------------------------------------------------- formas
def filas(C, nv, k):
    """Rejilla fina a partir de curvas de control (m, nu*k+1, 3), suavizada a lo largo de v."""
    from scipy.interpolate import PchipInterpolator
    C = np.asarray(C, float)
    s = np.r_[0, np.cumsum(np.maximum(np.linalg.norm(np.diff(C, axis=0), axis=2).mean(1), .004))]
    # reparto: densidad mezcla de longitud y de control, para no perder los cantos
    t = np.interp(np.linspace(0, 1, nv * k + 1), (s / s[-1] + np.linspace(0, 1, len(C))) / 2, s)
    return PchipInterpolator(s, C)(t)


def bloque(cen, tam, nu=16, nv=10, k=5, p=5., ejes=np.eye(3), forma=None, eje_polo=2, **kw):
    """Volumen de cantos redondeados (superelipsoide); los polos caen en el eje indicado."""
    u, v = np.meshgrid(np.linspace(0, 2 * np.pi, nu * k + 1), np.linspace(0, np.pi, nv * k + 1))
    a, b = [i for i in range(3) if i != eje_polo]
    D = np.zeros(u.shape + (3,))
    # la separación de filas se concentra en los cantos
    vv = v - .22 * np.sin(4 * v)
    uu = u - .10 * np.sin(4 * u)
    D[..., a], D[..., b], D[..., eje_polo] = np.cos(uu) * np.sin(vv), np.sin(uu) * np.sin(vv), np.cos(vv)
    r = (np.abs(D) ** p).sum(-1) ** (-1 / p)
    X = D * r[..., None] * np.asarray(tam) / 2
    if forma:
        X = forma(X)
    return Pieza(X @ np.asarray(ejes, float) + cen, nu, nv, k, **kw)


def cinta(C, ancho, alto, nu=6, nv=16, k=4, p=2.5, normal=None, cerrada=False, perfil=None, **kw):
    """Tubo de sección superelíptica (ancho × alto) a lo largo de una curva; sirve para tirantes, aros y varillas."""
    n = nv * k + 1
    if cerrada:
        c = curva(C, n, True)
        T = np.roll(c[:-1], -1, 0) - np.roll(c[:-1], 1, 0)
        T = np.vstack([T, T[:1]])
        e = np.ones(n)
    else:
        q = curva(C, 400)
        L = np.linalg.norm(np.diff(q, axis=0), axis=1).sum()
        r = min(alto / 2 / L, .1)
        t = np.arange(n) / k
        s = np.interp(t, [0, 1, nv - 1, nv], [0, r, 1 - r, 1])
        e = np.where(t < 1, np.sin(np.minimum(t, 1) * np.pi / 2), np.where(t > nv - 1, np.sin(np.clip(nv - t, 0, 1) * np.pi / 2), 1))
        c = np.stack([np.interp(s, np.linspace(0, 1, 400), q[:, i]) for i in range(3)], 1)
        T = np.gradient(curva(C, 400), axis=0)
        T = np.stack([np.interp(s, np.linspace(0, 1, 400), T[:, i]) for i in range(3)], 1)
    T /= np.linalg.norm(T, axis=1, keepdims=True)
    if normal is None:
        N = np.zeros((n, 3))
        N[0] = np.eye(3)[np.abs(T[0]).argmin()]
        for i in range(n):
            q = N[i - 1] if i else N[0]
            N[i] = q - T[i] * (q @ T[i])
            N[i] /= np.linalg.norm(N[i])
    else:
        N = np.asarray(normal(c) if callable(normal) else np.broadcast_to(normal, (n, 3)), float)
        N = N - T * (N * T).sum(1, keepdims=True)
        N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9)
    B = np.cross(T, N)
    a = np.linspace(0, 2 * np.pi, nu * k + 1) + np.pi / max(nu, 1)
    ca, sa = np.cos(a), np.sin(a)
    r = (np.abs(ca) ** p + np.abs(sa) ** p) ** (-1 / p)
    pf = np.ones(n) if perfil is None else perfil(np.linspace(0, 1, n))
    G = c[:, None] + (B[:, None] * (ca * r)[None, :, None] * ancho / 2 + N[:, None] * (sa * r)[None, :, None] * alto / 2) * (e * pf)[:, None, None]
    return Pieza(G, nu, nv, k, aro=cerrada, **kw)


def _casco(nu, k, filas_, nv, **kw):
    """Pieza sobre la cabeza: filas_ = [(elevación en grados, separación, desplazamiento(dir)|None)…] de fuera a dentro."""
    a = np.linspace(0, 2 * np.pi, nu * k + 1)
    C = []
    for f in filas_:
        el = np.radians(f[0] if np.ndim(f[0]) else np.full(len(a), f[0]))
        d = np.stack([np.sin(a) * np.cos(el), np.sin(el), np.cos(a) * np.cos(el)], 1)
        P = rayo(d, f[1])
        if len(f) > 2 and f[2] is not None:
            P = P + f[2](a, d, P)
        C.append(P)
    C = np.array(C)
    for q in (0, -1):
        C[q] = C[q][:-1].mean(0)
    # quita el escalón de la rejilla de distancias
    for _ in range(2):
        C[:, :-1] = (np.roll(C[:, :-1], 1, 1) + 2 * C[:, :-1] + np.roll(C[:, :-1], -1, 1)) / 4
        C[:, -1] = C[:, 0]
    return Pieza(filas(C, nv, k), nu, nv, k, **kw)


# ------------------------------------------------------------------ diseños
def gorro(e):
    c, v, alt = e["colores"], e.get("vuelta", .30), e.get("altura", .30)
    b = e.get("borde", 8)
    fu = lambda y: (lambda a, d, P: np.c_[np.zeros(len(a)), np.full(len(a), y), np.full(len(a), -y * .35)])
    F = [(90, .06, fu(alt)), (80, .06, fu(alt)), (68, .06, fu(alt * .8)), (55, .06, fu(alt * .45)), (42, .055, fu(alt * .15)), (32, .05),
         (b + 19, .05), (b + 17, .10), (b + 12, .115), (b + 5, .115), (b, .10), (b - 1.5, .06), (b, .018), (b + 14, .012), (45, .012), (75, .012), (90, .012)]

    def pinta(L, p):
        L.tela(e["tela"], _estampado(L, e.get("estampado"), color(c["base"])), giro=False)
        y1 = p.fila(6.5 / 16)
        L.surco(L.y - y1, .02, .02)
        m = _s(y1 - .004, y1 + .004, L.y) * (L.v < .72)
        if c.get("vuelta"):
            L.tela(e["tela"], color(c["vuelta"]), m)
        if e.get("etiqueta", True):                  # etiqueta tejida sin texto
            q = np.maximum(np.abs(L.xc) - .085, np.abs(L.y - p.fila(8.6 / 16)) - .045)
            k = _s(.004, -.004, q)
            L.h += k * .012
            L.mezcla(k, color(c.get("etiqueta", "#e8e2d6")))
            L.pespunte(q + .012, L.xc + L.y, color(c["hilo"]))
    out = [_casco(26, 5, F, 26, arruga=e.get("arrugas", .035), semilla=e["semilla"], pinta=pinta, liso=lambda X, Y: np.clip(1.3 - Y / (.62 * Y.max()) * 1.3, 0, 1))]
    if e.get("pompon"):
        top = out[0].G[0, 0]
        def pp(L, p):
            L.tela("lana", color(c.get("pompon", c["base"])))
            L.h += telas.ruido(L.x * 40, L.y * 40, 3, 3) * .05
            L.sombra *= .7 + .5 * telas.ruido(L.x * 26, L.y * 26, 5, 2)
        out.append(bloque(top + [0, .15, 0], (.42, .40, .42), 16, 11, p=2., pinta=pp, arruga=.05, eje_polo=1))
    return out, "HatAttachment", "Hat"


def _gajos(L, p, n, hilo, hasta):
    a = p.ancho / n
    d = np.abs((L.x / a) % 1 - .5) * a
    d = a / 2 - d
    L.surco(np.where(L.y < hasta, d, 9), .009, .014)
    L.pespunte(np.where(L.y < hasta, d - .020, 9), L.y, hilo)


def gorra(e):
    c, alt, b = e["colores"], e.get("altura", .10), e.get("borde", 18)
    fr = lambda y: (lambda a, d, P: np.c_[np.zeros(len(a)), y * (1 + .25 * np.cos(a)), np.zeros(len(a))])
    F = [(90, .035, fr(alt)), (78, .035, fr(alt)), (64, .04, fr(alt * .9)), (50, .045, fr(alt * .6)), (38, .045, fr(alt * .25)), (28, .04), (b, .04),
         (b - 2, .028), (b, .012), (40, .010), (70, .010), (90, .010)]

    def pinta(L, p):
        L.tela(e["tela"], _estampado(L, e.get("estampado"), color(c["base"])))
        y1 = p.fila(7 / 11)
        _gajos(L, p, 6, color(c["hilo"]), y1)
        for z in (.02, .05, .16):
            L.pespunte(np.where(L.y < y1, y1 - z - L.y, 9), L.x, color(c["hilo"]))
        a = p.ancho / 6                                  # ojales de ventilación
        for q in range(6):
            r = np.hypot((L.x - (q + 0) * a - a / 2 * 0 + a * .5) % p.ancho - a * .5 - a * .5, L.y - y1 * .46)
            k = _s(.026, .020, np.abs(r - .0))
            L.h += _s(.030, .024, r) * _s(.010, .016, r) * .014
            L.mezcla(_s(.012, .009, r) * k, np.array([.04, .04, .05]))
        for g in e.get("graficos", []):
            # el centro del panel cae en la nuca (u=.5); se lleva al frente
            xc = L.xc
            L.xc = np.where(L.x < p.ancho / 2, L.x, L.x - p.ancho)
            db = L.db
            L.db = -(L.y - y1 * .60)
            _grafico(L, {"y": 0, **g}, 0)
            L.xc, L.db = xc, db
    copa = _casco(24, 5, F, 17, arruga=e.get("arrugas", .012), semilla=e["semilla"], pinta=pinta)
    top = copa.G[0, 0]
    vis, k, nu, nv = e.get("visera", .52), 5, 8, 16
    t = np.linspace(-1, 1, nv * k + 1)
    ang = np.radians(66) * t
    d = np.stack([np.sin(ang) * np.cos(np.radians(b + 1)), np.full(len(t), np.sin(np.radians(b + 1))), np.cos(ang) * np.cos(np.radians(b + 1))], 1)
    I = rayo(d, .02)
    La = vis * np.sqrt(np.maximum(1 - np.abs(t) ** 2.6, 0))
    a = np.linspace(0, 2 * np.pi, nu * k + 1)
    ra = (np.cos(a) + 1) / 2                             # 0 en la copa, 1 en el borde
    g_ = np.sign(np.sin(a)) * np.abs(np.sin(a)) ** .6 * .022
    G = I[:, None] + np.stack([I[:, None, 0] * .10 * ra * (La / vis)[:, None], np.zeros((len(t), len(a))), La[:, None] * ra], -1)
    cu = e.get("curva_visera", .42)
    G[..., 1] += g_ * np.maximum(1 - np.abs(t) ** 8, 0)[:, None] - cu * (G[..., 0] ** 2) * (.25 + .75 * ra) - .10 * La[:, None] * ra + .10 * cu
    G[0], G[-1] = G[0].mean(0), G[-1].mean(0)

    def pv(L, p):
        L.tela(e["tela"], color(c.get("visera") or c["base"]))
        for q in range(1, 5):                            # pespuntes concéntricos
            L.pespunte((np.cos(L.u / nu * 2 * np.pi) + 1) / 2 * vis - vis * q / 5 - .06, L.y, color(c["hilo"]), (L.v > .8) & (L.v < nv - .8))
    out = [copa, Pieza(G, nu, nv, k, pinta=pv)]
    out.append(bloque(top + [0, .012, 0], (.10, .05, .10), 8, 4, p=2.2, eje_polo=1, pinta=lambda L, p: L.tela(e["tela"], color(c["base"]))))
    return out, "HatAttachment", "Hat"


def pescador(e):
    c, alt, b, w = e["colores"], e.get("altura", .07), e.get("borde", 22), e.get("ala", .40)
    ca = e.get("caida", .55)
    su = lambda y: (lambda a, d, P: np.c_[np.zeros(len(a)), np.full(len(a), y), np.zeros(len(a))])

    def ala(t, h=0.):
        def f(a, d, P):
            r = np.stack([d[:, 0], 0 * a, d[:, 2]], 1)
            r /= np.linalg.norm(r, axis=1, keepdims=True)
            o = 1 + .07 * np.sin(a * 3 + e["semilla"]) + .05 * np.sin(a * 5 + 1)
            return r * (t * w * .8)[..., None] if np.ndim(t) else r * t * w * .82 + np.c_[0 * a, h - t * w * ca * o, 0 * a]
        return f
    F = [(90, .04, su(alt)), (75, .04, su(alt)), (62, .045, su(alt)), (55, .05, su(alt * .7)), (45, .045, su(alt * .3)), (b + 4, .035), (b, .035, ala(.06)), (b, .035, ala(.35)), (b, .035, ala(.7)),
         (b, .035, ala(1.)), (b, .035, ala(1.02, -.022)), (b, .035, ala(.7, -.035)), (b, .03, ala(.3, -.035)), (b, .012), (45, .010), (70, .010), (90, .010)]

    def pinta(L, p):
        L.tela(e["tela"], _estampado(L, e.get("estampado"), color(c["base"])))
        hi, y1, y2 = color(c["hilo"]), p.fila(6 / 16), p.fila(9.5 / 16)
        _gajos(L, p, 4, hi, p.fila(3 / 16))
        L.surco(L.y - p.fila(3 / 16), .010, .014)
        L.pespunte(L.y - p.fila(3 / 16) - .02, L.x, hi)
        L.surco(L.y - y1, .012, .016)
        L.pespunte(y1 - .022 - L.y, L.x, hi)
        for q in range(1, 7):
            L.pespunte(np.where(L.y < y2 + .1, L.y - y1 - (y2 - y1) * q / 7, 9), L.x, hi)
        if c.get("interior"):
            L.tela(e["tela"], color(c["interior"]), _s(y2 + .004, y2 + .012, L.y))
    return [_casco(28, 5, F, 24, arruga=e.get("arrugas", .022), semilla=e["semilla"], pinta=pinta)], "HatAttachment", "Hat"


def _cremallera(L, d, s, c):
    cinta_ = _s(.030, .026, np.abs(d))
    L.h = L.h * (1 - cinta_) - cinta_ * .006
    L.mezcla(cinta_, color(c["cierre"]))
    f = (s / .030 + .5 * (d > 0)) % 1
    di = _s(.015, .012, np.abs(np.abs(d) - .003)) * _s(.33, .25, np.abs(f - .5))
    L.h += di * .014
    L.mezcla(di, color(c["metal"]))
    L.met, L.rug = np.maximum(L.met, di), np.where(di > .5, .32, L.rug)
    L.sombra *= 1 - .4 * np.exp(-((np.abs(d) - .032) / .008) ** 2)
    L.pespunte(np.abs(d) - .050, s, color(c["hilo"]))


def _bolsa(e, cr=None, bols=(), col="base"):
    c = e["colores"]

    def pinta(L, p):
        L.tela(e["tela"], _estampado(L, e.get("estampado"), color(c.get(col) or c["base"])))
        L.h += (telas.ruido(L.x * 3, L.y * 5, 5, 3) - .5) * .02
        P = p.pos(L)
        if cr is not None:
            _cremallera(L, np.where(P[:, 2] * cr[2] > -1e9, P[:, cr[0]] - cr[1], 9), P[:, 0] if cr[0] != 0 else P[:, 1], c)
        for z in bols:
            L.surco(P[:, z[0]] - z[1], .012, .014)
            L.pespunte(P[:, z[0]] - z[1] - .022, P[:, 0], color(c["hilo"]))
    return pinta


def mochila(e):
    c = e["colores"]
    W, Hh, D = e.get("ancho", 1.12), e.get("alto", 1.30), e.get("fondo", .46)
    y0, z0 = e.get("centro_y", .72), -.43 - D / 2

    def gota(X):
        X = X.copy()
        t = X[..., 1] / Hh + .5
        X[..., 0] *= 1 - .10 * t ** 2
        X[..., 2] = np.where(X[..., 2] < 0, X[..., 2] * (1.12 - .30 * t), X[..., 2])
        return X
    out = [bloque((0, y0, z0), (W, Hh, D), 22, 13, p=4.2, forma=gota, arruga=e.get("arrugas", .045), semilla=e["semilla"], eje_polo=2,
                  pinta=_bolsa(e, (1, y0 + Hh * .27, -1), ((1, y0 - Hh * .42),)))]
    ph = Hh * .46
    zf = z0 - D * .53
    out.append(bloque((0, y0 - Hh * .20, zf), (W * .78, ph, .22), 18, 10, p=4., forma=gota, arruga=.03, semilla=e["semilla"] + 3, eje_polo=2,
                      pinta=_bolsa(e, (1, y0 - Hh * .20 + ph * .24, -1), (), "bolsillo")))
    for s in (-1, 1):
        out.append(bloque((s * W * .52, y0 - Hh * .24, z0), (.16, ph * .8, D * .62), 10, 7, p=3.6, arruga=.02, eje_polo=0, pinta=_bolsa(e, None, (), "bolsillo")))
    cor = lambda L, p: (L.tela(e.get("tela_correa", "canale"), color(c.get("correa") or c["base"])),
                        [L.pespunte(np.abs(np.abs(p.pos(L, "sec")) - .042), L.y, color(c["hilo"])) for _ in (0,)])
    # tirantes: por encima del hombro, por delante y bajo la axila hasta la base
    for s in (-1, 1):
        ctl = pegar([(s * .34, 1.32, -.36), (s * .35, 1.44, -.15), (s * .36, 1.45, .12), (s * .37, 1.25, .42), (s * .40, .85, .48), (s * .46, .45, .42)], .055)
        fin = pegar([(s * .60, .22, .22)], .05)
        fin2 = np.array([[s * .60, .16, -.18]])
        C = np.vstack([[(s * .30, y0 + Hh * .40, z0 + D * .40)], ctl, fin, pegar(fin2, .05), [(s * W * .42, y0 - Hh * .36, z0 + D * .30)]])
        out.append(cinta(C, .17, .05, 6, 26, 4, p=3.5, normal=lambda q: _dist(q)[1], pinta=cor))
    out.append(cinta([(-.14, y0 + Hh * .47, z0 + .10), (-.11, y0 + Hh * .60, z0 + .10), (.11, y0 + Hh * .60, z0 + .10), (.14, y0 + Hh * .47, z0 + .10)], .08, .045, 6, 10, 4, normal=(0, 1, .01), pinta=cor))
    met = dict(color=c["metal"], metal=1., rugosidad=.3)
    out.append(bloque((W * .30, y0 + Hh * .27 - .05, z0 - D * .47), (.035, .13, .035), 6, 5, p=3, eje_polo=1, **met))
    out.append(bloque((-W * .22, y0 - Hh * .20 + ph * .24 - .05, zf - .125), (.035, .13, .035), 6, 5, p=3, eje_polo=1, **met))
    return out, "BodyBackAttachment", "Back"


def _cadena_curva(largo, sep):
    P = []
    for a in np.linspace(0, 2 * np.pi, 40, endpoint=False):
        f = max(np.cos(a), 0) ** 1.5
        P.append((.50 * np.sin(a), 1.46 - f * largo, .02 + .42 * np.cos(a)))
    return pegar(P, sep, 12)


def cadena(e):
    c, r = e["colores"], e.get("grosor", .024)
    m = dict(color=c["metal"], metal=1., rugosidad=e.get("rugosidad", .24))
    la = e.get("eslabon", .15)
    P = _cadena_curva(e.get("largo", .42), r * 1.6)
    q = curva(P, 1000, True)
    L = np.linalg.norm(np.diff(q, axis=0), axis=1).sum()
    n = int(min(max(round(L / (la * .70)), 8), 40)) // 2 * 2
    la = L / n / .70
    C = curva(P, n + 1, True)[:-1]
    T = np.roll(C, -1, 0) - np.roll(C, 1, 0)
    T /= np.linalg.norm(T, axis=1, keepdims=True)
    _, N = _dist(C)
    out = []
    a = np.linspace(0, 2 * np.pi, 8, endpoint=False)
    for i in range(n):
        N_ = N[i] - T[i] * (N[i] @ T[i])
        N_ /= np.linalg.norm(N_)
        B = np.cross(T[i], N_)
        g = .5 if i % 2 else -.5                          # eslabones alternados a ±30°
        w, h = B * np.cos(g) + N_ * np.sin(g), None
        el = C[i] + np.cos(a)[:, None] * T[i] * la * .5 + np.sin(a)[:, None] * w * la * .30
        out.append(cinta(el, r * 2, r * 2, 5, 8, 3, p=2., cerrada=True, gemela=0 if i else None, **m))
    if e.get("colgante", "disco"):
        i = C[:, 1].argmin()
        y = C[i] + [0, -.15, .012]
        ej = np.eye(3)
        if e["colgante"] == "rombo":
            out.append(bloque(y, (.20, .28, .06), 8, 6, p=1.25, **m))
        elif e["colgante"] == "barra":
            out.append(bloque(y - [0, .05, 0], (.075, .34, .06), 8, 8, p=5, eje_polo=1, **m))
        else:
            def disco(L, p):
                L.tela("saten", color(c["metal"]))
                L.met[:], L.rug[:] = 1., .26
                q = p.pos(L) - y
                r_ = np.hypot(q[:, 0], q[:, 1])
                L.surco(r_ - .105, .008, .012)
                for t in range(8):                        # rayos de sol
                    w = np.radians(t * 45)
                    L.surco(np.where((r_ > .05) & (r_ < .09) & (q[:, 0] * np.cos(w) + q[:, 1] * np.sin(w) > 0), -q[:, 0] * np.sin(w) + q[:, 1] * np.cos(w), 9), .006, .010)
                L.surco(r_ - .038, .006, .010)
            out.append(bloque(y, (.27, .27, .045), 16, 7, p=2., forma=lambda X: np.stack([X[..., 0], X[..., 1], X[..., 2]], -1), pinta=disco))
    return out, "NeckAttachment", "Neck"


def gafas(e):
    c = e["colores"]
    an, al, sep = e.get("ancho", .40), e.get("alto", .29), e.get("separacion_lentes", .25)
    z, y, g = .615, e.get("centro_y", 2.03), e.get("grosor", .040)
    mar = dict(color=c["base"], metal=e.get("metal", 0.), rugosidad=.28)
    a = np.linspace(0, 2 * np.pi, 16, endpoint=False)
    p = dict(redonda=2., cuadrada=4.5, ovalada=2.4).get(e.get("montura", "cuadrada"), 3.)
    k = (np.abs(np.cos(a)) ** p + np.abs(np.sin(a)) ** p) ** (-1 / p)
    out = []
    fz = lambda x: z - .30 * np.abs(x) ** 2.2                # ligera curva hacia las sienes
    for s in (-1, 1):
        x = s * sep + np.cos(a) * k * an / 2
        out.append(cinta(np.c_[x, y + np.sin(a) * k * al / 2 * (1 + .10 * np.cos(a) * s), fz(x)], g, g * 1.1, 6, 20, 3, p=3, cerrada=True, **mar))
        f = lambda X, s=s: np.stack([X[..., 0], X[..., 1] * (1 + .10 * X[..., 0] / (an / 2) * s), X[..., 2] - .30 * (np.abs(X[..., 0] + s * sep) ** 2.2 - sep ** 2.2)], -1)

        def lente(L, p_):
            t = np.clip((p_.pos(L)[:, 1] - y) / al + .5, 0, 1)[:, None]
            L.col = color(c["lente"]) * (1 - t * .55) + color(c.get("lente2") or c["lente"]) * t * .55
            L.rug[:], L.met[:] = .08, .55
        out.append(bloque((s * sep, y, fz(sep)), (an, al, .022), 14, 5, p=p + 1, forma=f, pinta=lente))
        q = s * (sep + an / 2)
        C = [(q - s * .01, y + al * .22, fz(q)), (s * .585, y + al * .24, z - .16), (s * .605, y + al * .24, .30), (s * .62, y + al * .22, .02), (s * .605, y - .06, -.16)]
        out.append(cinta(C, .05, .028, 6, 12, 3, p=3, normal=(1, 0, 0), **mar))
    q = sep - an / 2
    out.append(cinta([(-q, y + .04, fz(q)), (0, y + .065, z + .012), (q, y + .04, fz(q))], g * .8, g * .8, 6, 7, 3, p=2.5, normal=(0, 1, 0), **mar))
    return out, "FaceFrontAttachment", "Face"


def bufanda(e):
    c, r = e["colores"], e.get("grosor", .30)
    def pinta(L, p):
        L.tela(e["tela"], _estampado(L, e.get("estampado"), color(c["base"])), giro=True)
    a = np.linspace(0, 2 * np.pi, 20, endpoint=False)
    P = np.c_[.56 * np.sin(a), 1.44 - .07 * np.cos(a), .04 + .50 * np.cos(a)]
    pf = lambda t: 1 + .10 * np.sin(t * 2 * np.pi * 3 + 1) + .06 * np.sin(t * 2 * np.pi * 7)
    out = [cinta(P, r * 1.05, r * .72, 12, 30, 4, p=2.2, normal=(0, 1, 0), cerrada=True, arruga=.11, semilla=e["semilla"], perfil=pf, pinta=pinta)]
    for s, largo in ((.17, e.get("largo", .95)), (-.02, e.get("largo", .95) * .72)):
        C = pegar([(s * 1.2, 1.38, .56), (s * 1.15, 1.18, .58), (s, 1.38 - largo * .5, .5), (s * 1.1, 1.38 - largo, .46)], .07 if s < .1 else .11)

        def pc(L, p):
            pinta(L, p)
            f = np.abs((L.x / .035) % 1 - .5)              # flecos marcados en la punta
            m = _s(p.alto - .16, p.alto - .13, L.y)
            L.h += m * (.5 - f) * .05
            L.sombra *= 1 - m * _s(.30, .48, f) * .75
            L.surco(L.y - p.alto + .15, .01, .02)
        out.append(cinta(C, .30, .075, 10, 14, 4, p=3., normal=lambda q: _dist(q)[1], arruga=.05, semilla=e["semilla"] + 7, pinta=pc))
    kn = out[1].G[: out[1].k * 3].mean((0, 1))
    out.append(bloque(kn + [-.06, .01, .02], (.34, .27, .20), 12, 8, p=2.6, arruga=.08, semilla=4, eje_polo=0, pinta=pinta))
    return out, "NeckAttachment", "Neck"


def rinonera(e):
    c = e["colores"]
    a = np.linspace(0, 2 * np.pi, 28, endpoint=False)
    y = e.get("centro_y", .12)
    P = pegar(np.c_[.7 * np.sin(a), y + .05 * np.cos(a) * 0, .5 * np.cos(a)], .05)
    P[:, 1] = y
    cor = lambda L, p: L.tela("canale", color(c.get("correa") or c["base"]), giro=True)
    out = [cinta(P, .13, .045, 6, 36, 4, p=3.5, normal=lambda q: _dist(q)[1], cerrada=True, pinta=cor)]
    W, Hh, D = e.get("ancho", .86), e.get("alto", .46), e.get("fondo", .26)
    z = .42 + D / 2
    def f(X):
        X = X.copy()
        t = X[..., 0] / (W / 2)
        X[..., 1] *= 1 - .18 * t ** 2
        X[..., 1] -= .05 * (1 - t ** 2)
        X[..., 2] -= .16 * t ** 2 * W / 2
        return X
    out.append(bloque((0, y, z), (W, Hh, D), 24, 13, p=3.6, forma=f, arruga=e.get("arrugas", .035), semilla=e["semilla"], pinta=_bolsa(e, (1, y + Hh * .20, 1))))
    out.append(bloque((0, y - Hh * .16, z + D * .47), (W * .62, Hh * .46, .12), 16, 9, p=3.8, forma=lambda X: np.stack([X[..., 0], X[..., 1] - .03 * (1 - (X[..., 0] / (W * .31)) ** 2), X[..., 2] - .10 * (X[..., 0] / .3) ** 2 * .3], -1),
                      arruga=.02, pinta=_bolsa(e, (1, y - Hh * .10, 1), (), "bolsillo")))
    out.append(bloque((W * .25, y + Hh * .20 - .05, z + D * .50), (.032, .12, .032), 6, 5, p=3, eje_polo=1, color=c["metal"], metal=1., rugosidad=.3))
    return out, "WaistFrontAttachment", "Waist"


def libre(e):
    """Construcción por piezas: bloque, tubo, aro… con medidas en studs y coordenadas del maniquí."""
    out = []
    for z in e.get("piezas", []):
        z = dict(z)
        f = z.pop("forma")
        t, col = z.pop("tela", None), z.pop("color", "#8890a0")
        mat = dict(color=col, metal=z.pop("metal", 0.), rugosidad=z.pop("rugosidad", .5))
        if t:
            es, bo, gr, cs = z.pop("estampado", None), z.pop("bolsillos", []), z.pop("graficos", []), z.pop("costuras", [])
            rg, mt = mat["rugosidad"], mat["metal"]

            def pinta(L, p, t=t, col=col, es=es, bo=bo, gr=gr, cs=cs):
                L.tela(t, _estampado(L, es, color(col)))
                for q in cs:                             # costura a una altura (eje v) o en vertical (eje u), en fracción 0..1
                    d = L.y - q["en"] * p.alto if q.get("eje", "v") == "v" else L.x - q["en"] * p.ancho
                    L.surco(d)
                    L.pespunte(d - .02, L.x if q.get("eje", "v") == "v" else L.y, color(e["colores"]["hilo"]))
                for q in bo:
                    _aplicar_bolsillo(L, q, color(e["colores"]["hilo"]), t, color(col), color(e["colores"]["metal"]))
                for q in gr:
                    _grafico(L, q, p.alto / 2)
            mat = dict(pinta=pinta)
        com = {k: z[k] for k in ("nu", "nv", "arruga", "semilla") if k in z}
        if f == "bloque":
            r = np.radians(z.get("rotacion", (0, 0, 0)))
            cx, cy, cz, sx, sy, sz = *np.cos(r), *np.sin(r)
            R = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]]).T @ np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]]).T @ np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]]).T
            out.append(bloque(np.array(z["centro"], float), z["tam"], p=z.get("cuadratura", 4.), ejes=R, eje_polo="xyz".index(z.get("polo", "z")), **com, **mat))
        elif f in ("tubo", "aro"):
            C = np.array(z["puntos"], float)
            if z.get("pegado") is not None:
                C = pegar(C, z["pegado"])
            n = z.get("normal")
            n = (lambda q: _dist(q)[1]) if n == "cuerpo" else n
            w = z.get("ancho", .1)
            out.append(cinta(C, w, z.get("alto", w), p=z.get("cuadratura", 2.), normal=n, cerrada=f == "aro", **com, **mat))
        elif f == "casco":
            fi = [tuple(q[:2]) + ((lambda a, d, P, y=q[2]: np.c_[0 * a, 0 * a + y, 0 * a]) if len(q) > 2 else None,) for q in z["filas"]]
            out.append(_casco(com.pop("nu", 24), 5, fi, com.pop("nv", 18), **com, **mat))
        else:
            raise ValueError(f"Forma desconocida: {f}. Hay: bloque, tubo, aro, casco")
    if not out:
        raise ValueError("El accesorio libre necesita 'piezas'")
    return out, e.get("ancla", "HatAttachment"), e.get("categoria", "Hat")


_COL = dict(base="#39424e", hilo="#c9cdd3", metal="#c4c7cc", cierre="#23252a")
TIPOS = {
    "gorro": dict(f=gorro, tela="canale", colores=dict(base="#8a4b38")),
    "gorra": dict(f=gorra, tela="popelina", colores=dict(base="#2f3b4a")),
    "pescador": dict(f=pescador, tela="mezclilla", colores=dict(base="#7d8a96")),
    "mochila": dict(f=mochila, tela="nailon", colores=dict(base="#3f4a3c")),
    "rinonera": dict(f=rinonera, tela="nailon", colores=dict(base="#2b2d33")),
    "cadena": dict(f=cadena, tela="saten", colores=dict(metal="#d9b45a"), colgante="disco"),
    "gafas": dict(f=gafas, tela="saten", colores=dict(base="#17181b", lente="#20242c", lente2="#6b5a78")),
    "bufanda": dict(f=bufanda, tela="punto", colores=dict(base="#a33d3d")),
    "libre": dict(f=libre, tela="popelina", colores={}, piezas=[]),
}


def especificacion(tipo, cambios=None):
    from .motor import mezclar
    t = TIPOS[tipo]
    e = dict(tipo=tipo, base="rigido", semilla=1, textura=1024, estampado=dict(tipo="liso"), graficos=[], colores=dict(_COL))
    mezclar(e, copy.deepcopy({k: v for k, v in t.items() if k != "f"}))
    return mezclar(e, cambios or {})


# -------------------------------------------------------------------- malla
class Rigido:
    """Une las piezas en una sola malla con su UV; tiene los mismos campos que la malla de tela."""

    def __init__(self, e):
        self.e = e
        self.piezas, self.ancla, self.categoria = TIPOS[e["tipo"]]["f"](e)
        prop = [i for i, p in enumerate(self.piezas) if p.gemela is None]
        cajas = [(self.piezas[i].ancho, self.piezas[i].alto) for i in prop]
        # las piezas metálicas lisas no necesitan tantos píxeles
        cajas = [(max(a, .03), max(b, .03)) for a, b in cajas]
        self.escala, pos = empacar(cajas, 7 / 1024)
        self.caja = {i: (cajas[j], pos[j]) for j, i in enumerate(prop)}
        V, F, UV, FU, N, z = [], [], [], [], [], []
        nv = nu = 0
        for i, p in enumerate(self.piezas):
            v, f, t, _ = p.malla(p.k)
            u = self.uv(p, i)[::p.k, ::p.k].reshape(-1, 2)
            V.append(v), F.append(f + nv), UV.append(u), FU.append(t + nu), N.append(normales(v, f)), z.append(np.full(len(f), i))
            nv, nu = nv + len(v), nu + len(u)
        self.V, self.F, self.UV, self.FU, self.N = (np.vstack(q) for q in (V, F, UV, FU, N))
        self.zona = np.concatenate(z)
        self.FN = self.F
        self.n_cara = len(self.F)

    def uv(self, p, i):
        (w, h), (x, y, g) = self.caja[i if p.gemela is None else p.gemela]
        q = np.stack([p.X / p.ancho * w, p.Y / p.alto * h], -1) * self.escala
        if g:
            q = np.stack([h * self.escala - q[..., 1], q[..., 0]], -1)
        return q + [x, y]

    def esquinas(self):
        ll = np.c_[self.F.ravel(), self.FN.ravel(), self.FU.ravel()]
        u, inv = np.unique(ll, axis=0, return_inverse=True)
        self.de = u[:, 0]
        F = inv.reshape(-1, 3).astype(np.int32)
        V, N, uv = self.V[u[:, 0]], self.N[u[:, 1]], self.UV[u[:, 2]]
        return V, F, N, uv, tangentes(V, F, N, uv)


def _ayudas(p, sel, xyz):
    p.fila = lambda f: float(np.interp(f * (p.nv * p.k), np.arange(len(p.Y)), p.Y[:, 0]))
    def pos(L, que=None):
        return (np.cos(L.u / p.nu * 2 * np.pi) * .085) if que == "sec" else xyz
    p.pos = pos


def hornear(S, cam, tam=1024):
    R = tam * (2 if tam <= 1024 else 1)
    e = S.e
    alt, n0 = [], 0
    for p in S.piezas:
        v, f, _, inv = p.malla(1)
        alt.append((v, f, inv, n0))
        n0 += len(v)
    VA, FA = np.vstack([a[0] for a in alt]), np.vstack([a[1] + a[3] for a in alt])
    NA = normales(VA, FA)
    ao = cam.oclusion(VA, FA, NA, VA + NA * .006, n=90)
    ps, buf = np.full((R, R), -1, np.int16), np.zeros((R, R, 17), np.float32)
    for i, p in enumerate(S.piezas):
        if p.gemela is not None:
            continue
        v, f, inv, o = alt[i]
        nv, nu = p.X.shape[0], p.X.shape[1]
        jj, ii = np.meshgrid(np.arange(nv) / p.k, np.arange(nu) / p.k, indexing="ij")
        g = inv + o
        at = np.concatenate([p.X[..., None], p.Y[..., None], ii[..., None], jj[..., None], p.X[..., None], (p.ancho - p.X)[..., None], p.Y[..., None], (p.alto - p.Y)[..., None],
                             NA[g], ao[g][..., None], np.zeros(g.shape + (2,)), p.G], -1)
        I = np.arange(nv * nu).reshape(nv, nu)
        T = np.vstack([np.stack([I[:-1, :-1], I[:-1, 1:], I[1:, 1:]], -1).reshape(-1, 3), np.stack([I[:-1, :-1], I[1:, 1:], I[1:, :-1]], -1).reshape(-1, 3)])
        _raster(S.uv(p, i).reshape(-1, 2), T, at.reshape(-1, 17).astype(np.float32), R, ps, np.full(len(T), i, np.int16), buf)
    V, F, N, uv, tg = S.esquinas()
    m = np.isin(S.zona, [i for i, p in enumerate(S.piezas) if p.gemela is None])
    tb, pt = np.zeros((R, R, 7), np.float32), np.full((R, R), -1, np.int16)
    _raster(uv, F[m].astype(np.int64), np.c_[N, tg].astype(np.float32), R, pt, np.zeros(m.sum(), np.int16), tb)
    H, col = np.zeros((R, R), np.float32), np.zeros((R, R, 3), np.float32)
    rug, met, som = np.full((R, R), .9, np.float32), np.zeros((R, R), np.float32), np.ones((R, R), np.float32)
    for i, p in enumerate(S.piezas):
        m = ps == i
        if not m.any():
            continue
        a = buf[m]
        L = Lienzo(a, e["semilla"] * 13 + i)
        if p.pinta:
            _ayudas(p, m, a[:, 14:17].astype(float))
            p.pinta(L, p)
        else:
            n = telas.ruido(L.x * 30, L.y * 30, i, 3)
            L.col = color(p.mat["color"]) * (.92 + .16 * n)[:, None]
            L.rug, L.met = np.clip(p.mat.get("rugosidad", .5) + (n - .5) * .12, .04, 1), np.full(len(n), float(p.mat.get("metal", 0.)))
        H[m], col[m], rug[m], met[m], som[m] = L.h, L.col, L.rug, L.met, L.sombra
    return componer(e, R, tam, S.escala, ps, pt, buf[..., :14], tb, H, col, rug, met, som, ps >= 0)
