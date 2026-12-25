"""Hornea las texturas: color, normales (OpenGL), rugosidad y metal."""
import numba as nb
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter

from . import calibra, dibujos, telas, zonas
from .gl import normales
from .malla import suavizar


@nb.njit(parallel=True, fastmath=True, cache=True)
def _raster(uv, F, A, R, S, sello, buf):
    """Dibuja triángulos en UV interpolando atributos (por franjas, sin carreras)."""
    nt, nb_ = A.shape[1], 24
    alto = R // nb_ + 1
    for b in nb.prange(nb_):
        y0b, y1b = b * alto, min(R, (b + 1) * alto)
        for t in range(len(F)):
            i, j, k = F[t]
            ax, ay, bx, by, cx, cy = uv[i, 0] * R - .5, uv[i, 1] * R - .5, uv[j, 0] * R - .5, uv[j, 1] * R - .5, uv[k, 0] * R - .5, uv[k, 1] * R - .5
            lo, hi = max(y0b, int(np.floor(min(ay, by, cy)))), min(y1b - 1, int(np.ceil(max(ay, by, cy))))
            if lo > hi:
                continue
            d = (bx - ax) * (cy - ay) - (cx - ax) * (by - ay)
            if abs(d) < 1e-12:
                continue
            x0, x1 = max(0, int(np.floor(min(ax, bx, cx)))), min(R - 1, int(np.ceil(max(ax, bx, cx))))
            for y in range(lo, hi + 1):
                for x in range(x0, x1 + 1):
                    v = ((x - ax) * (cy - ay) - (cx - ax) * (y - ay)) / d
                    w = ((bx - ax) * (y - ay) - (x - ax) * (by - ay)) / d
                    if v >= -1e-3 and w >= -1e-3 and v + w <= 1.001:
                        u = 1 - v - w
                        S[y, x] = sello[t]
                        for a in range(nt):
                            buf[y, x, a] = u * A[i, a] + v * A[j, a] + w * A[k, a]


def color(c):
    """'#rrggbb' o [r,g,b] → 0..1"""
    if isinstance(c, str):
        c = c.lstrip("#")
        return np.array([int(c[i:i + 2], 16) for i in (0, 2, 4)]) / 255.
    c = np.asarray(c, float)
    return c / 255. if c.max() > 1 else c


def _s(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def _poli(px, py, P):
    """Distancia con signo a un polígono (negativa dentro)."""
    P = np.asarray(P, float)
    d = np.full(px.shape, 1e9)
    s = np.ones(px.shape)
    for i in range(len(P)):
        a, b = P[i], P[i - 1]
        e, wx, wy = b - a, px - a[0], py - a[1]
        t = np.clip((wx * e[0] + wy * e[1]) / (e @ e), 0, 1)
        d = np.minimum(d, (wx - e[0] * t) ** 2 + (wy - e[1] * t) ** 2)
        c = np.stack([py >= a[1], py < b[1], e[0] * wy > e[1] * wx])
        s = np.where(c.all(0) | (~c).all(0), -s, s)
    return s * np.sqrt(d)


class Lienzo:
    """Capa de trabajo de un panel: coordenadas de tela de sus texeles y lo que se va pintando."""

    def __init__(self, a, semilla):
        # xc: distancia al centro · yb: altura desde el borde inferior · d*: distancia a cada borde
        self.x, self.y, self.u, self.v, self.dl, self.dr, self.db, self.dt = (a[:, i].astype(np.float64) for i in range(8))
        self.xc = (self.dl - self.dr) / 2
        n = len(self.x)
        self.h, self.sombra = np.zeros(n), np.ones(n)
        self.col, self.rug, self.met = np.ones((n, 3)), np.full(n, .9), np.zeros(n)
        self.s = semilla
        self.t = self.db / np.maximum(self.db + self.dt, 1e-9)           # altura de 0 a 1
        self.vf, self.vb, self.vt, self.nf, self.nb, self.vc = a[:, 16:22].astype(np.float64).T      # sitio en la vista del avatar (calibra.py)
        self.cara = a[:, 14].astype(np.float64), a[:, 15].astype(np.float64)       # distancia al centro de delante y de detrás

    def mezcla(self, m, c):
        m = np.clip(m, 0, 1)[:, None]
        self.col = self.col * (1 - m) + c * m

    def tela(self, nombre, c, m=None, giro=False, fuerza=1.):
        x, y = (self.y, self.x) if giro else (self.x, self.y)
        h, k, r = telas.TELAS[nombre](x + 50, y + 50, self.s)
        m = np.ones(len(x)) if m is None else np.clip(m, 0, 1)
        self.trama = k
        self.h = self.h * (1 - m) + h * m * fuerza
        q = np.asarray(c) if np.ndim(c) == 2 else np.broadcast_to(c, (len(x), 3))
        k = np.clip(k, .15, 1.45)[:, None]
        q = q * k + np.maximum(k - 1, 0) * .25
        if nombre == "mezclilla":                     # la trama blanca asoma entre el índigo
            q = q + np.maximum(k - 1.02, 0) * (np.array([.86, .88, .90]) - q) * 1.5
        if nombre == "vaquero":
            q = q + np.maximum(k - .96, 0) * (np.asarray(c) * 1.5 + .16 - q) * 1.6
        self.mezcla(m, q)
        self.rug = self.rug * (1 - m) + r * m

    def surco(self, d, ancho=.012, fondo=.012, m=1.):
        g = np.exp(-(d / ancho) ** 2) * m
        self.h -= g * fondo
        self.sombra *= 1 - .38 * g

    def pespunte(self, d, s, c, m=1., paso=.040, r=.0052):
        """Puntadas a distancia 0 de d, avanzando a lo largo de s."""
        f = (s / paso) % 1 - .5
        largo = np.maximum(np.abs(f) - .27, 0) * paso
        q = np.sqrt(d ** 2 + largo ** 2)
        k = _s(r * 1.35, r * .55, q) * m
        self.h -= np.exp(-(d / .012) ** 2) * .0045 * m
        self.h += k * .0065
        self.sombra *= 1 - .22 * np.exp(-(d / .010) ** 2) * m * (1 - k)
        self.mezcla(k, c)
        self.rug = np.where(k > .5, .72, self.rug)

    def fruncido(self, d, s, m=1., f=.0045):
        """Pequeños tirones de la tela junto a una costura."""
        n = telas.ruido(s / .055, d / .16, self.s + 31, 2) - .5
        self.h += n * np.exp(-np.maximum(d, 0) / .055) * f * 2 * m


def _aplicar_bolsillo(L, b, hilo, tela, base, metal):
    t = b["tipo"]
    x, y = L.xc - b.get("x", 0), L.db - b.get("y", .3)
    a, h = b.get("ancho", .5), b.get("alto", .4)
    esp = b.get("simetrico", False)
    lados = (1, -1) if esp else (1,)
    x0 = L.xc
    if b.get("desde_frente"):
        x0 = L.cara[0]
        y = b["y"] - L.dt
    for s in lados:
        x = x0 * s - b.get("x", 0)
        if t == "canguro":
            P = [(-a, 0), (a, 0), (a, h * .38), (a * .62, h), (-a * .62, h), (-a, h * .38)]
        elif t in ("parche", "cargo"):
            P = [(-a / 2, h * .08), (-a / 2 + .04, 0), (a / 2 - .04, 0), (a / 2, h * .08), (a / 2, h), (-a / 2, h)]
        elif t == "trasero":
            P = [(-a / 2, h * .22), (0, 0), (a / 2, h * .22), (a / 2 + .015, h), (-a / 2 - .015, h)]
        else:
            P = None
        if t == "monedero":                  # bolsillito de los vaqueros, dentro de la boca
            px, py = (L.dl if s > 0 else L.dr) - b.get("x", .10), L.dt - b.get("bajada", .16)
            d = np.maximum(np.abs(px - a / 2) - a / 2, np.abs(py - h / 2) - h / 2)
            m = _s(.003, -.005, d) * (np.hypot((px + b.get("x", .10)) / b.get("boca_a", .36), (py + .06) / b.get("boca_h", .24)) < 1)
            L.h += m * .008
            L.surco(np.where(np.abs(py - h / 2) < h / 2 + .01, d, 9), .008, .008, m > 0)
            for q in (.014, .030):
                L.pespunte(np.where(m > .5, d + q, 9), px + py, hilo)
            continue
        if t == "ribete":                    # bolsillo cortado en diagonal con vivo
            an = np.radians(b.get("angulo", 68))
            u, w = x * np.cos(an) + y * np.sin(an), -x * np.sin(an) + y * np.cos(an)
            d = np.maximum(np.abs(u) - h / 2, np.abs(w) - .042)
            L.h += _s(.004, -.006, d) * .013
            if b.get("color"):
                L.mezcla(_s(.004, -.006, d), color(b["color"]))
            L.surco(d, .010, .010)
            if b.get("color"):
                L.mezcla(_s(.003, -.003, d), color(b["color"]))
            if b.get("cremallera"):
                k = _s(.012, .009, np.abs(w)) * _s(h / 2 - .008, h / 2 - .014, np.abs(u))
                k2 = k * (.45 + .55 * (((u / .022) % 1) < .55))
                L.mezcla(k, metal * (.45 + .55 * k2[:, None]))
                L.h += k2 * .010
                L.met, L.rug = np.maximum(L.met, k), np.where(k > .5, .3, L.rug)
                ti = _s(.004, -.004, np.maximum(np.abs(u - h / 2 + .030) - .030, np.abs(w) - .016))
                L.mezcla(ti, metal)
                L.h += ti * .014
                L.met, L.rug = np.maximum(L.met, ti), np.where(ti > .5, .28, L.rug)
            else:
                L.surco(np.where(np.abs(u) < h / 2 - .02, w, 9), .007, .016)
            L.pespunte(d - .016, np.where(np.abs(w) > .04, u, w), hilo, d < .04)
            continue
        if t == "vaquero":                   # boca curva: del borde de la pretina a la costura lateral
            px, py = (L.dl if s > 0 else L.dr), L.dt - b.get("bajada", .10)
            d = (np.hypot(px / a, py / h) - 1) * min(a, h)
            m = (px < a * 1.3) & (py > 0) & (py < h * 1.3)
            L.surco(np.where(m, d, 9), .010, .013)
            for q in (.022, .048):
                L.pespunte(np.where(m, d - q, 9), np.arctan2(py, px) * (a + h) / 2, hilo)
            continue
        d = _poli(x, y, P)
        dentro = _s(.003, -.005, d)
        if t == "trasero" and b.get("bordado"):
            barras = dibujos.triangulo_rayas()
            tinta = dibujos.poner(barras, .5 + x / (a * .66), (y / h - .20) / .54)[:, 3]
            L.mezcla(tinta, color(b["bordado"]))
            L.h += tinta * (.008 + .002 * np.sin((x+y)*540))
        L.h += dentro * .012
        L.sombra *= 1 - .42 * np.exp(-np.maximum(d, 0) / .018) * (d > 0)
        c = b.get("color")
        if c:
            L.tela(tela, color(c), dentro)
            L.h += dentro * .012
        boca = (y > h - .006)
        s_ = np.where(np.abs(np.gradient(d)) > 0, x + y, x + y)
        L.pespunte(d + .016, s_, hilo, ~boca)
        if b.get("doble", True):
            L.pespunte(d + .040, s_, hilo, ~boca)
        if t == "canguro":
            incl = _s(.0, .02, y - h * .40) * dentro
            L.surco(np.where(incl > .5, d, 9), .012, .014)
        if t in ("parche", "cargo", "trasero"):
            L.surco(np.where(dentro > .5, y - h + .070, 9), .006, .006)
            L.pespunte(np.where(dentro > .5, y - h + .058, 9), x, hilo)
        if t == "cargo":
            fl = _poli(x, y, [(-a / 2 - .012, h + .03), (a / 2 + .012, h + .03), (a / 2 + .012, h - .13), (0, h - .17), (-a / 2 - .012, h - .13)])
            q = _s(.003, -.005, fl)
            if b.get("tapa"):
                L.tela(tela, color(b["tapa"]), q)
            L.h += q * .014
            L.sombra *= 1 - .45 * np.exp(-np.maximum(fl, 0) / .016) * (fl > 0)
            L.pespunte(fl + .016, x + y, hilo)
            bo = np.hypot(np.abs(x) - b.get("separacion", 0.), y - h + .11) - .026
            L.h += _s(.004, -.004, bo) * .012
            L.mezcla(_s(.003, -.003, bo), metal)
            L.met = np.where(bo < 0, 1, L.met)
            L.rug = np.where(bo < 0, .35, L.rug)


def _grafico(L, g, alto):
    """Dibujos propios, sin marcas: formas geométricas y paisajes abstractos."""
    if g["tipo"] in dibujos.FIGURAS or g["tipo"] == "imagen":
        return _dibujo(L, g)
    x, y = (L.xc - g.get("x", 0)) / g["tam"], (L.db - g.get("y", alto)) / g["tam"]
    C = [color(c) for c in g["colores"]]
    c = lambda i: C[i % len(C)]
    n = telas.ruido(L.x * 38 + 9, L.y * 38 + 9, 77, 3)
    gas = _s(.16, .30, n) if g.get("gastado", True) else np.ones(len(x))
    pon = lambda d, k: L.mezcla(_s(.008, -.008, d) * gas * .97, k)
    t = g["tipo"]
    r = np.hypot(x, y)
    if t == "ocaso":
        for i in range(7):
            f0 = -1 + 2 * (i / 7) ** 1.0
            q = np.maximum(r - 1, -np.minimum(y - f0 - .03 * (7 - i) * .35, f0 + 2 / 7 - y))
            pon(q, c(0) * (i / 6) + c(1) * (1 - i / 6))
        m = y + .50 - .34 * np.abs(((x * 1.25 + .2) % 1) - .5) * 2 + .10 * np.sin(x * 9)
        pon(np.maximum(m, r - 1), c(2))
    elif t == "ondas":
        for i in range(9):
            y0 = -.9 + i * .225
            w = y - y0 - .16 * np.sin(x * 3.4 + i * .75) * np.exp(-x * x * .7)
            pon(np.maximum(np.abs(w) - .045 * (1 + .6 * np.sin(i * 1.3)), np.abs(x) - 1.15 + .06 * i), c(i))
    elif t == "orbita":
        pon(r - .36, c(0))
        for i, (k, e) in enumerate(((.62, .20), (.86, .28), (1.1, .36))):
            an = .5 + i * 1.05
            u, w = x * np.cos(an) + y * np.sin(an), -x * np.sin(an) + y * np.cos(an)
            pon((np.abs(np.hypot(u / k, w / e) - 1) * e - .022), c(1 + i))
            pon(np.hypot(u - k * .8, w - e * .6) - .075, c(2 + i))
    elif t == "flor":
        an = np.arctan2(y, x)
        for i, k in enumerate((1., .72, .42)):
            pon(r - k * (.62 + .38 * np.abs(np.cos(an * 3 + i * .52)) ** .6), c(i))
        pon(r - .17, c(3))
    elif t == "bloques":
        for i, (a, b, w, h, q) in enumerate(((-.55, .35, .42, .55, .3), (.45, .48, .5, .40, -.2), (.1, -.42, .75, .32, .12), (-.62, -.55, .26, .26, .8))):
            u, v = (x - a) * np.cos(q) + (y - b) * np.sin(q), -(x - a) * np.sin(q) + (y - b) * np.cos(q)
            pon(np.maximum(np.abs(u) - w, np.abs(v) - h), c(i))


def _dibujo(L, g):
    """Figura o imagen colocada sobre la tela.  cara: frente, detras o panel (centro del panel); y en studs desde abajo o yt de 0 a 1."""
    R = dibujos.figura(g)
    alto_t = float(np.median(L.db + L.dt))
    X = L.xc * getattr(L, "signo", 1) if g.get("cara", "panel") == "panel" else L.cara[g["cara"] == "detras"]
    x = X - g.get("x", 0.)
    y = (L.t - g["yt"]) * alto_t if "yt" in g else L.db - g.get("y", alto_t * .5)
    if g.get("vista"):                                   # x, y, ancho y alto en fracciones del alto de la prenda, tal como se ve puesta
        x, y = (L.vb if g.get("cara") == "detras" else L.vf) - g.get("x", 0.), L.vt - g["y"]
    an = np.radians(g.get("angulo", 0.))
    x, y = x * np.cos(an) + y * np.sin(an), -x * np.sin(an) + y * np.cos(an)
    a = g["ancho"]
    h = g["altot"] * alto_t if "altot" in g else g.get("alto") or a * R.shape[0] / R.shape[1]
    u, v = x / a + .5, y / h + (0. if g.get("apoyo") == "base" else .5)
    q = dibujos.poner(R, 1 - u if g.get("espejo") else u, v)
    m = q[:, 3] * g.get("opacidad", 1.)
    if g.get("vista"):                                   # rodea el costado un poco, sin salir por la otra cara
        m = m * _s(.02, .28, L.vc * (-1 if g.get("cara") == "detras" else 1))
    if g.get("gastado"):
        m = m * (1 - g["gastado"] * _s(.30, .10, telas.ruido(L.x * 38 + 9, L.y * 38 + 9, 77, 3)))
    c = np.broadcast_to(color(g["color"]), (len(m), 3)) if g.get("color") else q[:, :3]
    if g.get("neon"):                                    # tubo encendido: sin sombra de tela y con halo alrededor
        L.mezcla(np.clip(dibujos.poner(dibujos.halo(R), 1 - u if g.get("espejo") else u, v)[:, 3], 0, 1) * .55, color(g["neon"]))
        L.mezcla(m, c)
        L.h += m * .010
        L.rug = L.rug * (1 - m) + .35 * m
        L.sombra = L.sombra * (1 - m) + m
        return
    if g.get("bordado"):                                 # hilo en relieve con puntadas en diagonal
        z = .5 + .5 * np.sin((L.x * .8 + L.y) * 2 * np.pi / .017)
        c = c * (.86 + .16 * z)[:, None]
        L.h += m * (.011 + .003 * z) * g["bordado"]
        L.sombra *= 1 - .30 * m * (1 - m) * 4
        L.rug = L.rug * (1 - m) + .55 * m
    else:                                                # tinta: deja ver la trama
        c = c * np.clip(.80 + .22 * (L.trama if hasattr(L, "trama") else 1.), .6, 1.2)[:, None]
    L.mezcla(m, c)


def _atardecer(L, est, base):
    """Cielo en degradado hasta el horizonte y agua con reflejos, siguiendo la altura de la pernera."""
    v_ = est.get("vista")
    t = (L.vt if v_ else L.t) + (.004 if v_ else .012) * (telas.ruido(L.x * 3, L.y * 1.2, 5, 2) - .5)
    P = est.get("tramos") or [[0, "#241c38"], [.16, "#2d2048"], [.30, "#4a2168"], [.335, "#3b1d58"], [.345, "#c21f8f"], [.40, "#d92a98"], [.47, "#a02c9c"], [.58, "#6d2f96"],
                              [.74, "#47306f"], [.90, "#2e2747"]]
    k = np.array([p[0] for p in P])
    C = np.array([color(p[1]) for p in P])
    q = np.stack([np.interp(t, k, C[:, i]) for i in range(3)], 1)
    q = np.where((t > k[-1])[:, None], base, q)
    ho = est.get("horizonte", .34)
    for x0, w, cara in est.get("reflejos", [[0., .26, 0]]):
        d = (ho - t) / ho                                # 0 en el horizonte, 1 en el bajo
        X = (L.vb if cara else L.vf) if v_ else L.cara[cara]
        if v_:                                           # rayas finas y horizontales que se deshilachan hacia los lados
            y_ = t * est.get("rayas", 110) + .35 * telas.ruido(X * 14, t * 6, 3, 2)
            i, m = np.floor(y_), 0
            for k in (0, 1):                             # dos destellos por raya, con forma de lente
                h, c = telas.ruido(i * 7.31 + 40 + x0 * 90, i * 0 + 3 + 11 * k, 23, 1), telas.ruido(i * 3.77 + x0 * 50, i * 0 + 7 + 5 * k, 31, 1) - .5
                an = w * (.35 + .65 * np.abs(np.cos(np.pi * np.clip(d, 0, 1) * 1.15)) ** 1.2) * np.clip(2.4 * h - .35, .12, 1.3)
                u = np.abs(X - x0 - c * w * .9) / an
                m = np.maximum(m, _s(.12, -.12, np.abs(y_ - i - .5) * 2.1 - np.maximum(1 - u ** 1.6, 0)) * (u < 1))
            m = m * _s(0, .04, d) * _s(.90, .70, d) * _s(-.6, .2, L.vc * (-1 if cara else 1))
            q = q * (1 - m[:, None]) + (color(est.get("brillo", "#e44bb4")) * (1 - d[:, None] * .35)) * m[:, None]
            continue
        r = telas.ruido(L.cara[cara] * 5 + 40, d * 34, 23, 2)
        an = w * (.55 + .75 * np.sin(np.pi * np.clip(d, 0, 1)) ** .7)
        m = _s(.46, .56, r) * _s(an, an * .35, np.abs(L.cara[cara] - x0) * (.8 + .5 * telas.ruido(d * 30, d * 0, 8, 1))) * _s(0, .03, d) * _s(.86, .70, d)
        q = q * (1 - m[:, None]) + color(est.get("brillo", "#e44bb4")) * m[:, None]
    return q


def _estampado(L, est, base):
    """Color de cada texel según el estampado."""
    n = len(L.x)
    q = np.broadcast_to(base, (n, 3)).copy()
    if not est or est.get("tipo", "liso") == "liso":
        return q
    if est["tipo"] == "atardecer":
        return _atardecer(L, est, base)
    C = [color(c) for c in est.get("colores", ["#ffffff"])]
    e = est.get("escala", .25)
    mz = lambda q, m, c: q * (1 - m[:, None]) + c * m[:, None]
    t, b = est["tipo"], .004
    if t == "destellos":
        q = mz(q, _s(est.get("degradado", .3), 0, L.vt), C[0])
        for x, y, r in est.get("puntos", []):
            u, v = np.abs(L.vf - x), np.abs(L.vt - y)
            d = np.sqrt(u / r) + np.sqrt(v / (1.24*r))
            m = _s(1.06, .94, d)
            q = mz(q, m, C[-1])
            L.sombra *= 1 - .22 * m * (1 - m)
    elif t == "llamas":
        # Motivo periódico. La línea central de cada llama oscila a dos escalas.
        n = est.get("repeticiones", 8)
        x = L.dl / np.maximum(L.dl + L.dr, 1e-8)
        y = L.vt / est.get("altura", .54)
        a = x * 2 * np.pi
        fase = 2.5 * np.cos(2*a) + .6 * np.sin(3*a)
        u = n*x + .29*np.sin(10*y+fase) + .115*np.sin(18*y+fase)
        h = .82 + .16 * np.cos(2*a) + .1 * np.sin(5*a)
        for i, c in enumerate(C):
            k = i / max(len(C)-1, 1)
            t_ = y / (h*(1.-.49*k))
            d = np.abs((u+.5+.09*k*np.sin(11*y)) % 1 - .5)
            w = (1-t_)*(.49-.26*k) * (1 + .32*np.sin(18*y + fase))
            q = mz(q, _s(.014, -.014, d-w) * _s(.0, .14, y), c)
    elif t in ("rayas", "rayas_verticales"):
        z = L.db if t == "rayas" else L.xc
        for i, c in enumerate(C):
            f = ((z / e + i * est.get("salto", .5 / max(len(C), 1))) % 1) * e
            w = est.get("grosor", .25) * e
            q = mz(q, _s(-b, b, f) * _s(w + b, w - b, f), c)
    elif t == "cuadros":
        for k, z in enumerate((L.xc, L.db)):
            for i, c in enumerate(C):
                w = e * (.42 if i == 0 else .06)
                f = np.abs(((z / e + .5 + i * .33) % 1) - .5) * e
                q = mz(q, _s(w / 2 + b, w / 2 - b, f) * (.55 if i == 0 else .75), c)
    elif t == "jaspeado":
        r = telas.ruido(L.x * 95, L.y * 14, 5, 3)
        q = mz(q, _s(.50, .66, r) * est.get("fuerza", .7), C[0])
    elif t == "lavado":
        r = telas.ruido(L.x / e, L.y / e, 11, 5)
        w = telas.ruido(L.x / e * 2 + r * 3, L.y / e * 2 - r * 3, 17, 4)
        for i, c in enumerate(C):
            q = mz(q, _s(.40 + .1 * i, .72 + .06 * i, w if i % 2 == 0 else 1 - w) * est.get("fuerza", .8), c)
    elif t == "degradado":
        q = mz(q, _s(est.get("desde", 0), est.get("hasta", 1.6), L.db), C[0])
    elif t == "lunares":
        f = L.y / e
        i = np.floor(f)
        d = np.hypot(((L.x / e + .5 * (i % 2)) % 1 - .5), f - i - .5) * e
        w = est.get("grosor", .22) * e
        q = mz(q, _s(w + b, w - b, d), C[0])
    elif t == "manchas":
        for i, c in enumerate(C):
            r = telas.ruido(L.x / e + i * 9, L.y / e * 1.3 + i * 5, 40 + i, 3)
            q = mz(q, _s(.535, .55, r), c)
    return q


def _seguir(pat, planos, p, X2, k):
    """Desplazamiento de las coordenadas de tela de una pierna para casar con el panel de cadera de encima."""
    cad = [(c, x) for c, x in zip(pat.paneles, planos) if c.info["tipo"] == "cadera"]
    fila, nu = p.idx[-1], p.idx.shape[1] - 1
    d = np.full((nu, 2), np.nan)
    for i in range(nu):
        for c, x in cad:
            a, b = (np.where(c.idx[0] == fila[j])[0] for j in (i, i + 1))
            if len(a) and len(b):
                d[i] = (x[0, a[0]] + x[0, b[0]]) / 2 - (X2[-1, i] + X2[-1, i + 1]) / 2
    ok = ~np.isnan(d[:, 0])
    if not ok.any():
        return 0.
    i = np.arange(nu)
    d = d[ok][np.abs(i[:, None] - i[ok][None]).argmin(1)]
    # un solo valor por cada tramo contiguo (delante o detrás)
    g = np.r_[0, np.cumsum(np.abs(np.diff(d[:, 0])) > .35)]
    for q in np.unique(g):
        d[g == q] = d[g == q].mean(0)
    c = np.minimum((np.arange(nu * k + 1) / k).astype(int), nu - 1)
    return d[c][None]


def hornear(S, cam, tam=1024):
    """Devuelve dict(alb, nor, rgh, mtl) en uint8, fila 0 arriba."""
    e, alta, pat, x = S.e, S.alta, S.pat, S.x
    R = tam * (2 if tam <= 1024 else 1)
    k = alta.k
    Nh = normales(x, alta.F)
    ao = cam.oclusion(x, alta.F, Nh, x + Nh * .008)
    ao = suavizar(ao[:, None], alta.E, .5, 1)[:, 0]
    xs = suavizar(x, alta.E, .5, 3)
    cur = ((x - xs) * Nh).sum(1)
    cur = np.clip(cur / (np.abs(cur).std() * 2.5 + 1e-9), -1, 1)
    apr = np.zeros(alta.n)                                   # compresión local: dónde nacen las arrugas finas
    l = 1 - np.linalg.norm(x[alta.E[:, 0]] - x[alta.E[:, 1]], axis=1) / alta.L
    np.add.at(apr, alta.E.ravel(), np.repeat(np.clip(l, 0, .3), 2))
    apr = suavizar(np.clip(apr, 0, .4)[:, None], alta.E, .5, 6)[:, 0]

    tipos = np.full(alta.n, "", object)
    for p, G in zip(pat.paneles, alta.rej):
        tipos[G.ravel()] = p.info["tipo"]
    m = np.isin(tipos, ["cadera", "pierna", "torso", "falda"])
    vis = np.zeros((alta.n, 6))
    xr = getattr(alta, "reposo", x)                         # en la postura de la plantilla
    vis[m] = calibra.coordenadas(xr[m], Nh[m], e["base"], e.get("ajuste", "avatar") == "avatar", e["base"] == "pantalon")
    if getattr(S, "doble", False) and e.get("ajuste") == "proyeccion":
        from .avatar import avatar
        A = avatar()
        V = A.vestir(S.V, S.W) if A else S.V
        P = alta.M @ V[:len(pat.P)]
        vista = np.c_[P[:, :2], np.tanh(P[:, 2] * 6)]
        vis = calibra.desplegar(vista, True)
        # Proyección frontal directa en la zona de la estampa.
        vis[:, :2] = P[:, :1] / np.ptp(P[:, 1])
        vis[:, 2] = (P[:, 1] - P[:, 1].min()) / np.ptp(P[:, 1])
    ps = np.full((R, R), -1, np.int16)
    buf = np.zeros((R, R, 22), np.float32)
    lisa = None
    s = np.arange(k) / k
    for q, (p, G, X2, uvn) in enumerate(zip(pat.paneles, alta.rej, S.planos, S.uvn)):
        def sube(A):
            nv, nu = A.shape[0] - 1, A.shape[1] - 1
            r = np.empty((nv * k + 1, nu * k + 1, A.shape[2]))
            jj, ii = np.arange(nv * k + 1) / k, np.arange(nu * k + 1) / k
            j, i = np.minimum(jj.astype(int), nv - 1), np.minimum(ii.astype(int), nu - 1)
            t, w = (jj - j)[:, None, None], (ii - i)[None, :, None]
            r[:] = (A[j][:, i] * (1 - w) + A[j][:, i + 1] * w) * (1 - t) + (A[j + 1][:, i] * (1 - w) + A[j + 1][:, i + 1] * w) * t
            return r
        cx, uu = sube(X2), sube(uvn)
        dl = np.insert(np.cumsum(p.lu, 1), 0, 0, 1)
        db = np.insert(np.cumsum(p.lv, 0), 0, 0, 0)
        jj, ii = np.meshgrid(np.arange(G.shape[0]) / k, np.arange(G.shape[1]) / k, indexing="ij")
        n = Nh[G] * (-1 if S.volteado[q] else 1)
        ao_, cur_, apr_ = ao[G], cur[G], apr[G]
        if e.get("espalda_lisa") and p.info["tipo"] == "torso" and p.info["lado"] < 0:      # sin arrugas pintadas debajo del dibujo
            w = np.clip((.72 - np.abs(x[G][..., 0])) / .2, 0, 1) * e["espalda_lisa"]
            if lisa is None:
                lisa = normales(suavizar(x, alta.E, .5, 60), alta.F)
            n = n * (1 - w)[..., None] + lisa[G] * w[..., None]
            ao_, cur_, apr_ = ao_ * (1 - w) + np.maximum(ao_, .93) * w, cur_ * (1 - w), apr_ * (1 - w)
        if p.info["tipo"] == "pierna":                       # la trama sigue sin saltos desde la cadera
            cx = cx + _seguir(pat, S.planos, p, X2, k)
        at = np.concatenate([cx, ii[..., None], jj[..., None], dl[..., None], (dl[:, -1:] - dl)[..., None], db[..., None], (db[-1:] - db)[..., None],
                             n, ao_[..., None], cur_[..., None] * (-1 if S.volteado[q] else 1), apr_[..., None],
                             *[(dl - dl[:, [int(round(c_ * k))]])[..., None] for c_ in p.info.get("centros", (p.nu / 2,) * 2)], vis[G]], -1)
        I = np.arange(G.size).reshape(G.shape)
        T = np.vstack([np.stack([I[:-1, :-1], I[:-1, 1:], I[1:, 1:]], -1).reshape(-1, 3), np.stack([I[:-1, :-1], I[1:, 1:], I[1:, :-1]], -1).reshape(-1, 3)])
        _raster(uu.reshape(-1, 2), T, at.reshape(-1, 22).astype(np.float32), R, ps, np.full(len(T), q, np.int16), buf)

    # base tangente de la malla exportada
    V, F, N, uv, tg = S.esquinas()
    m = S.zona == 0
    tb, pt = np.zeros((R, R, 7), np.float32), np.full((R, R), -1, np.int16)
    _raster(uv, F[m].astype(np.int64), np.c_[N, tg].astype(np.float32), R, pt, np.zeros(m.sum(), np.int16), tb)

    H, col = np.zeros((R, R), np.float32), np.zeros((R, R, 3), np.float32)
    rug, met, som = np.full((R, R), .9, np.float32), np.zeros((R, R), np.float32), np.ones((R, R), np.float32)
    c = e["colores"]
    pon = {n_: color(c.get(n_) or c["base"]) for n_ in ("base", "puno", "manga", "cuello", "forro", "hilo", "espalda", "metal", "cierre", "puno_manga")}
    for q, p in enumerate(pat.paneles):
        m = ps == q
        if not m.any():
            continue
        L = Lienzo(buf[m], e.get("semilla", 1) * 13 + q)
        if (p.info["tipo"] == "cadera" and not e.get("corte_amplio")) or (p.info["tipo"] == "torso" and e.get("alinear")):
            W2 = (L.dl + L.dr) / 2
            L.xc = np.clip(L.nf if p.info["lado"] > 0 else L.nb, -1, 1) * W2
            L.dl, L.dr = W2 + L.xc, W2 - L.xc
        L.signo = -p.info["lado"] if p.info["tipo"] == "manga" else 1        # en las mangas, x crece hacia delante en las dos
        _pintar(L, p, e, pon, buf[m][:, 13])
        H[m], col[m], rug[m], met[m], som[m] = L.h, L.col, L.rug, L.met, L.sombra
    # forro y extras
    hecho = ps >= 0
    yy, xx = np.mgrid[0:R, 0:R]
    for q in range(len(pat.paneles), len(S.cajas)):
        a, b, g = S.pos[q]
        w, h = np.array(S.cajas[q][::-1] if g else S.cajas[q]) * S.escala
        m = (xx >= (a - .003) * R) & (xx <= (a + w + .003) * R) & (yy >= (b - .003) * R) & (yy <= (b + h + .003) * R) & ~hecho
        if q == len(pat.paneles):
            X, Y = xx[m] / R / S.escala, yy[m] / R / S.escala
            h_, k_, r_ = telas.felpa(X, Y, 3)
            col[m], rug[m] = pon["forro"] * ((.62 if e.get("forro_luz") is None else e["forro_luz"]) * k_)[:, None], r_
        else:
            z = S.extras[q - len(pat.paneles) - 1]
            n = telas.ruido(xx[m] / 9., yy[m] / 9., q, 3)
            col[m], rug[m], met[m] = color(c.get(z["clave"]) or c["base"]) * (.90 + .2 * n)[:, None], z.get("rugosidad", .4), z.get("metal", 0.)
            if z.get("trenzado"):
                col[m] *= (.72 + .28 * np.abs(np.sin((xx[m] + yy[m]) * .55)))[:, None]
            if z.get("pinta"):
                u, v = (xx[m] / R - a) / S.escala, (yy[m] / R - b) / S.escala
                if g:
                    u, v = v, S.cajas[q][1] - u
                col[m], rug[m], met[m], H[m], som[m] = zonas.pintar_pieza(z, u, v, e, pon, q)
                buf[m, 11] = 1.
                ps[m] = q
            if z.get("pelo") or z.get("solapa"):
                u, v = (xx[m] / R - a) / S.escala, (yy[m] / R - b) / S.escala
                if g:
                    u, v = v, S.cajas[q][1] - u
            if z.get("solapa"):
                fase = np.abs((v / .035) % 1 - .5)
                diente = _s(.48, .24, fase) * _s(.40, .32, u / z["caja"][0])
                col[m] = col[m] * 1.23 * (1-diente[:, None]) + pon["metal"] * diente[:, None]
                met[m], rug[m], H[m] = .50*diente, .82-.55*diente, .005*diente
                buf[m, 11], ps[m] = 1., q
            if z.get("pelo"):
                from .pelo import fibras
                tono, H[m] = fibras(u, v, z["semilla"])
                col[m] = color(z["color"]) * tono[:, None]
                buf[m, 11] = 1.
                ps[m] = q
        hecho |= m
    return componer(e, R, tam, S.escala, ps, pt, buf, tb, H, col, rug, met, som, hecho)


def componer(e, R, tam, escala, ps, pt, buf, tb, H, col, rug, met, som, hecho):
    """Une relieve, pliegues, sombra y color en los cuatro mapas finales."""
    # normales: pliegues de la malla fina + relieve de tejido y costuras
    dentro = (ps >= 0) & (pt >= 0)
    T, Nl = tb[..., 3:6], tb[..., :3]
    Nl = Nl / np.maximum(np.linalg.norm(Nl, axis=-1, keepdims=True), 1e-9)
    T = T - Nl * (T * Nl).sum(-1, keepdims=True)
    T /= np.maximum(np.linalg.norm(T, axis=-1, keepdims=True), 1e-9)
    Bt = np.cross(Nl, T) * np.where(tb[..., 6:] < 0, -1, 1)
    nh = buf[..., 8:11]
    t = np.stack([(nh * T).sum(-1), (nh * Bt).sum(-1), np.maximum((nh * Nl).sum(-1), .30)], -1)
    t = np.where(dentro[..., None], t, [0, 0, 1])
    t /= np.linalg.norm(t, axis=-1, keepdims=True)
    fz = e.get("fuerza_pliegues", 1.)
    t[..., :2] *= fz
    pad = distance_transform_edt(ps < 0, return_distances=False, return_indices=True)
    Hp = H[pad[0], pad[1]]
    esc = R * escala
    gy, gx = np.gradient(gaussian_filter(Hp, .6 * R / 2048), 1 / esc)
    fr = e.get("fuerza_relieve", 1.)
    lim = lambda g: np.tanh(g * fr / 1.4) * 1.4
    nx, ny = t[..., 0] / t[..., 2] - np.where(ps >= 0, lim(gx), 0), t[..., 1] / t[..., 2] - np.where(ps >= 0, lim(gy), 0)
    nor = np.stack([nx, ny, np.ones_like(nx)], -1)
    nor /= np.linalg.norm(nor, axis=-1, keepdims=True)

    a, cv = buf[..., 11], buf[..., 12]
    fs = e.get("fuerza_sombra", 1.)
    luz = np.where(ps >= 0, (1 - fs * .75 * np.clip(1 - a * 1.08, 0, 1)) * (1 + .11 * cv) * som, 1)
    col = np.clip(col * luz[..., None], 0, 1)
    rug = np.clip(rug + np.where(ps >= 0, -.05 * np.maximum(cv, 0), 0), .05, 1)

    # relleno alrededor de cada recorte para que no se vean bordes al alejarse
    pad = distance_transform_edt(~hecho, return_distances=False, return_indices=True)
    out = {}
    for n_, M in (("alb", col), ("nor", nor * .5 + .5), ("rgh", rug[..., None]), ("mtl", met[..., None])):
        M = M[pad[0], pad[1]]
        if R > tam:
            M = M.reshape(tam, 2, tam, 2, -1).mean((1, 3))
        if n_ == "nor":
            v = M * 2 - 1
            M = v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9) * .5 + .5
        M = np.repeat(M, 3, -1) if M.shape[-1] == 1 else M
        out[n_] = np.clip(M[::-1] * 255 + .5, 0, 255).astype(np.uint8)
    return out


def _referencia_franja(L, f):
    borde = f.get("desde_borde", "bajo")
    if borde == "costado":
        return np.minimum(L.dl, L.dr)
    if borde == "centro":
        return np.abs(L.xc)
    if f.get("relativa"):
        ref = L.t if borde == "bajo" else 1 - L.t
    else:
        ref = L.db if borde == "bajo" else L.dt
    return ref - f.get("pico", 0) * np.abs(L.xc)


def _pintar(L, p, e, pon, apr):
    t = p.info["tipo"]
    hilo = pon["hilo"]
    tela, base = e["tela"], pon["base"]
    if t == "manga":
        base = pon["manga"]
    elif t == "cuello":
        base = pon["cuello"]
    elif t == "torso" and p.info["lado"] < 0:
        base = pon["espalda"]
    est = e.get("estampado")
    if est and est.get("donde", "todo") != "todo" and t not in est["donde"]:
        est = None
    q = _estampado(L, est, base) if t != "cuello" or p.info.get("suelto") else np.broadcast_to(base, (len(L.x), 3)).copy()
    for f in e.get("franjas", []):                      # bloques de color con costura
        if t in f.get("donde", ["torso"]):
            ref = _referencia_franja(L, f)
            m = _s(f["de"] - .003, f["de"] + .003, ref) * _s(f["a"] + .003, f["a"] - .003, ref)
            q = q * (1 - m[:, None]) + color(f["color"]) * m[:, None]
    if t == "manga":
        tela = e.get("tela_manga") or tela
    elif t == "cuello":
        tela = e.get("tela_cuello") or tela
    L.tela(tela, q, giro=t == "cuello" and tela not in ("canale",))
    ac = (1 - .85 * e.get("espalda_lisa", 0.) if t == "torso" and p.info["lado"] < 0 else 1.) * e.get("arrugas_finas", 1.) * {"saten": .35, "peluche": .12}.get(tela, 1.)      # el satén y el pelo no se arrugan fino
    r = np.abs(telas.ruido(L.x * 4.5, L.y * 13, L.s + 3, 3) - .5) * 2         # arrugas finas donde la tela se comprime
    L.h += (1 - r) ** 5 * (.0025 + .040 * np.clip(apr, 0, .3)) * ac
    L.h += (telas.ruido(L.x * 3, L.y * 3.5, L.s + 4, 3) - .5) * .022 * ac
    for f in e.get("franjas", []):
        if t in f.get("donde", ["torso"]) and f.get("costura", True):
            ref = _referencia_franja(L, f)
            for z in (f["de"], f["a"]):
                L.surco(ref - z)
                L.pespunte(ref - z - .020, L.xc, hilo)
    zonas.pintar(L, p, e, pon, False)
    for g in e.get("graficos", []):
        if t in g.get("donde", ["torso"]) and g.get("lado", 1) in (0, p.info.get("lado", 1)):
            _grafico(L, g, float(L.db.max()) * .62)
    for b in e.get("bolsillos", []):
        if t in b.get("donde", ["torso"]) and b.get("lado", 1) == p.info.get("lado", 1):
            _aplicar_bolsillo(L, b, hilo, tela, base, pon["metal"])

    cos = e.get("pespunte", True)
    ct = e.get("tela_puno", "canale")
    # puños elásticos, pretina y dobladillos
    filas = p.info.get("puno", 0) if t in ("manga", "pierna") else (2 if t == "torso" and e.get("puno_bajo", 0) > 0 else 0)
    if filas:
        m = _s(filas + .04, filas - .04, L.v)
        L.tela(ct, pon["puno_manga" if t == "manga" and e["colores"].get("puno_manga") else "puno"], m)
        if t != "pierna":
            zonas.rayas(L, L.v / filas, e.get("puno_rayas"), m)
        L.surco((L.v - filas) * .07, .011, .016)
        L.fruncido(np.maximum(L.v - filas, 0) * .1, L.x, (L.v > filas) * 1., .010)
        if cos:
            L.pespunte((L.v - filas) * .08 - .022, L.x, hilo)
    elif t != "cuello" and t != "cadera":
        L.surco(L.db - .075, .007, .006)
        L.h += _s(.075, .068, L.db) * .006
        L.fruncido(np.abs(L.db - .075), L.x, 1., .006)
        for z in (.062, .044):
            L.pespunte(L.db - z, L.x, hilo)
    if t in ("cadera", "falda"):
        nv = p.nv - 2
        m = _s(nv - .04, nv + .04, L.v)
        L.h += m * .010
        if e.get("pretina_elastica"):
            L.tela(ct, pon["puno"], m)
        L.surco((L.v - nv) * .06, .010, .014)
        L.pespunte((L.v - nv) * .06 + .020, L.x, hilo)
        if not e.get("pretina_elastica"):
            L.pespunte((L.v - nv) * .06 - .018, L.x, hilo)
            L.pespunte(L.dt - .016, L.x, hilo)
            if t == "cadera":
                for z in e.get("trabillas") or (-.42, -.20, .20, .42):
                    d = np.maximum(np.abs(L.xc - z) - .022, nv - .15 - L.v)
                    k = _s(.003, -.004, d)
                    L.h += k * .014
                    L.sombra *= 1 - .4 * np.exp(-np.maximum(d, 0) / .010) * (d > 0) * (L.v > nv - .15)
                    L.pespunte(np.where(L.v > nv - .1, np.abs(L.xc - z) - .013, 9), L.y, hilo)
        if t == "cadera":
            L.surco(np.where(L.v < nv, L.xc, 9), .008, .012)
            L.pespunte(np.where(L.v < nv, L.xc - .020, 9), L.y, hilo)
            L.pespunte(np.where(L.v < nv, L.xc - .040, 9), L.y, hilo)
            if p.info["lado"] > 0 and e.get("bragueta", True) and not e.get("pretina_elastica"):
                r = np.where(L.db < .20, np.hypot(np.maximum(L.xc - .0, 0), (L.db - .20)) - .095, L.xc - .095)
                m = (L.v < nv) & (L.xc > .01) & (L.db > .1)
                L.pespunte(np.where(m, r, 9), L.db + L.xc, hilo)
                bo = np.hypot(L.xc - .01, (L.v - nv - 1) * .05) - (-1 if e.get("solapa_pretina") else .030)
                L.h += _s(.004, -.004, bo) * .016
                L.mezcla(_s(.003, -.003, bo), pon["metal"])
                L.met, L.rug = np.where(bo < 0, 1, L.met), np.where(bo < 0, .34, L.rug)
        if t == "cadera" and p.info["lado"] < 0:
            ca = L.dt - .22 - .10 * (1 - np.abs(L.xc) / .75)
            L.surco(ca, .008, .012)
            for z in (.018, .040):
                L.pespunte(ca + z, L.x, hilo)

    if t == "cadera" and p.info["lado"] > 0 and e.get("solapa_pretina"):      # la pretina cruza en pico y se abrocha a un lado
        rp = e["pretina"]
        y = L.dt / rp                                    # 0 arriba, 1 en la costura de la pretina
        X = L.xc
        pico = [(-.150, 1.62), (-.235, 1.88), (-.17, .10), (.30, .02), (.62, .00), (.62, .92), (.36, .98)]
        P = [(a, -b * rp) for a, b in pico]
        d = _poli(X, -L.dt, P)
        L.sombra *= 1 - .55 * np.exp(-np.maximum(d, 0) / .020) * (d > 0) * _s(.45, .20, X)
        k = _s(.003, -.004, d)
        L.tela(tela, base * (1.34 if e.get("corte_amplio") else 1.06), k)
        L.h += k * .018
        for z in (.014, .028):
            L.pespunte(np.where((d < 0) & (X < .52), d + z, 9), X + L.dt, hilo)
    # costuras laterales, sisas y hombros
    if t in ("torso", "cadera", "falda", "pierna", "manga"):
        for d in (L.dl, L.dr):
            if p.info.get("abierto") and d is p.info["abierto"]:
                continue
            L.surco(d, .010, .016)
            L.fruncido(d, L.y, 1., .008)
        if cos and t in ("torso", "pierna", "cadera"):
            L.pespunte(L.dl - .022, L.y, hilo)
            L.pespunte(L.dr - .022, L.y, hilo)
    if t in ("torso", "manga"):
        L.surco(L.dt, .010, .016)
        L.fruncido(L.dt, L.x, 1., .010)
        if cos and t == "torso":
            L.pespunte(L.dt - .024, L.x, hilo)
    if t == "cuello":
        fo = p.info["forma"]
        if fo in ("redondo", "pico") or (fo in ("alto", "cisne") and e.get("cuello_elastico", True)):
            L.tela(ct, pon["cuello"], np.ones(len(L.x)))
            zonas.rayas(L, L.t, e.get("puno_rayas"), 1.)
            L.surco(L.db, .010, .012)
        else:
            L.surco(L.db, .010, .012)
            for z in ((.022,) if fo in ("camisa", "solapa") else (.050, .072)):
                L.pespunte(L.dt - z, L.x, hilo)
                if not p.info["cerrado"]:
                    L.pespunte(np.minimum(L.dl, L.dr) - z, L.y, hilo, L.v > p.nv - 1)
            if fo == "capucha":
                L.surco(L.xc, .009, .013)
                L.pespunte(np.abs(L.xc) - .022, L.y, hilo)

    if (filas or t == "cuello") and e.get("rayas_puno"):
        altura = L.t if t == "cuello" else L.v / filas
        for de, a, tinta in e["rayas_puno"]:
            m = _s(de-.012, de+.012, altura) * _s(a+.012, a-.012, altura)
            L.mezcla(m, color(tinta) * L.trama[:, None])

    # cierres delanteros
    if t == "torso" and p.info["lado"] > 0 or (t == "cuello" and p.info["forma"] == "alto"):
        ci = e.get("cierre")
        if ci == "cremallera":
            z = np.minimum(L.dl, L.dr) if t == "cuello" else np.abs(L.xc)
            zs = np.where(L.dl < L.dr, L.dl, -L.dr) if t == "cuello" else L.xc
            y = L.y if t != "cuello" else L.db
            if t == "torso" and e.get("cremallera_diagonal"):
                x0, y0, pendiente = e["cremallera_diagonal"]
                dz = np.maximum(L.db - y0, 0.)
                zs = (L.xc - x0 - pendiente * dz) / np.sqrt(1 + pendiente**2 * (dz > 0))
                z = np.abs(zs)
                y = L.db + dz * (np.hypot(1, pendiente) - 1)
                if e.get("solapas"):
                    hueco = (L.xc > x0 - .265*dz) & (zs < .3*dz)
                    L.sombra *= np.where(hueco, 1-.54*_s(.0,.12,dz), 1)
                    z = np.where(dz > .035, 9., z)
            cinta = _s(.036, .032, z)
            L.h = L.h * (1 - cinta) - cinta * .010
            L.mezcla(cinta, pon["cierre"])
            L.rug = L.rug * (1 - cinta) + .8 * cinta
            f = (y / .030 + .5 * (zs > 0)) % 1
            di = _s(.017, .014, np.abs(np.abs(zs) - .003)) * _s(.33, .25, np.abs(f - .5))
            L.h += di * .016
            L.mezcla(di, pon["metal"])
            L.met, L.rug = np.maximum(L.met * (1 - cinta), di), np.where(di > .5, .32, L.rug)
            L.sombra *= 1 - .45 * np.exp(-((z - .038) / .008) ** 2)
            L.h += _s(.034, .044, z) * np.exp(-np.maximum(z - .044, 0) / .03) * .008
            L.pespunte(z - .062, y, hilo)
        elif ci == "botones" and t == "torso":
            w = .085
            L.h += _s(w + .004, w - .004, np.abs(L.xc)) * .010
            L.sombra *= 1 - .40 * np.exp(-((L.xc - w - .006) / .012) ** 2) * (L.xc > w)
            for z in (w - .016, -w + .016):
                L.pespunte(L.xc - z, L.y, hilo)
            top = float(L.db[np.abs(L.xc) < .05].max())
            nb_ = e.get("num_botones", 6)
            for i in range(nb_):
                y0 = top - .07 - i * (top - .20) / nb_
                r = np.hypot(L.xc, L.db - y0)
                k = _s(.036, .032, r)
                L.sombra *= 1 - .5 * np.exp(-np.maximum(r - .034, 0) / .010) * (r > .034)
                L.h = L.h * (1 - k) + k * (.022 - .006 * _s(.024, .018, r))
                if e.get("botones_presion"):
                    L.mezcla(k, pon["metal"])
                    L.h += k * .012 * np.sqrt(np.maximum(1 - (r / .036) ** 2, 0))
                    L.met, L.rug = np.maximum(L.met, k), np.where(k > .5, .28, L.rug)
                    continue
                ag = np.minimum.reduce([np.hypot(L.xc - a, L.db - y0 - b) for a in (-.008, .008) for b in (-.008, .008)])
                L.mezcla(k, color(e["colores"].get("boton", "#e9e4d8")))
                L.mezcla(_s(.0055, .0035, ag) * k, np.array([.15, .13, .12]))
                L.rug = np.where(k > .5, .30, L.rug)
    zonas.pintar(L, p, e, pon, True)
    if e.get("mate"):
        L.rug = np.where(L.met > .4, L.rug, L.rug + (1 - L.rug) * e["mate"])
