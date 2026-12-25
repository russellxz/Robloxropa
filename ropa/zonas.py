"""Zonas de color cosidas sobre un panel (bloques, vivos, acolchados, tiras) y piezas con volumen: bolsillo cargo y lazo.

zonas: lista que se pinta en orden.  Cada una lleva donde=[torso|manga|cadera|pierna|falda] y lado (1 delante, -1 detrás, 0 los dos), y una forma:
  poli:    [[x, t], ...]   x de -1 a 1 (de costura a costura; en la manga, + hacia delante), t de 0 (bajo) a 1 (arriba)
  tira:    [a, b]          banda a lo largo, entre x=a y x=b en studs desde el centro (en la manga, el hombro)
  costado: [a, b]          banda a lo largo, en studs desde la costura lateral
  banda:   [a, b]          banda horizontal, en studs desde el bajo (o desde arriba con "desde": "alto")
y además color, tela, vivo (color del cordoncillo), vivo_ancho, acolchado {paso, eje: x|y}, relieve, metal, t: [de, a] y encima (se pinta sobre los puños)."""
import numpy as np

from . import telas


def _s(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def toca(z, p):
    i = p.info
    return i["tipo"] in z.get("donde", ["torso"]) and (i["tipo"] in ("manga", "pierna", "cuello") or z.get("lado", 0) in (0, i.get("lado", 1)))


def _distancia(L, z, p):
    """Distancia con signo al borde de la zona, en studs (negativa dentro), y coordenadas locales."""
    from .textura import _poli
    ancho = np.maximum(L.dl + L.dr, 1e-6)
    sg = -p.info["lado"] if p.info["tipo"] == "manga" else 1
    x, y = L.xc * sg, L.db
    H = float(np.median(L.db + L.dt))
    if "poli" in z:
        W = float(np.median(ancho))
        px, py = 2 * x / ancho * W / 2, L.t * H
        P = [(a * W / 2, b * H) for a, b in z["poli"]]
        d = _poli(px, py, P)
        x, y = px, py
    elif "tira" in z:
        a, b = z["tira"]
        d = np.maximum(a - x, x - b)
    elif "costado" in z:
        a, b = z["costado"]
        q = np.minimum(L.dl, L.dr)
        d = np.maximum(a - q, q - b)
    else:
        a, b = z["banda"]
        q = L.dt if z.get("desde") == "alto" else L.db
        d = np.maximum(a - q, q - b)
    if "t" in z:
        d = np.maximum(d, np.maximum(z["t"][0] - L.t, L.t - z["t"][1]) * H)
    return d, x, y


def pintar(L, p, e, pon, encima):
    from .textura import color
    for z in e.get("zonas") or []:
        if bool(z.get("encima")) != encima or not toca(z, p):
            continue
        d, x, y = _distancia(L, z, p)
        m = _s(.003, -.003, d)
        if not m.any():
            continue
        if z.get("color"):
            L.tela(z.get("tela", e["tela"]), color(z["color"]), m)
        L.h += m * z.get("relieve", .004)
        if z.get("metal"):
            L.met, L.rug = np.maximum(L.met, m), np.where(m > .5, .32, L.rug)
        ac = z.get("acolchado")
        if ac:                                           # canutillos rellenos entre pespuntes
            q = (x if ac.get("eje", "y") == "x" else y) / ac.get("paso", .07) + ac.get("fase", 0.)
            f = q - np.floor(q)
            b = np.sqrt(np.maximum(4 * f * (1 - f), 0))
            k = m * _s(0., .02, -d)
            L.h += k * b * ac.get("paso", .07) * .40
            L.sombra *= 1 - k * .55 * (1 - b) ** 1.5
        if z.get("pespunte", bool(z.get("color")) and not z.get("vivo")):
            L.pespunte(d + .016, x + y, pon["hilo"], d < 0)
        L.sombra *= 1 - z.get("borde", .30) * np.exp(-np.maximum(d, 0) / .010) * (d > 0)
        if z.get("vivo"):                                # cordoncillo redondo sobre la costura
            w = z.get("vivo_ancho", .016)
            v = _s(w + .003, w - .003, np.abs(d))
            L.mezcla(v, color(z["vivo"]))
            L.h += v * np.sqrt(np.maximum(1 - (d / w) ** 2, 0)) * w * .9
            L.sombra *= 1 - .45 * np.exp(-((np.abs(d) - w - .004) / .006) ** 2)
            L.rug = np.where(v > .5, .5, L.rug)
            L.met = L.met * (1 - v)


def rayas(L, borde, lista, m):
    """Rayas de un puño, cuello o cintura de canalé: [[de, a, color], ...] con de y a de 0 a 1 en la altura del puño."""
    from .textura import color
    k = getattr(L, "trama", 1.)
    for a, b, c in lista or []:
        q = _s(a - .02, a + .02, borde) * _s(b + .02, b - .02, borde) * m
        L.mezcla(q, color(c) * np.clip(np.broadcast_to(k, len(L.x)), .78, 1.1)[:, None])


# ------------------------------------------------------------------ piezas con volumen
def _tapa(G):
    c = np.stack([G[:-1, :-1], G[:-1, 1:], G[1:, 1:], G[1:, :-1]], -1).reshape(-1, 4)
    return np.vstack([c[:, [0, 1, 2]], c[:, [0, 2, 3]]])


def bolsa(S, panel, x, y, ancho, alto, fondo, nu=4, nv=5, perfil=None, hunde=.012, desde_arriba=False):
    """Pieza cerrada apoyada en la tela: cara abombada sobre el panel, y dorso hundido en él.  y es el borde de abajo."""
    u, v = np.linspace(-1, 1, nu + 1), np.linspace(0, 1, nv + 1)
    pt, nn = np.empty((nv + 1, nu + 1, 3)), np.empty((nv + 1, nu + 1, 3))
    for j in range(nv + 1):
        for i in range(nu + 1):
            h = y + v[j] * alto * (-1 if desde_arriba else 1)
            pt[j, i], nn[j, i] = S(panel, x + u[i] * ancho / 2, h, desde_arriba)
    for _ in range(4):                                   # sin los saltos de la tela
        for A in (pt, nn):
            B = A.copy()
            B[1:-1] = (A[:-2] + 2 * A[1:-1] + A[2:]) / 4
            B[:, 1:-1] = (B[:, :-2] + 2 * B[:, 1:-1] + B[:, 2:]) / 4
            A[:] = B
    # rectángulo plano que mejor sigue la tela: una bolsa no se arruga como la pernera
    c, ej = pt.mean((0, 1)), nn.mean((0, 1))
    ej /= np.linalg.norm(ej)
    ar = pt[-1].mean(0) - pt[0].mean(0)
    ar -= ej * (ar @ ej)
    ar /= np.linalg.norm(ar)
    if desde_arriba:
        ar = -ar
    la = np.cross(ar, ej)
    pl = c + (u[None, :, None] * ancho / 2) * la + ((v[:, None, None] - .5) * alto) * ar
    if desde_arriba:
        pt, nn = pt[::-1], nn[::-1]
    sale = ((pt - pl) @ ej)
    sale = np.maximum(sale, sale.mean())
    base = pl + sale[..., None] * ej
    f = (np.ones((nv + 1, nu + 1)) if perfil is None else perfil(u[None, :], v[:, None]) * np.ones((nv + 1, nu + 1))) * fondo
    cara, dorso = base + f[..., None] * ej, base - (hunde + .02 * np.abs(u)[None, :, None]) * ej
    n = (nu + 1) * (nv + 1)
    G = np.arange(n).reshape(nv + 1, nu + 1)
    b = np.r_[G[0, :-1], G[:-1, -1], G[-1, :0:-1], G[:0:-1, 0]]
    b2 = np.roll(b, -1)
    V = np.vstack([cara.reshape(-1, 3), dorso.reshape(-1, 3)])
    F = np.vstack([_tapa(G), _tapa(G)[:, ::-1] + n, np.c_[b2, b, b + n], np.c_[b2, b + n, b2 + n]]).astype(np.int32)
    q = V[F] - V.mean(0)
    m = .03
    uu, vv = np.meshgrid((u + 1) / 2 * ancho + m, v * alto + m)
    uv = np.stack([uu, vv], -1).reshape(-1, 2)
    cen = np.array([ancho / 2 + m, alto / 2 + m])
    # canto y dorso: reutilizan el borde de la cara, desplazado un poco hacia dentro o hacia fuera
    uv = np.vstack([uv, cen + (uv - cen) * [1 + 1.6 * m / ancho, 1 + 1.6 * m / alto]])
    if np.einsum("ij,ij->", q[:, 0], np.cross(q[:, 1], q[:, 2])) < 0:
        F = F[:, ::-1]
    return dict(V=V, F=F, FU=F.copy(), uv=uv, caja=(ancho + 2 * m, alto + 2 * m), pegado=True, ancla=pt.mean((0, 1)), medidas=(ancho, alto, m), eje=ej, arriba=ar)


class Vuelta:
    """Como extras.Sitio, pero x se cuenta desde la costura de fuera de la pernera (+ hacia delante) y puede cruzarla."""

    def __init__(self, S):
        self.S = S

    def __call__(self, panel, x, yb, desde_arriba=False):
        S = self.S
        i = next(k for k, p in enumerate(S.pat.paneles) if p.nombre == panel)
        p, G = S.pat.paneles[i], S.alta.rej[i]
        j = np.abs(np.r_[0, np.cumsum(p.lv[:, 0])] - yb).argmin()
        dl = np.r_[0, np.cumsum(p.lu[j])]
        q = (x if p.info["lado"] < 0 else -x) % dl[-1]
        v = G[j, np.abs(dl - q).argmin()]
        return S.x[v], S.N[v]


def cargo(S, panel, g):
    """Bolsillo de fuelle con solapa y dos broches, con volumen de verdad."""
    S = Vuelta(S)
    a, h, x, y = g.get("ancho", .46), g.get("alto", .52), g.get("gira", 0.), g.get("y", 1.1)
    f = g.get("fondo", .085)
    # el bolsillo se abre hacia abajo; la solapa monta por encima
    b = bolsa(S, panel, x, y, a, h, f, 4, 4, lambda u, v: (.55 + .45 * np.cos(np.clip(np.abs(u) - .55, 0, 1) * 2.4)) * (.72 + .28 * np.sin(np.pi * np.clip(1.15 - v, 0, 1))))
    s = bolsa(S, panel, x, y + h * .70, a * 1.12, h * .40, f + .030, 4, 2, lambda u, v: np.where(v > .9, .55, 1.) * (1 - .12 * u ** 2))
    b.update(clave="base", rugosidad=.6, pinta=dict(tipo="bolsa", color=g.get("color")))
    s.update(clave="base", rugosidad=.5, pinta=dict(tipo="solapa", color=g.get("solapa")))
    return [b, s]


def pintar_pieza(z, u, v, e, pon, semilla):
    """Tela, costuras y broches de una pieza con volumen.  Devuelve color, rugosidad, metal, relieve y sombra."""
    from .textura import Lienzo, color
    a, h, m = z["medidas"]
    n = len(u)
    A = np.zeros((n, 22))
    x, y = u - m, v - m
    A[:, 0], A[:, 1], A[:, 4], A[:, 5], A[:, 6], A[:, 7] = x, y, x, a - x, y, h - y
    L = Lienzo(A, semilla)
    t = z["pinta"]
    c = color(t["color"]) if t.get("color") else pon["base"]
    L.tela(e["tela"], c)
    X = x - a / 2
    d = -np.minimum.reduce([x, a - x, y, h - y])
    L.pespunte(d + .020, x + y, pon["hilo"])
    L.sombra *= 1 - .35 * np.exp(d / .012) * (d < .02)
    if t["tipo"] == "bolsa":                             # tabla central y fuelles
        for k in (-.20, .20):
            L.surco(X - k * a, .010, .018)
        L.h += _s(.21 * a, .19 * a, np.abs(X)) * .010
        L.sombra *= 1 - .25 * np.exp(-((np.abs(X) - .22 * a) / .02) ** 2)
        L.h += (telas.ruido(x * 5, y * 9, semilla, 3) - .5) * .03
    else:
        for k in (-.33, .33):
            r = np.hypot(X - k * a, y - h * .42)
            b = _s(.034, .030, r)
            L.sombra *= 1 - .55 * np.exp(-np.maximum(r - .032, 0) / .012) * (r > .032)
            L.h = L.h * (1 - b) + b * (.02 + .02 * np.sqrt(np.maximum(1 - (r / .034) ** 2, 0)))
            L.mezcla(b, pon["metal"])
            L.met, L.rug = np.maximum(L.met, b), np.where(b > .5, .28, L.rug)
        L.h += (telas.ruido(x * 5, y * 9, semilla, 3) - .5) * .02
    return L.col, L.rug, L.met, L.h, L.sombra


def lazo(S, e, g):
    """Cordón de la cintura atado en lazo, con dos cabos y herretes."""
    from .extras import juntar, tubo
    r, esc = g.get("grosor", .020), g.get("tam", 1.)
    P, n = S("delantero", 0., g.get("y", .06), True)
    n = np.array([n[0] * .2, 0., 1.])
    n /= np.linalg.norm(n)
    y = np.array([0, 1., 0])
    x = np.cross(y, n)
    c = P + n * (r + .030)
    M = lambda q: c + np.array([x * a * esc + y * b * esc + n * f for a, b, f in q])
    lista, metal = [], []
    for s in (1, -1):
        ojo = [(0, 0, .010), (.06 * s, .050, .022), (.15 * s, .072, .024), (.215 * s, .030, .016), (.19 * s, -.030, .012), (.10 * s, -.036, .018), (.015 * s, -.004, .014)]
        lista.append(tubo(_curva(M(ojo), 11), r, 5))
        # los cabos bajan pegados a la tela
        C = []
        for t in np.linspace(0, 1, 6):
            q, m = S("delantero", s * (.030 + .055 * t) * esc, g.get("y", .06) + .02 + t * g.get("largo", .42), True)
            C.append(q + m * (r + .014))
        C[0] = c + x * s * .012 - y * .015
        C = _curva(np.array(C), 8)
        lista.append(tubo(C, r * .92, 5))
        d = (C[-1] - C[-2]) / np.linalg.norm(C[-1] - C[-2])
        metal.append(tubo([C[-1] - d * .012, C[-1] + d * .040, C[-1] + d * .085], [r * 1.12, r * 1.18, r], 5))
    a = np.linspace(0, 1, 3)
    lista.append(tubo([c - y * .030 * esc + n * .016, c + n * .034, c + y * .030 * esc + n * .016], [r * 1.0, r * 1.5, r * 1.0], 6))
    return [dict(juntar(lista), clave="cordon", rugosidad=.85, trenzado=True, ancla=P), dict(juntar(metal), clave="metal", metal=1., rugosidad=.3, ancla=P, pegado=True)]


def _curva(P, n):
    from scipy.interpolate import CubicSpline
    t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    return CubicSpline(t, P)(np.linspace(0, t[-1], n))
