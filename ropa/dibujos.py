"""Dibujos para estampar o bordar: palmeras, ramas, sol y figuras propias, o una imagen de la persona.
Cada uno es una imagen RGBA (0..1, fila 0 arriba) que luego se coloca sobre la tela."""
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

N = 1024
ESC = 2                                                  # se dibuja al doble y se reduce


def _lienzo(w=N, h=N):
    im = Image.new("L", (w * ESC, h * ESC), 0)
    return im, ImageDraw.Draw(im)


def _alfa(im):
    return np.asarray(im.resize((im.width // ESC, im.height // ESC), Image.LANCZOS), np.float32) / 255


def _tinta(a, c=(1, 1, 1)):
    return np.dstack([np.broadcast_to(np.asarray(c, np.float32), (*a.shape, 3)), a])


def _bezier(p, n=40):
    p = np.asarray(p, float)
    t = np.linspace(0, 1, n)[:, None]
    return p[0] * (1 - t) ** 2 + 2 * p[1] * t * (1 - t) + p[2] * t ** 2


def _cinta(d, C, w0, w1):
    """Trazo que se afina."""
    T = np.gradient(C, axis=0)
    M = np.stack([-T[:, 1], T[:, 0]], 1) / np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-9)
    w = np.linspace(w0, w1, len(C))[:, None] / 2
    d.polygon([tuple(q) for q in np.vstack([C + M * w, (C - M * w)[::-1]])], fill=255)


def _hoja(d, C, largo, rng, abre=.9, grosor=9, n=30, un_lado=0., ini=.06):
    """Hoja de palma: nervio C con foliolos puntiagudos que caen hacia la punta."""
    T = np.gradient(C, axis=0)
    T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-9)
    _cinta(d, C, grosor * .8, 2)
    for i in range(n):
        t = ini + (1 - ini) * i / (n - 1)
        k = t * (len(C) - 1)
        a, f = int(k), k - int(k)
        b = min(a + 1, len(C) - 1)
        p, u = C[a] * (1 - f) + C[b] * f, T[a] * (1 - f) + T[b] * f
        q = np.array([-u[1], u[0]])
        l = largo * (np.sin(np.pi * min(t * .86 + .14, 1)) ** .7 * .9 + .1) * rng.uniform(.82, 1.12)
        for s in (1, -1):
            an = abre * (1 - .45 * t) * rng.uniform(.9, 1.1)
            v = u * np.cos(an) + q * s * np.sin(an)
            fin = p + v * l * (1 - un_lado * (s < 0)) + np.array([0, l * .10])
            med = p + v * l * .5
            w = q * s * grosor * .5 - u * grosor * .35
            d.polygon([tuple(p - u * grosor * .6), tuple(med + w), tuple(fin), tuple(med - w), tuple(p + u * grosor * .6)], fill=255)


@lru_cache(8)
def palma(semilla=1, inclina=.16, grueso=1., foliolos=26):
    """Palmera de silueta: tronco curvo y copa de hojas arqueadas."""
    rng = np.random.default_rng(semilla)
    im, d = _lienzo()
    e = N * ESC
    copa = np.array([.5 + inclina * .35, .36]) * e
    tr = _bezier([(.5 - inclina, 1.0), (.5 - inclina * .55, .66), copa / e], 60) * e
    _cinta(d, tr, e * .042, e * .024)
    for a, l in ((4, .42), (34, .43), (66, .36), (108, .35), (144, .42), (176, .43), (-32, .38), (212, .38), (-64, .27)):
        a = np.radians(a + rng.uniform(-6, 6))
        l *= rng.uniform(.93, 1.07) * e
        v = np.array([np.cos(a), -np.sin(a)])
        fin = copa + v * l * np.array([1, .92]) + np.array([0, l * (.42 if np.sin(a) < .9 else .15)])
        me = copa + v * l * .62 + np.array([0, -l * .20])
        _hoja(d, _bezier([copa, me, fin]), l * (.27 if grueso == 1 else .24), rng, 1.0 if grueso == 1 else .82, e * .0062 * grueso, foliolos)
    return _tinta(_alfa(im))


@lru_cache(8)
def rama(semilla=1, n=5):
    """Rama con hojas de palma que suben alternadas, para bordar en las mangas."""
    rng = np.random.default_rng(semilla)
    im, d = _lienzo(N, int(N * 1.6))
    w, h = im.size
    tallo = _bezier([(.60 * w, .985 * h), (.18 * w, .62 * h), (.46 * w, .10 * h)], 90)
    _cinta(d, tallo, w * .022, w * .010)
    for i in range(n):
        t = .20 + .62 * i / (n - 1)
        p = tallo[int(t * 89)]
        s = 1 if i % 2 else -1
        l = w * (.30 + .13 * np.sin(np.pi * t)) * (1.25 if s > 0 else 1.)
        fin = p + np.array([s * l * .95, -l * .42])
        _hoja(d, _bezier([p, p + np.array([s * l * .42, -l * .62]), fin]), l * .42, rng, .8, w * .016, 17, .25)
    _hoja(d, _bezier([tallo[70], tallo[86] + [-.02 * w, -.02 * h], (.56 * w, .015 * h)]), w * .20, rng, .75, w * .016, 15)
    return _tinta(_alfa(im))


@lru_cache(4)
def sol(c0=(1, .62, .86), c1=(1, .13, .62)):
    """Sol de atardecer con franjas."""
    y, x = np.mgrid[0:N, 0:N] / (N - 1) * 2 - 1
    r = np.hypot(x, y)
    a = np.clip((.99 - r) * N / 3, 0, 1)
    for yy, g in ((-.16, .022), (.02, .032), (.26, .040), (.50, .052), (.74, .060)):
        a = a * np.clip((np.abs(y - yy) - g) * N / 3, 0, 1)
    t = np.clip((y + 1) / 2, 0, 1)[..., None]
    return np.dstack([np.array(c0) * (1 - t) + np.array(c1) * t, a]).astype(np.float32)


@lru_cache(4)
def triangulo_rayas(n=6):
    """Triángulo invertido hecho de barras bordadas."""
    im, d = _lienzo()
    e = N * ESC
    for i in range(n):
        y0, y1 = (i + .06) / n, (i + .54) / n
        m0, m1 = y0 * .5, y1 * .5
        if i == n - 1:
            m1 = .5
            y1 = .985
        d.polygon([(m0 * e, y0 * e), ((1 - m0) * e, y0 * e), ((1 - m1) * e, y1 * e), (m1 * e, y1 * e)], fill=255)
    return _tinta(_alfa(im))


@lru_cache(8)
def imagen(archivo, _fecha=0):
    """Imagen de la persona (PNG con transparencia o cualquier otra)."""
    im = Image.open(archivo).convert("RGBA")
    im.thumbnail((2048, 2048), Image.LANCZOS)
    return np.asarray(im, np.float32) / 255


def halo(R):
    """Resplandor alrededor de un dibujo de neón."""
    k = id(R)
    if k not in _halos:
        from scipy.ndimage import gaussian_filter
        s = max(R.shape[:2]) * .03
        a = gaussian_filter(R[..., 3], s, mode="constant")
        _halos.clear()
        _halos[k] = np.dstack([R[..., :3], np.clip(a * 1.5, 0, 1)]).astype(np.float32)
    return _halos[k]


_halos = {}


@lru_cache(4)
def estrella(fino=.30):
    """Destello de cuatro puntas, más largo que ancho."""
    y, x = np.mgrid[0:N, 0:N] / (N - 1) * 2 - 1
    f = (np.abs(x) / .66 + 1e-9) ** .46 + (np.abs(y) / .99 + 1e-9) ** .46
    return _tinta(np.clip((1 - f) * N / 18, 0, 1).astype(np.float32))


FIGURAS = {"estrella": estrella, "palma": palma, "rama": rama, "sol": sol, "triangulo_rayas": triangulo_rayas}


def figura(g):
    if g["tipo"] == "imagen":
        from .cuerpo import RAIZ
        f = RAIZ / Path(g["archivo"])                    # las rutas sueltas se cuentan desde la carpeta del programa
        return imagen(str(f), f.stat().st_mtime)
    kw = {k: tuple(v) if isinstance(v, list) else v for k, v in g.get("forma", {}).items()}
    return FIGURAS[g["tipo"]](**kw)


def poner(R, u, v):
    """Muestra la imagen en (u, v) de 0 a 1 (v hacia arriba); fuera es transparente."""
    from scipy.ndimage import map_coordinates
    h, w = R.shape[:2]
    m = (u > 0) & (u < 1) & (v > 0) & (v < 1)
    out = np.zeros((len(u), 4), np.float32)
    if m.any():
        c = np.stack([(1 - v[m]) * h - .5, u[m] * w - .5])
        P = np.dstack([R[..., :3] * R[..., 3:], R[..., 3]])          # color ya multiplicado: sin halos en el borde
        for i in range(4):
            out[m, i] = map_coordinates(P[..., i], c, order=1, mode="constant")
        out[m, :3] /= np.maximum(out[m, 3:], 1e-4)
    return out
