"""Tejidos procedurales: relieve (en studs), variación de color y rugosidad, en coordenadas de la tela."""
import numba as nb
import numpy as np


@nb.njit(fastmath=True, inline="always")
def _h(i, j, s):
    n = (i * 374761393 + j * 668265263 + s * 1274126177) & 0x7fffffff
    n = ((n ^ (n >> 13)) * 1274126177) & 0x7fffffff
    return ((n ^ (n >> 16)) & 0xffff) / 65535.


@nb.njit(parallel=True, fastmath=True, cache=True)
def ruido(x, y, s, oct=1):
    """Ruido de valor 0..1 con octavas."""
    r = np.empty(len(x), np.float32)
    for k in nb.prange(len(x)):
        a, amp, t, X, Y = 0., 1., 0., x[k], y[k]
        for o in range(oct):
            i, j = int(np.floor(X)), int(np.floor(Y))
            u, v = X - i, Y - j
            u, v = u * u * (3 - 2 * u), v * v * (3 - 2 * v)
            a += amp * ((_h(i, j, s + o) * (1 - u) + _h(i + 1, j, s + o) * u) * (1 - v) + (_h(i, j + 1, s + o) * (1 - u) + _h(i + 1, j + 1, s + o) * u) * v)
            t += amp
            amp *= .5
            X, Y = X * 2.03 + 7.1, Y * 2.03 + 3.7
        r[k] = a / t
    return r


@nb.njit(parallel=True, fastmath=True, cache=True)
def celdas(x, y, s):
    """Worley: distancia al borde de celda (para cuero)."""
    r = np.empty(len(x), np.float32)
    for k in nb.prange(len(x)):
        i, j = int(np.floor(x[k])), int(np.floor(y[k]))
        a = b = 9.
        for p in range(i - 1, i + 2):
            for q in range(j - 1, j + 2):
                d = (p + .15 + .7 * _h(p, q, s) - x[k]) ** 2 + (q + .15 + .7 * _h(p, q, s + 9) - y[k]) ** 2
                if d < a:
                    a, b = d, a
                elif d < b:
                    b = d
        r[k] = np.sqrt(b) - np.sqrt(a)
    return r


def _ondas(v):
    return .5 + .5 * np.cos(2 * np.pi * v)


def felpa(x, y, s):
    p = .021
    f = x / p
    c = np.abs(f - np.floor(f) - .5) * 2
    h = _ondas(y / .024 + c * .5) * (1 - c * c * .7)
    n = ruido(x * 60, y * 60, s, 3)
    m = ruido(x * 5, y * 5, s + 5, 3)
    return h * .0011 + n * .0022, .93 + .05 * h + .12 * (n - .5) + .07 * (m - .5), .90 + .06 * (n - .5)


def canale(x, y, s):
    f = x / .046
    c = _ondas(f) ** .75
    h = _ondas(y / .020 + np.abs(f - np.floor(f) - .5)) * c
    n = ruido(x * 70, y * 70, s, 2)
    return c * .0105 + h * .0010 + n * .0012, .74 + .28 * c + .08 * (n - .5), .90 + 0 * c


def mezclilla(x, y, s):
    d = _ondas((x + y * 1.7) / .0165)
    ur = ruido(x * 90, y * 5, s, 2)
    tr = ruido(x * 6, y * 80, s + 3, 2)
    m = ruido(x * 3.2, y * 2.4, s + 8, 4)
    return d * .0020 + ur * .0014, .80 + .20 * d + .42 * (ur - .5) + .20 * (tr - .5) + .30 * (m - .5), .86 - .05 * d


def vaquero(x, y, s):
    """Mezclilla gruesa y oscura, con motas claras en diagonal en vez de vetas."""
    d = _ondas((x + y * 1.5) / .0150)
    a, b = x * .83 + y * .55, y * .83 - x * .55
    mo = ruido(a * 62, b * 150, s, 2)
    fi = ruido(x * 120, y * 120, s + 3, 2)
    m = ruido(x * 2.6, y * 2.6, s + 8, 3)
    return d * .0024 + mo * .0016 + fi * .0010, .84 + .14 * d + .40 * np.maximum(mo - .52, -.12) + .18 * (fi - .5) + .16 * (m - .5), .88 - .05 * d


def punto(x, y, s):
    p, q = .066, .050
    f = x / p
    c = (f - np.floor(f) - .5) * 2
    a = np.abs(c)
    h = _ondas(y / q - a * .55) ** .8 * np.sqrt(np.maximum(1 - (2 * a - 1) ** 2, 0))
    n = ruido(x * 55, y * 55, s, 3)
    m = ruido(np.floor(f) * 1.7, np.floor(y / q - a * .55) * 1.3, s + 2, 1)
    return h * .0135 + n * .0022, .62 + .40 * h + .14 * (n - .5) + .07 * (m - .5), .93 + 0 * h


def trenzas(x, y, s):
    h, c, r = punto(x, y, s)
    P = .46
    u = (x / P - np.floor(x / P) - .5) * P
    ph = y / .34 * 2 * np.pi
    a1, a2 = np.sin(ph) * .055, -np.sin(ph) * .055
    w = .052
    z1 = np.maximum(1 - ((u - a1) / w) ** 2, 0) ** .5 * (.7 + .3 * np.cos(ph))
    z2 = np.maximum(1 - ((u - a2) / w) ** 2, 0) ** .5 * (.7 - .3 * np.cos(ph))
    z = np.maximum(z1, z2)
    can = np.exp(-((np.abs(u) - .135) / .012) ** 2)
    est = _ondas((y + np.where(z1 > z2, 1, -1) * u * 1.6) / .030)
    k = z > .05
    return np.where(k, z * .034 + est * .003, h * .7 - can * .012), np.where(k, .80 + .18 * z + .10 * est - .05, c * (1 - .35 * can)), r


def nailon(x, y, s):
    g = np.maximum(_ondas(x / .082) ** 40, _ondas(y / .082) ** 40)
    n = ruido(x * 9, y * 14, s, 4)
    r = np.abs(ruido(x * 5, y * 8, s + 3, 3) - .5) * 2
    f = ruido(x * 120, y * 120, s + 1, 1)
    return g * .0010 + n * .0060 + (1 - r) ** 6 * .0030, .97 + .03 * g + .05 * (f - .5) + .04 * (n - .5), .52 + .10 * (n - .5) + .03 * f


def cuero(x, y, s):
    c = np.clip(celdas(x * 34, y * 34, s) * 2.6, 0, 1)
    g = np.clip(celdas(x * 13, y * 13, s + 4) * 4, 0, 1)
    n = ruido(x * 4, y * 4, s + 2, 4)
    r = (1 - np.abs(ruido(x * 5, y * 11, s + 7, 3) - .5) * 2) ** 12
    return c * .0026 + g * .0010 - r * .0050, .82 + .12 * c + .22 * (n - .5) - .16 * r, .50 - .08 * c + .20 * (n - .5) + .10 * r


def popelina(x, y, s):
    a, b = _ondas(x / .012), _ondas(y / .012)
    n = ruido(x * 60, y * 12, s, 2) + ruido(x * 12, y * 60, s + 2, 2)
    m = ruido(x * 7, y * 9, s + 4, 4)
    return (a * .5 + b * .5) * .0007 + m * .0030, .96 + .03 * a * b + .06 * (n / 2 - .5) + .03 * (m - .5), .78 + 0 * a


def pana(x, y, s):
    f = x / .044
    c = np.sqrt(np.maximum(1 - ((f - np.floor(f) - .5) * 2.15) ** 2, 0))
    n = ruido(x * 80, y * 25, s, 3)
    m = ruido(x * 3, y * 3, s + 1, 3)
    return c * .0105 + n * .0025 * c, .60 + .42 * c + .16 * (n - .5) + .14 * (m - .5), .88 - .06 * c


def lana(x, y, s):
    d = _ondas((x + np.abs((y / .16) % 1 - .5) * .16) / .036)
    n = ruido(x * 65, y * 65, s, 4)
    m = ruido(x * 30, y * 30, s + 6, 2)
    return n * .0065 + d * .0025, .82 + .13 * d + .34 * (n - .5) + .10 * (m - .5), .95 + 0 * d


def saten(x, y, s):
    n = ruido(x * 3, y * 6, s, 4)
    f = ruido(x * 140, y * 12, s + 1, 2)
    return n * .0025 + f * .0004, .98 + .05 * (f - .5), .47 + .08 * (n - .5)


def peluche(x, y, s):
    """Pelo largo peinado hacia abajo, en mechones."""
    b = ruido(x * 7, y * 5, s + 9, 2) - .5
    u = x + .05 * b
    q = y * 5.5 + 2.2 * ruido(x * 13, y * 2.5, s + 5, 2)
    f = q - np.floor(q)                                  # cada mechón nace hundido y acaba en punta
    m, h, p = ruido(u * 20, y * 4.5, s, 2), ruido(u * 60, y * 9, s + 1, 2), ruido(u * 130, y * 17, s + 2, 2)
    r = .34 * m + .36 * h + .30 * p
    return r * .015 + f * .0015, .76 + .46 * r + .06 * f + .16 * (p - .5), .97 + 0 * r


def napa(x, y, s):
    """Cuero fino y mate, de grano pequeño."""
    c = np.clip(celdas(x * 52, y * 52, s) * 2.2, 0, 1)
    n = ruido(x * 3.2, y * 3.6, s + 2, 4)
    f = ruido(x * 26, y * 26, s + 5, 3)
    r = (1 - np.abs(ruido(x * 4, y * 9, s + 7, 3) - .5) * 2) ** 14
    return c * .0009 + f * .0016 - r * .0022, .93 + .05 * c + .16 * (n - .5) + .06 * (f - .5) - .06 * r, .50 - .05 * c + .16 * (n - .5) + .08 * (f - .5)


TELAS = dict(peluche=peluche, napa=napa, felpa=felpa, canale=canale, mezclilla=mezclilla, vaquero=vaquero, punto=punto, trenzas=trenzas, nailon=nailon, cuero=cuero,
             popelina=popelina, pana=pana, lana=lana, saten=saten)
