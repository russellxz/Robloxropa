"""Dónde se ve cada punto de la prenda en el avatar de la persona.

Cada cuerpo de Roblox estira la tela a su manera, y un dibujo centrado en la plantilla puede acabar en un costado.  Se mide en Studio
pintando la prenda con colores según su sitio en la plantilla (studio/calibrar.lua) y fotografiándola de frente y de espaldas; aquí se
leen esas fotos.  El resultado es privado: avatar/calibra_<base>.npz"""
import numpy as np
from PIL import Image
from scipy.ndimage import median_filter, zoom
from scipy.spatial import cKDTree

from .cuerpo import RAIZ

RUTA = RAIZ / "avatar"
_cache = {}


def leer(fotos, rangos, placa, centro, escala, base, zona):
    """fotos: dict xf, xb, zf, zb (X o Z con Y; de frente o de espaldas).  placa: rectángulo de la carta de colores en la foto xf.
    centro: píxel x del eje del cuerpo; escala: píxeles por stud; zona: rectángulo (x0, y0, x1, y1) donde está la prenda."""
    I = {k: np.asarray(Image.open(v).convert("RGB"), float) for k, v in fotos.items()}
    a, b, c, d = placa
    n = 9
    C = np.array([[I["xf"][int(d - (j + .5) * (d - b) / n) - 3:int(d - (j + .5) * (d - b) / n) + 4, int(a + (i + .5) * (c - a) / n) - 3:int(a + (i + .5) * (c - a) / n) + 4].mean((0, 1))
                   for j in range(n)] for i in range(n)])
    fi = np.stack([zoom(C[..., k], 161 / n, order=1) for k in range(3)], -1)
    m = fi.shape[0]
    g = np.stack(np.meshgrid(np.linspace(0, 1, m), np.linspace(0, 1, m), indexing="ij"), -1).reshape(-1, 2)
    T = cKDTree(fi.reshape(-1, 3))
    x0, y0, x1, y1 = zona
    P, Q = [], []
    for cara, s in (("f", 1), ("b", -1)):
        v, ok = {}, True
        for e in "xz":
            im = I[e + cara][y0:y1, x0:x1]
            dd, q = T.query(im.reshape(-1, 3))
            w = g[q].reshape(*im.shape[:2], 2)
            v[e] = np.dstack([median_filter(w[..., k], 5) for k in (0, 1)])
            ok = ok & (dd.reshape(im.shape[:2]) < 14)
        yy, xx = np.mgrid[y0:y1, x0:x1]
        r = lambda k, t: rangos[k][0] + t * (rangos[k][1] - rangos[k][0])
        # el importador de Studio gira la malla media vuelta: x y z cambian de signo
        p = np.stack([-r("X", v["x"][..., 0]), r("Y", (v["x"][..., 1] + v["z"][..., 1]) / 2), -r("Z", v["z"][..., 0])], -1)
        P.append(p[ok])
        Q.append(np.stack([s * (xx[ok] - centro) / escala, -yy[ok] / escala, np.full(ok.sum(), s)], -1))
    P, Q = np.vstack(P)[::3], np.vstack(Q)[::3]
    Q[:, 1] -= Q[:, 1].min()
    np.savez_compressed(RUTA / f"calibra_{base}.npz", P=P.astype(np.float32), Q=Q.astype(np.float32))
    _cache.clear()
    return P, Q


def _datos(base):
    if base not in _cache:
        f = RUTA / f"calibra_{base}.npz"
        _cache[base] = _tabla(np.load(f), CX[base]) if f.exists() else None
    return _cache[base]


CX = dict(pantalon=.35, superior=0.)                     # centro del tubo en la plantilla
NA, NY = 48, 36


def _polar(X, cx):
    """Ángulo alrededor del tubo (0 hacia fuera, + delante) y altura.  Los dos lados del cuerpo se tratan igual."""
    return np.arctan2(X[:, 2], np.abs(X[:, 0]) - cx), X[:, 1]


def _tabla(z, cx):
    """Resume las fotos en una tabla suave por ángulo y altura: x, y y cara."""
    from scipy.ndimage import gaussian_filter
    P, Q = z["P"].astype(float), z["Q"].astype(float)
    a, y = _polar(P, cx)
    lo, hi = np.percentile(y, .1), np.percentile(y, 99.9)
    i = np.floor((a / (2 * np.pi) % 1) * NA).astype(int) % NA
    j = np.clip((y - lo) / (hi - lo) * NY, 0, NY - 1).astype(int)
    k = i * NY + j
    T, w = np.zeros((NA * NY, 3)), np.zeros(NA * NY)
    o = np.argsort(k, kind="stable")
    q = np.stack([np.abs(Q[:, 0]) if cx else Q[:, 0] * np.sign(P[:, 0]), Q[:, 1], Q[:, 2]], 1)[o]
    ks, ini = np.unique(k[o], return_index=True)
    for c, b, e in zip(ks, ini, np.r_[ini[1:], len(o)]):
        if e - b > 4:
            T[c], w[c] = np.median(q[b:e], 0), min(e - b, 60)
    T, w = T.reshape(NA, NY, 3), w.reshape(NA, NY)
    gf = lambda A, s: gaussian_filter(A, s, mode=("wrap", "nearest"))
    out = []
    for c in range(3):
        v = np.zeros((NA, NY))
        for s in (12, 6, 3, 1.6):                        # de lo grueso a lo fino: rellena los huecos y quita el ruido
            v = v + gf((T[..., c] - v) * w, s) / (gf(w, s) + (1e-3 if s > 2 else 6))
        out.append(v)
    return np.stack(out, -1), lo, hi, cx


def hay(base):
    return _datos(base) is not None


def vista(X, base):
    """Para cada punto X de la plantilla: posición en la foto del avatar (x hacia su izquierda, y hacia arriba; studs del avatar) y cara (1 delante, -1 detrás)."""
    T, lo, hi, cx = _datos(base)
    a, y = _polar(X, cx)
    u = (a / (2 * np.pi) % 1) * NA - .5
    v = np.clip((y - lo) / (hi - lo) * NY - .5, 0, NY - 1.001)
    i, j = np.floor(u).astype(int), v.astype(int)
    f, g = (u - i)[:, None], (v - j)[:, None]
    q = lambda i, j: T[i % NA, j]
    r = (q(i, j) * (1 - f) + q(i + 1, j) * f) * (1 - g) + (q(i, j + 1) * (1 - f) + q(i + 1, j + 1) * f) * g
    r[:, 0] *= np.where(X[:, 0] < 0, -1, 1)
    return r


def desplegar(V, dos, n=40):
    """V de vista().  Devuelve por punto (delante, detrás, altura): coordenada horizontal para dibujar en cada cara, que sigue por el costado
    sin cortes, en fracciones del alto de la prenda; y las mismas de -1 a 1 (±1 = costura lateral), y la cara (1 delante, -1 detrás).  dos: son dos tubos (perneras)."""
    x, y, s = V.T
    lo, hi = np.percentile(y, .2), np.percentile(y, 99.8)
    H = hi - lo
    t = (y - lo) / H
    b = np.clip((t * n).astype(int), 0, n - 1)
    sil = np.array([np.percentile(np.abs(x[b == k]), 99) if (b == k).sum() > 8 else np.nan for k in range(n)])
    k = np.arange(n)
    sil = np.interp(k, k[np.isfinite(sil)], sil[np.isfinite(sil)])
    sil = np.convolve(np.pad(sil, 2, mode="edge"), np.ones(5) / 5, "valid")
    R = np.interp(t * n - .5, k, sil)
    c = R / 2 if dos else 0 * R                          # centro del tubo
    v = np.clip((np.abs(x) - c) / (R - c), -1, 1)
    u = c + (R - c) * np.where(v > 0, .6 * v + .4 * np.arcsin(v), v)
    borde = c + (R - c) * (.6 + .4 * np.pi / 2)
    otra = np.where((v < 0) & dos, -u, 2 * borde - u)    # al otro lado: sigue por el costado, o por dentro de la pierna
    g = np.where(x < 0, -1, 1)
    f, a = np.where(s > 0, u, otra) * g, np.where(s < 0, u, otra) * g
    return np.stack([f / H, a / H, t, f / borde, a / borde, np.clip(s, -1, 1)], 1)


def coordenadas(X, N, base, usar=True, dos=True):
    """Coordenadas de dibujo de una prenda: medidas sobre el avatar o, si no las hay (o usar=False), de la propia plantilla."""
    if usar and hay(base):
        V = vista(X, base)
    else:
        V = np.stack([X[:, 0], X[:, 1], np.where(N[:, 2] >= 0, 1., -1.)], 1)
    return desplegar(V, dos)
