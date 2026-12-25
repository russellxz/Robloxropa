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


def leer_fino(fotos, rx, ry, placa, centro, escala, base="superior", ancho=.86, paso=.01, crudo=None):
    """Tronco con detalle: fotos[cara][i][j], cara f o b, pintadas con X en rx[i] e Y en ry[j] (rangos solapados, coordenadas de Studio).
    Guarda dos rejillas (delante y detrás) de la plantilla a la foto; lo que la tela esconde en un pliegue se rellena entre sus dos orillas."""
    from scipy.ndimage import gaussian_filter
    n, (a, b, c, d) = 9, placa
    im = lambda f: np.asarray(Image.open(f).convert("RGB"), float)
    I = im(fotos["f"][0][0])
    C = np.array([[I[int(d - (j + .5) * (d - b) / n) - 3:int(d - (j + .5) * (d - b) / n) + 4, int(a + (i + .5) * (c - a) / n) - 3:int(a + (i + .5) * (c - a) / n) + 4].mean((0, 1))
                   for j in range(n)] for i in range(n)])
    m = 401
    fi = np.stack([zoom(C[..., k], m / n, order=1, grid_mode=False) for k in range(3)], -1)
    m = fi.shape[0]
    T = cKDTree(fi.reshape(-1, 3))
    gx, gy = np.arange(-ancho, ancho + 1e-6, paso), np.arange(min(map(min, ry)), max(map(max, ry)) + 1e-6, paso)
    sal = {}
    for cara, lado in (("f", 1), ("b", -1)):
        X, Y, wx, wy, todo = 0, 0, 0, 0, True
        for i in range(len(rx)):
            for j in range(len(ry)):
                J = im(fotos[cara][i][j])
                k = J.reshape(-1, 3).astype(np.int64) @ [65536, 256, 1]
                un, inv = np.unique(k, return_inverse=True)      # muchos píxeles repiten color: se busca cada uno una vez
                dd, q = T.query(np.stack([un >> 16, un >> 8 & 255, un & 255], 1).astype(float))
                dd, q = dd[inv.ravel()], q[inv.ravel()]
                u, v = np.unravel_index(q, (m, m))
                u, v = median_filter((u / (m - 1)).reshape(J.shape[:2]), 3), median_filter((v / (m - 1)).reshape(J.shape[:2]), 3)
                todo = todo & (dd.reshape(J.shape[:2]) < 12)
                pu, pv = np.clip(np.minimum(u - .012, .988 - u) / .03, 0, 1), np.clip(np.minimum(v - .012, .988 - v) / .03, 0, 1)
                X, wx = X + pu * (rx[i][0] + u * (rx[i][1] - rx[i][0])), wx + pu
                Y, wy = Y + pv * (ry[j][0] + v * (ry[j][1] - ry[j][0])), wy + pv
        ok = todo & (wx > .3) & (wy > .3)
        yy, xx = np.nonzero(ok)
        x, y = -(X[ok] / wx[ok]), Y[ok] / wy[ok]             # el importador gira la malla media vuelta
        k = np.abs(x) < ancho
        if crudo is not None:
            crudo[cara] = (xx[k], yy[k], x[k], y[k])
        x, y, Q = x[k], y[k], np.stack([lado * (xx[k] - centro) / escala, -yy[k] / escala], 1)
        cel = np.round((x + ancho) / paso).astype(int) * 100000 + np.round((y - gy[0]) / paso).astype(int)
        o = np.argsort(cel, kind="stable")
        ks, ini = np.unique(cel[o], return_index=True)
        fin = np.r_[ini[1:], len(o)]
        A, w = np.zeros((len(gx), len(gy), 2)), np.zeros((len(gx), len(gy)))
        for c0, i0, i1 in zip(ks, ini, fin):
            if i1 - i0 > 1:
                A[c0 // 100000, c0 % 100000], w[c0 // 100000, c0 % 100000] = np.median(Q[o[i0:i1]], 0), min(i1 - i0, 12)
        G = np.stack(np.meshgrid(gx, gy, indexing="ij"), -1)
        for tope in (.30, .12, .06):                         # se ajusta de lo grueso a lo fino y se tiran los puntos de otras capas de tela
            m0 = w > 0
            B = np.c_[np.ones(m0.sum()), G[m0]]
            cf = np.linalg.lstsq(B * w[m0][:, None], A[m0] * w[m0][:, None], rcond=None)[0]
            g = cf[0] + G @ cf[1:]
            for sg in (16, 8, 4, 2.4):
                r = (A - g) * w[..., None]
                g = g + np.stack([gaussian_filter(r[..., e], sg) for e in (0, 1)], -1) / (gaussian_filter(w, sg) + (1e-4 if sg > 4 else .8))[..., None]
            w = np.where(np.linalg.norm(A - g, axis=-1) < tope, w, 0)
        sal[cara] = g.astype(np.float32)
    np.savez_compressed(RUTA / f"calibra_{base}.npz", f=sal["f"], b=sal["b"], x0=-ancho, y0=gy[0], paso=paso)
    _cache.clear()
    return sal


def _datos(base):
    if base not in _cache:
        f = RUTA / f"calibra_{base}.npz"
        z = np.load(f) if f.exists() else None
        _cache[base] = None if z is None else {k: z[k] for k in z.files} if "paso" in z.files else _tabla(z, CX[base])
    return _cache[base]


def _rejilla(X, D):
    """vista() con las rejillas de leer_fino."""
    x0, y0, p = float(D["x0"]), float(D["y0"]), float(D["paso"])
    n, m = D["f"].shape[:2]
    u, v = np.clip((X[:, 0] - x0) / p, 0, n - 1.001), np.clip((X[:, 1] - y0) / p, 0, m - 1.001)
    i, j = u.astype(int), v.astype(int)
    f, g = (u - i)[:, None], (v - j)[:, None]
    en = lambda A: (A[i, j] * (1 - f) + A[i + 1, j] * f) * (1 - g) + (A[i, j + 1] * (1 - f) + A[i + 1, j + 1] * f) * g
    s = np.clip((X[:, 2] - .05) / .16, -1, 1)
    q = np.where(s[:, None] > 0, en(D["f"]), en(D["b"]))
    fuera = np.sign(X[:, 0]) * np.maximum(np.abs(X[:, 0]) + x0, 0) * 1.5      # las mangas siguen de largo
    return np.stack([q[:, 0] + fuera, q[:, 1] + np.minimum(X[:, 1] - y0, 0) * 2, s], 1)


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


def relieve(X, base="superior"):
    """Cuánto hay que sacar (+) o meter (-) la espalda en cada punto para que en el avatar de la persona quede sin escalones."""
    from scipy.interpolate import RegularGridInterpolator
    f = RUTA / f"relieve_{base}.npz"
    if not f.exists():
        return np.zeros(len(X))
    z = np.load(f)
    g = RegularGridInterpolator((z["x"], z["y"]), z["d"], bounds_error=False, fill_value=0.)
    return g(np.stack([np.abs(X[:, 0]), X[:, 1]], 1))


def hay(base):
    return _datos(base) is not None


def vista(X, base):
    """Para cada punto X de la plantilla: posición en la foto del avatar (x hacia su izquierda, y hacia arriba; studs del avatar) y cara (1 delante, -1 detrás)."""
    D = _datos(base)
    return _rejilla(X, D) if isinstance(D, dict) else _vista(X, *D)


def _vista(X, T, lo, hi, cx):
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
        V = np.stack([X[:, 0], X[:, 1], np.clip(N[:, 2] * 2.2, -1, 1)], 1)
    return desplegar(V, dos)
