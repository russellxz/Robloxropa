"""Saca un dibujo o logo de una foto de referencia de la persona y lo deja como PNG con transparencia, listo para bordar o estampar.
python -m ropa.calco foto.png salida.png x0 y0 x1 y1 [umbral]"""
import sys

import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation, binary_erosion, binary_fill_holes, distance_transform_edt, gaussian_filter, label


def _s(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def recorte(foto, caja, aumento=6):
    im = Image.open(foto).convert("RGB").crop(caja)
    return np.asarray(im.resize((im.width * aumento, im.height * aumento), Image.LANCZOS), np.float32) / 255


def limpiar(m, minimo, sueltas=True):
    """Quita motas y, si se pide, lo que toca el borde del recorte (costuras y piezas vecinas)."""
    L, n = label(m)
    t = np.bincount(L.ravel())
    fuera = t < minimo
    if sueltas:
        fuera[np.unique(np.r_[L[0], L[-1], L[:, 0], L[:, -1]])] = True
    fuera[0] = True
    return ~fuera[L]


def calcar(foto, caja, umbral=.42, colores=None, aumento=6, minimo=250, suelto=True, medida="valor", contorno=None, grosor=9, tapar=()):
    """colores: paleta a la que se ajusta cada punto, para quitar las sombras de la foto.  contorno: color del borde de alrededor."""
    I = recorte(foto, caja, aumento)
    v = I.max(-1) if medida == "valor" else I.max(-1) - I.min(-1)
    v = gaussian_filter(v, aumento * .22)
    for x0, y0, x1, y1 in tapar:                         # rectángulos en píxeles de la foto
        a, b = caja[:2]
        v[int((y0 - b) * aumento):int((y1 - b) * aumento), int((x0 - a) * aumento):int((x1 - a) * aumento)] = 0
    m = limpiar(v > umbral, minimo, suelto)
    cerca = binary_dilation(m, iterations=3)
    a = _s(umbral - .07, umbral + .07, v) * cerca
    C = I
    if colores is not None:
        P = np.array([[int(c[i:i + 2], 16) / 255 for i in (1, 3, 5)] for c in colores], np.float32)
        n = lambda X: X / np.maximum(X.max(-1, keepdims=True), 1e-3)
        d = ((n(I)[..., None, :] - n(P)) ** 2).sum(-1)   # por tono: la sombra no cuenta
        k = d.argmin(-1)
        w = np.stack([gaussian_filter(np.where(k == i, a, 0), aumento * .30) for i in range(len(P))], -1).argmax(-1)
        nucleo = binary_erosion(m, iterations=max(1, int(aumento * .7)))     # el filo de la foto engaña: manda el color de dentro
        q = distance_transform_edt(~nucleo, return_distances=False, return_indices=True)
        cerca = np.hypot(*(q - np.indices(m.shape))) < aumento * 1.6
        C = P[np.where(cerca, w[q[0], q[1]], w)]
    if contorno:
        c = np.array([int(contorno[i:i + 2], 16) / 255 for i in (1, 3, 5)], np.float32)
        g = gaussian_filter(binary_dilation(binary_fill_holes(m), iterations=grosor).astype(np.float32), 1.6)
        C = C * a[..., None] + c * (1 - a[..., None])
        a = np.maximum(a, _s(.3, .7, g))
    return np.dstack([C, a]).astype(np.float32)


def espejo(R, x0, x1, eje):
    """Repite a la derecha de eje (fracciones del ancho) lo que hay entre x0 y x1, en espejo."""
    w = R.shape[1]
    i = np.arange(int(x0 * w), int(x1 * w))
    j = np.round(2 * eje * w - i).astype(int)
    ok = (j >= 0) & (j < w)
    S = R.copy()
    m = R[:, i[ok], 3:]
    S[:, j[ok], :3] = R[:, i[ok], :3] * m + S[:, j[ok], :3] * (1 - m)
    S[:, j[ok], 3:] = np.maximum(m, S[:, j[ok], 3:])
    return S


def guardar(R, salida):
    # el color se extiende por fuera del borde para que no salgan halos al reducir
    Image.fromarray((np.clip(R, 0, 1) * 255 + .5).astype(np.uint8), "RGBA").save(salida)


if __name__ == "__main__":
    f, o, *n = sys.argv[1:]
    guardar(calcar(f, tuple(map(int, n[:4])), float(n[4]) if len(n) > 4 else .42), o)
