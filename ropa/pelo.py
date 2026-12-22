"""Solapa de pelo para una chaqueta. Se puede medir sola con python -m ropa.pelo."""
import numpy as np
from scipy.interpolate import CubicSpline


# Una mitad, del pecho al centro de la nuca. Cada fila describe la raíz,
# el extremo de los mechones y la dirección en que se ahueca el pelo.
_GUIA = np.array([
    [.100, .986, .578,  .208, .900, .591,  .00, .04, 1.00],
    [.214, 1.22, .566,  .478, .982, .628,  .04, .13, 1.00],
    [.353, 1.41, .489,  .810, 1.04, .578,  .16, .35,  .92],
    [.486, 1.49, .302, 1.151, .998, .367,  .44, .67,  .63],
    [.536, 1.51,-.046, 1.333, .914,-.062,  .64, .83, -.01],
    [.461, 1.51,-.307, 1.186, 1.01,-.419,  .44, .67, -.66],
    [.310, 1.50,-.401,  .835, 1.10,-.524,  .17, .44, -.94],
    [.160, 1.50,-.447,  .429, 1.16,-.501,  .05, .34,-1.00],
    [.000, 1.50,-.460,  .000, 1.20,-.476,  .00, .31,-1.00],
])


def _secciones(sitio, semilla):
    # En +X la solapa se recoge antes para dejar el paso a la cremallera.
    izq = _GUIA.copy()
    izq[:3, :6] += [[.168, .283, -.016, .172, .280, .002],
                    [.123, .122, -.020, .133, .126, -.002],
                    [.041, .025, -.012, .045, .030, -.004]]
    der = _GUIA * [-1, 1, 1, -1, 1, 1, -1, 1, 1]
    t = np.linspace(-8, 8, 55)
    curva = CubicSpline(np.arange(-8, 9), np.vstack([der, izq[-2::-1]]))
    raiz, borde, normal = np.split(curva(t), 3, axis=1)
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    if sitio is not None:
        # La holgura real se mide en los paños del torso ya simulados.
        for panel, signo, ref in (("delantero", 1, .60), ("espalda", -1, .49)):
            puntos = [sitio.x[g.ravel()] for p, g in zip(sitio.pat.paneles, sitio.alta.rej)
                      if p.nombre.startswith(panel)]
            if puntos:
                v = np.vstack(puntos)
                z = v[(v[:, 1] > .9) & (v[:, 1] < 1.34), 2]
                if len(z):
                    ajuste = np.clip(np.percentile(z * signo, 95) - ref, -.055, .13)
                    dz = ajuste * signo * np.maximum(signo * normal[:, 2], 0)
                    raiz[:, 2] += .55 * dz
                    borde[:, 2] += dz

    # Perfil convexo y envés fino. La punta alterna en longitud y caída,
    # pero comparte sus dos aristas con el envés, sin láminas sueltas.
    rng = np.random.default_rng(semilla)
    largo = np.linalg.norm(borde - raiz, axis=1)
    volumen = np.minimum(.325, .42 * largo + .068)
    raiz[:, 1] += .105
    borde[:, 1] -= .039
    mechon = (-1.) ** np.arange(len(t)) * rng.uniform(.010, .032, len(t))
    mechon *= np.minimum(1, largo / .48)
    u = np.array([0., .045, .245, .55, .83, 1., .77, .26])
    h = np.array([0., .61, 1., .94, .56, .08, -.13, -.16])
    s = u + (mechon / largo)[:, None] * [0, 0, 0, .1, .34, 1, .18, 0]
    v = raiz[:, None] + (borde - raiz)[:, None] * s[..., None]
    v += normal[:, None] * (volumen[:, None] * h)[..., None]
    v[:, 5, 1] -= np.maximum(mechon, 0) * .56
    return v


def cuello(sitio=None, color="#c79adf", semilla=17):
    """Extra cerrado para extras.crear. sitio es opcional y admite un extras.Sitio.

    La U recorre las dos solapas pasando por la nuca. La V sigue la caída
    del pelo, con la costura escondida bajo la raíz. Cada tapa tiene su isla.
    """
    v = _secciones(sitio, semilla)
    n, m, _ = v.shape
    V = np.vstack([v.reshape(-1, 3), v[[0, -1]].mean(1)])
    caja = (3.60, 1.10)
    u = np.linspace(.10, caja[0] - .10, n)
    h = np.array([0, .12, .27, .47, .68, .82, .89, .96, 1.]) * caja[1]
    uv = np.stack(np.meshgrid(u, h, indexing="ij"), axis=-1).reshape(-1, 2)
    i, j = np.indices((n - 1, m))
    a, b = i * m + j, i * m + (j + 1) % m
    c = i * (m + 1) + j
    F, FU = [], []
    for p, q, paso, lista in ((a, b, m, F), (c, c + 1, m + 1, FU)):
        lista.extend([np.stack([p, p + paso, q + paso], -1).reshape(-1, 3),
                      np.stack([p, q + paso, q], -1).reshape(-1, 3)])
    ang = np.arange(m) * (2 * np.pi / m)
    for k, centro in enumerate((.045, caja[0] - .045)):
        vs = np.arange(m) + k * (n - 1) * m
        us = np.arange(m) + len(uv)
        uv = np.vstack([uv, np.c_[np.cos(ang), np.sin(ang)] * .035 + [centro, .50], [centro, .50]])
        for fila, polo, lista in ((vs, n * m + k, F), (us, len(uv) - 1, FU)):
            tapa = np.stack([fila, np.roll(fila, -1), np.full(m, polo)], axis=1)
            lista.append(tapa[:, ::-1] if k else tapa)
    return dict(V=V, F=np.vstack(F).astype(np.int32), uv=uv, FU=np.vstack(FU).astype(np.int32),
                caja=caja, ancla=v[n // 2, 0].copy(), pegado=True, clave="cuello", pelo=True,
                color=color, semilla=semilla, rugosidad=.88, metal=0.)


def pesos(V):
    """La nuca queda en el torso. Solo las puntas siguen parte del giro del hombro."""
    from .cuerpo import PARTES
    k = .26 * np.clip(np.abs(V[:, 0]) - .49, 0, 1)
    W = np.zeros((len(V), len(PARTES)))
    W[:, PARTES.index("UpperTorso")] = 1 - k
    for lado, signo in (("Left", 1), ("Right", -1)):
        W[:, PARTES.index(lado + "UpperArm")] = k * (V[:, 0] * signo > 0)
    return W


def fibras(u, v, semilla):
    """Hebras claras y oscuras siguiendo la dirección del pelo en el patrón UV."""
    from .telas import ruido
    v = v / 1.1
    mechon = ruido(13*u, 2*v, semilla, 3)
    x = u + .044 * np.sin(6*u + 3*v) + .023 * mechon + .006 * np.sin(50*u + 9*v)
    fino = ruido(203*x, 10*v, semilla + 8, 2)
    hebra = ruido(86*x, 5*v, semilla + 1, 3)
    brillo = np.clip(.24 + .40 * mechon + .56 * hebra + .69 * fino, .35, 1.85)
    luz = np.interp(v, [0, .1, .21, .45, .7, .84, 1], [.42, .94, 1.18, 1., .84, .49, .36])
    return brillo * luz, .002 * fino + .004 * hebra + .007 * mechon


if __name__ == "__main__":
    from . import geom
    pieza = cuello()
    V, F = pieza["V"], pieza["F"]
    print(len(F), "triángulos,", len(geom.aristas_borde(F)), "aristas abiertas,",
          geom.cruces(V, F).sum(), "caras cruzadas")
