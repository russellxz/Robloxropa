"""Prueba de movimiento: recorre las animaciones y señala dónde se rompe la prenda.

Pinta de rojo el cuerpo que en reposo está tapado, de amarillo el forro y de gris la tela, y cuenta los píxeles rojos y amarillos que
se ven desde varios lados.  Es lo mismo que notaría quien mira."""
import numpy as np

from . import geom, pose
from .avatar import avatar
from .cuerpo import PARTES, cuerpo
from .gl import normales

VISTAS = ((0, 4), (45, 4), (90, 4), (180, 4), (-45, 4), (-135, 4), (0, -22), (180, -22))
VISTAS_ESTRICTAS = VISTAS + ((-90, 4), (0, -65), (180, -65))
MOMENTOS = dict(caminar=(.26, .55, .79), correr=(.16, .33, .5), saludar=(.6, 1.1), brazos=(.8, 1.6), bailar=(.12, .37, .62, .87), sentarse=(0.,), abiertas=(0.,))


def _pierna(k):
    return [PARTES.index(k + p) for p in ("UpperLeg", "LowerLeg", "Foot")]


def tapado(V, F, W, CV, parte):
    """Puntos del cuerpo que quedan por dentro de la tela en reposo."""
    gp, gf, ix = np.full(len(CV), -1), np.zeros(len(F), np.int64), np.arange(len(F))
    l, r = _pierna("Left"), _pierna("Right")
    s = (W[:, l].sum(1) - W[:, r].sum(1))[F].mean(1)
    a, b = np.where(s > -.5)[0], np.where(s < .5)[0]
    ix, gf = np.r_[a, b], np.r_[np.ones(len(a), np.int64), np.full(len(b), 2)]
    gp = np.where(np.isin(parte, l), 1, np.where(np.isin(parte, r), 2, np.where(CV[:, 0] > 0, 1, 2)))
    q, c, h = geom.cercano(CV, V, F[ix].astype(np.int32), gp, gf)
    n = normales(V, F)[F[ix[c]]].mean(1)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
    s = ((CV - q) * n).sum(1)
    ok = s < -.35 * h
    for b in bocas(F):                                  # lo que ya sale por una boca (cintura, bajos, puños) es piel a la vista
        cb, nb, r = _plano(V[b], V)
        x = CV - cb
        ok &= ~((x @ nb > -.12) & (np.linalg.norm(x, axis=1) < 2.2 * r))
    return ok


def bocas(F):
    """Contornos abiertos de la tela, cada uno como lista de vértices en orden."""
    sig = {int(a): int(b) for a, b in geom.aristas_borde(F)}
    out = []
    while sig:
        a, b = sig.popitem()
        l = [a]
        while b != a and b in sig:
            l.append(b)
            b = sig.pop(b)
        if len(l) > 5:
            out.append(np.array(l))
    return out


def _plano(X, V):
    """Centro, normal hacia fuera y radio de una boca."""
    c = X.mean(0)
    n = np.linalg.svd(X - c)[2][2]
    cerca = V[np.linalg.norm(V - c, axis=1) < 2.5 * np.linalg.norm(X - c, axis=1).max()].mean(0)
    return c, n * (1 if (c - cerca) @ n > 0 else -1), np.linalg.norm(X - c, axis=1).max()


def probar(cam, S, colocar, sobre="avatar", animaciones=None, lado=300, vistas=None, debajo=(), estricto=False):
    """Devuelve máximos por mil de piel y forro y fotos ordenadas por gravedad.

    En modo estricto para pantalones largos revisa los muslos completos aunque
    ya asomen en reposo. Las bocas de los bajos siguen delimitando la prenda.
    """
    if vistas is None:
        vistas = VISTAS_ESTRICTAS if estricto else VISTAS
    A = avatar() if sobre == "avatar" else None
    C, J, d = A or cuerpo(), A.huesos if A else cuerpo().huesos, cam.d
    r = colocar(S, False, A, None, debajo)
    V, CV = np.asarray(r[5], float), np.asarray(r[6], float)
    Fo, Fi = S.F[:S.n_cara], S.F[S.zona == 2]
    Fx = S.F[(S.zona != 2) & (np.arange(len(S.F)) >= S.n_cara)]
    ta = tapado(V, Fo, S.W, CV, C.parte)
    if estricto and S.e["base"] == "pantalon":
        # La normal del triángulo más cercano no indica contención lejos
        # de la tela. Desde abajo llegaba a contar el cuello como rotura.
        ta &= np.isin(C.parte, _pierna("Left") + _pierna("Right") +
                      [PARTES.index("LowerTorso"), PARTES.index("UpperTorso")])
        for lado_cuerpo in ("Left", "Right"):
            muslo, pierna, _ = _pierna(lado_cuerpo)
            ta |= (C.parte == muslo) | ((C.parte == pierna) & (CV[:, 1] > V[:, 1].min() + .16))
        cintura = max(V[b, 1].min() for b in bocas(Fo))
        ta |= (C.parte == PARTES.index("LowerTorso")) & (CV[:, 1] < cintura)
    m = ta[C.F].all(1)
    bs = bocas(Fo)
    foco = np.array([0, (V[:, 1].min() + V[:, 1].max()) / 2, 0])
    r_ = max(np.ptp(V[:, 1]) * .5 + .15, np.abs(V[:, [0, 2]]).max() * .95)
    dist = r_ / np.tan(np.radians(14)) * 1.25
    out, fotos = {}, []
    for a in animaciones or MOMENTOS:
        peor = (0., 0.)
        for t in MOMENTOS.get(a, (0.,)):
            R, q = pose.de_animacion(a, t, J) if a in pose.ANIMACIONES else pose.giros(a, J)
            v = np.einsum("nk,kij,nj->ni", S.W, R, V) + S.W @ q
            c = np.einsum("nij,nj->ni", R[C.parte], CV) + q[C.parte]
            d.malla("cuerpo", c, C.F[~m], color=(.75, .75, .8, 1))
            d.malla("tapado", c, C.F[m], color=(1, .02, .02, 1))
            d.malla("p", v, Fo, color=(.35, .36, .42, 1))
            Tv, Tf, k0 = [], [], 0                      # tapa las bocas: lo que se ve por ellas no es una rotura
            for b in bs:
                k = len(b)
                Tv.append(np.vstack([v[b], v[b].mean(0)]))
                i = np.arange(k)
                Tf.append(np.stack([i, (i + 1) % k, np.full(k, k)], 1) + k0)
                k0 += k + 1
            if bs:
                d.malla("bocas", np.vstack(Tv), np.vstack(Tf), color=(.2, .3, .6, 1))
            d.malla("forro", v, Fi, color=(.9, .75, .0, 1))
            if len(Fx):
                d.malla("resto", v, Fx, color=(.35, .36, .42, 1))
            for g, h in vistas:
                I = cam.foto(lado, lado, g, h, dist, foco, visibles={"cuerpo", "tapado", "p", "forro", "resto", "bocas"}).astype(int)[..., :3]
                fondo = cam_fondo(cam, lado, g, h, dist, foco)
                tela = max(int((np.abs(I - fondo).sum(-1) > 24).sum()), 1)
                rj = (I[..., 0] > 60) & (I[..., 0] > 2.2 * I[..., 1]) & (I[..., 0] > 2.2 * I[..., 2])
                am = (I[..., 0] > 50) & (I[..., 1] > .55 * I[..., 0]) & (I[..., 0] > 2 * I[..., 2])
                e = 1000 * rj.sum() / tela, 1000 * am.sum() / tela
                fotos.append((e[0] + e[1] * .3, f"{a} {t} {g},{h}", I.astype(np.uint8)))
                peor = max(peor[0], e[0]), max(peor[1], e[1])
        out[a] = tuple(round(float(x), 1) for x in peor)
    for k in ("tapado", "forro", "resto", "bocas"):
        d.quitar(k)
    d.malla("cuerpo", cuerpo().V, cuerpo().F, color=(.75, .62, .52, 1))
    fotos.sort(key=lambda f: -f[0])
    return out, fotos


_fondos = {}


def cam_fondo(cam, lado, g, h, dist, foco):
    k = lado, g, h
    if k not in _fondos:
        _fondos[k] = cam.foto(lado, lado, g, h, dist, foco, visibles=set()).astype(int)[..., :3]
    return _fondos[k]
