"""Jaula exterior: parte de la jaula oficial y solo desplaza, hacia fuera, lo que cubre la prenda."""
import numpy as np
from scipy.sparse import coo_matrix, csr_matrix, diags, identity, kron
from scipy.sparse.linalg import splu

from . import geom
from .cuerpo import PARTES, cuerpo, triangulos
from .gl import normales
from .malla import suavizar

GRUPO = np.array([0, 0, 3, 1, 1, 1, 2, 2, 2, 4, 4, 4, 5, 5, 5])   # tronco, brazos, cabeza, piernas


def ajustar(S, margen=.018, vueltas=14, suavidad=.8, tangente=1.):
    B = cuerpo()
    V, F = B.JV, B.JF
    # los vértices coincidentes (cortes de UV) se mueven juntos
    uni, inv = np.unique(V.round(4), axis=0, return_inverse=True)
    inv = inv.ravel()
    Fu = inv[F].astype(np.int32)
    Fu = Fu[(Fu[:, 0] != Fu[:, 1]) & (Fu[:, 1] != Fu[:, 2]) & (Fu[:, 2] != Fu[:, 0])]
    Vu = np.zeros_like(uni)
    Vu[inv] = V
    E = np.unique(np.sort(np.vstack([Fu[:, [0, 1]], Fu[:, [1, 2]], Fu[:, [2, 0]]]), 1), axis=0)
    N = suavizar(normales(Vu, Fu), E, .5, 2)
    N /= np.linalg.norm(N, axis=1, keepdims=True)
    pv = np.zeros(len(uni), int)
    pv[inv] = GRUPO[B.parte_jaula]
    base = S.e["base"]
    if base == "falda":
        pv[(pv == 4) | (pv == 5)] = 0
    if base == "superior" and S.V[:, 1].min() < -.2:
        pv[(pv == 4) | (pv == 5)] = 0
    gf = pv[Fu].min(1).astype(np.int64)
    gf[(pv[Fu] == 0).any(1)] = 0
    # muestras de la cara exterior: vértices, centros y mitades de arista
    vale = np.ones(S.n_cara, bool)
    k = [i for i, p in enumerate(S.pat.paneles) if p.info.get("forma") == "capucha"]
    vale &= ~np.isin(S.panel_tri, k)                    # la capucha sobresale: se queda fuera de la jaula
    T = S.F[:S.n_cara][vale]
    bar = np.vstack([np.eye(3), np.full((1, 3), 1 / 3), [[.5, .5, 0], [0, .5, .5], [.5, 0, .5]]])
    X = np.einsum("sk,fka->fsa", bar, S.V[T]).reshape(-1, 3)
    w = np.stack([S.W[:, GRUPO == g].sum(1) for g in range(6)], 1)
    if base != "pantalon":
        w[:, 0] += w[:, 4] + w[:, 5]
        w[:, 4:] = 0
    g = np.einsum("sk,fkg->fsg", bar, w[T]).reshape(-1, 6).argmax(1).astype(np.int64)
    # ajuste asimétrico: castiga mucho que la tela asome y poco que sobre aire, con desplazamiento suave
    n = len(Vu)
    lap = coo_matrix((np.r_[-np.ones(2 * len(E))], (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), (n, n)).tocsr()
    lap = diags(1 / np.maximum(-np.asarray(lap.sum(1)).ravel(), 1)) @ (lap - diags(np.asarray(lap.sum(1)).ravel()))
    _, c, _ = geom.cercano(X, Vu, Fu, g, gf)
    X, g, c = X[c >= 0], g[c >= 0], c[c >= 0]
    toca = np.zeros(n)
    toca[np.unique(Fu[c])] = 1
    for _ in range(1):                                   # un anillo más alrededor para que la transición sea suave
        toca = np.maximum(toca, (suavizar(toca[:, None], E, 1., 1)[:, 0] > .34) * (pv != 3) * 1.)
    libre = np.where(toca > 0)[0]
    Lr = lap[:, libre]
    Lr = Lr[np.asarray(np.abs(Lr).sum(1)).ravel() > 0]
    LL = kron(Lr.T @ Lr, identity(3))
    D, m_ = np.zeros((n, 3)), len(X)
    # el movimiento va sobre todo en la dirección de la normal, como recomienda la guía de jaulas
    blo = (np.eye(3)[None] - N[libre][:, :, None] * N[libre][:, None, :]) * tangente + np.eye(3) * 2e-3
    ii = np.arange(len(libre) * 3).reshape(-1, 3)
    TT = csr_matrix((blo.ravel(), (np.repeat(ii, 3, 1).ravel(), np.tile(ii, (1, 3)).ravel())), (3 * len(libre),) * 2)
    peso = np.ones(m_)
    for s in range(vueltas):
        C = Vu + D
        q, c, _ = geom.cercano(X, C, Fu, g, gf)
        A, B1, C1 = C[Fu[c, 0]], C[Fu[c, 1]], C[Fu[c, 2]]
        nn = np.cross(B1 - A, C1 - A)
        ar = np.linalg.norm(nn, axis=1, keepdims=True)
        nn /= np.maximum(ar, 1e-12)
        b1 = (np.cross(C1 - B1, q - B1) * nn).sum(1) / np.maximum(ar[:, 0], 1e-12)
        b2 = (np.cross(A - C1, q - C1) * nn).sum(1) / np.maximum(ar[:, 0], 1e-12)
        be = np.clip(np.stack([b1, b2, 1 - b1 - b2], 1), 0, 1)
        r = ((X - q) * nn).sum(1) + margen
        w_ = np.where(r > 0, peso, .012)
        peso = np.where(r > .002, np.minimum(peso * 2.2, 300), peso)
        fi = np.repeat(np.arange(m_), 9)
        co = (Fu[c][:, :, None] * 3 + np.arange(3)).reshape(m_, -1).ravel()
        J = csr_matrix(((be[:, :, None] * nn[:, None]).reshape(-1), (fi, co)), (m_, 3 * n))
        t = J @ D.ravel() + r
        J = J[:, (libre[:, None] * 3 + np.arange(3)).ravel()]
        M = J.T @ diags(w_) @ J + suavidad * LL + TT
        D[libre] = splu(M.tocsc()).solve(J.T @ (w_ * t)).reshape(-1, 3)
        if s > 5 and (r > .004).mean() < .01:
            break
    # Roblox pide que ningún punto movido de la jaula quede a más de 0,60 studs de la prenda; desde la interior puede alejarse lo que haga falta
    lejos = max(.57, float(np.linalg.norm(X - geom.cercano(X, Vu, Fu, g, gf)[0], axis=1).max()) + margen)
    # nunca hacia dentro, ni más lejos de lo que admite el validador, ni al otro lado entre las piernas
    N0 = normales(Vu, Fu)

    def limites(D):
        h = (D * N0).sum(1)
        D = D + N0 * np.where(toca > 0, np.maximum(.002 - h, 0), 0)[:, None]
        l = np.linalg.norm(D, axis=1)
        D = D * np.minimum(1, lejos / np.maximum(l, 1e-9))[:, None]
        for lado, gr in ((1, 4), (-1, 5)):
            x, x0 = (Vu + D)[:, 0] * lado, Vu[:, 0] * lado
            tope = np.minimum(.003, x0)                  # si la plantilla ya está más cerca del centro, no la mete
            m = (pv == gr) & (Vu[:, 1] < -.35) & (x < tope)
            D[m, 0] = ((tope - x0) * lado)[m]
        h = (D * N0).sum(1)                              # y vuelve a asegurar que nada quede hacia dentro
        return D + N0 * np.where(toca > 0, np.maximum(2e-4 - h, 0), 0)[:, None]

    D = limites(D)
    base_c = geom.cruces(Vu, Fu)
    for _ in range(25):                                  # donde la jaula se cruce consigo misma (axilas), alisa
        ma = geom.cruces(Vu + D, Fu) & ~base_c
        if not ma.any():
            break
        f = np.zeros(n)
        f[np.unique(Fu[ma])] = .5
        D = limites(suavizar(D, E, (f * toca)[:, None], 1) * (1 - .04 * f[:, None]))
    FP = S.F.astype(np.int32)
    for _ in range(30):                                  # los que se queden lejos de la tela se acercan a ella, o vuelven a su sitio si están en el borde
        m = np.where((toca > 0) & (np.linalg.norm(D, axis=1) > 1e-6))[0]
        q, _, h = geom.cercano((Vu + D)[m], S.V, FP, np.full(len(m), -1), np.zeros(len(FP), np.int64))
        mal = h > .565
        if not mal.any():
            break
        i = m[mal]
        fuera = ((q[mal] - (Vu + D)[i]) * N0[i]).sum(1) > 0      # la tela está más afuera: empuja; si no, recoge
        D[i] = np.where(fuera[:, None], D[i] + N0[i] * .05, D[i] * .8)
    # En las puntas de los pies la normal puede apuntar en sentido opuesto
    # al bajo. Dejar intactos los puntos que no alcanzan la tela.
    m = np.flatnonzero(np.linalg.norm(D, axis=1) > 1e-6)
    if len(m):
        _, _, h = geom.cercano((Vu + D)[m], S.V, FP, np.full(len(m), -1), np.zeros(len(FP), np.int64))
        D[m[h > .59]] = 0
    OV = V + D[inv]
    tocado, d = toca > 0, np.linalg.norm(D, axis=1)
    return dict(V=OV, tocado=tocado[inv], d=d[inv])


def empujar(V, W, debajo):
    """La prenda (V, W) puesta encima de otra: cada punto se aparta lo que la jaula exterior de la de debajo sobresale de la interior,
    que es como Roblox superpone la ropa en capas."""
    B = cuerpo()
    uni, inv = np.unique(B.JV.round(4), axis=0, return_inverse=True)
    F = inv.ravel()[B.JF].astype(np.int32)
    D = np.zeros_like(uni)
    D[inv.ravel()] = debajo - B.JV
    parte = np.zeros(len(uni), int)
    parte[inv.ravel()] = GRUPO[B.parte_jaula]
    gf = parte[F].min(1).astype(np.int64)
    out = V.copy()
    for g in np.unique(GRUPO):
        w = W[:, GRUPO == g].sum(1)
        m = np.where(w > 0)[0]
        if len(m):
            q, c, _ = geom.cercano(V[m], uni, F, np.full(len(m), g), gf)
            ok = c >= 0
            out[m[ok]] += w[m[ok], None] * (geom.baricentricas(q[ok], uni[F[c[ok]]])[:, :, None] * D[F[c[ok]]]).sum(1)
    return out
