"""Pesos del hombro para que la chaqueta no se parta al mover los brazos (opción `hombro_movil`).

Se dobla la prenda en varias posturas de brazo, se le devuelve en cada una la forma que tenía en reposo (suavizando y
reponiendo el detalle, «delta mush»), se saca lo que entre en el cuerpo, y se buscan los pesos de torso, brazo y antebrazo
que mejor repiten ese resultado con el doblez por huesos de Roblox."""
import numpy as np
from scipy.optimize import nnls
from scipy.sparse import coo_matrix, diags
from scipy.spatial import cKDTree

from .cuerpo import PARTES, cuerpo, cuerpo_base

K = {p: i for i, p in enumerate(PARTES)}
# brazo izquierdo, en grados; el derecho es su espejo
GIROS = [(0, 0, 0), (0, 0, 40), (0, 0, 80), (0, 0, 115), (0, 0, 150), (-60, 0, 5), (-90, 0, 10), (55, 0, 5), (-50, 0, 70), (-80, 0, 45), (0, 0, -8)]


def _suave(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def _ejes(P, F, vecino):
    from .gl import normales
    n = normales(P, F)
    t = P[vecino] - P
    t -= (t * n).sum(1, keepdims=True) * n
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
    return np.stack([n, t, np.cross(n, t)], -1)


def _cuerpo():
    """Puntos y normales del torso y los brazos del maniquí, con la parte a la que pertenecen."""
    from .gl import normales
    B = cuerpo()
    ok = np.isin(B.parte, [K[k] for k in ("UpperTorso", "LeftUpperArm", "RightUpperArm", "LeftLowerArm", "RightLowerArm")])
    F, N = B.F[ok[B.F].all(1)], normales(B.V, B.F)
    b = np.vstack([np.eye(3), np.full((1, 3), 1 / 3), [[.5, .5, 0], [0, .5, .5], [.5, 0, .5], [.6, .2, .2], [.2, .6, .2], [.2, .2, .6]]])
    Q, M = (np.einsum("sk,fkj->sfj", b, X[F]).reshape(-1, 3) for X in (B.V, N))
    return Q, M / np.linalg.norm(M, axis=1, keepdims=True), np.tile(B.parte[F[:, 0]], len(b))


def _saca(X, C, R, t, aire):
    Q, M, parte = C
    q, m = np.einsum("nij,nj->ni", R[parte], Q) + t[parte], np.einsum("nij,nj->ni", R[parte], M)
    T = cKDTree(q)
    for _ in range(3):
        d, i = T.query(X)
        X = X + m[i] * np.where(d < .45, np.maximum(aire - ((X - q[i]) * m[i]).sum(1), 0), 0)[:, None]
    return X


def repartir(P, F, W, vueltas=14):
    """Pesos nuevos para la cara P, F de una prenda de tronco.  W: los de partida (solido.pesos)."""
    from .pose import giros
    n, J, C = len(P), cuerpo_base().huesos, _cuerpo()
    a = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    a = np.vstack([a, a[:, ::-1]])
    A = coo_matrix((np.ones(len(a)), (a[:, 0], a[:, 1])), (n, n)).tocsr()
    A.data[:] = 1
    L = diags(.6 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A + diags(np.full(n, .4))

    def alisa(X):
        for _ in range(vueltas):
            X = L @ X
        return X
    vecino = np.zeros(n, int)
    vecino[a[:, 0]] = a[:, 1]
    s0 = alisa(P)
    d0 = np.einsum("nji,nj->ni", _ejes(s0, F, vecino), P - s0)
    sal = W.copy()
    for lado, sg in (("Left", 1), ("Right", -1)):
        h = [K["UpperTorso"], K[lado + "UpperArm"], K[lado + "LowerArm"]]
        zona = np.where((W[:, h].sum(1) > .98) & (P[:, 0] * sg > .15) & (P[:, 1] > max(J["LeftLowerArm"][1] + .18, J["UpperTorso"][1] + .10)))[0]
        filas, metas = [], []
        for g in GIROS:
            R, t = giros({lado + "UpperArm": (g[0], g[1] * sg, g[2] * sg)}, J)
            s = alisa(np.einsum("nk,kij,nj->ni", W, R, P) + W @ t)
            metas.append(_saca(s + np.einsum("nij,nj->ni", _ejes(s, F, vecino), d0), C, R, t, .07)[zona])
            filas.append(np.stack([P[zona] @ R[k].T + t[k] for k in h], -1))
        filas, metas = np.concatenate(filas, 1), np.concatenate(metas, 1)
        for i, v in enumerate(zona):
            w, _ = nnls(np.vstack([filas[i], np.full((1, 3), 30.)]), np.r_[metas[i], 30.])
            sal[v] = 0
            sal[v, h] = w / w.sum()
    # en lo alto del hombro se conserva la mitad del giro en seco: con todo el reparto la tela se hunde y asoma el cuerpo
    c = .5 * _suave((P[:, 1] - 1.15) / .30)[:, None]
    return c * W + (1 - c) * sal
