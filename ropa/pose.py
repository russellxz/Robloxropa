"""Dobla la prenda con el esqueleto R15, como hará Roblox al animar el avatar."""
import numpy as np
from scipy.spatial.transform import Rotation

from .cuerpo import PADRE, PARTES, cuerpo

# giros en grados (x, y, z) de cada articulación; el maniquí mira hacia +z y su izquierda es +x
POSES = {
    "brazos_arriba": dict(LeftUpperArm=(0, 0, 120), RightUpperArm=(0, 0, -120)),
    "brazos_en_cruz": dict(LeftUpperArm=(0, 0, 65), RightUpperArm=(0, 0, -65)),
    "correr": dict(LeftUpperArm=(-55, 0, 0), LeftLowerArm=(-70, 0, 0), RightUpperArm=(45, 0, 0), RightLowerArm=(-60, 0, 0), UpperTorso=(8, 10, 0),
                   LeftUpperLeg=(35, 0, 0), LeftLowerLeg=(50, 0, 0), RightUpperLeg=(-55, 0, 0), RightLowerLeg=(45, 0, 0)),
    "sentado": dict(LeftUpperLeg=(-88, 0, 0), RightUpperLeg=(-88, 0, 0), LeftLowerLeg=(85, 0, 0), RightLowerLeg=(85, 0, 0),
                    LeftUpperArm=(-25, 0, 0), RightUpperArm=(-25, 0, 0)),
}


def giros(pose, J=None):
    """Giro R y traslación t de cada parte del cuerpo.  J: articulaciones (las del maniquí oficial si no se dan)."""
    J, M = J or cuerpo().huesos, {}

    def de(h):
        if h not in J or h in ("Root", "HumanoidRootNode"):
            return np.eye(3), np.zeros(3)
        if h not in M:
            R0, t0 = de(PADRE[h])
            R = Rotation.from_euler("xyz", POSES[pose].get(h, (0, 0, 0)), degrees=True).as_matrix()
            M[h] = R0 @ R, t0 + R0 @ (J[h] - R @ J[h])
        return M[h]
    for p in PARTES:
        de(p)
    return np.stack([M[p][0] for p in PARTES]), np.stack([M[p][1] for p in PARTES])


def posar(V, W, pose, J=None):
    R, t = giros(pose, J)
    return np.einsum("nk,kij,nj->ni", W, R, V) + W @ t


def posar_cuerpo(V, parte, pose, J=None):
    return posar(V, np.eye(len(PARTES))[parte], pose, J)


def estirones(S, pose):
    """Fracción de aristas de la cara que se estiran a más del triple (tela que se queda enganchada a otro hueso)."""
    F = S.F[:S.n_cara]
    E = np.unique(np.sort(np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1), axis=0)
    l = lambda V: np.linalg.norm(V[E[:, 0]] - V[E[:, 1]], axis=1)
    a, b = l(S.V), l(posar(S.V, S.W, pose))
    return float((b > 3 * np.maximum(a, .02)).mean())
