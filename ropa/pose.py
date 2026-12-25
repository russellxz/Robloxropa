"""Dobla la prenda con el esqueleto R15, como hará Roblox al animar el avatar."""
import numpy as np
from scipy.spatial.transform import Rotation

from .cuerpo import APERTURA, PADRE, PARTES, cuerpo_base, esta_abierta

# giros en grados (x, y, z) de cada articulación; el maniquí mira hacia +z y su izquierda es +x
POSES = {
    "brazos_arriba": dict(LeftUpperArm=(0, 0, 120), RightUpperArm=(0, 0, -120)),
    "brazos_en_cruz": dict(LeftUpperArm=(0, 0, 65), RightUpperArm=(0, 0, -65)),
    "correr": dict(LeftUpperArm=(-55, 0, 0), LeftLowerArm=(-70, 0, 0), RightUpperArm=(45, 0, 0), RightLowerArm=(-60, 0, 0), UpperTorso=(8, 10, 0),
                   LeftUpperLeg=(35, 0, 0), LeftLowerLeg=(50, 0, 0), RightUpperLeg=(-55, 0, 0), RightLowerLeg=(45, 0, 0)),
    "sentado": dict(LeftUpperLeg=(-88, 0, 0), RightUpperLeg=(-88, 0, 0), LeftLowerLeg=(85, 0, 0), RightLowerLeg=(85, 0, 0),
                    LeftUpperArm=(-25, 0, 0), RightUpperArm=(-25, 0, 0)),
    "abiertas": dict(LeftUpperLeg=(0, 0, 30), RightUpperLeg=(0, 0, -30)),
    "natural": dict(LeftUpperLeg=(0, 0, 5), RightUpperLeg=(0, 0, -5)),
}


def _onda(t, dur, fase=0.):
    return np.sin(2 * np.pi * (t / dur + fase))


def _caminar(t):
    a = _onda(t, 1.05)
    r = lambda f: 6 + 38 * max(0., _onda(t, 1.05, f)) ** 1.5
    return dict(LeftUpperLeg=(-30 * a, 0, 0), RightUpperLeg=(30 * a, 0, 0), LeftLowerLeg=(r(.25), 0, 0), RightLowerLeg=(r(.75), 0, 0),
                LeftUpperArm=(28 * a, 0, 4), RightUpperArm=(-28 * a, 0, -4), LeftLowerArm=(-14 + 10 * a, 0, 0), RightLowerArm=(-14 - 10 * a, 0, 0),
                UpperTorso=(2, 6 * a, 0), LowerTorso=(0, -4 * a, 0), Head=(0, -4 * a, 0)), .05 * abs(_onda(t, 1.05, .25))


def _correr(t):
    a = _onda(t, .66)
    r = lambda f: 25 + 70 * max(0., _onda(t, .66, f))
    return dict(LeftUpperLeg=(-12 - 48 * a, 0, 0), RightUpperLeg=(-12 + 48 * a, 0, 0), LeftLowerLeg=(r(.25), 0, 0), RightLowerLeg=(r(.75), 0, 0),
                LeftUpperArm=(55 * a, 0, 8), RightUpperArm=(-55 * a, 0, -8), LeftLowerArm=(-80, 0, 0), RightLowerArm=(-80, 0, 0),
                UpperTorso=(9, 10 * a, 0), LowerTorso=(6, -6 * a, 0), Head=(-10, -6 * a, 0)), .16 * abs(_onda(t, .66, .25))


def _saludar(t):
    e = min(1., t / .5)
    return dict(RightUpperArm=(0, 0, -150 * e), RightLowerArm=(0, 0, (-8 + 26 * _onda(t, .7)) * e), LeftUpperArm=(0, 0, 4), UpperTorso=(0, 0, 3 * e), Head=(0, 0, 5 * e)), 0.


def _brazos(t):
    k = .5 - .5 * np.cos(2 * np.pi * t / 3.2)
    return dict(LeftUpperArm=(0, 0, 165 * k), RightUpperArm=(0, 0, -165 * k)), 0.


def _saltar(t):
    f = (t / 1.3) % 1
    v = max(0., np.sin(np.pi * np.clip((f - .18) / .60, 0, 1)))            # en el aire
    g = np.exp(-((f - .10) / .07) ** 2) + np.exp(-((f - .86) / .07) ** 2)  # se agacha al despegar y al caer
    return dict(LeftUpperLeg=(-38 * v - 45 * g, 0, 5), RightUpperLeg=(-8 * v - 45 * g, 0, -5), LeftLowerLeg=(55 * v + 80 * g, 0, 0), RightLowerLeg=(22 * v + 80 * g, 0, 0),
                LeftUpperArm=(25 * g, 0, 8 + 130 * v), RightUpperArm=(25 * g, 0, -8 - 130 * v), LeftLowerArm=(-15, 0, 0), RightLowerArm=(-15, 0, 0),
                UpperTorso=(12 * g, 0, 0)), 1.1 * v - .45 * g


def _bailar(t):
    a, b = _onda(t, 1.), _onda(t, 2.)
    f = 22 + 16 * abs(a)
    return dict(LowerTorso=(0, 10 * b, 9 * a), UpperTorso=(4, -14 * b, -14 * a), Head=(6 * abs(a), 8 * b, 6 * a),
                LeftUpperArm=(-50 - 30 * a, 0, 55 + 45 * b), RightUpperArm=(-50 + 30 * a, 0, -55 + 45 * b),
                LeftLowerArm=(-75 - 25 * a, 0, 0), RightLowerArm=(-75 + 25 * a, 0, 0),
                LeftUpperLeg=(-f - 10 * a, 0, 10 - 9 * a), RightUpperLeg=(-f + 10 * a, 0, -10 - 9 * a),
                LeftLowerLeg=(1.7 * f, 0, 0), RightLowerLeg=(1.7 * f, 0, 0)), -.12 - .10 * abs(a)


# movimientos para la ventana: nombre → (rótulo, función del tiempo que da los giros y cuánto sube el cuerpo)
ANIMACIONES = {
    "quieto": ("Quieto", lambda t: ({}, 0.)), "caminar": ("Caminar", _caminar), "correr": ("Correr", _correr), "saltar": ("Saltar", _saltar),
    "saludar": ("Alzar la mano", _saludar), "brazos": ("Brazos arriba", _brazos), "bailar": ("Bailar", _bailar),
    "sentarse": ("Sentarse", lambda t: (POSES["sentado"], 0.)),
    "natural": ("De pie", lambda t: (POSES["natural"], 0.)),
    "abiertas": ("Piernas abiertas", lambda t: (POSES["abiertas"], 0.)),
}


def de_animacion(nombre, t, J=None):
    """R y t de cada parte en el segundo t de una animación."""
    g, sube = ANIMACIONES[nombre][1](t)
    R, q = giros(g, J)
    return R, q + [0, sube, 0]


def giros(pose, J=None):
    """Giro R y traslación t de cada parte del cuerpo.  pose: nombre o diccionario de giros.  J: articulaciones (las del maniquí oficial si no se dan)."""
    if J is None and esta_abierta():                    # la prenda está cosida con las piernas abiertas: giros desde esa postura
        (R, t), (R0, t0) = giros(pose, cuerpo_base().huesos), giros(APERTURA, cuerpo_base().huesos)
        R = np.einsum("kij,klj->kil", R, R0)
        return R, t - np.einsum("kij,kj->ki", R, t0)
    J, M = J or cuerpo_base().huesos, {}
    G = POSES[pose] if isinstance(pose, str) else pose

    def de(h):
        if h not in J or h in ("Root", "HumanoidRootNode"):
            return np.eye(3), np.zeros(3)
        if h not in M:
            R0, t0 = de(PADRE[h])
            R = Rotation.from_euler("xyz", G.get(h, (0, 0, 0)), degrees=True).as_matrix()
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
