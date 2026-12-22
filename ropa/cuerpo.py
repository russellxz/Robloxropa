"""Maniquí oficial de Roblox: malla visible, jaulas, esqueleto R15 y campo de distancias."""
import contextlib
import copy
import functools
import os
from pathlib import Path

import numba as nb
import numpy as np

from . import fbx

RAIZ = Path(__file__).resolve().parent.parent
PLANTILLAS = RAIZ / "plantillas"
MANIQUI = PLANTILLAS / "maniqui" / "ClassicMannequin_With-Cages.fbx"
CACHE = Path(os.path.expanduser("~")) / ".robloxropa"

PARTES = ["LowerTorso", "UpperTorso", "Head", "LeftUpperArm", "LeftLowerArm", "LeftHand",
          "RightUpperArm", "RightLowerArm", "RightHand", "LeftUpperLeg", "LeftLowerLeg", "LeftFoot",
          "RightUpperLeg", "RightLowerLeg", "RightFoot"]
PADRE = {"HumanoidRootNode": "Root", "LowerTorso": "HumanoidRootNode", "UpperTorso": "LowerTorso", "Head": "UpperTorso"}
for _l in ("Left", "Right"):
    PADRE.update({_l + "UpperArm": "UpperTorso", _l + "LowerArm": _l + "UpperArm", _l + "Hand": _l + "LowerArm",
                  _l + "UpperLeg": "LowerTorso", _l + "LowerLeg": _l + "UpperLeg", _l + "Foot": _l + "LowerLeg"})
HUESOS = ["Root"] + list(PADRE)


def geometrias(ruta):
    """{nombre del modelo: geometría} con vértices, polígonos y UV sin alterar."""
    r, _ = fbx.leer(ruta)
    O = r.uno("Objects")
    g = {n.props[0]: n for n in O.todos("Geometry")}
    m = {n.props[0]: n for n in O.todos("Model")}
    out = {}
    for c in r.uno("Connections").hijos:
        if c.props[1] in g and c.props[2] in m:
            n = g[c.props[1]]
            u = n.uno("LayerElementUV")
            I = n.uno("PolygonVertexIndex").props[0].astype(np.int32)
            fin = np.where(I < 0)[0]
            I[fin] = ~I[fin]
            out[m[c.props[2]].props[1].split("\0")[0]] = dict(
                V=n.uno("Vertices").props[0].reshape(-1, 3).copy(), I=I, fin=fin,
                UV=u.uno("UV").props[0].reshape(-1, 2).copy(), UI=u.uno("UVIndex").props[0].copy())
    return out


def triangulos(g):
    F, a = [], 0
    for b in g["fin"]:
        p = g["I"][a:b + 1]
        F += [(p[0], p[k], p[k + 1]) for k in range(1, len(p) - 1)]
        a = b + 1
    return np.array(F, np.int32)


@nb.njit(fastmath=True, cache=True)
def punto_tri(p, a, b, c):
    """Punto del triángulo abc más cercano a p."""
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = (ab * ap).sum(), (ac * ap).sum()
    if d1 <= 0 and d2 <= 0:
        return a
    bp = p - b
    d3, d4 = (ab * bp).sum(), (ac * bp).sum()
    if d3 >= 0 and d4 <= d3:
        return b
    vc = d1 * d4 - d3 * d2
    if vc <= 0 and d1 >= 0 and d3 <= 0:
        return a + ab * (d1 / (d1 - d3))
    cp = p - c
    d5, d6 = (ab * cp).sum(), (ac * cp).sum()
    if d6 >= 0 and d5 <= d6:
        return c
    vb = d5 * d2 - d1 * d6
    if vb <= 0 and d2 >= 0 and d6 <= 0:
        return a + ac * (d2 / (d2 - d6))
    va = d3 * d6 - d5 * d4
    if va <= 0 and (d4 - d3) >= 0 and (d5 - d6) >= 0:
        return b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6)))
    s = 1. / (va + vb + vc)
    return a + ab * (vb * s) + ac * (vc * s)


@nb.njit(parallel=True, fastmath=True, cache=True)
def distancia_signada(P, V, F):
    """Distancia a una malla cerrada (negativa dentro) y triángulo más cercano."""
    out, cual = np.empty(len(P)), np.empty(len(P), np.int32)
    cen = np.empty((len(F), 3))
    rad = np.empty(len(F))
    for i in range(len(F)):
        c = (V[F[i, 0]] + V[F[i, 1]] + V[F[i, 2]]) / 3
        cen[i] = c
        rad[i] = max(np.sqrt(((V[F[i, 0]] - c) ** 2).sum()), np.sqrt(((V[F[i, 1]] - c) ** 2).sum()), np.sqrt(((V[F[i, 2]] - c) ** 2).sum()))
    for i in nb.prange(len(P)):
        p = P[i]
        best, bi, w = 1e18, 0, 0.
        for t in range(len(F)):
            A, B, C = V[F[t, 0]], V[F[t, 1]], V[F[t, 2]]
            ax, ay, az = A[0] - p[0], A[1] - p[1], A[2] - p[2]
            bx, by, bz = B[0] - p[0], B[1] - p[1], B[2] - p[2]
            cx, cy, cz = C[0] - p[0], C[1] - p[1], C[2] - p[2]
            la, lb, lc = np.sqrt(ax * ax + ay * ay + az * az), np.sqrt(bx * bx + by * by + bz * bz), np.sqrt(cx * cx + cy * cy + cz * cz)
            det = ax * (by * cz - bz * cy) - ay * (bx * cz - bz * cx) + az * (bx * cy - by * cx)
            den = la * lb * lc + (ax * bx + ay * by + az * bz) * lc + (bx * cx + by * cy + bz * cz) * la + (cx * ax + cy * ay + cz * az) * lb
            w += np.arctan2(det, den)
            dc = np.sqrt((cen[t, 0] - p[0]) ** 2 + (cen[t, 1] - p[1]) ** 2 + (cen[t, 2] - p[2]) ** 2) - rad[t]
            if dc < best:
                q = punto_tri(p, A, B, C)
                d = np.sqrt((q[0] - p[0]) ** 2 + (q[1] - p[1]) ** 2 + (q[2] - p[2]) ** 2)
                if d < best:
                    best, bi = d, t
        out[i] = -best if w > np.pi else best
        cual[i] = bi
    return out, cual


class Cuerpo:
    PASO = .035

    def __init__(self):
        if not MANIQUI.exists():
            raise FileNotFoundError(f"Falta la plantilla oficial {MANIQUI}. Ejecuta: python -m ropa.instalar")
        g = geometrias(MANIQUI)
        self.jaula = g["_InnerCage"]
        self.JV, self.JF = self.jaula["V"], triangulos(self.jaula)
        V, F, n = [], [], 0
        self.parte = np.concatenate([np.full(len(g[p + "_Geo"]["V"]), k) for k, p in enumerate(PARTES)])
        for p in PARTES:
            q = g[p + "_Geo"]
            V.append(q["V"])
            F.append(triangulos(q) + n)
            n += len(q["V"])
        self.V, self.F = np.vstack(V), np.vstack(F)
        self._partes_y_huesos(g)
        self._campo()

    def _partes_y_huesos(self, g):
        """Qué parte del cuerpo es cada vértice de la jaula, y dónde está cada articulación."""
        from scipy.spatial import cKDTree
        arb = cKDTree(self.JV)
        en = {}
        for p in PARTES:
            _, i = arb.query(g[p + "_OuterCage"]["V"])
            en[p] = set(i.tolist())
        cen = lambda a, b: self.JV[sorted(en[a] & en[b])].mean(0)
        J = {"Root": np.zeros(3), "HumanoidRootNode": np.zeros(3), "LowerTorso": np.zeros(3)}
        for h, pad in PADRE.items():
            if h not in J:
                J[h] = cen(pad, h)
        J["UpperTorso"][0] = J["Head"][0] = 0
        for a in ("UpperArm", "LowerArm", "Hand", "UpperLeg", "LowerLeg", "Foot"):  # simetría exacta
            m = (J["Left" + a] + J["Right" + a] * [-1, 1, 1]) / 2
            J["Left" + a], J["Right" + a] = m, m * [-1, 1, 1]
        self.huesos = J
        d = np.stack([cKDTree(g[p + "_Geo"]["V"]).query(self.JV)[0] for p in PARTES], 1)
        for k, p in enumerate(PARTES):
            d[:, k] = np.where([i in en[p] for i in range(len(self.JV))], 0, d[:, k] + 1)
        self.parte_jaula = d.argmin(1)

    def _campo(self):
        """Distancia al cuerpo (jaula interior ∪ malla visible) en una rejilla regular."""
        f = CACHE / getattr(self, "cache", f"campo_{self.PASO}.npz")
        self.org = np.array([-2.2, -2.8, -1.2])
        self.dim = np.ceil(np.array([4.4, 5.8, 2.6]) / self.PASO).astype(int)
        if f.exists():
            self.sdf = np.load(f)["d"]
            return
        ej = [self.org[k] + self.PASO * np.arange(self.dim[k]) for k in range(3)]
        P = np.stack(np.meshgrid(*ej, indexing="ij"), -1).reshape(-1, 3)
        d = distancia_signada(P, self.JV, self.JF)[0]
        self.sdf = d.reshape(self.dim).astype(np.float32)
        CACHE.mkdir(exist_ok=True)
        np.savez_compressed(f, d=self.sdf)


    def abierto(self):
        """El mismo cuerpo con las piernas separadas, que es como se cortan y se cosen los pantalones (ver postura_abierta)."""
        from .pose import giros
        B = copy.copy(self)
        R, t = giros(APERTURA, self.huesos)
        B.V = np.einsum("nij,nj->ni", R[self.parte], self.V) + t[self.parte]
        s = np.clip((self.huesos["LeftUpperLeg"][1] + .10 - self.JV[:, 1]) / .30, 0, 1)
        s = s * s * (3 - 2 * s)
        izq = np.array(["Left" in p for p in PARTES])[self.parte_jaula].astype(float)
        izq = np.where(np.abs(self.JV[:, 0]) < .012, .5, np.where(np.isin(self.parte_jaula, [0, 1]), self.JV[:, 0] > 0, izq))
        brazo = np.array(["Arm" in p or "Hand" in p for p in PARTES])[self.parte_jaula]
        s[brazo] = 0
        g = lambda k: self.JV @ R[k].T + t[k]
        l, r, c = PARTES.index("LeftUpperLeg"), PARTES.index("RightUpperLeg"), PARTES.index("LowerTorso")
        B.JV = g(c) * (1 - s)[:, None] + (g(l) * izq[:, None] + g(r) * (1 - izq)[:, None]) * s[:, None]
        B.cache = f"campo_abierto_{self.PASO}.npz"
        B._campo()
        return B


APERTURA = dict(LeftUpperLeg=(0, 0, 13), RightUpperLeg=(0, 0, -13))
_abierta = False


@functools.lru_cache(1)
def cuerpo_base():
    """El maniquí oficial en la postura de la plantilla."""
    return Cuerpo()


@functools.lru_cache(1)
def _cuerpo_abierto():
    return cuerpo_base().abierto()


def cuerpo():
    return _cuerpo_abierto() if _abierta else cuerpo_base()


def esta_abierta():
    return _abierta


@contextlib.contextmanager
def postura_abierta(si=True):
    """Mientras dura, el maniquí de trabajo tiene las piernas separadas.  En la plantilla los muslos casi se tocan: cosiendo ahí las perneras
    nacen pegadas y se rompen al andar.  La malla terminada vuelve a la postura de la plantilla (solido.reposo), que es la de las jaulas."""
    global _abierta
    antes, _abierta = _abierta, bool(si)
    try:
        yield
    finally:
        _abierta = antes
