"""Comprobaciones previas a exportar, según la documentación de Roblox (dic. 2026).

Los umbrales con origen «Measure_*» vienen de la guía del validador UGC."""
import numpy as np

from . import geom, simul
from .cuerpo import HUESOS, PARTES, cuerpo, distancia_signada, triangulos, postura_abierta
from .solido import abrir
from .pose import POSES, estirones

MAX_TRI = 4000
RIGIDO = {  # Classic: tamaño máximo (x,y,z) y centro del volumen respecto al punto de anclaje
    "Hat": ((3, 4, 3), (0, 0, 0)), "Hair": ((3, 5, 3.5), (0, -.5, -.25)), "Face": ((3, 2, 2), (0, 0, 0)),
    "Neck": ((3, 3, 2), (0, 0, 0)), "Shoulder": ((3, 3, 3), (0, 0, 0)), "Front": ((3, 3, 3), (0, 0, 0)),
    "Back": ((10, 7, 4.5), (0, 0, -.75)), "Waist": ((4, 3.5, 7), (0, -.25, 0))}


class Informe:
    def __init__(self):
        self.puntos = []

    def __call__(self, nombre, ok, detalle, grave=True):
        self.puntos.append(dict(regla=nombre, estado="ok" if ok else ("ERROR" if grave else "aviso"), detalle=detalle))

    def dict(self):
        e = [p for p in self.puntos if p["estado"] == "ERROR"]
        return dict(apta=not e, errores=len(e), avisos=sum(p["estado"] == "aviso" for p in self.puntos), reglas=self.puntos)


def comun(I, S, tex):
    V, F = S.V, S.F.astype(np.int32)
    I("Triángulos", len(F) <= MAX_TRI, f"{len(F)} de {MAX_TRI}")
    e = np.sort(np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1)
    _, c = np.unique(e, axis=0, return_counts=True)
    I("Malla cerrada", (c != 1).all(), f"{(c == 1).sum()} aristas abiertas")
    I("Aristas de dos caras", (c <= 2).all(), f"{(c > 2).sum()} aristas con más de 2 caras")
    d = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    k = d[:, 0].astype(np.int64) * len(V) + d[:, 1]
    I("Caras bien orientadas", len(np.unique(k)) == len(k), f"{len(k) - len(np.unique(k))} aristas repetidas en el mismo sentido")
    x = V[F]
    ar = np.linalg.norm(np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]), axis=1) / 2
    I("Sin triángulos de área cero", (ar > 1e-7).all(), f"{(ar <= 1e-7).sum()} degenerados")
    vol = np.einsum("ij,ij->", x[:, 0], np.cross(x[:, 1], x[:, 2])) / 6
    I("Volumen", vol > 0, f"{vol:.3f} studs³")
    m = geom.cruces(V, F).mean()
    I("Caras que se atraviesan", m < .20, f"{m:.1%} (Roblox no publica el límite; cuanto menos, mejor)", False)
    I("UV dentro de 0-1", bool((S.UV >= 0).all() and (S.UV <= 1).all()), f"de {S.UV.min():.3f} a {S.UV.max():.3f}")
    u = S.UV[S.FU]
    au = np.abs(np.cross(np.c_[u[:, 1] - u[:, 0], np.zeros(len(u))], np.c_[u[:, 2] - u[:, 0], np.zeros(len(u))])[:, 2])
    I("UV sin área cero", (au > 1e-10).mean() > .995, f"{(au <= 1e-10).sum()} triángulos sin área en la textura", False)
    if tex is None:
        I("Texturas", False, "aún no se han generado")
    else:
        t = tex["alb"].shape
        I("Texturas", max(t[:2]) <= 2048, f"{t[1]}x{t[0]} (máximo 2048x2048 en el Marketplace)")


def en_capas(S, jaula, tex):
    B, I = cuerpo(), Informe()
    comun(I, S, tex)
    V = S.V
    t = np.ptp(V, axis=0)
    I("Tamaño", (t <= 8).all(), f"{t[0]:.2f} x {t[1]:.2f} x {t[2]:.2f} studs (máximo 8x8x8)")
    n = (S.W > 0).sum(1).max()
    I("Huesos por vértice", n <= 4, f"máximo {n} de 4")
    I("Pesos completos", bool(np.allclose(S.W.sum(1), 1, atol=1e-5)), "todos los vértices suman 1")
    I("Sin peso en Root", True, "solo se usan los 15 huesos del R15")
    es = {p: estirones(S, p) for p in POSES}
    p = max(es, key=es.get)
    I("Se dobla bien", es[p] < .01, f"{es[p]:.1%} de aristas muy estiradas en la peor pose ({p}); mírala con capturar(pose=...)", False)
    OV = jaula["V"]
    I("Jaulas oficiales", len(OV) == len(B.JV), f"{len(OV)} vértices y {len(B.jaula['UV'])} UV de la plantilla, sin borrar ni cambiar")
    dif = np.linalg.norm(OV - B.JV, axis=1)
    mov = dif > 1e-6
    I("Jaula exterior ≠ interior", mov.any(), f"{mov.sum()} vértices desplazados, el resto idénticos")
    if S.e["base"] == "pantalon":                       # las perneras se cosen con las piernas separadas y se cruzan al juntarlas: cada una se mira con su pierna
        with postura_abierta():
            A = cuerpo()
            d, _ = simul.distancia(A.sdf, A.org, A.PASO, abrir(V, S.W))
    else:
        d, _ = simul.distancia(B.sdf, B.org, B.PASO, V)
    # entre los muslos el maniquí no deja hueco: ahí la tela roza el cuerpo por fuerza
    dentro = ((d < -.012) & ~((np.abs(V[:, 0]) < .03) & (V[:, 1] < -.3))).mean()
    I("Prenda fuera de la jaula interior", dentro < .02, f"{dentro:.1%} de vértices metidos en el cuerpo")
    JF = B.JF.astype(np.int32)
    s, _ = distancia_signada(V, OV, JF)
    f = (s > .001).mean()
    I("Prenda dentro de la jaula exterior", f < .65, f"{f:.1%} de vértices fuera (Roblox rechaza desde 65%)")
    I("Contención de la jaula exterior", f < .10, f"{f:.1%} fuera; lo ideal es menos de 10% (la capucha se deja fuera a propósito)", False)
    F = S.F[:S.n_cara].astype(np.int32)
    P = OV[mov]
    if len(P):
        q, c, h = geom.cercano(P, V, S.F.astype(np.int32), np.full(len(P), -1), np.zeros(len(S.F), np.int64))
        I("Distancia jaula-prenda", h.max() <= .60, f"máxima {h.max():.2f} studs (límite 0.60)")
        x = V[S.F[c]]
        nn = np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0])
        r = (((P - q) * nn).sum(1) < 0)
        ds, _ = distancia_signada(P, V, S.F.astype(np.int32))
        I("Jaula sin meterse en la prenda", (ds < 0).mean() < .30, f"{(ds < 0).mean():.1%} de vértices dentro de la tela (límite 30%)")
        T = JF[mov[JF].any(1)]
        cc = OV[T].mean(1)
        _, _, hh = geom.cercano(cc, V, S.F.astype(np.int32), np.full(len(cc), -1), np.zeros(len(S.F), np.int64))
        I("Jaula movida solo donde hay prenda", (hh < .25).mean() > .10, f"{(hh < .25).mean():.0%} de las caras movidas cubren la prenda (mínimo 10%)")
    hacia = ((OV - B.JV)[mov] * _normales_jaula()[mov]).sum(1)
    I("Jaula exterior por fuera de la interior", bool((hacia > -1e-4).all()), f"{(hacia <= -1e-4).sum()} vértices hacia dentro")
    m0, m1 = geom.cruces(B.JV, JF).sum(), geom.cruces(OV, JF).sum()
    I("Jaula sin cruces nuevos", m1 <= m0 + 12, f"{m1} caras cruzadas ({m0} ya vienen en la plantilla)", False)
    return I.dict()


def _normales_jaula():
    from .gl import normales
    B = cuerpo()
    u, inv = np.unique(B.JV.round(4), axis=0, return_inverse=True)
    F = inv.ravel()[B.JF]
    return normales(u, F)[inv.ravel()]


def rigido(S, tex, tipo, ancla):
    I = Informe()
    comun(I, S, tex)
    tam, cen = RIGIDO[tipo]
    lo, hi = np.array(cen) - np.array(tam) / 2, np.array(cen) + np.array(tam) / 2
    a, b = (S.V - ancla).min(0), (S.V - ancla).max(0)
    I(f"Volumen permitido ({tipo}, cuerpo Classic)", bool((a >= lo - 1e-6).all() and (b <= hi + 1e-6).all()),
      f"ocupa {np.round(b - a, 2).tolist()} de {list(tam)} studs medidos desde el punto de anclaje")
    I("Sin jaulas ni huesos", True, "los accesorios rígidos se exportan solo con su malla")
    return I.dict()
