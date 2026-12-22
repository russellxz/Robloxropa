"""Sesión de trabajo: crea, modifica, simula, texturiza, valida y exporta una prenda."""
import copy
import json
import time

import numpy as np

from . import extras, malla, prendas, simul, solido, textura, tipos
from .cuerpo import RAIZ, cuerpo

PRENDAS = RAIZ / "prendas"
COLORES = dict(base="#5b6b7d", puno=None, manga=None, cuello=None, espalda=None, forro="#3a3d44", hilo="#c9cdd3", metal="#b9bcc2",
               cierre="#23252a", boton="#e9e4d8", cordon="#f1efe9")
TELA = dict(camiseta="felpa", camisa="popelina", sueter="punto", sudadera="felpa", chaqueta="nailon", vestido="saten",
            pantalon="mezclilla", short="mezclilla", falda="lana")
DETALLES = {
    "sudadera": dict(bolsillos=[dict(tipo="canguro", ancho=.40, alto=.42, y=.20)], cordones=True),
    "chaqueta": dict(bolsillos=[dict(tipo="ribete", x=.40, y=.55, alto=.34, simetrico=True)]),
    "camisa": dict(bolsillos=[dict(tipo="parche", x=.33, y=1.0, ancho=.30, alto=.32)]),
    "pantalon": dict(bolsillos=[dict(tipo="vaquero", x=.37, y=.30, ancho=.34, alto=.30, simetrico=True, donde=["cadera"], lado=1),
                                dict(tipo="trasero", x=.35, y=.05, ancho=.34, alto=.36, simetrico=True, donde=["cadera"], lado=-1)]),
}
DETALLES["short"] = DETALLES["pantalon"]


def mezclar(a, b):
    for k, v in b.items():
        if isinstance(v, dict) and isinstance(a.get(k), dict):
            mezclar(a[k], v)
        else:
            a[k] = copy.deepcopy(v)
    return a


def especificacion(tipo, cambios=None):
    e = tipos.partida(tipo)
    e.update(tipo=tipo, tela=TELA[tipo], colores=dict(COLORES), semilla=1, calidad=5, segundos=2.2, textura=1024,
             estampado=dict(tipo="liso"), franjas=[], graficos=[], bolsillos=[], cordones=False)
    mezclar(e, copy.deepcopy(DETALLES.get(tipo, {})))
    mezclar(e, cambios or {})
    b = e["colores"]["base"]
    for k in ("puno", "manga", "cuello", "espalda"):
        e["colores"][k] = e["colores"].get(k) or b
    return e


class Prenda:
    def __init__(self, nombre, e, aviso=None):
        self.nombre, self.e, self.aviso = nombre, e, aviso or (lambda *a, **k: None)
        self.x = self.S = self.tex = self.jaula = None

    # ---------------------------------------------------------------- pasos
    def patron(self):
        e = self.e
        self.pat = getattr(prendas, e["base"])(e)
        self.pat.longitudes()
        self.alta = malla.Alta(self.pat, int(e["calidad"]))
        self.x0 = malla.suavizar(self.alta.M @ self.pat.P, self.alta.E, np.where(self.alta.borde, 0, .5)[:, None], self.alta.k)
        self.aviso("tela", self.x0, self.alta.F, texto="Patrón cosido")

    def simular(self):
        e, a, p = self.e, self.alta, self.pat
        lado = a.M @ p.lado
        t = simul.Tela(a, self.x0, cuerpo(), a.M @ p.offset, a.M @ p.fijo, np.where(np.abs(lado) > .99, np.sign(lado), 0).astype(np.int8),
                       rigidez=e["rigidez"], grosor=e["grosor"], semilla=e["semilla"], presion=e.get("presion", 0.))
        n = int(e["segundos"] * 600)
        self.x = t.correr(n, cada=max(n // 60, 1), aviso=lambda x, f: self.aviso("tela", x, a.F, texto=f"Simulando la caída de la tela… {f:.0%}")).copy()

    def construir(self):
        ex = extras.crear(self.e, self.pat, self.alta, self.x)
        self.S = solido.Solido(self.pat, self.alta, self.x, self.e, ex)
        self.avisar_malla("Malla cerrada para Roblox")

    def avisar_malla(self, texto):
        V, F, N, uv, tg = self.S.esquinas()
        self.aviso("prenda", V, F, N=N, uv=uv, tan=tg, tex=self.tex, texto=texto)

    def texturizar(self, cam):
        self.tex = textura.hornear(self.S, cam, int(self.e["textura"]))
        self.avisar_malla("Texturas listas")

    def hacer(self, cam, desde="patron"):
        """Ejecuta los pasos necesarios desde el indicado y devuelve los tiempos."""
        orden = ["patron", "simular", "construir", "texturizar"]
        t = {}
        for paso in orden[orden.index(desde):]:
            t0 = time.time()
            self.texturizar(cam) if paso == "texturizar" else getattr(self, paso)()
            t[paso] = round(time.time() - t0, 1)
        self.guardar()
        return t

    # ---------------------------------------------------------------- disco
    @property
    def carpeta(self):
        return PRENDAS / self.nombre

    def guardar(self):
        self.carpeta.mkdir(parents=True, exist_ok=True)
        (self.carpeta / "diseño.json").write_text(json.dumps(self.e, ensure_ascii=False, indent=1), encoding="utf8")
