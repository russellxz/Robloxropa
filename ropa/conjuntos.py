"""Conjuntos guardados: cada uno es una pestaña de la ventana.

prendas/conjuntos.json      {"Fuego": ["FuegoPantalon", "FuegoChaqueta"], ...}   de dentro afuera
prendas/_vistas/<n>.npz     lo que dibuja la ventana, ya vestido sobre el avatar (se rehace solo si cambia la ropa o el avatar)"""
import hashlib
import json
import os
import re
from pathlib import Path

import numpy as np

from .cuerpo import RAIZ

PRENDAS = RAIZ / "prendas"
OTRA = os.environ.get("ROPA_CONJUNTOS")                  # colección suelta, abierta con «python -m ropa coleccion»
LISTA, VISTAS = Path(OTRA) if OTRA else PRENDAS / "conjuntos.json", PRENDAS / "_vistas"


def usar(archivo):
    """Cambia la lista de conjuntos en este proceso y en los que él abra."""
    global LISTA, OTRA
    if Path(archivo).resolve() == (PRENDAS / "conjuntos.json").resolve():
        return
    OTRA = os.environ["ROPA_CONJUNTOS"] = str(Path(archivo).resolve())
    LISTA = Path(OTRA)


def leer():
    try:
        d = json.loads(LISTA.read_text(encoding="utf-8-sig"))
        return {str(k): [str(p) for p in v] for k, v in d.items() if isinstance(v, list) and v}
    except (OSError, ValueError, AttributeError):
        return {}


def archivo(nombre):
    return VISTAS / (re.sub(r"[^A-Za-z0-9]+", "_", nombre) + "_" + hashlib.sha1(((OTRA or "") + nombre).encode()).hexdigest()[:6] + ".npz")


def huella(prendas):
    """Cambia si cambia alguna prenda o las medidas del avatar."""
    h = hashlib.sha1()
    for p in prendas:
        f = PRENDAS / p / "diseño.json"
        h.update(p.encode() + (f.read_bytes() if f.exists() else b"?"))
    f = RAIZ / "avatar" / "medidas.json"
    h.update(f.read_bytes() if f.exists() else b"maniqui")
    return h.hexdigest()


def al_dia(nombre, prendas):
    f = archivo(nombre)
    if not f.exists():
        return False
    try:
        with np.load(f) as z:
            return str(z["huella"]) == huella(prendas)
    except Exception:
        return False


def pendientes():
    return [n for n, p in leer().items() if not al_dia(n, p)]


def cargar(nombre):
    with np.load(archivo(nombre)) as z:
        return json.loads(str(z["cab"])), {k: z[k] for k in z.files if k not in ("cab", "huella")}


def _mitad(t, tope=1024):
    while t.shape[0] > tope:                             # la ventana no necesita más
        t = t.reshape(t.shape[0] // 2, 2, t.shape[1] // 2, 2, 3).mean((1, 3)).astype(np.uint8)
    return t


def guardar_vista(nombre, prendas, datos):
    VISTAS.mkdir(parents=True, exist_ok=True)
    m = {}
    for k, v in datos.items():
        v = np.asarray(v)
        m[k] = _mitad(v) if v.dtype == np.uint8 else v.astype(np.float32 if v.dtype.kind == "f" else np.int32)
    cab = dict(que="prenda", nombre=nombre, texto=" + ".join(prendas), color=[.6, .63, .7])
    if len(prendas) > 1:
        cab["capas"] = len(prendas)
    f = archivo(nombre)
    t = f.with_suffix(".parte")
    with open(t, "wb") as s:
        np.savez(s, cab=json.dumps(cab), huella=huella(prendas), **m)
    os.replace(t, f)                                     # la ventana nunca lee un archivo a medias
    return cab, m


def guardar_lista(d):
    PRENDAS.mkdir(parents=True, exist_ok=True)
    t = LISTA.with_suffix(".parte")
    t.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf8")
    os.replace(t, LISTA)
