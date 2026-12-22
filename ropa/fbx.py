"""Lectura y escritura de FBX binario, sin dependencias externas.

El formato es un árbol de nodos; cada nodo tiene nombre, propiedades tipadas e
hijos.  Se lee cualquier versión 7.x y se escribe 7.4 (la más compatible)."""
import struct
import zlib

import numpy as np

MAGIA = b"Kaydara FBX Binary  \x00\x1a\x00"
_ARR = {"f": "<f4", "d": "<f8", "l": "<i8", "i": "<i4", "b": "u1", "c": "u1"}


class Nodo:
    __slots__ = ("nombre", "props", "hijos")

    def __init__(self, nombre, *props, hijos=None):
        self.nombre, self.props, self.hijos = nombre, list(props), list(hijos or [])

    def add(self, nombre, *props):
        n = Nodo(nombre, *props)
        self.hijos.append(n)
        return n

    def uno(self, nombre):
        return next((h for h in self.hijos if h.nombre == nombre), None)

    def todos(self, nombre):
        return [h for h in self.hijos if h.nombre == nombre]

    def p70(self):
        n = self.uno("Properties70")
        return {} if n is None else {p.props[0]: p.props[4:] for p in n.todos("P")}


# ------------------------------------------------------------------ lectura
def leer(ruta):
    with open(ruta, "rb") as f:
        d = f.read()
    if d[:21] != MAGIA[:21]:
        raise ValueError(f"{ruta} no es un FBX binario")
    ver = struct.unpack_from("<I", d, 23)[0]
    raiz, pos = Nodo(""), 27
    while True:
        n, pos = _leer_nodo(d, pos, ver)
        if n is None:
            break
        raiz.hijos.append(n)
    return raiz, ver


def _leer_nodo(d, pos, ver):
    fmt, tam = ("<QQQ", 24) if ver >= 7500 else ("<III", 12)
    fin, nprops, _ = struct.unpack_from(fmt, d, pos)
    pos += tam
    ln = d[pos]
    pos += 1
    if fin == 0:
        return None, pos
    n = Nodo(d[pos:pos + ln].decode("utf8", "replace"))
    pos += ln
    for _ in range(nprops):
        t = chr(d[pos])
        pos += 1
        if t in "YCIFDL":
            f = {"Y": "<h", "C": "<?", "I": "<i", "F": "<f", "D": "<d", "L": "<q"}[t]
            v = struct.unpack_from(f, d, pos)[0]
            pos += struct.calcsize(f)
        elif t in "SR":
            m = struct.unpack_from("<I", d, pos)[0]
            v = d[pos + 4:pos + 4 + m]
            pos += 4 + m
            if t == "S":
                v = v.decode("utf8", "replace")
        elif t in _ARR:
            cnt, enc, m = struct.unpack_from("<III", d, pos)
            raw = d[pos + 12:pos + 12 + m]
            pos += 12 + m
            v = np.frombuffer(zlib.decompress(raw) if enc else raw, _ARR[t], cnt)
        else:
            raise ValueError(f"tipo de propiedad FBX desconocido: {t!r}")
        n.props.append(v)
    while pos < fin:
        h, pos = _leer_nodo(d, pos, ver)
        if h is None:
            break
        n.hijos.append(h)
    return n, fin


# ---------------------------------------------------------------- escritura
class L(int):
    """Entero de 64 bits (identificadores)."""


class Corto(int):
    """Entero de 16 bits."""


def _prop(v):
    if isinstance(v, bool):
        return b"C" + struct.pack("<?", v)
    if isinstance(v, L):
        return b"L" + struct.pack("<q", v)
    if isinstance(v, Corto):
        return b"Y" + struct.pack("<h", v)
    if isinstance(v, (int, np.integer)):
        return b"I" + struct.pack("<i", v)
    if isinstance(v, (float, np.floating)):
        return b"D" + struct.pack("<d", v)
    if isinstance(v, str):
        b = v.encode("utf8")
        return b"S" + struct.pack("<I", len(b)) + b
    if isinstance(v, bytes):
        return b"R" + struct.pack("<I", len(v)) + v
    if isinstance(v, np.ndarray):
        k, dt = {"f": ("d", "<f8"), "i": ("i", "<i4")}[v.dtype.kind]
        if v.dtype == np.int64:
            k, dt = "l", "<i8"
        raw = np.ascontiguousarray(v.ravel(), dtype=dt).tobytes()
        z = zlib.compress(raw, 6)
        return k.encode() + struct.pack("<III", v.size, 1, len(z)) + z
    raise TypeError(type(v))


def _esc(n, base):
    nom = n.nombre.encode()
    props = b"".join(_prop(p) for p in n.props)
    cuerpo = struct.pack("B", len(nom)) + nom + props
    pos = base + 12 + len(cuerpo)
    hijos = b""
    for h in n.hijos:
        b = _esc(h, pos + len(hijos))
        hijos += b
    if n.hijos or not n.props:
        hijos += b"\0" * 13
    return struct.pack("<III", pos + len(hijos), len(n.props), len(props)) + cuerpo + hijos


def escribir(ruta, nodos):
    out = bytearray(MAGIA + struct.pack("<I", 7400))
    for n in nodos:
        out += _esc(n, len(out))
    out += b"\0" * 13
    out += bytes([0xfa, 0xbc, 0xab, 0x09, 0xd0, 0xc8, 0xd4, 0x66, 0xb1, 0x76, 0xfb, 0x83, 0x1c, 0xf7, 0x26, 0x7e])
    out += b"\0" * 4
    out += b"\0" * ((-len(out)) % 16 or 16)
    out += struct.pack("<I", 7400) + b"\0" * 120
    out += bytes([0xf8, 0x5a, 0x8c, 0x6a, 0xde, 0xf5, 0xd9, 0x7e, 0xec, 0xe9, 0x0c, 0xe3, 0x75, 0x8f, 0x29, 0x0b])
    with open(ruta, "wb") as f:
        f.write(out)
