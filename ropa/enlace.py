"""Conexión local con la ventana: cabecera JSON + matrices en crudo, solo en 127.0.0.1."""
import json
import os
import queue
import socket
import struct
import subprocess
import sys
import threading
import time

import numpy as np

from .cuerpo import RAIZ

PUERTO = 47853
MAXIMO = 256 << 20
TIPOS = ("float32", "int32", "uint8")


def empaquetar(cab, mats=()):
    """mats: dict nombre→matriz"""
    mats = {k: np.ascontiguousarray(v) for k, v in dict(mats).items()}
    cab = dict(cab, mats=[[k, v.dtype.name, list(v.shape)] for k, v in mats.items()])
    c = json.dumps(cab).encode()
    d = b"".join(v.tobytes() for v in mats.values())
    return struct.pack("<4sII", b"ROPA", len(c), len(d)) + c + d


def _leer(s, n):
    b = bytearray()
    while len(b) < n:
        x = s.recv(min(n - len(b), 1 << 20))
        if not x:
            raise ConnectionError
        b += x
    return bytes(b)


def recibir(s):
    m, a, b = struct.unpack("<4sII", _leer(s, 12))
    if m != b"ROPA" or a > 1 << 20 or b > MAXIMO:
        raise ConnectionError("mensaje no válido")
    cab, d, i, out = json.loads(_leer(s, a)), _leer(s, b), 0, {}
    for k, t, f in cab.pop("mats"):
        if t not in TIPOS:
            raise ConnectionError("tipo no válido")
        n = int(np.prod(f)) * np.dtype(t).itemsize
        out[k] = np.frombuffer(d[i:i + n], t).reshape(f)
        i += n
    return cab, out


def abrir_ventana():
    py = sys.executable
    w = os.path.join(os.path.dirname(py), "pythonw.exe")
    fl = 0x00000008 | 0x00000200 | 0x01000000 if os.name == "nt" else 0     # aparte, grupo propio, fuera del trabajo del padre
    kw = dict(cwd=str(RAIZ), stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, close_fds=True)
    orden = [w if os.path.exists(w) else py, "-m", "ropa.ventana"]
    try:
        subprocess.Popen(orden, creationflags=fl, **kw)
    except OSError:                                    # algunos programas no dejan separarse del grupo de trabajo
        subprocess.Popen(orden, creationflags=fl & ~0x01000000, **kw)


class Enlace:
    """Envía cuadros a la ventana sin frenar el modelado; si se acumulan, solo cuenta el último de cada clase."""

    def __init__(self):
        self.s, self.q, self.lock = None, {}, threading.Condition()
        self.cerrada = False                           # si la persona la cierra, no se vuelve a abrir sola
        self.enviando = False
        self.entregado = True
        threading.Thread(target=self._bucle, daemon=True).start()

    def conectar(self, abrir=True):
        for i in range(60 if abrir else 1):
            try:
                self.s = socket.create_connection(("127.0.0.1", PUERTO), .5)
                self.s.settimeout(20)
                self.cerrada = False
                return True
            except OSError:
                if not abrir:
                    return False
                if i == 0:
                    abrir_ventana()
                time.sleep(.25)
        return False

    def enviar(self, cab, mats=()):
        with self.lock:
            self.q.pop(cab["que"], None)
            self.q[cab["que"]] = (cab, {k: np.array(v) for k, v in dict(mats).items()})
            self.lock.notify()

    def esperar(self, segundos=30):
        """Para que un cliente de línea de órdenes no salga a mitad de un envío."""
        with self.lock:
            return self.lock.wait_for(lambda: not self.q and not self.enviando, segundos) and self.entregado

    def _bucle(self):
        while True:
            with self.lock:
                while not self.q:
                    self.lock.wait()
                k = next(iter(self.q))
                m = self.q.pop(k)
                self.enviando = True
                self.entregado = False
            tenia = self.s is not None
            for _ in range(2):
                if self.s is None and (self.cerrada and k != "mostrar" or not self.conectar(not self.cerrada or k == "mostrar")):
                    break
                try:
                    self.s.sendall(empaquetar(*m))
                    self.entregado = True
                    break
                except OSError:
                    self.s = None
                    if tenia and not self.conectar(False):
                        self.cerrada = True
                        break
            with self.lock:
                self.enviando = False
                self.lock.notify_all()
