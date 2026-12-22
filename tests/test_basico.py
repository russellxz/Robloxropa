"""python -m unittest discover tests   (rápido: no simula prendas enteras)"""
import socket
import tempfile
import threading
import unittest
from pathlib import Path

import numpy as np

from ropa import enlace, exporta, fbx, motor, rigido, valida
from ropa.cuerpo import cuerpo


class Basico(unittest.TestCase):
    def test_fbx_ida_y_vuelta(self):
        n = fbx.Nodo("Objects")
        n.add("Vertices", np.arange(300.))
        n.add("PolygonVertexIndex", np.arange(200, dtype=np.int32))
        n.add("Nombre", "camisa", fbx.L(7), True, 2.5)
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "a.fbx"
            fbx.escribir(f, [n])
            r, v = fbx.leer(f)
        o = r.uno("Objects")
        self.assertEqual(v, 7400)
        np.testing.assert_array_equal(o.uno("Vertices").props[0], np.arange(300.))
        self.assertEqual(o.uno("Nombre").props[0], "camisa")

    def test_opciones(self):
        e = motor.especificacion("sudadera")
        for mal in ({"noexiste": 1}, {"textura": 4096}, {"tela": "papel"}, {"colores": {"base": "rojo"}}, {"tipo": "falda"}):
            with self.assertRaises(motor.Fallo):
                motor.revisar(e, mal)
        self.assertEqual(motor.revisar(e, {"colores": {"base": "#102030"}})["colores"]["base"], "#102030")
        for n in ("../x", "con espacio", "", "a" * 41, "1a"):
            with self.assertRaises(motor.Fallo):
                motor.Taller.nombre(n)

    def test_rigidos(self):
        for t in rigido.TIPOS:
            if t == "libre":
                continue
            S = rigido.Rigido(rigido.especificacion(t))
            r = valida.rigido(S, None, S.categoria, np.array(rigido.ANCLAS[S.ancla], float))
            mal = [q["regla"] for q in r["reglas"] if q["estado"] == "ERROR" and q["regla"] != "Texturas"]
            self.assertEqual(mal, [], t)

    def test_enlace(self):
        a, b = socket.socketpair()
        V = np.random.rand(5, 3).astype(np.float32)
        threading.Thread(target=lambda: a.sendall(enlace.empaquetar(dict(que="tela"), dict(V=V)))).start()
        c, m = enlace.recibir(b)
        self.assertEqual(c["que"], "tela")
        np.testing.assert_array_equal(m["V"], V)
        a.close(), b.close()

    def test_plantilla(self):
        B = cuerpo()
        self.assertEqual(len(B.jaula["UV"]), 1709)


if __name__ == "__main__":
    unittest.main()
