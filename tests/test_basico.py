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

    def test_costado_no_sigue_al_brazo(self):
        """Un punto del torso pegado al brazo no se mueve al levantarlo; el mismo punto en la manga, sí."""
        from ropa import pose, solido
        V = np.array([[.85, .45, 0.], [.85, .45, 0.]])
        W = solido.pesos(V, "superior", np.array([-.4, .6]))
        d = np.linalg.norm(pose.posar(V, W, "brazos_en_cruz") - V, axis=1)
        self.assertLess(d[0], 1e-6)
        self.assertGreater(d[1], .3)

    def test_perneras(self):
        from ropa import cuerpo as c, solido
        W = solido.pesos(np.array([[.01, -1.2, 0.]]), "pantalon", None, np.array([1]))
        self.assertAlmostEqual(W[0, [c.PARTES.index("RightUpperLeg"), c.PARTES.index("RightLowerLeg")]].sum(), 0)

    def test_avatar(self):
        """Con las medidas de un avatar inventado y alto, la manga acaba en su muñeca y el bajo en su cadera."""
        import json
        from ropa import avatar, cuerpo as c
        d = dict(piel="#806040", partes={}, puntos={}, anclajes={})
        for l, s in (("Left", -1), ("Right", 1)):       # ejes de Studio: mira a -z y su izquierda es -x
            for q, t, m in (("UpperArm", (.8, 1.4, .7), (1.1, .6, 0)), ("LowerArm", (.7, 1.2, .7), (1.4, -.4, 0)), ("Hand", (.5, 1, .7), (1.6, -1.3, 0)),
                            ("UpperLeg", (.8, 3.2, .9), (.4, -2.7, 0)), ("LowerLeg", (.7, 3.4, .8), (.4, -5.8, 0)), ("Foot", (.6, .7, 1.4), (.4, -7.7, -.4))):
                d["partes"][l + q] = [t, [s * m[0], m[1], m[2]]]
            for q, m in dict(Shoulder=(.95, 1.2), Elbow=(1.25, .1), Wrist=(1.6, -.9), Hip=(.4, -1.05), Knee=(.4, -4.2), Ankle=(.4, -7.4)).items():
                d["puntos"][l + q] = [s * m[0], m[1], 0]
        d["partes"].update(Head=[(1.2, 1, 1), (0, 2.25, 0)], UpperTorso=[(1.9, 2.9, 1.1), (0, .55, 0)], LowerTorso=[(1.3, .9, .8), (0, -.95, 0)])
        d["puntos"].update(Neck=[0, 1.84, 0], Waist=[0, -.68, 0])
        with tempfile.TemporaryDirectory() as t:
            f = Path(t) / "m.json"
            f.write_text(json.dumps(d), encoding="utf8")
            A = avatar.Avatar(f)
        self.assertTrue(np.isfinite(A.V).all())
        W = np.eye(len(c.PARTES))
        i = [c.PARTES.index(k) for k in ("LeftLowerArm", "LowerTorso")]
        r = A.vestir(np.array([cuerpo().huesos["LeftHand"], [0, -.157, .3]]), W[i])
        np.testing.assert_allclose(r[0], [1.6, -.9, 0], atol=.05)
        self.assertAlmostEqual(r[1, 1], -1.05 + avatar.BAJO[0], delta=.05)

    def test_conjuntos(self):
        """Una pestaña se guarda, se lee igual y deja de estar al día si cambia la prenda."""
        from unittest import mock
        from ropa import conjuntos as k
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            (t / "A").mkdir()
            (t / "A" / "diseño.json").write_text("{}", encoding="utf8")
            with mock.patch.multiple(k, PRENDAS=t, LISTA=t / "conjuntos.json", VISTAS=t / "_vistas"):
                self.assertEqual(k.leer(), {})
                k.guardar_lista({"Uno": ["A"], "Dos ñ": ["A"]})
                self.assertEqual(k.pendientes(), ["Uno", "Dos ñ"])
                k.guardar_vista("Uno", ["A"], dict(V=np.ones((4, 3)), alb=np.full((2048, 2048, 3), 7, np.uint8)))
                self.assertEqual(k.pendientes(), ["Dos ñ"])
                c, m = k.cargar("Uno")
                self.assertEqual((c["nombre"], m["V"].dtype, m["alb"].shape), ("Uno", np.float32, (1024, 1024, 3)))
                (t / "A" / "diseño.json").write_text('{"x": 1}', encoding="utf8")
                self.assertIn("Uno", k.pendientes())

    def test_plantilla(self):
        B = cuerpo()
        self.assertEqual(len(B.jaula["UV"]), 1709)


if __name__ == "__main__":
    unittest.main()
