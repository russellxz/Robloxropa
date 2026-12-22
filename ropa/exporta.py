"""Escribe el FBX (malla, esqueleto R15, pesos, jaulas y texturas incrustadas)."""
import datetime
from pathlib import Path

import numpy as np
from PIL import Image

from . import fbx
from .cuerpo import HUESOS, PADRE, PARTES, cuerpo
from .fbx import L, Nodo

CLASE = "\x00\x01"
# FileId y el pie del archivo son una firma de esta fecha: con otra, los lectores estrictos (Roblox) lo dan por dañado
FECHA = "1970-01-01 10:00:00:000"


def _p(n, *filas):
    q = n.add("Properties70")
    for f in filas:
        q.add("P", *f)
    return q


def _capa(g, tipo, nombre, mapeo, ref, dat, idx=None, extra=None):
    n = g.add(tipo, 0)
    n.add("Version", 101)
    n.add("Name", nombre)
    n.add("MappingInformationType", mapeo)
    n.add("ReferenceInformationType", ref)
    n.add(*dat)
    if idx:
        n.add(*idx)


class Escena:
    def __init__(self):
        self.o, self.c, self.i = Nodo("Objects"), Nodo("Connections"), 1000000

    def id(self):
        self.i += 1
        return L(self.i)

    def une(self, a, b, prop=None):
        self.c.add("C", *(("OO", a, b) if prop is None else ("OP", a, b, prop)))

    def modelo(self, nombre, clase, padre=0, t=(0, 0, 0)):
        i = self.id()
        n = self.o.add("Model", i, nombre + CLASE + "Model", clase)
        n.add("Version", 232)
        _p(n, ("InheritType", "enum", "", "", 1), ("DefaultAttributeIndex", "int", "Integer", "", 0),
           ("Lcl Translation", "Lcl Translation", "", "A", *map(float, t)),
           ("Lcl Rotation", "Lcl Rotation", "", "A", 0., 0., 0.), ("Lcl Scaling", "Lcl Scaling", "", "A", 1., 1., 1.))
        n.add("Shading", True)
        n.add("Culling", "CullingOff")
        self.une(i, L(padre))
        return i

    def malla(self, nombre, V, poli, fin, UV, UI, Nc, padre=0):
        """poli: índices de vértice por esquina; fin: posición de la última esquina de cada cara."""
        g = self.id()
        n = self.o.add("Geometry", g, nombre + CLASE + "Geometry", "Mesh")
        n.add("Properties70")
        n.add("GeometryVersion", 124)
        n.add("Vertices", np.asarray(V, float))
        q = np.asarray(poli, np.int32).copy()
        q[fin] = ~q[fin]
        n.add("PolygonVertexIndex", q)
        _capa(n, "LayerElementNormal", "", "ByPolygonVertex", "Direct", ("Normals", np.asarray(Nc, float)))
        _capa(n, "LayerElementUV", "UVMap", "ByPolygonVertex", "IndexToDirect", ("UV", np.asarray(UV, float)), ("UVIndex", np.asarray(UI, np.int32)))
        _capa(n, "LayerElementMaterial", "", "AllSame", "IndexToDirect", ("Materials", np.zeros(1, np.int32)))
        la = n.add("Layer", 0)
        la.add("Version", 100)
        for t in ("LayerElementNormal", "LayerElementUV", "LayerElementMaterial"):
            e = la.add("LayerElement")
            e.add("Type", t)
            e.add("TypedIndex", 0)
        m = self.modelo(nombre, "Mesh", padre)
        self.une(g, m)
        return g, m

    def material(self, nombre, modelo, texturas=None):
        i = self.id()
        n = self.o.add("Material", i, nombre + CLASE + "Material", "")
        n.add("Version", 102)
        n.add("ShadingModel", "Phong")
        n.add("MultiLayer", 0)
        _p(n, ("DiffuseColor", "Color", "", "A", 1., 1., 1.), ("SpecularColor", "Color", "", "A", .5, .5, .5),
           ("Shininess", "Number", "", "A", 20.), ("ReflectionFactor", "Number", "", "A", 0.))
        self.une(i, modelo)
        for prop, ruta in (texturas or {}).items():
            t, v = self.id(), self.id()
            nom, dat = ruta.stem, ruta.read_bytes()
            q = self.o.add("Texture", t, nom + CLASE + "Texture", "")
            q.add("Type", "TextureVideoClip")
            q.add("Version", 202)
            q.add("TextureName", nom + CLASE + "Texture")
            q.add("Media", nom + CLASE + "Video")
            q.add("FileName", ruta.name)
            q.add("RelativeFilename", ruta.name)
            _p(q, ("UseMaterial", "bool", "", "", 1), ("AlphaSource", "enum", "", "", 2))
            w = self.o.add("Video", v, nom + CLASE + "Video", "Clip")
            w.add("Type", "Clip")
            _p(w, ("Path", "KString", "XRefUrl", "", ruta.name))
            w.add("UseMipMap", 0)
            w.add("Filename", ruta.name)
            w.add("RelativeFilename", ruta.name)
            w.add("Content", dat)
            self.une(v, t)
            self.une(t, i, prop)
        return i

    def guardar(self, ruta):
        ah = datetime.datetime.now()
        h = Nodo("FBXHeaderExtension")
        h.add("FBXHeaderVersion", 1003)
        h.add("FBXVersion", 7400)
        h.add("EncryptionType", 0)
        t = h.add("CreationTimeStamp")
        t.add("Version", 1000)
        for k, v in zip(("Year", "Month", "Day", "Hour", "Minute", "Second", "Millisecond"), (*ah.timetuple()[:6], 0)):
            t.add(k, v)
        h.add("Creator", "Robloxropa")
        si = h.add("SceneInfo", "GlobalInfo" + CLASE + "SceneInfo", "UserData")
        si.add("Type", "UserData")
        si.add("Version", 100)
        me = si.add("MetaData")
        me.add("Version", 100)
        for k in ("Title", "Subject", "Author", "Keywords", "Revision", "Comment"):
            me.add(k, "")
        si.add("Properties70")
        gs = Nodo("GlobalSettings")
        gs.add("Version", 1000)
        en = lambda k, v: (k, "int", "Integer", "", v)
        # igual que las plantillas oficiales: Y arriba, frente +Z, 1 unidad = 1 stud
        _p(gs, en("UpAxis", 1), en("UpAxisSign", 1), en("FrontAxis", 2), en("FrontAxisSign", 1), en("CoordAxis", 0), en("CoordAxisSign", 1),
           en("OriginalUpAxis", -1), en("OriginalUpAxisSign", 1), ("UnitScaleFactor", "double", "Number", "", 100.),
           ("OriginalUnitScaleFactor", "double", "Number", "", 100.))
        doc = Nodo("Documents")
        doc.add("Count", 1)
        d = doc.add("Document", L(999), "Scene", "Scene")
        _p(d, ("SourceObject", "object", "", ""), ("ActiveAnimStackName", "KString", "", "", ""))
        d.add("RootNode", L(0))
        de = Nodo("Definitions")
        de.add("Version", 100)
        cu = {}
        for x in self.o.hijos:
            cu[x.nombre] = cu.get(x.nombre, 0) + 1
        de.add("Count", sum(cu.values()) + 1)
        for k, v in {"GlobalSettings": 1, **cu}.items():
            de.add("ObjectType", k).add("Count", v)
        fbx.escribir(ruta, [h, Nodo("FileId", b"\x28\xb3\x2a\xeb\xb6\x24\xcc\xc2\xbf\xc8\xb0\x2a\xa9\x2b\xfc\xf1"),
                            Nodo("CreationTime", FECHA), Nodo("Creator", "Robloxropa"),
                            gs, doc, Nodo("References"), de, self.o, self.c, _tomas()])


def _tomas():
    t = Nodo("Takes")
    t.add("Current", "")
    return t


def guardar_texturas(tex, carpeta, nombre):
    out = {}
    for k, suf in (("alb", "ALB"), ("nor", "NOR"), ("rgh", "RGH"), ("mtl", "MTL")):
        r = Path(carpeta) / f"{nombre}_{suf}.png"
        im = Image.fromarray(tex[k])
        (im.convert("L") if k in ("rgh", "mtl") else im).save(r, optimize=False, compress_level=6)
        out[k] = r
    return out


def _malla_prenda(E, S, nombre, padre, centro=0.):
    F = S.F
    return E.malla(nombre, S.V - centro, F.ravel(), np.arange(2, F.size, 3), S.UV, S.FU.ravel(), S.N[S.FN.ravel()], padre)


PROP = dict(alb="DiffuseColor", nor="NormalMap", rgh="ShininessExponent", mtl="ReflectionFactor")


def en_capas(S, jaula, tex, carpeta, nombre):
    carpeta = Path(carpeta)
    B, E = cuerpo(), Escena()
    rut = guardar_texturas(tex, carpeta, nombre)
    arm = E.modelo("Armature", "Null")
    a = E.id()
    E.o.add("NodeAttribute", a, "Armature" + CLASE + "NodeAttribute", "Null").add("TypeFlags", "Null")
    E.une(a, arm)
    hueso = {}
    for h in HUESOS:
        pad = PADRE.get(h)
        t = B.huesos[h] - (B.huesos[pad] if pad else 0)
        hueso[h] = E.modelo(h, "LimbNode", hueso[pad] if pad else arm, t)
        i = E.id()
        n = E.o.add("NodeAttribute", i, h + CLASE + "NodeAttribute", "LimbNode")
        _p(n, ("Size", "double", "Number", "", 1.))
        n.add("TypeFlags", "Skeleton")
        E.une(i, hueso[h])
    g, m = _malla_prenda(E, S, nombre, arm)
    E.material(nombre + "_Mat", m, {PROP[k]: r for k, r in rut.items()})
    sk = E.id()
    n = E.o.add("Deformer", sk, nombre + CLASE + "Deformer", "Skin")
    n.add("Version", 101)
    n.add("Link_DeformAcuracy", 50.)
    E.une(sk, g)
    for h in HUESOS:
        w = S.W[:, PARTES.index(h)] if h in PARTES else np.zeros(len(S.V))
        i = np.where(w > 0)[0]
        c = E.id()
        n = E.o.add("Deformer", c, h + CLASE + "SubDeformer", "Cluster")
        n.add("Version", 100)
        n.add("UserData", "", "")
        if len(i):
            n.add("Indexes", i.astype(np.int32))
            n.add("Weights", w[i])
        M = np.eye(4)
        M[:3, 3] = B.huesos[h]
        n.add("Transform", np.linalg.inv(M).T.ravel())
        n.add("TransformLink", M.T.ravel())
        E.une(c, sk)
        E.une(hueso[h], c)
    po = E.o.add("Pose", E.id(), nombre + CLASE + "Pose", "BindPose")
    po.add("Type", "BindPose")
    po.add("Version", 100)
    po.add("NbPoseNodes", len(HUESOS) + 2)
    for i, p in [(arm, np.zeros(3)), (m, np.zeros(3))] + [(hueso[h], B.huesos[h]) for h in HUESOS]:
        q = po.add("PoseNode")
        q.add("Node", i)
        M = np.eye(4)
        M[:3, 3] = p
        q.add("Matrix", M.T.ravel())
    from .gl import normales
    ja = E.modelo("Cages", "Null")
    a = E.id()
    E.o.add("NodeAttribute", a, "Cages" + CLASE + "NodeAttribute", "Null").add("TypeFlags", "Null")
    E.une(a, ja)
    J = B.jaula
    for suf, V in (("_InnerCage", J["V"]), ("_OuterCage", jaula["V"])):
        N = normales(V, B.JF)
        _, mm = E.malla(nombre + suf, V, J["I"], J["fin"], J["UV"], J["UI"], N[J["I"]], ja)
        E.material(nombre + suf + "_Mat", mm)
    r = carpeta / f"{nombre}.fbx"
    E.guardar(r)
    return r, rut


def rigido(S, tex, carpeta, nombre):
    """La malla se centra en el origen, como piden las especificaciones de accesorios rígidos."""
    E = Escena()
    rut = guardar_texturas(tex, carpeta, nombre)
    _, m = _malla_prenda(E, S, nombre, 0, (S.V.min(0) + S.V.max(0)) / 2)
    E.material(nombre + "_Mat", m, {PROP[k]: r for k, r in rut.items()})
    r = Path(carpeta) / f"{nombre}.fbx"
    E.guardar(r)
    return r, rut


def releer(ruta, nombre):
    """Vuelve a abrir el FBX escrito y comprueba que contiene lo esperado."""
    from .cuerpo import geometrias
    r, ver = fbx.leer(ruta)
    g = geometrias(ruta)
    O = r.uno("Objects")
    cl = [d for d in O.todos("Deformer") if d.props[2] == "Cluster"]
    n = len(g[nombre]["V"])
    w = np.zeros(n)
    c = np.zeros(n, int)
    for d in cl:
        if d.uno("Indexes"):
            i = d.uno("Indexes").props[0]
            np.add.at(w, i, d.uno("Weights").props[0])
            np.add.at(c, i, 1)
    B = cuerpo()
    ok_j = all(nombre + s in g and np.array_equal(g[nombre + s]["I"], B.jaula["I"]) and np.allclose(g[nombre + s]["UV"], B.jaula["UV"]) and
               np.array_equal(g[nombre + s]["UI"], B.jaula["UI"]) for s in ("_InnerCage", "_OuterCage"))
    if r.uno("CreationTime").props[0] != FECHA:
        raise ValueError("La firma del FBX no corresponde a su fecha")
    return dict(version=ver, mallas=sorted(g), vertices=n, triangulos=len(g[nombre]["fin"]),
                huesos=sum(m.props[2] == "LimbNode" for m in O.todos("Model")), pesos_ok=bool(np.allclose(w, 1, atol=1e-6) and c.max() <= 4) if cl else None,
                jaulas_identicas_a_la_plantilla=bool(ok_j), texturas_incrustadas=len(O.todos("Video")))
