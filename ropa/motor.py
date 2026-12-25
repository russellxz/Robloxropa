"""Sesión de trabajo: crea, modifica, simula, texturiza, valida y exporta prendas y accesorios."""
import copy
import hashlib
import io
import json
import re
import time

import numpy as np
from PIL import Image

from . import conjuntos, exporta, extras, jaula, malla, pose as poses, prendas, rigido, simul, solido, telas, textura, tipos, valida
from .avatar import avatar
from .cuerpo import PARTES, RAIZ, cuerpo, cuerpo_base, postura_abierta
from .enlace import Enlace

PRENDAS, ESTADO = RAIZ / "prendas", RAIZ / ".estado"
COLORES = dict(base="#5b6b7d", puno=None, manga=None, cuello=None, espalda=None, forro="#3a3d44", hilo="#c9cdd3", metal="#b9bcc2",
               cierre="#23252a", boton="#e9e4d8", cordon="#f1efe9")
TELA = dict(camiseta="felpa", camisa="popelina", sueter="punto", sudadera="felpa", chaqueta="nailon", vestido="saten",
            pantalon="mezclilla", short="mezclilla", falda="lana")
_PAN = [dict(tipo="vaquero", ancho=.36, alto=.24, simetrico=True, donde=["cadera"], lado=1),
        dict(tipo="trasero", x=.35, y=.05, ancho=.34, alto=.36, simetrico=True, donde=["cadera"], lado=-1)]
DETALLES = {
    "sudadera": dict(bolsillos=[dict(tipo="canguro", ancho=.40, alto=.42, y=.20)], cordones=True),
    "chaqueta": dict(bolsillos=[dict(tipo="ribete", x=.40, y=.55, alto=.34, simetrico=True)]),
    "camisa": dict(bolsillos=[dict(tipo="parche", x=.33, y=1.0, ancho=.30, alto=.32)]),
    "pantalon": dict(bolsillos=_PAN), "short": dict(bolsillos=_PAN),
}
# qué hay que rehacer cuando cambia cada opción (lo que no aparece aquí obliga a cortar el patrón de nuevo)
SOLO_TEXTURA = {"tela", "tela_puno", "colores", "estampado", "franjas", "rayas_puno", "graficos", "bolsillos", "textura", "pespunte", "fuerza_pliegues", "fuerza_relieve",
                "fuerza_sombra", "arrugas_finas", "num_botones", "bragueta", "pretina_elastica", "cuello_elastico", "nota", "zonas", "puno_rayas", "tela_manga", "tela_cuello", "botones_presion", "mate"}
SOLO_MALLA = {"ajuste", "despejar", "alinear", "cadena", "broches", "suavidad", "cordones", "cordon_largo", "tirador", "cargo", "lazo", "remaches", "broche_radio", "forro_doble", "forro_tela", "hombro_movil", "vista_corta", "espalda_lisa"}
SOLO_SIMULA = {"rigidez", "semilla", "segundos", "presion", "grosor"}
OPCIONALES = dict(ajuste="avatar", despejar=True, alinear=False, vuelo_lateral=0., vuelo_frente=.62, cierra_bajo=0., volumen=0., fuelles=0, fuelle_alto=0., fuelle_giro=.35, curva_bajo=1., fondo=1., solapa_pretina=False, trabillas=None, cadena=False, broches=False, pelo=None,
                  cremallera_diagonal=None, puno_abotonado=False, tamano_puntada=1., suavidad=2, cordon_largo=.55, tirador=.27, presion=0., tela_puno="canale", pespunte=True, fuerza_pliegues=1., fuerza_relieve=1.,
                  fuerza_sombra=1., arrugas_finas=1., num_botones=6, bragueta=True, pretina_elastica=False, cuello_elastico=True, apertura=.10, vuelo=0., nota="")
OPCIONALES.update(corte_amplio=False, hueco=.012, zonas=None, puno_rayas=None, tela_manga=None, tela_cuello=None, botones_presion=False, mate=0., broche_radio=None, cargo=None, lazo=False, remaches=None, solapa_ancho=.30,
                  refuerzo_sisa=False, vista_interior=False, caida_interior=0.)
OPCIONALES.update(hombro_movil=False, vista_corta=False, forro_doble=None, forro_luz=None, forro_tela=False, espalda_lisa=0., solapas=False, vuelta_bajo=False, rayas_puno=None)
PASOS = ["patron", "simular", "construir", "texturizar"]


PIEL = (.75, .62, .52, 1)


def _promedio(N, FN, n):
    """Normales suaves: media de las caras que comparten cada normal."""
    s = np.zeros((n, 3))
    np.add.at(s, FN.ravel(), N)
    return s / np.maximum(np.linalg.norm(s, axis=1, keepdims=True), 1e-9)


DE_ANCLA = dict(Hat="Head", Hair="Head", Face="Head", Neck="UpperTorso", Body="UpperTorso", Waist="LowerTorso", Shoulder="UpperTorso")


def pesos_de(S, rigida):
    """Pesos de los 15 huesos por vértice; un accesorio rígido va entero con la parte a la que se engancha."""
    if not rigida:
        return S.W
    k = next((v for a, v in DE_ANCLA.items() if a in S.ancla), "UpperTorso")
    return np.eye(len(PARTES))[np.full(len(S.V), PARTES.index(k))]


def colocar(S, rigida, A=None, pose=None, debajo=()):
    """debajo: jaulas exteriores de las prendas que van por dentro, de la más pegada al cuerpo a la más suelta.
    Devuelve la prenda lista para dibujar y el cuerpo que la lleva (el avatar A o, sin él, el maniquí oficial), con o sin pose."""
    from .gl import normales
    B, V0, N0 = cuerpo(), S.V, S.N
    Vr = V0
    guardado = getattr(S, "sobre_avatar", None)          # vestir el avatar es lo lento: se hace una vez por malla
    C, J = A or B, A.huesos if A else None
    CV = C.V
    for j in debajo if not rigida else ():
        V0 = jaula.empujar(V0, S.W, j)
    if rigida:
        V = V0 + (A.anclas[S.ancla] - np.array(rigido.ANCLAS[S.ancla])) if A else V0
    else:
        V = V0
        if A and guardado and guardado[0] is A and guardado[1] is V0 and not debajo:
            V, CV = guardado[2:]
        elif A:                                           # el forro se dibuja algo más hundido para que no asome
            fo = S.F[S.zona == 2]
            V = A.vestir(V0, S.W)
            m = np.zeros(len(V), bool)
            m[fo.ravel()] = True
            m[S.F[S.zona == 1].ravel()] = False
            if getattr(S, "doble", False):
                # Aplicar el espesor sobre la cara ya vestida. Proyectar cada
                # capa por separado invierte el forro en el centro del tiro.
                n = len(S.ori)
                espesor = np.linalg.norm(V0[:n] - V0[n:2*n], axis=1)
                V[n:2*n] = V[:n] - normales(V[:n], S.F[:S.n_cara]) * espesor[:, None]
            else:
                V = V + np.where(m[:, None], normales(V, fo) * .035, 0)
            CV = A.acomodar(V, S.F[:S.n_cara], W=S.W)
            S.sobre_avatar = A, V0, V, CV
        if not A and debajo:
            S.sobre_avatar = None
        if pose:
            V, CV = poses.posar(V, S.W, pose, J), poses.posar_cuerpo(CV, C.parte, pose, J)
    try:
        if (A or pose or debajo) and not rigida:
            S.V = V
            S.N = _promedio(normales(V[S.F].reshape(-1, 3), np.arange(3 * len(S.F)).reshape(-1, 3)), S.FN, len(N0))
        else:
            S.V = V
        return (*S.esquinas(), V, CV, C.F, A.piel if A else PIEL)
    finally:
        S.V, S.N = Vr, N0


class Fallo(ValueError):
    """Error que se le explica a la IA que usa el programa."""


def mezclar(a, b):
    for k, v in b.items():
        if isinstance(v, dict) and isinstance(a.get(k), dict):
            mezclar(a[k], v)
        else:
            a[k] = copy.deepcopy(v)
    return a


def especificacion(tipo, cambios=None):
    if tipo in rigido.TIPOS:
        return rigido.especificacion(tipo, cambios)
    if tipo not in tipos.TIPOS:
        raise Fallo(f"Tipo desconocido: {tipo}. Prendas: {', '.join(tipos.TIPOS)}. Accesorios rígidos: {', '.join(rigido.TIPOS)}")
    e = tipos.partida(tipo)
    e.update(tipo=tipo, tela=TELA[tipo], colores=dict(COLORES), semilla=1, calidad=5, segundos=2.2, textura=1024,
             estampado=dict(tipo="liso"), franjas=[], graficos=[], bolsillos=[], cordones=False)
    mezclar(e, copy.deepcopy(DETALLES.get(tipo, {})))
    return mezclar(e, cambios or {})


def revisar(e, cambios):
    """Avisa pronto de opciones mal escritas o fuera de rango."""
    if not isinstance(cambios, dict):
        raise Fallo("'cambios' debe ser un objeto JSON")
    if {"tipo", "base"} & set(cambios):
        raise Fallo("El tipo no se cambia: crea otra prenda")
    if e["base"] != "rigido":
        val = set(e) | set(OPCIONALES)
        mal = [k for k in cambios if k not in val]
        if mal:
            raise Fallo(f"Opciones desconocidas: {', '.join(mal)}. Para {e['tipo']} hay: {', '.join(sorted(val - {'base', 'tipo'}))}")
    n = mezclar(copy.deepcopy(e), cambios)
    for k in ("tela_manga", "tela_cuello"):
        if n.get(k) and n[k] not in telas.TELAS:
            raise Fallo(f"Tela desconocida: {n[k]}. Hay: {', '.join(telas.TELAS)}")
    if n["textura"] not in (256, 512, 1024, 2048):
        raise Fallo("textura debe ser 256, 512, 1024 o 2048 (máximo de Roblox)")
    if n.get("tela") not in telas.TELAS:
        raise Fallo(f"Tela desconocida: {n.get('tela')}. Hay: {', '.join(telas.TELAS)}")
    if e["base"] != "rigido":
        if n.get("vuelta_bajo") and not n.get("vista_interior"):
            raise Fallo("Activa la vista interior para coser la vuelta del bajo")
        if n.get("vista_interior") and (not n.get("corte_amplio") or n["base"] != "pantalon" or n["largo_y"] >= -1.78):
            raise Fallo("La vista interior requiere un pantalón largo de corte amplio")
        if n.get("caida_interior") and (not n.get("vista_interior") or not 0 <= n["caida_interior"] <= .2):
            raise Fallo("Usa una caída de 0 a 0,2 con la vista interior activada")
        if n.get("corte_amplio") and (n["base"] != "pantalon" or n["columnas"] % 2
                                     or n["filas_cadera"] < 3 or n["filas_pierna"] < 3
                                     or not 0 < n.get("hueco", .012) < .3):
            raise Fallo("El corte amplio requiere pantalón, columnas pares, al menos tres filas por panel y hueco entre 0 y 0,3")
        for k, a, b in (("calidad", 2, 6), ("segundos", .2, 8), ("rigidez", 0, 1), ("columnas", 8, 40)):
            if not a <= n[k] <= b:
                raise Fallo(f"{k} debe estar entre {a} y {b}")
    for k, v in n["colores"].items():
        if v is not None:
            try:
                assert textura.color(v).shape == (3,)
            except Exception:
                raise Fallo(f"Color no válido en colores.{k}: {v!r}; usa '#rrggbb'") from None
    return n


def _resuelta(e):
    """Copia con los colores que se heredan ya puestos."""
    e = copy.deepcopy(e)
    if e["base"] != "rigido":
        for k in ("puno", "manga", "cuello", "espalda"):
            e["colores"][k] = e["colores"].get(k) or e["colores"]["base"]
    return e


class Prenda:
    def __init__(self, nombre, e, aviso=None):
        self.nombre, self.d, self.aviso = nombre, e, aviso or (lambda *a, **k: None)
        self.en_vivo = aviso is not None
        self.e = _resuelta(e)
        self.x = self.S = self.tex = self.J = None
        self.sobre = avatar                             # cuerpo sobre el que se enseña (None: maniquí oficial)
        self.rigida = e["base"] == "rigido"
        self.abierta = e["base"] == "pantalon"          # se cose y se simula con las piernas separadas

    # ---------------------------------------------------------------- pasos
    def patron(self):
        self.J = None
        if self.rigida:
            return
        e = self.e
        with postura_abierta(self.abierta):
            self._patron(e)
        if self.en_vivo:
            self.aviso("tela", texto="Patrón cosido", **self._tela(self.x0))

    def _patron(self, e):
        self.pat = getattr(prendas, e["base"])(e)
        self.pat.longitudes()
        self.alta = malla.Alta(self.pat, int(e["calidad"]))
        self.x0 = malla.suavizar(self.alta.M @ self.pat.P, self.alta.E, np.where(self.alta.borde, 0, .5)[:, None], self.alta.k)
        self._pesos_tela()

    def _pesos_tela(self):
        """Pesos de la tela fina, para enseñar la simulación sobre el avatar."""
        a, p, self._cv = self.alta, self.pat, None
        manga = np.concatenate([np.full((g.shape[0] - 1) * (g.shape[1] - 1), q.info.get("tipo") == "manga") for g, q in zip(a.rej, p.paneles)])
        lado = a.M @ p.lado
        self.Wx = solido.pesos(self.x0, self.e["base"], solido.hasta_sisa(self.x0, a.Q, manga),
                               np.where(np.abs(lado) > .99, np.sign(lado), 0) if self.e["base"] == "pantalon" else None)

    def _tela(self, x):
        if self.abierta:
            x = solido.reposo(x, self.Wx)
        A = self.sobre()
        if not A:
            B = cuerpo_base()
            return dict(V=x, F=self.alta.F, W=self.Wx, CV=B.V, CF=B.F, piel=np.array(PIEL))
        V = A.vestir(x, self.Wx)
        if self._cv is None:                            # una vez, con la malla gruesa (sus nudos son los primeros de la fina)
            Q = self.pat.Q
            self._cv = A.acomodar(V[:len(self.pat.P)], np.vstack([Q[:, [0, 1, 2]], Q[:, [0, 2, 3]]]), 2, self.Wx[:len(self.pat.P)])
        return dict(V=V, F=self.alta.F, W=self.Wx, CV=self._cv, CF=A.F, piel=np.array(A.piel))

    def simular(self):
        if self.rigida:
            return
        with postura_abierta(self.abierta):
            self._simular()

    def _simular(self):
        e, a, p = self.e, self.alta, self.pat
        lado = a.M @ p.lado
        t = simul.Tela(a, self.x0, cuerpo(), a.M @ p.offset, a.M @ p.fijo, np.where(np.abs(lado) > .99, np.sign(lado), 0).astype(np.int8),
                       rigidez=e["rigidez"], grosor=e["grosor"], semilla=e["semilla"], presion=e.get("presion", 0.), medio=getattr(p, "medio", .010))
        n = int(e["segundos"] * 600)
        def progreso(x, f):
            self.aviso("tela", texto=f"Simulando la caída de la tela… {f:.0%}", **self._tela(x))
        self.x = t.correr(n, propia=getattr(p, "medio", 0) >= 0 and not e.get("vuelo_lateral"),
                          cada=max(n // 60, 1), aviso=progreso if self.en_vivo else None).copy()
        self.x += e.get("volumen", 0.) * (self.x0 - self.x)                  # tela gruesa: conserva parte de las bolsas con que se cosió

    def construir(self):
        self.J = None
        if self.rigida:
            self.S = rigido.Rigido(self.e)
        else:
            with postura_abierta(self.abierta):
                if self.abierta:
                    self.alta.reposo = solido.reposo(self.x, self.Wx)
                # Con una vista en la entrepierna no podemos simplificar el
                # forro por separado. Reservar primero sus dos caras y el borde.
                vista = self.e.get("vista_interior")
                def adornos(x):
                    piezas = extras.crear(self.e, self.pat, self.alta, x)
                    if vista:
                        from .geom import aristas_borde
                        q = self.pat.Q
                        caras = np.vstack([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
                        total = 4 * len(q) + 2 * len(aristas_borde(caras)) + sum(len(z["F"]) for z in piezas)
                        if total > valida.MAX_TRI:
                            raise Fallo(f"Con el forro completo hay {total} triángulos. Reduce filas o adornos para no superar {valida.MAX_TRI}.")
                    return piezas
                self.S = S = solido.Solido(self.pat, self.alta, self.x, self.e, adornos,
                                           presupuesto=valida.MAX_TRI if vista or self.e.get("forro_doble") else 3950)
                if self.abierta:                         # la malla terminada va en la postura de la plantilla, la de las jaulas
                    from .gl import normales
                    S.V = solido.reposo(S.V, S.W)
                    if S.doble:
                        from .amplio import ajustar_tiro
                        ajustar_tiro(S)
                        S.W = solido.podar(S.W)
                        self.alta.reposo = self.alta.M @ S.V[:len(self.pat.P)]
                    S.N = _promedio(normales(S.V[S.F].reshape(-1, 3), np.arange(3 * len(S.F)).reshape(-1, 3)), S.FN, len(S.N))
        self.mostrar("Malla cerrada para Roblox", False)

    def texturizar(self, cam):
        self.S.e = self.e
        self.tex = (rigido if self.rigida else textura).hornear(self.S, cam, int(self.e["textura"]))
        self.mostrar(f"{len(self.S.F)} triángulos · texturas listas")

    def mostrar(self, texto, con=True):
        V, F, N, uv, tg, _, CV, CF, piel = colocar(self.S, self.rigida, self.sobre())
        t = {k: self.tex[k] for k in self.tex} if con and self.tex else {}
        self.aviso("prenda", V=V, F=F, N=N, uv=uv, tan=tg, W=pesos_de(self.S, self.rigida)[self.S.de], CV=CV, CF=CF, piel=np.array(piel), texto=texto, **t)

    def hacer(self, cam, desde="patron"):
        t = {}
        for paso in PASOS[PASOS.index(desde):]:
            t0 = time.time()
            self.texturizar(cam) if paso == "texturizar" else getattr(self, paso)()
            t[paso] = round(time.time() - t0, 1)
        self.guardar()
        return t

    def jaula(self):
        if self.J is None and not self.rigida:
            self.aviso("texto", texto="Ajustando la jaula exterior…")
            # Evitar que la jaula se pliegue en cada valle de una pernera ancha.
            opciones = dict(margen=.04, vueltas=18, suavidad=60., tangente=200.) if self.S.doble else {}
            self.J = jaula.ajustar(self.S, **opciones)
        return self.J

    def validar(self):
        if self.rigida:
            return valida.rigido(self.S, self.tex, self.S.categoria, np.array(rigido.ANCLAS[self.S.ancla], float))
        return valida.en_capas(self.S, self.jaula(), self.tex)

    # ---------------------------------------------------------------- disco
    @property
    def carpeta(self):
        return PRENDAS / self.nombre

    def huella(self):
        return hashlib.sha1(json.dumps(self.d, sort_keys=True).encode()).hexdigest()

    def guardar(self):
        self.carpeta.mkdir(parents=True, exist_ok=True)
        (self.carpeta / "diseño.json").write_text(json.dumps(self.d, ensure_ascii=False, indent=1), encoding="utf8")
        d = {"t_" + k: v for k, v in self.tex.items()}
        if self.x is not None:
            d["x"] = self.x
        np.savez_compressed(self.carpeta / "trabajo.npz", huella=self.huella(), **d)

    @classmethod
    def abrir(cls, nombre, aviso, cam):
        d = json.loads((PRENDAS / nombre / "diseño.json").read_text(encoding="utf8"))
        P = cls(nombre, d, aviso)
        f = P.carpeta / "trabajo.npz"
        z = np.load(f) if f.exists() else None
        if z is None or str(z["huella"]) != P.huella():
            P.hacer(cam)
            return P
        P.tex = {k[2:]: z[k] for k in z.files if k.startswith("t_")}
        P.patron()
        P.x = z["x"] if "x" in z.files else None
        P.S = None
        P.construir()
        P.mostrar(f"{len(P.S.F)} triángulos")
        return P


VISTAS = dict(frente=(0, 7), espalda=(180, 7), izquierda=(90, 7), derecha=(-90, 7), tres_cuartos=(35, 10), tres_cuartos_atras=(215, 10), arriba=(0, 75), abajo=(0, -60))


class Taller:
    """Lo que usan el servidor MCP y la línea de órdenes.  Debe llamarse siempre desde el mismo hilo (OpenGL)."""

    def __init__(self, ventana=True):
        self._cam, self.abiertas, self.actual = None, {}, None
        self.enlace = Enlace() if ventana else None
        self.progreso = lambda t: None

    @property
    def cam(self):
        if self._cam is None:
            from .gl import Camara
            self._cam = Camara()
            B = cuerpo()
            self._cam.d.malla("cuerpo", B.V, B.F, color=PIEL)
        return self._cam

    def _aviso(self, nombre):
        def f(que, texto="", capas=1, **m):
            self.progreso(texto)
            if self.enlace is None:
                return
            t = lambda v: v.astype(np.float32) if v.dtype.kind == "f" else (v if v.dtype == np.uint8 else v.astype(np.int32))
            m = {k: t(np.asarray(v)) for k, v in m.items()}
            c = dict(que=que, nombre=nombre, texto=texto)
            if capas > 1:
                c["capas"] = int(capas)
            P = self.actual
            if P is not None:
                c["color"] = [float(v) for v in textura.color(P.d["colores"].get("base") or "#9aa0ab")]
            self.enlace.enviar(c, m)
            if que == "prenda" and ("alb" in m or "0_alb" in m):
                ESTADO.mkdir(exist_ok=True)
                np.savez(ESTADO / "vista.npz", cab=json.dumps(c), **m)
        return f

    # ------------------------------------------------------------- prendas
    @staticmethod
    def nombre(n):
        if not isinstance(n, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,39}", n):
            raise Fallo("El nombre solo puede llevar letras sin tilde, números y _, empezar por letra y tener hasta 40 caracteres")
        return n

    def lista(self):
        out = []
        for f in sorted(PRENDAS.glob("*/diseño.json")):
            d = json.loads(f.read_text(encoding="utf8"))
            out.append(dict(nombre=f.parent.name, tipo=d["tipo"], exportada=(f.parent / (f.parent.name + ".fbx")).exists()))
        return out

    def crear(self, nombre, tipo, cambios=None, reemplazar=False):
        self.nombre(nombre)
        if (PRENDAS / nombre / "diseño.json").exists() and not reemplazar:
            raise Fallo(f"Ya existe «{nombre}». Usa modificar, otro nombre, o reemplazar=true")
        e = revisar(especificacion(tipo), cambios or {})
        P = self.actual = Prenda(nombre, e, self._aviso(nombre))
        t = P.hacer(self.cam)
        self.abiertas = {nombre: P}
        return P, t

    def abrir(self, nombre):
        self.nombre(nombre)
        if nombre not in self.abiertas:
            if not (PRENDAS / nombre / "diseño.json").exists():
                raise Fallo(f"No existe «{nombre}». Hay: {', '.join(p['nombre'] for p in self.lista()) or 'ninguna'}")
            self.actual = None
            P = Prenda.abrir(nombre, self._aviso(nombre), self.cam)
            self.abiertas = {nombre: P}                # solo una en memoria: el equipo tiene poca RAM
        self.actual = self.abiertas[nombre]
        return self.actual

    def guardar_conjunto(self, titulo, nombres):
        """Lo deja como pestaña de la ventana."""
        if not isinstance(titulo, str) or not 0 < len(titulo.strip()) <= 24:
            raise Fallo("El título del conjunto debe tener entre 1 y 24 caracteres")
        titulo = titulo.strip()
        datos = self.conjunto(nombres, titulo)
        conjuntos.guardar_vista(titulo, list(nombres), datos)
        conjuntos.guardar_lista({**conjuntos.leer(), titulo: list(nombres)})
        return datos

    def rehacer_conjuntos(self, todos=False, primero=None):
        """Vuelve a vestir los conjuntos cuya ropa o cuyo avatar ha cambiado; uno roto no detiene a los demás."""
        C, hechos = conjuntos.leer(), []
        for n in sorted(C if todos else conjuntos.pendientes(), key=lambda n: n != primero):
            self.progreso(f"Vistiendo {n}…")
            try:
                conjuntos.guardar_vista(n, C[n], self.conjunto(C[n], n, avisar=False))
                hechos.append(n)
            except Exception as e:
                self.progreso(f"{n}: {e}")
        return hechos

    def conjunto(self, nombres, titulo=None, avisar=True):
        """De dentro afuera. Comparte el cuerpo y conserva los pesos y mapas de cada capa."""
        if not isinstance(nombres, (tuple, list)) or not nombres:
            raise Fallo("Indica las prendas en orden, empezando por la interior")
        for nombre in nombres:
            self.nombre(nombre)
            if nombre not in self.abiertas and not (PRENDAS / nombre / "diseño.json").is_file():
                raise Fallo(f"No existe «{nombre}»")
        A = avatar()
        C = A or cuerpo()
        cv = C.V.copy()
        debajo, datos = [], {}
        for i, nombre in enumerate(nombres):
            p = self.abiertas.get(nombre) or Prenda.abrir(nombre, None, self.cam)
            S = p.S
            V, F, N, uv, tan, _, ajustado, _, piel = colocar(S, p.rigida, A, debajo=debajo)
            # En las zonas de solape manda la capa más próxima al cuerpo.
            if not p.rigida:
                libre = np.all(cv == C.V, axis=1)
                cv[libre] = ajustado[libre]
                if i + 1 < len(nombres):
                    debajo.append(p.jaula()["V"])
            prefijo = f"{i}_" if len(nombres) > 1 else ""
            capa = dict(V=V, F=F, N=N, uv=uv, tan=tan, W=pesos_de(S, p.rigida)[S.de], **p.tex)
            datos.update({prefijo + k: v for k, v in capa.items()})
        datos.update(CV=cv, CF=C.F, piel=np.array(piel))
        titulo = titulo or " + ".join(nombres)
        if avisar:
            self._aviso(titulo)("prenda", texto=" + ".join(nombres), capas=len(nombres), **datos)
        return datos

    def modificar(self, nombre, cambios):
        P = self.abrir(nombre)
        d = revisar(P.d, cambios)
        dif = {k for k in d if d.get(k) != P.d.get(k)}
        if not dif:
            return P, {}
        if P.rigida:
            desde = "construir"
        elif dif <= SOLO_TEXTURA:
            desde = "texturizar"
        elif dif <= SOLO_TEXTURA | SOLO_MALLA:
            desde = "construir"
        elif dif <= SOLO_TEXTURA | SOLO_MALLA | SOLO_SIMULA:
            desde = "simular"
        else:
            desde = "patron"
        N = Prenda(nombre, d, P.aviso)                  # si algo falla, la anterior sigue intacta
        for k in ("pat", "alta", "x0", "x", "S", "J", "tex", "Wx", "_cv"):
            if hasattr(P, k):
                setattr(N, k, getattr(P, k))
        if desde == "texturizar" and not P.rigida:
            N.S = copy.copy(P.S)
        t = N.hacer(self.cam, desde)
        self.abiertas = {nombre: N}
        self.actual = N
        return N, t

    # ------------------------------------------------------------ capturas
    def captura(self, nombre, vistas=("frente", "espalda", "izquierda", "derecha"), modo="textura", acercar=1., altura=None, jaula=False, maniqui=True, ancho=460, alto=560, pose=None, sobre="avatar",
                contraste=(1, .25, .65, 1)):
        P = self.abrir(nombre)
        d = self.cam.d
        if modo not in ("textura", "arcilla", "malla", "normales"):
            raise Fallo("modo: textura, arcilla, malla o normales")
        if pose and ((pose if isinstance(pose, str) else "correr") not in poses.POSES or P.rigida):
            raise Fallo(f"pose: {', '.join(poses.POSES)} (solo ropa en capas)")
        if sobre not in ("avatar", "clasico"):
            raise Fallo("sobre: avatar (el de la persona) o clasico (maniquí oficial)")
        B, A = cuerpo(), avatar() if sobre == "avatar" and not jaula else None
        V, F, N, uv, tg, VP, CV, CF, piel = colocar(P.S, P.rigida, A, pose)
        d.malla("cuerpo", CV, CF, color=contraste if pose else piel)
        for k in P.tex or ():
            d.textura(k, P.tex[k])
        d.malla("p", V, F, N, uv, tg, texturas=modo in ("textura", "normales"), color=(.62, .64, .70, 1))
        d.quitar("lineas"), d.quitar("jaula")
        if modo == "malla":
            d.malla("lineas", VP, P.S.F, color=(.08, .10, .2, .75), lineas=True)
        if jaula and not P.rigida:
            d.malla("jaula", P.jaula()["V"], cuerpo().JF, color=(.9, .2, .1, .8), lineas=True)
        a, b = V.min(0), V.max(0)
        foco = np.array([0, (a[1] + b[1]) / 2 if altura is None else altura, (a[2] + b[2]) / 2 if P.rigida else 0])
        r = max(np.ptp(V[:, 1]) * .5 + .15, np.linalg.norm(np.abs(V[:, [0, 2]]).max(0)) * .95 * alto / ancho * .82)
        dist = r / np.tan(np.radians(14)) * 1.22 / max(acercar, .1)
        fs = []
        for v in vistas:
            if isinstance(v, str) and v in VISTAS:
                g, h = VISTAS[v]
            else:
                try:
                    g, h = map(float, v.split(",") if isinstance(v, str) else v)
                except Exception:
                    raise Fallo(f"Vista desconocida: {v}. Usa {', '.join(VISTAS)} o 'giro,altura' en grados") from None
            fs.append(self.cam.foto(ancho, alto, g, h, dist, foco, modo={"arcilla": 2, "malla": 2, "normales": 1}.get(modo, 0),
                                    visibles=None if maniqui else {"p", "lineas", "jaula"}))
        d.quitar("lineas"), d.quitar("jaula")
        d.malla("cuerpo", B.V, B.F, color=PIEL)          # el horneado cuenta con el maniquí oficial
        return fs

    def hoja_texturas(self, nombre, lado=512):
        P = self.abrir(nombre)
        r = lambda k: np.array(Image.fromarray(P.tex[k]).resize((lado, lado), Image.LANCZOS))
        return np.vstack([np.hstack([r("alb"), r("nor")]), np.hstack([r("rgh"), r("mtl")])])

    # ------------------------------------------------------------ exportar
    def exportar(self, nombre, forzar=False):
        P = self.abrir(nombre)
        I = P.validar()
        (P.carpeta / "validacion.json").write_text(json.dumps(I, ensure_ascii=False, indent=1), encoding="utf8")
        if not I["apta"] and not forzar:
            return I, None
        P.aviso("texto", texto="Escribiendo el FBX…")
        if P.rigida:
            f, _ = exporta.rigido(P.S, P.tex, P.carpeta, nombre)
        else:
            f, _ = exporta.en_capas(P.S, P.jaula(), P.tex, P.carpeta, nombre)
        R = exporta.releer(f, nombre)
        c = P.carpeta / "capturas"
        c.mkdir(exist_ok=True)
        vs = ("frente", "espalda", "izquierda", "derecha", "tres_cuartos")
        for v, im in zip(vs, self.captura(nombre, vs, ancho=900, alto=1000)):
            Image.fromarray(im).save(c / f"{v}.png")
        cen = (P.S.V.min(0) + P.S.V.max(0)) / 2
        cat = P.S.categoria if P.rigida else P.e["categoria"]
        out = dict(carpeta=str(P.carpeta), fbx=f.name, categoria=cat, relectura=R)
        if P.rigida:
            out.update(anclaje=P.S.ancla, posicion_respecto_al_anclaje=[round(float(q), 3) for q in cen - np.array(rigido.ANCLAS[P.S.ancla])])
        P.aviso("texto", texto="Exportada · " + ("lista para probar en Studio" if I["apta"] else "con errores de validación"))
        return I, out


def jpg(img, calidad=88):
    b = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(img)).save(b, "JPEG", quality=calidad)
    return b.getvalue()
