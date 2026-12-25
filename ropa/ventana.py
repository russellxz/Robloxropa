"""Ventana para mirar: muestra la prenda mientras se modela.  Arrastrar gira, la rueda acerca."""
import json
import math
import queue
import socket
import sys
import threading
import time

import glfw
import moderngl
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .avatar import avatar
from .cuerpo import RAIZ, cuerpo
from .enlace import PUERTO, recibir
from .gl import Dibujante
from .pose import ANIMACIONES, de_animacion

ESTADO = RAIZ / ".estado"
VS = "#version 330\nuniform vec4 r;in vec2 p;out vec2 q;void main(){q=p;gl_Position=vec4(r.xy+p*r.zw,0,1);}"
FS = "#version 330\nuniform sampler2D t;in vec2 q;out vec4 s;void main(){s=texture(t,vec2(q.x,1.-q.y));}"


class Rotulo:
    def __init__(self, ctx):
        self.ctx, self.t, self.clave = ctx, None, None
        self.pr = ctx.program(VS, FS)
        self.va = ctx.vertex_array(self.pr, [(ctx.buffer(np.array([0, 0, 1, 0, 0, 1, 1, 1], "f4").tobytes()), "2f", "p")])

    def dibujar(self, nombre, texto, w, h, esc):
        if (nombre, texto, esc) != self.clave:
            self.clave = nombre, texto, esc
            try:
                f1, f2 = (ImageFont.truetype(n, int(s * esc)) for n, s in (("seguisb.ttf", 20), ("segoeui.ttf", 14)))
            except OSError:
                f1 = f2 = ImageFont.load_default()
            im = Image.new("RGBA", (int(620 * esc), int(64 * esc)), (0, 0, 0, 0))
            d = ImageDraw.Draw(im)
            d.text((0, 0), nombre, font=f1, fill=(38, 40, 48, 255))
            d.text((0, int(29 * esc)), texto, font=f2, fill=(84, 88, 100, 255))
            if self.t:
                self.t.release()
            self.t = self.ctx.texture(im.size, 4, im.tobytes())
        self.t.use(9)
        self.pr["t"] = 9
        a, b, m = self.t.size[0] / w * 2, self.t.size[1] / h * 2, 22 * esc
        self.pr["r"] = (-1 + m / w * 2, 1 - m / h * 2 - b, a, b)
        self.ctx.disable(moderngl.DEPTH_TEST)
        self.ctx.enable(moderngl.BLEND)
        self.ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
        self.va.render(moderngl.TRIANGLE_STRIP)
        self.ctx.disable(moderngl.BLEND)


class Botones:
    """Botonera adaptable para las animaciones o el selector de conjuntos."""

    def __init__(self, ctx, opciones=None):
        self.arriba = opciones is not None
        self.opciones = opciones or {k: r for k, (r, _) in ANIMACIONES.items()}
        self.ctx, self.pr, self.clave, self.t, self.cajas = ctx, ctx.program(VS, FS), None, None, []
        self.va = ctx.vertex_array(self.pr, [(ctx.buffer(np.array([0, 0, 1, 0, 0, 1, 1, 1], "f4").tobytes()), "2f", "p")])

    def _pintar(self, activa, encima, w, esc):
        try:
            f = ImageFont.truetype("seguisb.ttf", int(14 * esc))
        except OSError:
            f = ImageFont.load_default()
        al, pa, se = int(34 * esc), int(14 * esc), int(8 * esc)
        filas, x = [[]], 0
        for k, r in self.opciones.items():
            a = int(f.getlength(r)) + 2 * pa
            if x + a > w - 2 * pa and filas[-1]:
                filas.append([])
                x = 0
            filas[-1].append((k, r, x, a))
            x += a + se
        im = Image.new("RGBA", (w, len(filas) * (al + se) + se), (0, 0, 0, 0))
        d, self.cajas = ImageDraw.Draw(im), []
        for i, fila in enumerate(filas):
            x0, y = (w - fila[-1][2] - fila[-1][3]) // 2, se + i * (al + se)
            for k, r, x, a in fila:
                si = k == activa
                d.rounded_rectangle((x0 + x, y, x0 + x + a, y + al), al // 2, fill=(44, 46, 56, 245) if si else (255, 255, 255, 235 if k == encima else 190),
                                    outline=(44, 46, 56, 90), width=max(1, int(esc)))
                d.text((x0 + x + a / 2, y + al / 2), r, font=f, fill=(255, 255, 255, 255) if si else (48, 50, 60, 255), anchor="mm")
                self.cajas.append((k, x0 + x, y, x0 + x + a, y + al))
        if self.t:
            self.t.release()
        self.t, self.alto = self.ctx.texture(im.size, 4, im.tobytes()), im.size[1]

    def en(self, x, y, h):
        """Botón que hay en el punto (x, y) de la ventana, en píxeles."""
        if not self.arriba:
            y -= h - getattr(self, "alto", 0)
        return next((k for k, a, b, c, d in self.cajas if a <= x <= c and b <= y <= d), None)

    def dibujar(self, activa, encima, w, h, esc):
        if (activa, encima, w, esc) != self.clave:
            self.clave = activa, encima, w, esc
            self._pintar(activa, encima, w, esc)
        self.t.use(9)
        alto = self.alto / h * 2
        self.pr["t"], self.pr["r"] = 9, (-1, 1 - alto if self.arriba else -1, 2, alto)
        self.ctx.disable(moderngl.DEPTH_TEST)
        self.ctx.enable(moderngl.BLEND)
        self.ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
        self.va.render(moderngl.TRIANGLE_STRIP)
        self.ctx.disable(moderngl.BLEND)


class Figura:
    """Lo que se ve (cuerpo y prendas) con sus huesos, para doblarlo en cada cuadro."""

    def __init__(self, D, C, huesos):
        self.D, self.C, self.J, self.m = D, C, huesos, {}

    def poner(self, k, V, F, W=None, N=None, tan=None, **kw):
        from .gl import normales
        N = normales(V, F) if N is None else N
        self.D.malla(k, V, F, N, kw.pop("uv", None), tan, **kw)
        self.m[k] = [np.asarray(v, np.float32) if v is not None else None for v in (V, N, None if tan is None else tan[:, :3], W)]

    def quitar(self, k):
        self.D.quitar(k)
        self.m.pop(k, None)

    def vestir(self, c, m):
        """Instala un cuadro completo, incluyendo cada juego de pesos y de texturas."""
        n = int(c.get("capas", 1))
        if n < 1:
            raise ValueError("Faltan prendas")
        for i in range(n):
            s = f"{i}_" if n > 1 else ""
            for k in ("alb", "nor", "rgh", "mtl"):
                if s + k in m:
                    self.D.textura(f"{i}{k}", m[s + k])
            self.poner("p" + (str(i) if i else ""), m[s + "V"], m[s + "F"], m.get(s + "W"),
                       m[s + "N"], m[s + "tan"], uv=m[s + "uv"], color=(*c.get("color", (.6, .63, .7)), 1),
                       texturas=s + "alb" in m, tx=str(i))
        self.recortar(n)

    def recortar(self, n):
        for k in list(self.m):
            if k.startswith("p") and k[1:].isdigit() and int(k[1:]) >= n:
                self.quitar(k)
                for mapa in ("alb", "nor", "rgh", "mtl"):
                    anterior = self.D.tex.pop(k[1:] + mapa, None)
                    if anterior is not None:
                        anterior.release()

    def doblar(self, R, t):
        for k, (V, N, T, W) in self.m.items():
            if W is None or len(W) != len(V):
                continue
            M = (W @ R.reshape(len(R), 9).astype(np.float32)).reshape(-1, 3, 3)
            g = lambda X: np.einsum("nij,nj->ni", M, X)
            self.D.mover(k, g(V) + W @ t.astype(np.float32), g(N), None if T is None else g(T))


def escuchar(srv, cola):
    def uno(c):
        try:
            while True:
                m = recibir(c)
                while cola.qsize() > 4:                # si va atrasada, descarta cuadros de la simulación
                    time.sleep(.01)
                cola.put(m)
                glfw.post_empty_event()
        except (OSError, ValueError, KeyError, TypeError):
            c.close()
    while True:
        c, _ = srv.accept()
        threading.Thread(target=uno, args=(c,), daemon=True).start()


def _servidor():
    srv = socket.socket()
    if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
    try:
        srv.bind(("127.0.0.1", PUERTO))
    except OSError:                                    # ya hay una abierta: la trae al frente
        from .enlace import empaquetar
        with socket.create_connection(("127.0.0.1", PUERTO), 3) as s:
            s.sendall(empaquetar(dict(que="mostrar")))
        return
    srv.listen(8)
    return srv


def cargar_coleccion(conjuntos):
    """Prepara las capas antes de que GLFW tome el contexto de dibujo."""
    from .motor import Taller, Fallo
    if not isinstance(conjuntos, dict) or not conjuntos:
        raise Fallo("Indica un conjunto o más, cada uno con nombre y lista de prendas")
    taller = Taller(False)
    vistas = []
    for titulo, nombres in conjuntos.items():
        if not isinstance(titulo, str) or not titulo.strip():
            raise Fallo("Falta el nombre del conjunto")
        m = taller.conjunto(nombres)
        c = dict(que="prenda", nombre=titulo, capas=len(nombres), texto=" + ".join(nombres))
        vistas.append((c, m))
    return vistas


def main(conjuntos=None):
    vistas = cargar_coleccion(conjuntos) if conjuntos is not None else []
    srv = None if vistas else _servidor()
    if not vistas and srv is None:
        return
    if not glfw.init():
        sys.exit("No se pudo abrir la ventana")
    for k, v in ((glfw.CONTEXT_VERSION_MAJOR, 3), (glfw.CONTEXT_VERSION_MINOR, 3), (glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE), (glfw.SAMPLES, 4),
                 (glfw.SCALE_TO_MONITOR, glfw.TRUE)):
        glfw.window_hint(k, v)
    win = glfw.create_window(760, 690 if vistas else 820, "Robloxropa", None, None)
    try:
        from .icono import imagen
        glfw.set_window_icon(win, 2, [imagen(48), imagen(16)])
    except Exception:
        pass
    glfw.make_context_current(win)
    glfw.swap_interval(1)
    ctx = moderngl.create_context()
    D, rot, bot, cola = Dibujante(ctx), Rotulo(ctx), Botones(ctx), queue.Queue()
    selector = Botones(ctx, {i: f"{i + 1}  {c['nombre']}" for i, (c, _) in enumerate(vistas)}) if vistas else None
    A = avatar()
    B = A or cuerpo()
    from .cuerpo import PARTES
    fig = Figura(D, B, B.huesos)
    WC = np.eye(len(PARTES), dtype=np.float32)[B.parte]
    fig.poner("cuerpo", B.V, B.F, WC, color=A.piel if A else (.75, .62, .52, 1))
    st = dict(giro=25., alto=8., dist=11.5, foco=np.array([0, .1, 0.]), meta=None, toca=0., sucio=True, raton=None, nombre="Robloxropa", texto="Esperando la próxima prenda",
              anima="quieto", t0=0., encima=None, abajo=None)

    def aplicar(c, m):
        q = c["que"]
        if q == "mostrar":
            if glfw.get_window_attrib(win, glfw.ICONIFIED):
                glfw.restore_window(win)
            glfw.show_window(win)
            glfw.request_window_attention(win)
            return
        if q == "anima":
            if c.get("anima") in ANIMACIONES:
                st["anima"], st["t0"], st["sucio"] = c["anima"], time.time(), True
            return
        st["nombre"], st["texto"] = c.get("nombre", st["nombre"]), c.get("texto", st["texto"])
        if "CV" in m:
            fig.poner("cuerpo", m["CV"], m["CF"], WC if len(WC) == len(m["CV"]) else None, color=tuple(float(v) for v in m["piel"]))
        if q == "tela" and "F" in m or q == "prenda":
            if q == "tela":
                fig.poner("p", m["V"], m["F"], m.get("W"), color=(*c.get("color", (.6, .63, .7)), 1))
                fig.recortar(1)
            else:
                fig.vestir(c, m)
            X = np.vstack([v[0] for k, v in fig.m.items() if k[0] == "p"])
            a, b = X.min(0), X.max(0)
            st["meta"] = (np.array([0, (a[1] + b[1]) / 2, 0]), float(np.clip(np.linalg.norm(b - a) * 2.35, 4.2, 26)))
        st["sucio"] = True

    def elegir(i):
        aplicar(*vistas[i])
        st["indice"] = i
        glfw.set_window_title(win, f"Robloxropa · {st['nombre']} · {st['texto']}")

    def tecla(w, k, sc, a, mods):
        if a != glfw.PRESS or not vistas:
            return
        if k in (glfw.KEY_LEFT, glfw.KEY_RIGHT):
            elegir((st["indice"] + (1 if k == glfw.KEY_RIGHT else -1)) % len(vistas))
        elif glfw.KEY_1 <= k <= glfw.KEY_9 and k - glfw.KEY_1 < len(vistas):
            elegir(k - glfw.KEY_1)

    def b_en(w, x, y):
        fw, fh = glfw.get_framebuffer_size(w)
        ww, wh = glfw.get_window_size(w)
        x, y = x * fw / max(ww, 1), y * fh / max(wh, 1)
        i = selector.en(x, y, fh) if selector else None
        return i if i is not None else bot.en(x, y, fh)

    def boton(w, b, a, mods):
        x, y = glfw.get_cursor_pos(w)
        k = b_en(w, x, y)
        if a == glfw.PRESS and isinstance(k, int):
            elegir(k)
            return
        if a == glfw.PRESS and k:
            st["anima"], st["t0"], st["sucio"] = k, time.time(), True
            return
        st["raton"] = (x, y) if a == glfw.PRESS else None
        st["toca"] = time.time()

    def mover(w, x, y):
        if st["raton"]:
            st["giro"] -= (x - st["raton"][0]) * .4
            st["alto"] = float(np.clip(st["alto"] + (y - st["raton"][1]) * .3, -80, 85))
            st["raton"], st["toca"], st["sucio"] = (x, y), time.time(), True
        k = b_en(w, x, y)
        if k != st["encima"]:
            st["encima"], st["sucio"] = k, True

    def rueda(w, dx, dy):
        st["dist"] = float(np.clip(st["dist"] * .9 ** dy, 2, 34))
        st["toca"], st["sucio"], st["meta"] = time.time(), True, None

    def ensucia(*a):
        st["sucio"] = True
    glfw.set_mouse_button_callback(win, boton)
    glfw.set_key_callback(win, tecla)
    glfw.set_cursor_pos_callback(win, mover)
    glfw.set_scroll_callback(win, rueda)
    glfw.set_framebuffer_size_callback(win, ensucia)
    glfw.set_window_refresh_callback(win, ensucia)
    ultima = ESTADO / "vista.npz"
    if vistas:
        elegir(0)
        st.update(giro=0., alto=0., anima="natural", toca=time.time())
        st["foco"], st["dist"] = st["meta"]
    elif ultima.exists():                              # al abrirla sola enseña lo último que se hizo
        try:
            z = np.load(ultima)
            aplicar(json.loads(str(z["cab"])), {k: z[k] for k in z.files if k != "cab"})
        except Exception:
            pass
    if srv:
        threading.Thread(target=escuchar, args=(srv, cola), daemon=True).start()
    t0 = time.time()
    while not glfw.window_should_close(win):
        mini = glfw.get_window_attrib(win, glfw.ICONIFIED)
        glfw.wait_events_timeout(.5 if mini else .033)
        while not cola.empty():
            try:
                aplicar(*cola.get())
            except (KeyError, ValueError, TypeError):
                pass
        t = time.time()
        dt, t0 = min(t - t0, .1), t
        w, h = glfw.get_framebuffer_size(win)
        if mini or not w or not h:
            continue
        if not vistas and st["raton"] is None and t - st["toca"] > 6:
            st["giro"] += 14 * dt
            st["sucio"] = True
        if st["meta"]:
            f, d = st["meta"]
            st["foco"] = st["foco"] + (f - st["foco"]) * min(dt * 4, 1)
            st["dist"] += (d - st["dist"]) * min(dt * 4, 1)
            st["sucio"] = True
            if abs(d - st["dist"]) < .01:
                st["meta"] = None
        if st["anima"] != "quieto" or st["abajo"] != "quieto":
            st["sucio"] = True
        if not st["sucio"]:
            continue
        st["sucio"] = False
        fig.doblar(*de_animacion(st["anima"], t - st["t0"], fig.J))
        st["abajo"] = st["anima"]
        a, b = math.radians(st["giro"]), math.radians(st["alto"])
        r = st["dist"] * max(1, .92 * h / w)
        ojo = st["foco"] + r * np.array([math.sin(a) * math.cos(b), math.sin(b), math.cos(a) * math.cos(b)])
        D.dibujar(ctx.screen, (w, h), ojo, st["foco"])
        if selector:
            selector.dibujar(st["indice"], st["encima"], w, h, glfw.get_window_content_scale(win)[0])
        else:
            rot.dibujar(st["nombre"], st["texto"], w, h, glfw.get_window_content_scale(win)[0])
        bot.dibujar(st["anima"], st["encima"], w, h, glfw.get_window_content_scale(win)[0])
        glfw.swap_buffers(win)
    glfw.terminate()


if __name__ == "__main__":
    main()
