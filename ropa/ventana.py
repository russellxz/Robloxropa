"""Ventana para mirar: muestra la prenda mientras se modela.  Arrastrar gira, la rueda acerca."""
import json
import math
import queue
import os
import socket
import subprocess
import sys
import threading
import time

import glfw
import moderngl
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .avatar import avatar
from .cuerpo import RAIZ, cuerpo
from . import conjuntos
from .enlace import PUERTO, recibir
from .gl import Dibujante
from .pose import ANIMACIONES, de_animacion

ESTADO = RAIZ / ".estado"
VS = "#version 330\nuniform vec4 r;in vec2 p;out vec2 q;void main(){q=p;gl_Position=vec4(r.xy+p*r.zw,0,1);}"
FS = "#version 330\nuniform sampler2D t;in vec2 q;out vec4 s;void main(){s=texture(t,vec2(q.x,1.-q.y));}"


TAN = math.tan(math.radians(14))                       # medio campo de visión de Dibujante.dibujar


class Rotulo:
    def __init__(self, ctx):
        self.ctx, self.t, self.clave = ctx, None, None
        self.pr = ctx.program(VS, FS)
        self.va = ctx.vertex_array(self.pr, [(ctx.buffer(np.array([0, 0, 1, 0, 0, 1, 1, 1], "f4").tobytes()), "2f", "p")])

    def dibujar(self, nombre, texto, w, h, esc):
        if (nombre, texto, esc) != self.clave:
            self.clave = nombre, texto, esc
            f1, f2 = (_letra(n, int(s * esc)) for n, s in (("seguisb.ttf", 20), ("segoeui.ttf", 14)))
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


def _letra(archivo, tam):
    try:
        return ImageFont.truetype(archivo, tam)
    except OSError:
        return ImageFont.load_default(tam)


class Botones:
    """Fila de botones en la parte de abajo (margen: píxeles que deja libres hasta el borde)."""

    def __init__(self, ctx, opciones):
        self.opciones, self.margen, self.alto = dict(opciones), 0, 0
        self.ctx, self.pr, self.clave, self.t, self.cajas = ctx, ctx.program(VS, FS), None, None, []
        self.va = ctx.vertex_array(self.pr, [(ctx.buffer(np.array([0, 0, 1, 0, 0, 1, 1, 1], "f4").tobytes()), "2f", "p")])

    def _pintar(self, activa, encima, w, esc):
        f = _letra("seguisb.ttf", int(14 * esc))
        al, pa, se = int(34 * esc), int(14 * esc), int(8 * esc)
        filas, x = [[]], 0
        for k, r in self.opciones.items():              # si no caben en una fila, pasan a la siguiente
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
        y -= h - self.alto - self.margen
        return next((k for k, a, b, c, d in self.cajas if a <= x <= c and b <= y <= d), None)

    def dibujar(self, activa, encima, w, h, esc):
        if not self.opciones:
            self.cajas, self.clave = [], None
            return
        if (activa, encima, w, esc, tuple(self.opciones)) != self.clave:
            self.clave = activa, encima, w, esc, tuple(self.opciones)
            self._pintar(activa, encima, w, esc)
        self.t.use(9)
        self.pr["t"], self.pr["r"] = 9, (-1, -1 + self.margen / h * 2, 2, self.alto / h * 2)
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


def main(coleccion=None):
    """coleccion: archivo JSON con otros conjuntos para esta ventana (sin él, prendas/conjuntos.json)."""
    if coleccion:
        conjuntos.usar(coleccion)
    srv = socket.socket()
    if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
    try:
        srv.bind(("127.0.0.1", PUERTO))
        srv.listen(8)
    except OSError:                                    # ya hay una abierta
        srv.close()
        srv = None
        if not coleccion:                              # la trae al frente
            from .enlace import empaquetar
            with socket.create_connection(("127.0.0.1", PUERTO), 3) as s:
                s.sendall(empaquetar(dict(que="mostrar")))
            return
    if not glfw.init():
        sys.exit("No se pudo abrir la ventana")
    for k, v in ((glfw.CONTEXT_VERSION_MAJOR, 3), (glfw.CONTEXT_VERSION_MINOR, 3), (glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE), (glfw.SAMPLES, 4),
                 (glfw.SCALE_TO_MONITOR, glfw.TRUE)):
        glfw.window_hint(k, v)
    win = glfw.create_window(760, 820, "Robloxropa", None, None)
    try:
        from .icono import imagen
        glfw.set_window_icon(win, 2, [imagen(48), imagen(16)])
    except Exception:
        pass
    glfw.make_context_current(win)
    glfw.swap_interval(1)
    ctx = moderngl.create_context()
    D, rot, bot, cola = Dibujante(ctx), Rotulo(ctx), Botones(ctx, {k: r for k, (r, _) in ANIMACIONES.items()}), queue.Queue()
    pes = Botones(ctx, {})
    A = avatar()
    B = A or cuerpo()
    from .cuerpo import PARTES
    fig = Figura(D, B, B.huesos)

    def maniqui():
        """El cuerpo desnudo, con los huesos del avatar actual."""
        fig.C, fig.J = B, B.huesos
        fig.poner("cuerpo", B.V, B.F, np.eye(len(PARTES), dtype=np.float32)[B.parte], color=A.piel if A else (.75, .62, .52, 1))
    maniqui()
    st = dict(giro=25., alto=8., dist=11.5, foco=np.array([0, .1, 0.]), meta=None, toca=0., sucio=True, raton=None, nombre="Robloxropa", texto="Esperando la próxima prenda",
              anima="quieto", t0=0., encima=None, abajo=None, diseno=None, espera=None, mirado=0., rehace=None, fallo=False)

    def elegir(n):
        """Cambia de pestaña sin parar la animación."""
        st["diseno"], st["sucio"], st["toca"] = n, True, time.time()
        if conjuntos.al_dia(n, conjuntos.leer().get(n, [])):
            st["espera"] = None
            try:
                aplicar(*conjuntos.cargar(n))
                return
            except Exception:
                pass
        try:                                             # mientras tanto, la vista anterior de este mismo diseño
            aplicar(*conjuntos.cargar(n))
        except Exception:
            fig.recortar(0)                              # que no se quede puesta la ropa de la pestaña anterior
            maniqui()
        st["espera"], st["nombre"] = n, n
        st["texto"] = "No se pudo preparar este diseño: pídele a la IA que lo revise" if st["fallo"] else "Ajustándolo a tu avatar… (la primera vez tarda uno o dos minutos)"
        if st["rehace"] is None and not st["fallo"]:     # otro proceso la viste, para que la ventana no se congele
            fl = 0x08000000 | 0x00000200 if os.name == "nt" else 0
            st["rehace"] = subprocess.Popen([sys.executable, "-m", "ropa.vestir", n], cwd=str(RAIZ), stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                            stderr=subprocess.DEVNULL, creationflags=fl)

    def vigilar(t):
        """Mira de vez en cuando si hay pestañas nuevas, si cambió el avatar o si ya está lista la que se espera."""
        nonlocal A, B
        if t - st["mirado"] < .7:
            return
        st["mirado"] = t
        try:
            a = avatar()
        except (OSError, ValueError, KeyError):          # medidas a medio escribir
            a = A
        if a is not A:
            A, B = a, a or cuerpo()
            fig.recortar(0)
            maniqui()
            st["sucio"] = True
            if st["diseno"] in conjuntos.leer():
                elegir(st["diseno"])
        L = conjuntos.leer()
        if list(L) != list(pes.opciones):
            pes.opciones, st["sucio"] = {k: k for k in L}, True
        p = st["rehace"]
        if p is not None and p.poll() is not None:
            st["rehace"], st["fallo"] = None, p.returncode != 0
            if st["espera"]:
                elegir(st["espera"])
        elif st["espera"] in L and conjuntos.al_dia(st["espera"], L[st["espera"]]):
            elegir(st["espera"])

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
        if q in ("tela", "prenda"):
            st["diseno"], st["espera"] = st["nombre"], None
        if "CV" in m:
            b = next((b for b in (B, cuerpo()) if len(b.V) == len(m["CV"])), None)      # la vista puede ser del maniquí oficial
            if b is not None:
                fig.C, fig.J = b, b.huesos
            fig.poner("cuerpo", m["CV"], m["CF"], np.eye(len(PARTES), dtype=np.float32)[b.parte] if b is not None else None, color=tuple(float(v) for v in m["piel"]))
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

    def b_en(w, x, y):
        fw, fh = glfw.get_framebuffer_size(w)
        ww, wh = glfw.get_window_size(w)
        x, y = x * fw / max(ww, 1), y * fh / max(wh, 1)
        k = bot.en(x, y, fh)
        if k:
            return "anima", k
        k = pes.en(x, y, fh)
        return ("diseno", k) if k else None

    def boton(w, b, a, mods):
        x, y = glfw.get_cursor_pos(w)
        k = b_en(w, x, y)
        if a == glfw.PRESS and k:
            if k[0] == "diseno":
                st["fallo"] = False
                elegir(k[1])
            else:
                st["anima"], st["t0"], st["sucio"] = k[1], time.time(), True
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

    def tecla(w, k, sc, a, mods):
        L = list(pes.opciones)
        if a == glfw.PRESS and L and k in (glfw.KEY_LEFT, glfw.KEY_RIGHT):
            i = L.index(st["diseno"]) if st["diseno"] in L else (-1 if k == glfw.KEY_RIGHT else 0)
            elegir(L[(i + (1 if k == glfw.KEY_RIGHT else -1)) % len(L)])
        elif a == glfw.PRESS and glfw.KEY_1 <= k <= glfw.KEY_9 and k - glfw.KEY_1 < len(L):
            elegir(L[k - glfw.KEY_1])

    def ensucia(*a):
        st["sucio"] = True
    glfw.set_mouse_button_callback(win, boton)
    glfw.set_cursor_pos_callback(win, mover)
    glfw.set_scroll_callback(win, rueda)
    glfw.set_key_callback(win, tecla)
    glfw.set_framebuffer_size_callback(win, ensucia)
    glfw.set_window_refresh_callback(win, ensucia)
    ultima = ESTADO / "vista.npz"
    vigilar(time.time())
    if pes.opciones:                                   # con diseños guardados, empieza por el primero
        elegir(next(iter(pes.opciones)))
    elif ultima.exists():                                # al abrirla sola enseña lo último que se hizo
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
        vigilar(t)
        dt, t0 = min(t - t0, .1), t
        w, h = glfw.get_framebuffer_size(win)
        if mini or not w or not h:
            continue
        if st["raton"] is None and t - st["toca"] > 6:  # gira despacio mientras nadie la toca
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
        tapa = min((bot.alto + pes.alto * bool(pes.opciones)) / h, .5) * .8
        r = st["dist"] * max(1 / (1 - tapa), .92 * h / w)
        foco = st["foco"] - [0, r * TAN * tapa, 0]        # sube la figura para que los botones no tapen los pies
        ojo = foco + r * np.array([math.sin(a) * math.cos(b), math.sin(b), math.cos(a) * math.cos(b)])
        D.dibujar(ctx.screen, (w, h), ojo, foco)
        rot.dibujar(st["nombre"], st["texto"], w, h, glfw.get_window_content_scale(win)[0])
        esc, enc = glfw.get_window_content_scale(win)[0], st["encima"] or (None, None)
        bot.dibujar(st["anima"], enc[1] if enc[0] == "anima" else None, w, h, esc)
        pes.margen = bot.alto                            # las pestañas de diseños, justo encima de las animaciones
        pes.dibujar(st["diseno"], enc[1] if enc[0] == "diseno" else None, w, h, esc)
        glfw.swap_buffers(win)
    glfw.terminate()


if __name__ == "__main__":
    main()
