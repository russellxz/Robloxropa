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


def main():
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
    D, rot, cola = Dibujante(ctx), Rotulo(ctx), queue.Queue()
    A = avatar()
    B = A or cuerpo()
    D.malla("cuerpo", B.V, B.F, color=A.piel if A else (.75, .62, .52, 1))
    st = dict(giro=25., alto=8., dist=11.5, foco=np.array([0, .1, 0.]), meta=None, toca=0., sucio=True, raton=None, nombre="Robloxropa", texto="Esperando la próxima prenda")

    def aplicar(c, m):
        q = c["que"]
        if q == "mostrar":
            if glfw.get_window_attrib(win, glfw.ICONIFIED):
                glfw.restore_window(win)
            glfw.show_window(win)
            glfw.request_window_attention(win)
            return
        st["nombre"], st["texto"] = c.get("nombre", st["nombre"]), c.get("texto", st["texto"])
        if "CV" in m:
            D.malla("cuerpo", m["CV"], m["CF"], color=tuple(float(v) for v in m["piel"]))
        if q == "tela" and "F" in m or q == "prenda":
            if q == "tela":
                D.malla("p", m["V"], m["F"], color=(*c.get("color", (.6, .63, .7)), 1))
            else:
                con = "alb" in m
                for k in ("alb", "nor", "rgh", "mtl"):
                    if k in m:
                        D.textura(k, m[k])
                D.malla("p", m["V"], m["F"], m["N"], m["uv"], m["tan"], color=(*c.get("color", (.6, .63, .7)), 1), texturas=con)
            a, b = m["V"].min(0), m["V"].max(0)
            st["meta"] = (np.array([0, (a[1] + b[1]) / 2, 0]), float(np.clip(np.linalg.norm(b - a) * 2.35, 4.2, 14)))
        st["sucio"] = True

    def boton(w, b, a, mods):
        st["raton"] = glfw.get_cursor_pos(w) if a == glfw.PRESS else None
        st["toca"] = time.time()

    def mover(w, x, y):
        if st["raton"]:
            st["giro"] -= (x - st["raton"][0]) * .4
            st["alto"] = float(np.clip(st["alto"] + (y - st["raton"][1]) * .3, -80, 85))
            st["raton"], st["toca"], st["sucio"] = (x, y), time.time(), True

    def rueda(w, dx, dy):
        st["dist"] = float(np.clip(st["dist"] * .9 ** dy, 2, 25))
        st["toca"], st["sucio"], st["meta"] = time.time(), True, None

    def ensucia(*a):
        st["sucio"] = True
    glfw.set_mouse_button_callback(win, boton)
    glfw.set_cursor_pos_callback(win, mover)
    glfw.set_scroll_callback(win, rueda)
    glfw.set_framebuffer_size_callback(win, ensucia)
    glfw.set_window_refresh_callback(win, ensucia)
    ultima = ESTADO / "vista.npz"
    if ultima.exists():                                # al abrirla sola enseña lo último que se hizo
        try:
            z = np.load(ultima)
            aplicar(json.loads(str(z["cab"])), {k: z[k] for k in z.files if k != "cab"})
        except Exception:
            pass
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
        if not st["sucio"]:
            continue
        st["sucio"] = False
        a, b = math.radians(st["giro"]), math.radians(st["alto"])
        r = st["dist"] * max(1, .92 * h / w)
        ojo = st["foco"] + r * np.array([math.sin(a) * math.cos(b), math.sin(b), math.cos(a) * math.cos(b)])
        D.dibujar(ctx.screen, (w, h), ojo, st["foco"])
        rot.dibujar(st["nombre"], st["texto"], w, h, glfw.get_window_content_scale(win)[0])
        glfw.swap_buffers(win)
    glfw.terminate()


if __name__ == "__main__":
    main()
