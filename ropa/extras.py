"""Piezas pequeñas cerradas que se cosen sobre la prenda: tirador de cremallera, cordones, botones."""
import numpy as np

from .solido import aplanar


def _marco(d, aprox):
    d = d / np.linalg.norm(d)
    n = aprox - d * (d @ aprox)
    n /= np.linalg.norm(n)
    return d, n, np.cross(d, n)


def tubo(C, r, lados=6, normal=(0, 0, 1)):
    """Tubo cerrado con tapas a lo largo de la curva C."""
    C = np.asarray(C, float)
    n = len(C)
    r = np.broadcast_to(np.asarray(r, float), (n,))
    T = np.gradient(C, axis=0)
    V, nn = [], np.asarray(normal, float)
    a = np.arange(lados) * 2 * np.pi / lados
    for i in range(n):
        _, nn, b = _marco(T[i], nn)
        V.append(C[i] + r[i] * (np.cos(a)[:, None] * nn + np.sin(a)[:, None] * b))
    V = np.vstack(V + [C[:1], C[-1:]])
    F, FU = [], []
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]
    w = 2 * np.pi * r.max()
    uv = [(j / lados * w, s[i]) for i in range(n) for j in range(lados + 1)]
    q = lambda i, j: i * (lados + 1) + j
    for i in range(n - 1):
        for j in range(lados):
            k = (j + 1) % lados
            A, B, D, E = i * lados + j, i * lados + k, (i + 1) * lados + k, (i + 1) * lados + j
            F += [(A, B, D), (A, D, E)]
            FU += [(q(i, j), q(i, j + 1), q(i + 1, j + 1)), (q(i, j), q(i + 1, j + 1), q(i + 1, j))]
    m = len(uv)
    uv += [(w * .5, 0.), (w * .5, s[-1])]
    for j in range(lados):
        k = (j + 1) % lados
        F += [(k, j, n * lados), ((n - 1) * lados + j, (n - 1) * lados + k, n * lados + 1)]
        # las tapas usan un triángulo pequeño dentro del recorte para no tener área nula
        m2 = len(uv)
        uv += [(w * .2, s[-1] * .4), (w * .6, s[-1] * .4), (w * .4, s[-1] * .6)]
        FU += [(m2, m2 + 1, m2 + 2)] * 2
    F = np.array(F, np.int32)
    x = V[F]
    if np.einsum("ij,ij->", x[:, 0], np.cross(x[:, 1], x[:, 2])) < 0:
        F, FU = F[:, ::-1], np.array(FU)[:, ::-1]
    return dict(V=V, F=F, uv=np.array(uv), FU=np.array(FU, np.int32), caja=(w, float(s[-1])))


def caja(cen, ejes, tam, bisel=.25):
    """Bloque cerrado orientado con cantos biselados."""
    tx, ty, tz = np.asarray(tam) / 2
    b = min(tx, ty) * bisel * 2
    P = [(-tx + b, -ty), (tx - b, -ty), (tx, -ty + b), (tx, ty - b), (tx - b, ty), (-tx + b, ty), (-tx, ty - b), (-tx, -ty + b)]
    V = np.array([(x, y, -tz) for x, y in P] + [(x * .86, y * .9, tz) for x, y in P])
    n = len(P)
    F, FU, uv = [], [], [((v[0] + tx) * 1., (v[1] + ty) * 1.) for v in V]
    for i in range(n):
        k = (i + 1) % n
        F += [(i, k, n + k), (i, n + k, n + i)]
        m = len(uv)
        uv += [(.1 * tx, .1 * ty), (.9 * tx, .1 * ty), (.9 * tx, .5 * ty), (.1 * tx, .5 * ty)]
        FU += [(m, m + 1, m + 2), (m, m + 2, m + 3)]
    for i in range(1, n - 1):
        F += [(n, n + i, n + i + 1), (0, i + 1, i)]
        FU += [(n, n + i, n + i + 1), (0, i + 1, i)]
    E = np.array(ejes, float)
    F = np.array(F, np.int32)
    W = V @ E + cen
    if np.linalg.det(E) < 0:
        F, FU = F[:, ::-1], np.array(FU)[:, ::-1]
    return dict(V=W, F=F, uv=np.array(uv), FU=np.array(FU, np.int32), caja=(2 * tx, 2 * ty))


def aro(P, normal, r, lados=4):
    """Aro cerrado: un hilo grueso a lo largo del polígono plano P (eslabones, triángulos huecos)."""
    P, z = np.asarray(P, float), np.asarray(normal, float) / np.linalg.norm(normal)
    n = len(P)
    d = np.roll(P, -1, 0) - P
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    l = np.cross(z, d)                                   # hacia un lado de cada tramo
    m = l + np.roll(l, 1, 0)
    m /= np.maximum((m * l).sum(1, keepdims=True), .35)  # inglete en las esquinas
    a = (np.arange(lados) + .5) * 2 * np.pi / lados
    V = (P[:, None] + r * (np.cos(a)[None, :, None] * m[:, None] + np.sin(a)[None, :, None] * z)).reshape(-1, 3)
    i, j = np.meshgrid(np.arange(n), np.arange(lados), indexing="ij")
    q = lambda i, j: (i % n) * lados + j % lados
    A, B, C, D = q(i, j), q(i, j + 1), q(i + 1, j + 1), q(i + 1, j)
    F = np.vstack([np.stack([A, B, C], -1).reshape(-1, 3), np.stack([A, C, D], -1).reshape(-1, 3)]).astype(np.int32)
    w, h = 2 * np.pi * r, np.linalg.norm(np.roll(P, -1, 0) - P, axis=1).max()
    k = (j / lados * w).ravel()
    uv = np.vstack([np.stack([k + u * w / lados, np.full(k.shape, v * h)], -1) for u, v in ((0, 0), (1, 0), (1, 1), (0, 1))])
    t = np.arange(len(k))
    FU = np.vstack([np.stack([t, t + len(k), t + 2 * len(k)], -1), np.stack([t, t + 2 * len(k), t + 3 * len(k)], -1)]).astype(np.int32)
    x = V[F] - P.mean(0)
    if np.einsum("ij,ij->", x[:, 0], np.cross(x[:, 1], x[:, 2])) < 0:
        F, FU = F[:, ::-1], FU[:, ::-1]
    return dict(V=V, F=F, uv=uv, FU=FU, caja=(float(w), float(h)))


def domo(c, n, r, alto=.5, lados=8):
    """Botón a presión: media esfera achatada con base."""
    z, x, y = _marco(np.asarray(n, float), np.array([0, 1., .1]))
    a = np.arange(lados) * 2 * np.pi / lados
    aros = [(r, -.25 * r), (r, .12 * r), (.72 * r, alto * r * .8)]
    V = np.vstack([c + rr * (np.cos(a)[:, None] * x + np.sin(a)[:, None] * y) + h * z for rr, h in aros] + [[c + alto * r * z], [c - .25 * r * z]])
    m, F = len(aros) * lados, []
    for i in range(lados):
        k = (i + 1) % lados
        for f in range(len(aros) - 1):
            p, q = f * lados, (f + 1) * lados
            F += [(p + i, p + k, q + k), (p + i, q + k, q + i)]
        F += [(m - lados + i, m - lados + k, m), (k, i, m + 1)]
    F = np.array(F, np.int32)
    v = V[F] - V.mean(0)
    if np.einsum("ij,ij->", v[:, 0], np.cross(v[:, 1], v[:, 2])) < 0:
        F = F[:, ::-1]
    uv = np.stack([(V - c) @ x + r, (V - c) @ y + r], -1)
    uv[:lados] = r + (uv[:lados] - r) * 1.0 + 0
    uv[lados:2 * lados] = r + (uv[lados:2 * lados] - r) * .86
    uv[m + 1] = [r * .9, r * 1.1]
    return dict(V=V, F=F, uv=uv, FU=F.copy(), caja=(2 * r, 2 * r))


def juntar(L):
    """Une piezas iguales que comparten el mismo trozo de textura."""
    V, F, FU, uv, a, b = [], [], [], [], 0, 0
    for z in L:
        V.append(z["V"]), F.append(z["F"] + a), FU.append(z["FU"] + b), uv.append(z["uv"])
        a, b = a + len(z["V"]), b + len(z["uv"])
    return dict(V=np.vstack(V), F=np.vstack(F), FU=np.vstack(FU), uv=np.vstack(uv), caja=tuple(np.max([z["caja"] for z in L], 0)))


def triangulo(c, abajo, frente, tam, r, alto=.92):
    """Colgante: triángulo invertido hueco; c es el centro del lado de arriba."""
    d, z, x = _marco(np.asarray(abajo, float), np.asarray(frente, float))
    return aro([c - x * tam * .5, c + x * tam * .5, c + d * tam * alto], z, r, 4)


def cadena(C, N, ancho, r, paso):
    """Eslabones alternos (de cara y de canto) a lo largo de la curva C con normales N."""
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]
    n = max(int(round(s[-1] / paso)), 2)
    out = []
    en = lambda A, u: np.array([np.interp(u, s, A[:, k]) for k in range(3)])
    for i in range(n):
        u0, u1 = s[-1] * i / n, s[-1] * (i + 1) / n
        p, d, nn = (en(C, u0) + en(C, u1)) / 2, en(C, u1) - en(C, u0), en(N, (u0 + u1) / 2)
        d, z, x = _marco(d, nn)
        if i % 2:
            z, x = x, z
        L, W = paso * .5 + r * 1.6, ancho / 2
        out.append(aro([p - d * L, p - d * L * .45 + x * W, p + d * L * .45 + x * W, p + d * L, p + d * L * .45 - x * W, p - d * L * .45 - x * W], z, r, 3))
    return juntar(out)


METAL = dict(clave="metal", metal=1., rugosidad=.28)


def _por_dentro(pieza, x, F, N, hueco=.035):
    """Mete bajo la tela los vértices de una pieza de refuerzo que asomarían por fuera."""
    from . import geom
    F = np.asarray(F, np.int32)
    k = next(k for k in ("V", "x") if k in pieza)
    P = np.array(pieza[k], float)
    q, c, _ = geom.cercano(P, np.asarray(x, float), F, np.full(len(P), -1), np.zeros(len(F), np.int64))
    n = N[F[c]].mean(1)
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9
    fuera = ((P - q) * n).sum(1) > -hueco
    P[fuera] = (q - n * hueco)[fuera]
    return dict(pieza, **{k: P})


class Sitio:
    """Localiza puntos de la tela simulada por panel y coordenadas en studs."""

    def __init__(self, pat, alta, x, e=None):
        from .gl import normales
        self.pat, self.alta, self.x, self.N = pat, alta, x, normales(x, alta.F)
        from . import calibra
        self.e, self.vis = e or {}, None
        if self.e.get("alinear") or self.e.get("base") == "pantalon":
            m = np.zeros(alta.n, bool)
            for p, G in zip(pat.paneles, alta.rej):
                if p.info["tipo"] in ("cadera", "pierna", "torso"):
                    m[G.ravel()] = True
            self.vis = np.zeros((alta.n, 6))
            self.vis[m] = calibra.coordenadas(getattr(alta, "reposo", x)[m], self.N[m], self.e["base"], self.e.get("ajuste", "avatar") == "avatar", self.e["base"] == "pantalon")

    def __call__(self, panel, xc, yb, desde_arriba=False):
        i = next(k for k, p in enumerate(self.pat.paneles) if p.nombre == panel)
        p, G = self.pat.paneles[i], self.alta.rej[i]
        db = np.insert(np.cumsum(p.lv, 0), 0, 0, 0)
        j = np.abs((db[-1:] - db if desde_arriba else db)[:, G.shape[1] // 2] - yb).argmin()
        dl = np.r_[0, np.cumsum(p.lu[j])]
        c = dl - dl[-1] / 2
        if self.vis is not None and not self.e.get("corte_amplio"):
            c = np.clip(self.vis[G[j], 3 if p.info["lado"] > 0 else 4], -1, 1) * dl[-1] / 2
        k = np.abs(c - xc).argmin()
        v = G[j, k]
        return self.x[v], self.N[v]


def solapas(sitio, cierre):
    """Dos cantos de vaquero doblados que parten del carro de la cremallera."""
    x, y, pendiente = cierre
    t = np.linspace(0., 1., 7)
    v = .598 * t
    for lado in (-1, 1):
        u = x + (pendiente * v * (1 + .35*t) if lado == 1 else -.265 * v)
        muestras = [sitio("delantero", a, y + b) for a, b in zip(u, v)]
        C, N = (np.stack(r) for r in zip(*muestras))
        for _ in range(3):
            for r in (C, N):
                r[1:-1] = .25 * (r[:-2] + 2*r[1:-1] + r[2:])
        N[:, 2] = np.maximum(N[:, 2], .74)
        N /= np.linalg.norm(N, axis=1, keepdims=True)
        C += (.033 + .044*t)[:, None] * N
        C[:, 2] = np.maximum(C[:, 2], .484)
        C[:, 0] += lado * .015
        # El canto metálico sobresale del pliegue triangular de tela.
        p = tubo(C, .057, 5)
        for i, eje in enumerate(np.gradient(C, axis=0)):
            _, z, ancho = _marco(eje, N[i])
            w = .047 + (.185 if lado == 1 else .076) * t[i]
            perfil = np.array([[-.013, .003], [0., .030], [.028, .026], [w, .008], [.029, -.018]])
            p["V"][5*i:5*i+5] = C[i] + perfil @ np.stack([-lado*ancho, z])
            if i == 0 or i == len(t)-1:
                p["V"][-2 if i == 0 else -1] = C[i] - lado*.026*ancho + z*.006
        # La normal hacia la solapa está invertida en una de las dos cintas.
        a, b, c = p["V"][p["F"]].transpose(1, 0, 2)
        if np.sum(a * np.cross(b, c)) < 0:
            p["F"], p["FU"] = p["F"][:, ::-1], p["FU"][:, ::-1]
        yield dict(p, clave="cuello", ancla=C[0], pegado=True, solapa=True)


def crear(e, pat, alta, x):
    out = []
    S = Sitio(pat, alta, x, e)
    nombres = [p.nombre for p in pat.paneles]
    if e.get("corte_amplio") and e.get("vista_interior"):
        from .amplio import vista_interior, vuelta
        out.extend(vista_interior(e, lado) for lado in (-1, 1))
        if e.get("vuelta_bajo"):
            out.extend(vuelta(e, lado) for lado in (-1, 1))
    if e.get("pelo") and e["base"] == "superior":
        from .pelo import cuello
        out.append(cuello(S, e["pelo"] if isinstance(e["pelo"], str) else e["colores"]["cuello"], e["semilla"]))
    if e.get("refuerzo_sisa") and any(p.info["tipo"] == "manga" for p in pat.paneles):
        # Una segunda pieza bajo cada sisa gira entera con el húmero para
        # cubrir el pliegue cuando el brazo sube por encima del hombro.
        from .cuerpo import cuerpo_base
        J = cuerpo_base().huesos
        for lado in ("Left", "Right"):
            hueso = lado + "UpperArm"
            a = J[hueso]
            eje = J[lado + "LowerArm"] - a
            # El hombro gira alrededor de la articulación. La copa interior
            # debe contener también el extremo del brazo situado sobre su eje.
            centros = a + np.array([-.55, .04, .52, 1.04])[:, None] * eje
            centros[:, 0] += np.sign(a[0]) * .044
            panel = _por_dentro(tubo(centros, [.344, .38, .4, .312], 12), x, alta.F, S.N)
            out.append(dict(panel, ancla=centros[1], hueso=hueso, clave="manga", rugosidad=.82))
    if e.get("puno_abotonado"):
        for p in pat.paneles:
            if p.info["tipo"] == "manga" and p.info.get("puno"):
                G = alta.rej[pat.paneles.index(p)]
                fila = G[alta.k]
                i = fila[np.argmax(x[fila, 2])]
                pt, n = x[i], S.N[i]
                out.append(dict(domo(pt + n * .014, n, .046, lados=6), ancla=pt, **METAL))
    if e.get("cremallera_diagonal") and "delantero" in nombres:
        d = e["cremallera_diagonal"]
        if e.get("solapas"):
            out.extend(solapas(S, d))
        P, N = S("delantero", d[0], d[1])
        y, z, xx = _marco(np.array([0., 1., 0.]), N)
        centro = P + z * .045
        out.append(dict(caja(centro, (np.cross(y,z), y, z), (.073, .115, .053)), ancla=P, **METAL))
        out.append(dict(triangulo(centro - y*.062 + z*.024, -y, z, .178, .017), ancla=P, **METAL))
    elif e.get("cierre") == "cremallera" and "delantero" in nombres:
        # baja hasta donde el pecho ya mira al frente: así el tirador cuelga apoyado y no en el aire
        y0 = e.get("tirador", .27)
        while y0 < .7:
            N = np.mean([S("delantero", x_, y0 + d_, True)[1] for d_ in (.02, .06, .10) for x_ in (-.05, 0, .05)], 0)
            if N[2] > .85 * np.linalg.norm(N):
                break
            y0 += .03
        P, _ = S("delantero", 0, y0, True)
        P2, _ = S("delantero", 0, y0 + .12, True)
        y, z, xx = _marco(P - P2, N)
        c = caja(P + z * .008, (np.cross(y, z), y, z), (.052, .062, .030))
        out.append(dict(c, clave="metal", metal=1., rugosidad=.30, ancla=P))
        c = caja(P + z * .022 - y * .075, (np.cross(y, z), y, z), (.034, .115, .013))
        out.append(dict(c, clave="metal", metal=1., rugosidad=.34, ancla=P))
    for g in e.get("cargo") or []:
        from .zonas import cargo
        out += [z for l in ("pierna_d", "pierna_i") if l in nombres for z in cargo(S, l, g)]
    if e.get("lazo") and "delantero" in nombres:
        from .zonas import lazo
        out += lazo(S, e, e["lazo"] if isinstance(e["lazo"], dict) else {})
    for g in e.get("remaches") or []:                    # broches metálicos con volumen: x e y como en los bolsillos
        for s in ((1, -1) if g.get("simetrico") else (1,)):
            if g["panel"] in nombres:
                P, n = S(g["panel"], g["x"] * s, g["y"], g.get("desde") == "alto")
                out.append(dict(domo(P + n * g.get("sale", .012), n, g.get("radio", .034), lados=8), ancla=P, **METAL))
    if e.get("cordones") and "delantero" in nombres:
        for s in (-1, 1):
            C, largo = [], e.get("cordon_largo", .55)
            for t in np.linspace(.02, largo, 7):
                p, n = S("delantero", s * (.15 + .02 * np.sin(t * 9 + s)), t, True)
                C.append(p + n * (.064 if e.get("corte_amplio") else .022))
            C = np.array(C)
            C[1:-1] = (C[:-2] + 2 * C[1:-1] + C[2:]) / 4
            ancho = .017
            if e.get("corte_amplio"):
                C[:, 2] = np.maximum(C[:, 2], .59 + .11 * np.linspace(0., 1., len(C)))
                ancho = .024
            out.append(dict(tubo(C, ancho, 6), clave="cordon", rugosidad=.85, trenzado=True, ancla=C[2]))
            d = C[-1] - C[-2]
            d /= np.linalg.norm(d)
            out.append(dict(tubo([C[-1] - d * .01, C[-1] + d * .035, C[-1] + d * .075], [.021, .022, .019], 6), clave="metal", metal=1., rugosidad=.32, ancla=C[2]))
    if e.get("broches") and "delantero" in nombres and e["base"] == "pantalon":
        acabado = dict(METAL, metal=.52) if e.get("corte_amplio") else METAL
        for x_, y_ in ((-.115, .42), (-.150, 1.30)):
            P, n = S("delantero", x_, y_ * e["pretina"], True)
            radio = e.get("broche_radio") or (.062 if e.get("corte_amplio") else .036)
            out.append(dict(domo(P + n * (.030 + .2 * radio if e.get("corte_amplio") else .016), n, radio, lados=10), ancla=P, **acabado))
    if e.get("cadena") and "delantero" in nombres:
        g = e["cadena"] if isinstance(e["cadena"], dict) else {}
        x0, x1, y0, y1, comba = (g.get(k, v) for k, v in dict(x0=.20, x1=.56, y0=e["pretina"], y1=.24, comba=.20).items())
        t = np.linspace(0, 1, 40)
        X = [S("delantero", x0 + (x1 - x0) * u, y0 + (y1 - y0) * u + comba * 4 * u * (1 - u), True) for u in t]
        C, N = np.array([p for p, _ in X]), np.array([n for _, n in X])
        for _ in range(12):                                      # la tela va a saltos de vértice: se alisa la caída
            C[1:-1] = (C[:-2] + 2 * C[1:-1] + C[2:]) / 4
            N[1:-1] = (N[:-2] + 2 * N[1:-1] + N[2:]) / 4
        N /= np.linalg.norm(N, axis=1, keepdims=True)
        C = C + N * g.get("relieve", .034)
        escala = g.get("escala", 1.)
        acabado = dict(METAL, metal=g.get("metal", 1.))
        out.append(dict(cadena(C, N, .050*escala, .0085*escala, .060*escala), pegado=True, ancla=C[0], **acabado))
        i = int(g.get("colgante", .72) * 39)
        c = C[i] + [0, -.035*escala, 0] + N[i] * g.get("saliente", .008)
        if g.get("libre", True):                                 # cuelga a plomo, por delante de los pliegues de debajo
            G = np.vstack([S("delantero", x_, y_, True)[0] for x_ in np.linspace(-.62, .62, 26) for y_ in np.linspace(.10, .62, 14)])
            cerca = G[(np.abs(G[:, 0] - c[0]) < .16 * escala) & (G[:, 1] < c[1] + .05) & (G[:, 1] > c[1] - .24 * escala)]
            if len(cerca):
                c[2] = max(c[2], cerca[:, 2].max() + .045)
            N[i] = [N[i][0] * .4, 0, 1]
        dije = triangulo(c, [0, -1, 0], N[i], .150*escala, .0125*escala, g.get("alto_triangulo", .92))
        out.append(dict(dije, ancla=C[i], pegado=e.get("corte_amplio", False), **acabado))
    return out
