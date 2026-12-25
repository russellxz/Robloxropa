"""Diseño de patrones: de una descripción (tipo, medidas, cuello, cierre...) a paneles cosidos."""
import numpy as np

from .cuerpo import APERTURA, cuerpo, cuerpo_base, esta_abierta
from .malla import Patron

# medidas del maniquí por altura: y, semiancho, frente, espalda
_T = np.array([(-.45, .70, .40, .37), (.05, .70, .40, .37), (.20, .645, .40, .35), (.35, .62, .40, .32), (.50, .62, .41, .30),
               (.65, .64, .43, .31), (.80, .66, .49, .34), (.95, .66, .50, .36), (1.10, .66, .51, .37),
               (1.25, .66, .48, .38), (1.40, .66, .45, .37)])
ZC = .03


def seccion(y):
    return [float(np.interp(y, _T[:, 0], _T[:, k])) for k in (1, 2, 3)]


def _suave(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def _arco(P):
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    return s / s[-1]


def _en(P, q):
    s = _arco(P)
    return np.stack([np.interp(q, s, P[:, a]) for a in range(3)], 1)


def _anillo(y, a, z, n=4.2):
    """Medio contorno (derecha→izquierda del cuerpo) a la altura y, con profundidad z (negativa = espalda)."""
    c = np.linspace(-1, 1, 241)
    c = np.sign(c) * (1 - (1 - np.abs(c)) ** 2.2)
    f = np.maximum(1 - np.abs(c) ** n, 0) ** (1 / n)
    return np.stack([a * c, np.full_like(c, y), ZC + z * f], 1)


def _fuelle(t, an, e, sem=0.):
    """Tela amontonada: bolsas redondas con un pliegue hondo entre ellas, en diagonal alrededor del tubo.
    t: 0..1 a lo largo; an: ángulo alrededor.  Devuelve cuánto se aleja y cuánto cuelga."""
    n, A = e.get("fuelles", 0), e.get("fuelle_alto", 0.)
    if not n or not A:
        return 0 * an, 0 * an
    f = n * t + e.get("fuelle_giro", .35) * np.sin(an + sem) + .16 * np.sin(2 * an + 2.3 * sem + 1.1) + .13 * np.sin(3 * an - sem)
    q = f - np.floor(f)
    b = np.sqrt(np.maximum(4 * q * (1 - q), 0))
    va = .82 + .30 * np.sin(np.floor(f) * 2.4 + sem) * np.sin(an - sem)
    env = _suave(t / .16) * _suave((1 - t) / .07)
    return A * va * env * (b - .45), A * .55 * env * b * (.5 - q)


def _bolsas(t, an, e, sem):
    """Pantalón ancho amontonado: bolsas grandes que cuelgan sobre un pliegue hondo, inclinadas y distintas a cada lado.
    t: 0 en la entrepierna, 1 en el bajo; an: 0 hacia fuera, ±90° delante y detrás.  Devuelve la altura del pliegue, -.35…1."""
    n = e["fuelles"]
    f = n * np.clip(t, 0, 1) ** 1.12 + e.get("fuelle_giro", .5) * (1 - np.cos(an)) * .55 \
        + .22 * np.sin(an * 1. + sem) + .13 * np.sin(2 * an + 1.7 * sem) + .08 * np.sin(3 * an - 2.3 * sem)
    i, q = np.floor(f), f - np.floor(f)
    b = np.sin(np.pi * q ** 1.45) ** .85                 # sale poco a poco y se mete de golpe por abajo
    va = .80 + .30 * np.sin(i * 2.4 + sem) * np.cos(an - i * 1.9 - sem)
    return (b * 1.35 - .35) * va * _suave(t / .10) * _suave((1 - t) / .05)


# ------------------------------------------------------------------ partes de arriba
def superior(e):
    """Camiseta, camisa, suéter, sudadera, chaqueta o vestido.  e = especificación completa."""
    B = cuerpo()
    pat = Patron()
    h, hb = e["holgura"], e["holgura_bajo"]
    nx, ns = e["columnas"], max(3, round(e["columnas"] * .22))
    nn = nx - 2 * ns
    na, nb = e["filas_sisa"], e["filas_cuerpo"]
    rb = e["puno_bajo"]
    y0, ya = e["bajo"], .66 - .10 * min(h / .2, 1.5)
    xh, yh = .665 + e["hombro"], 1.50 - .32 * max(e["hombro"] - .02, 0)
    cx, cy = .435 + e["cuello_ancho"], 1.515
    falda = e.get("vuelo", 0.)
    abierta = e["cierre"] == "abierta"
    off = e["separacion"]

    # alturas de las filas bajo la sisa: el puño elástico ocupa 2 filas
    if rb > 0:
        ys = np.r_[y0, y0 + rb * .5, y0 + rb, np.linspace(y0 + rb, ya, nb - 1)[1:]]
    else:
        ys = np.linspace(y0, ya, nb + 1)

    def medidas(y):
        a, f, b = seccion(y)
        t = np.clip((ya - y) / max(ya - y0, .1), 0, 1)
        k = h * (1 - t) + hb * t
        if rb > 0 and y <= y0 + rb + 1e-6:
            k = e["ajuste_bajo"]
        w = max(0, .18 - y) * falda if falda else 0
        return a + k + w, f + k + w - ZC, b + k + w + ZC

    def perfil(s):
        """Arco de la sisa al hombro pasando por el pecho (s=1) o la espalda (s=-1)."""
        a, f, b = medidas(ya)
        z = f if s > 0 else -b
        th = np.linspace(0, np.pi / 2, 200)
        n = 4.
        yy = ya + (yh - ya) * np.sin(th) ** (2 / n)
        zz = -.05 + (z + ZC + .05) * np.cos(th) ** (2 / n)
        t = _arco(np.stack([zz, yy, 0 * zz], 1))
        return lambda q: (np.interp(q, t, yy), np.interp(q, t, zz))

    caida = {1: e["escote_delante"], -1: e["escote_detras"]}
    pico = e["escote_pico"]

    def fila_alta(s, t):
        P = perfil(s)
        c = np.linspace(-1, 1, 241)
        c = np.sign(c) * (1 - (1 - np.abs(c)) ** 1.6)
        a0 = medidas(ya)[0]
        xe = a0 + (xh - a0) * _suave(t * 1.6)
        x = xe * c
        u = np.clip(np.abs(x) / cx, 0, 1)
        forma = (1 - u) if pico and s > 0 else np.sqrt(np.maximum(1 - u ** 2.4, 0))
        tm = 1 - caida[s] * forma * t ** 1.5
        yy, zz = P(t * tm)
        borde = _suave(t * 3.2) * .80
        fz = borde + (1 - borde) * np.maximum(1 - np.abs(c) ** 4.2, 0) ** (1 / 4.2)
        yy = yy + (cy - yh) * np.clip(1 - (np.abs(x) - cx) / max(xh - cx, .05), 0, 1) * _suave((t - .7) / .3)
        return np.stack([x, yy, ZC * (1 - t) - .05 * t + (zz - (ZC * (1 - t) - .05 * t)) * fz], 1), x

    # columnas de la fila superior: hombros y escote exactos
    def fracciones(s):
        P, x = fila_alta(s, 1.)
        q = _arco(P)
        obj = np.r_[np.linspace(-xh, -cx, ns + 1), np.zeros(nn - 1), np.linspace(cx, xh, ns + 1)]
        qa, qb = np.interp([-cx, cx], x, q)
        r = np.interp(obj, x, q)
        r[ns:nx - ns + 1] = np.linspace(qa, qb, nn + 1)
        return r

    ids = {}
    nf = nb + na
    for s, nom in ((1, "delantero"), (-1, "espalda")):
        qt = fracciones(s)
        G = np.empty((nf + 1, nx + 1), int)
        for j in range(nf + 1):
            if j <= nb:
                a, f, b = medidas(ys[j])
                L = _anillo(ys[j], a, f if s > 0 else -b)
                q = np.linspace(0, 1, nx + 1)
                t = 0
            else:
                t = (j - nb) / na
                L = fila_alta(s, t)[0]
                q = np.linspace(0, 1, nx + 1) * (1 - _suave(t)) + qt * _suave(t)
            P = _en(L, q)
            if falda and e.get("pliegues"):
                k = np.clip((.10 - ys[j]) / .4, 0, 1) if j <= nb else 0
                P[1:-1, 2] += s * k * .05 * np.where(np.arange(1, nx) % 2, 1, -1)
            for i in range(nx + 1):
                if s < 0:
                    if j <= nb and i in (0, nx):
                        G[j, i] = ids["delantero"][j, i]
                        continue
                    if j == nf and (i <= ns or i >= nx - ns):
                        G[j, i] = ids["delantero"][j, i]
                        continue
                banda = rb > 0 and j <= 2
                G[j, i] = pat.punto(P[i], off * (.75 if banda else 1), .03 if banda else .02 if j == nf else 0.)
        ids[nom] = G
    ev = np.full(nf, 1 + e["largo_extra"])
    ev[nb:] = 1 + e["largo_extra"] * .35
    eu = np.full(nf + 1, 1 + e["ancho_extra"])
    if rb > 0:
        ev[:2], eu[:3] = 1., .97
    D, S = ids["delantero"], ids["espalda"]
    # el delantero mira hacia +z: columnas de derecha (-x) a izquierda (+x) del cuerpo
    if abierta:
        m = nx // 2
        ap = e.get("apertura", .10)
        for j in range(nf + 1):  # separa el centro y añade el borde del otro lado
            p = pat.P[D[j, m]]
            p[0] = -ap * (.35 + .65 * (1 - j / nf))
        D2 = D[:, m:].copy()
        for j in range(nf + 1):
            p = pat.P[D[j, m]].copy()
            p[0] *= -1
            D2[j, 0] = pat.punto(p, off)
        pat.panel("delantero_d", D[:, :m + 1], eu[:, None], ev[:, None], tipo="torso", lado=1)
        pat.panel("delantero_i", D2, eu[:, None], ev[:, None], tipo="torso", lado=1)
        ids["delantero_i"] = D2
    else:
        pat.panel("delantero", D, eu[:, None], ev[:, None], tipo="torso", lado=1)
    pat.panel("espalda", S[:, ::-1], eu[:, None], ev[:, None], tipo="torso", lado=-1)

    if e["manga"] > 0:
        for lado, nom in ((-1, "manga_d"), (1, "manga_i")):
            col = 0 if lado < 0 else nx
            Di = ids["delantero_i"] if (abierta and lado > 0) else D
            cD = 0 if lado < 0 else Di.shape[1] - 1
            sisa = [*Di[nb:, cD], *S[nb:nf, col][::-1]]      # axila → pecho → hombro → espalda
            _manga(pat, e, B, nom, lado, sisa[:-1], na)
    _cuello(pat, e, D, S, ids.get("delantero_i"), ns, nn, nf)
    pat.info = dict(filas_puno=2 if rb > 0 else 0, nb=nb, na=na, ns=ns, nn=nn, nf=nf)
    return pat.cerrar()


def _manga(pat, e, B, nom, lado, sisa, na):
    J = B.huesos
    l = "Left" if lado > 0 else "Right"
    hombro, codo, mano = J[l + "UpperArm"], J[l + "LowerArm"], J[l + "Hand"]
    ancla = np.mean([pat.P[i] for i in sisa], 0)
    cod = codo + [.015 * lado, 0, 0]
    d = mano - cod
    fin = mano + d / np.linalg.norm(d) * .02
    cam = np.array([ancla, (ancla + cod) / 2 + [.02 * lado, .03, 0], cod, (cod + fin) / 2, fin])
    dens = _en(cam, np.linspace(0, 1, 80))
    from .malla import suavizar
    dens = suavizar(dens, np.stack([np.arange(79), np.arange(1, 80)], 1), .5, 30)
    dens[0], dens[-1] = ancla, fin
    largo = e["manga"]
    nf, rp = e["filas_manga"], e["puno_manga"]
    nc = len(sisa)
    Lt = np.linalg.norm(np.diff(dens, axis=0), axis=1).sum() * largo
    fr = np.r_[np.linspace(0, 1 - rp / Lt, nf - 1), 1 - rp / Lt / 2, 1] if rp > 0 else np.linspace(0, 1, nf + 1)
    fr = fr * largo
    G = np.empty((nf + 1, nc + 1), int)
    G[0, :nc], G[0, nc] = sisa, sisa[0]
    angs = -np.pi / 2 + np.pi * np.arange(nc) / na       # axila, frente, hombro, espalda
    r0, r1 = .275 + e["holgura_manga"], .255 + e["holgura_puno"]
    A = np.array([pat.P[i] for i in sisa])
    for j in range(1, nf + 1):
        t = fr[j]
        c = _en(dens, [t])[0]
        d = _en(dens, [min(t + .02, 1)])[0] - _en(dens, [max(t - .02, 0)])[0]
        d /= np.linalg.norm(d)
        f = np.array([0, 0, 1.]) - d * d[2]
        f /= np.linalg.norm(f)
        u = np.cross(f, d) * lado
        u = u if u[1] > 0 else -u
        k = t / largo
        r = r0 * (1 - k) + r1 * k + e["globo"] * np.sin(np.pi * min(k * 1.05, 1)) ** 1.2
        puno = rp > 0 and j >= nf - 1
        if puno:
            r = .255 + e["ajuste_puno"]
        fu, cae = _fuelle(k / max(fr[nf - 2] / largo, .1) if rp > 0 else k, angs, e, 1.3)
        r = r + (0 if puno else fu)
        # el brazo es una caja redondeada: superelipse
        co, si = np.cos(angs), np.sin(angs)
        m = (np.abs(co) ** 3 + np.abs(si) ** 3) ** (-1 / 3)
        T = c + (r * m)[:, None] * (co[:, None] * f + si[:, None] * u) - (0 if puno else 1) * cae[:, None] * d
        w = _suave(t / largo / .42)
        ini = A + (c - A.mean(0))
        P = ini * (1 - w) + T * w
        for i in range(nc):
            G[j, i] = pat.punto(P[i], e["separacion"] * (.75 if puno else 1), .03 if puno else 0.)
        G[j, nc] = G[j, 0]
    ev = np.full(nf, 1 + e["manga_extra"])
    ev[0] = 1 + e["manga_extra"] * .3
    eu = np.full(nf + 1, 1 + e["ancho_extra"])
    if rp > 0:
        ev[-2:], eu[-3:] = 1., .97
    H = G if lado < 0 else G[:, ::-1]
    # de puño a hombro para que la v del panel suba como en el torso
    pat.panel(nom, H[::-1, ::-1], eu[::-1, None], ev[::-1, None], tipo="manga", lado=lado, puno=2 if rp > 0 else 0,
              centros=[q if lado > 0 else nc - q for q in (.74 * na, 1.26 * na)])


def _cuello(pat, e, D, S, D2, ns, nn, nf):
    tipo = e["cuello"]
    if tipo == "ninguno":
        return
    dl = D[nf, ns:ns + nn + 1]
    es = S[nf, ns:ns + nn + 1]
    if D2 is not None:                      # chaqueta abierta: del centro izq. por la espalda al centro der.
        m = nn // 2
        izq = D2[nf, :D2.shape[1] - ns]
        lazo = [*izq, *es[::-1][1:-1], *dl[:m + 1]]
        cerrado = False
    else:                                   # empieza en el centro delantero y rodea por la izquierda del cuerpo
        m = nn // 2
        lazo = [*dl[m:], *es[::-1][1:-1], *dl[:m + 1]]
        cerrado = tipo not in ("camisa", "solapa", "moto", "muesca")
    n = len(lazo) - 1
    P0 = np.array([pat.P[i] for i in lazo])
    cen = np.array([0, 0, -.05])
    rad = P0 - cen
    rad[:, 1] = 0
    rad /= np.linalg.norm(rad, axis=1, keepdims=True)
    tras = _suave((-(P0[:, 2]) + .12) / .40)     # 0 delante, 1 detrás
    a = e["cuello_alto"]
    # cada fila: (hacia fuera, hacia arriba, separación del cuerpo) delante y, si cambia, detrás
    H = {
        "redondo": [(.015, a, .03)],
        "pico": [(.0, a, .03)],
        "alto": [(.075, a * .5, .035), (.165, a, .035)],
        "cisne": [(.05, a * .5, .03), (.12, a, .03), (.185, a * .92, .07), (.19, a * .25, .08)],
        "camisa": [(.045, a * .5, .03), (.10, a, .03), (.165, a * .75, .075), (.235, -a * .75, .085)],
        "capucha": [(.06, .05, .04), (.14, .09, .05), (.20, .07, .09), (.22, -.01, .10), (.20, -.08, .10), (.15, -.10, .085)],
    }
    DETRAS = {"capucha": [(.14, .07, .04), (.31, .15, .05), (.46, .13, .09), (.53, -.06, .12), (.47, -.32, .12), (.30, -.48, .09)]}
    cam = None
    H["solapa"] = H["camisa"]
    H["moto"] = [(.045, a * .5, .035), (.12, a, .035)]                          # tirilla abierta de cazadora
    if tipo == "muesca":                                                        # solapa ancha que cae sobre el pecho y cuello detrás
        b = e.get("solapa_ancho", .30)
        H["muesca"] = [(.020, .030, .03), (.045, .015, .045), (.050, -.02, .050), (.045, -.05, .050)]
        cam = np.array([(.045, a * .55, .03), (.085, a, .03), (.17, a * .55, .07), (.25, -a * .55, .08)])
    H = H[tipo]
    cam = np.array(DETRAS.get(tipo, H)) if cam is None else cam
    K = len(H)
    G = np.empty((K + 1, n + 1), int)
    G[0] = lazo
    for j, (o, u, s0) in enumerate(H, 1):
        for i in range(n + 1):
            if cerrado and i == n:
                G[j, i] = G[j, 0]
                continue
            oo, uu, s = np.array([o, u, s0]) * (1 - tras[i]) + cam[j - 1] * tras[i]
            p = P0[i] + rad[i] * oo + [0, uu, 0]
            if tipo in ("camisa", "solapa") and j == K:
                q = abs(2 * i / n - 1) ** 4         # puntas del cuello
                p += rad[i] * .10 * q + [0, -.10 * q, 0]
            if tipo == "muesca" and j >= 3:                                     # el pico de la solapa sube y sale; abajo muere en la cremallera
                q = abs(2 * i / n - 1)                                           # 1 en la cremallera, baja hacia la nuca
                k, fr = (j - 2) / 2, 1 - tras[i]
                largo = b * (.18 + .95 * np.exp(-((q - .64) / .22) ** 2)) * _suave((1 - q) / .10)
                p += np.array([np.sign(P0[i][0] or 1.) * .92, .10 * np.exp(-((q - .62) / .16) ** 2) - .16, 0]) * fr * k * largo
            G[j, i] = pat.punto(p, s, {'capucha': .006, 'cisne': .01, 'camisa': .015}.get(tipo, .02), zona=1)
    ev = np.ones(K) * (1.10 if tipo == "capucha" else 1.02)
    eu = np.linspace(1, 1.05, K + 1) if tipo == "capucha" else np.full(K + 1, .98)
    pat.panel("cuello", G, eu[:, None], ev[:, None], tipo="cuello", forma=tipo, cerrado=cerrado,
              suelto=tipo in ("capucha", "camisa", "solapa", "cisne", "muesca"))


# ------------------------------------------------------------------ partes de abajo
def pantalon(e):
    if e.get("corte_amplio"):
        from .amplio import pantalon as amplio
        return amplio(e)
    pat = Patron()
    nx = e["columnas"] // 2 * 2
    m = nx // 2
    nc = 2                                   # columnas de la entrepierna
    yc, yw = -.42 - e["tiro_extra"], e["cintura"]
    nh, nl = e["filas_cadera"], e["filas_pierna"]
    h = e["holgura"]
    off = e["separacion"]
    rb = e["pretina"]
    ys = np.r_[np.linspace(yc, yw - rb, nh - 1), yw - rb / 2, yw]
    ids = {}
    for s in (1, -1):
        G = np.empty((nh + 1, nx + 1), int)
        for j, y in enumerate(ys):
            a, f, b = seccion(y)
            k = e["ajuste_cintura"] if j >= nh - 1 else h * min(1, (ys[nh - 1] - y) / .25 + .35)
            k = max(k, e["ajuste_cintura"])
            kx = k
            if e.get("vuelo_lateral"):                    # el vuelo sale por los costados; delante y detrás va ceñido
                kx = k + e["vuelo_lateral"] * np.clip((yw - rb - y) / (yw - rb - yc), 0, 1) ** .55 if j < nh - 1 else k
            P = _en(_anillo(y, a + kx, (f + k - ZC) if s > 0 else -(b + k + ZC)), np.linspace(0, 1, nx + 1))
            for i in range(nx + 1):
                if s < 0 and i in (0, nx):
                    G[j, i] = ids[1][j, i]
                    continue
                G[j, i] = pat.punto(P[i], off * (.8 if j >= nh - 1 else 1), .02 if j >= nh - 1 else 0.)
        ids[s] = G
    ev = np.full(nh, 1 + e["largo_extra"] * .6)
    eu = np.full(nh + 1, 1 + e["ancho_extra"])
    ev[-2:], eu[-3:] = 1., .97
    # tira de la entrepierna: une el centro delantero con el trasero
    a, b = ids[1][0, m], ids[-1][0, m]
    med = [pat.punto(pat.P[a] * (1 - t) + pat.P[b] * t + [0, -.03 * np.sin(np.pi * t), 0], .015) for t in np.arange(1, nc) / nc]
    tira = [a, *med, b]
    pat.panel("delantero", ids[1], eu[:, None], ev[:, None], tipo="cadera", lado=1)
    pat.panel("trasero", ids[-1][:, ::-1], eu[:, None], ev[:, None], tipo="cadera", lado=-1)
    rp = e["puno_pierna"]
    yf = e["largo_y"]
    yl = np.r_[np.linspace(yc, yf + rp, nl - 1), yf + rp / 2, yf] if rp > 0 else np.linspace(yc, yf, nl + 1)
    for lado, nom in ((-1, "pierna_d"), (1, "pierna_i")):
        if lado < 0:
            anillo = [*ids[1][0, :m + 1], *med, *ids[-1][0, :m + 1][::-1]]     # costado→delante→entrepierna→detrás→costado
        else:
            anillo = [*ids[1][0, m:][::-1], *med, *ids[-1][0, m:]]
        nr = len(anillo) - 1
        A = np.array([pat.P[i] for i in anillo[:-1]])
        G = np.empty((nl + 1, nr + 1), int)
        G[0] = anillo
        for j in range(1, nl + 1):
            y = yl[j]
            t = (yc - y) / (yc - yf)
            puno = rp > 0 and j >= nl - 1
            k = h + (e["holgura_bajo"] - h) * t ** e.get("curva_bajo", 1.) + e["globo"] * np.sin(np.pi * t)
            if puno:
                k = e["ajuste_puno"]
            # el muslo de la plantilla llega justo al centro: la tela lo rebasa un poco para cubrirlo también al separar las piernas
            xi, xo = .016 - np.minimum(np.clip(cuerpo_base().huesos["LeftUpperLeg"][1] - y, 0, 9) * np.sin(np.radians(APERTURA["LeftUpperLeg"][2])) * .85, .20) * _suave(t / .12), .695 + k
            kz = k * e.get("fondo", 1.)
            zf, zb = .36 + kz, .345 + kz
            cx, hw = (xi + xo) / 2, (xo - xi) / 2
            th = np.linspace(0, 2 * np.pi, 361)
            c, sn = np.cos(th), np.sin(th)
            mm = (np.abs(c) ** 4 + np.abs(sn) ** 4) ** -.25
            L = np.stack([lado * (cx + hw * c * mm), np.full_like(th, y), ZC * 0 + np.where(sn > 0, zf, zb) * sn * mm], 1)
            q = _arco(L)
            iin, ife = 180, 90
            # reparte: costado→entrepierna por delante (m), tira (nc), y vuelta por detrás (m)
            dq = .5 * nc / (2 * m + nc) * .8
            qi = q[iin]
            qs = np.r_[np.linspace(0, qi - dq, m + 1), np.linspace(qi - dq, qi + dq, nc + 1)[1:-1], np.linspace(qi + dq, 1, m + 1)][:-1]
            T = _en(L, qs)
            if e.get("vuelo_lateral") and not puno:
                # sección pegada al cuerpo por dentro; el vuelo y las bolsas crecen hacia fuera
                xo, zf, zb = .695, .375, .36
                cx, hw = (xi + xo) / 2, (xo - xi) / 2
                an = np.linspace(-np.pi, np.pi, 721)      # 0 fuera, + delante
                mm = (np.abs(np.cos(an)) ** 4 + np.abs(np.sin(an)) ** 4) ** -.25
                bx, bz = cx + hw * np.cos(an) * mm, np.where(an > 0, zf, zb) * np.sin(an) * mm
                r = np.hypot(bx - cx, bz)
                a2 = np.arctan2(bz, bx - cx)
                w = np.clip((np.cos(a2) + e.get("vuelo_frente", .62)) / (1 + e.get("vuelo_frente", .62)), 0, 1) ** 1.15
                k = e["vuelo_lateral"] + (e["holgura_bajo"] - e["vuelo_lateral"]) * t ** e.get("curva_bajo", 1.)
                k = k * (1 - e.get("cierra_bajo", 0.) * _suave((t - .90) / .10))
                bo = _bolsas(t, a2, e, .6 if lado < 0 else 2.1)
                o = .022 + w * (k + e["fuelle_alto"] * bo) + .035 * bo * np.clip(1 - w * 3, 0, 1) * (np.cos(a2) < 0) * 0
                R = (r + np.maximum(o, .018)) / np.maximum(r, 1e-9)
                X, Z = cx + (bx - cx) * R, bz * R
                L = np.stack([lado * np.maximum(X, xi - .01), np.full_like(X, y), Z], 1)
                # mismo recorrido que el resto: costado → delante → entrepierna → detrás → costado
                L = np.vstack([L[360:], L[1:361]])
                q = _arco(L)
                qi = q[360]
                qs = np.r_[np.linspace(0, qi - dq, m + 1), np.linspace(qi - dq, qi + dq, nc + 1)[1:-1], np.linspace(qi + dq, 1, m + 1)][:-1]
                T = _en(L, qs)
            elif not puno:                              # bolsas de tela, menos por dentro, donde las piernas se tocan
                cen = np.array([lado * cx, y, 0])
                v = (T - cen) * [1, 0, 1]
                fu, cae = _fuelle(t if rp == 0 else (yc - y) / (yc - yl[nl - 2]), np.arctan2(v[:, 2], v[:, 0] * lado), e, .7)
                fu = fu * np.clip(.35 + T[:, 0] * lado / .5, .35, 1)
                T = T + v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9) * fu[:, None] - np.array([0, 1, 0]) * cae[:, None]
            w = _suave(t / .22)
            ini = A + [0, y - yc, 0]
            P = ini * (1 - w) + T * w
            for i in range(nr):
                G[j, i] = pat.punto(P[i], .014 if abs(P[i, 0]) < .1 else off * (.8 if puno else 1), .03 if puno else 0, lado if abs(P[i, 0]) < .5 else 0)
            G[j, nr] = G[j, 0]
        evl = np.full(nl, 1 + e["largo_extra"])
        eul = np.full(nl + 1, 1 + e["ancho_extra"])
        evl[0] = 1 + e["largo_extra"] * .5
        if rp > 0:
            evl[-2:], eul[-3:] = 1., .97
        H = G[::-1] if lado < 0 else G[::-1, ::-1]
        pat.panel(nom, H, eul[::-1, None], evl[::-1, None], tipo="pierna", lado=lado, puno=2 if rp > 0 else 0,
                  centros=(m / 2, nr - m / 2) if lado < 0 else (nr - m / 2, m / 2))
    pat.info = dict(nh=nh, m=m, nc=nc)
    if esta_abierta():
        from .solido import _pesos, abrir
        pat.cerrar()
        pat.P = abrir(pat.P, _pesos(pat.P, "pantalon", None, pat.lado))
        return pat
    return pat.cerrar()


def falda(e):
    pat = Patron()
    nx, nf = e["columnas"], e["filas"]
    yw, yf, rb = e["cintura"], e["largo_y"], e["pretina"]
    ys = np.r_[np.linspace(yf, yw - rb, nf - 1), yw - rb / 2, yw]
    ids = {}
    for s in (1, -1):
        G = np.empty((nf + 1, nx + 1), int)
        for j, y in enumerate(ys):
            a, f, b = seccion(max(y, -.45))
            t = max(0., (yw - rb - y) / max(yw - rb - yf, .1))
            k = e["ajuste_cintura"] if j >= nf - 1 else e["ajuste_cintura"] + e["holgura"] * min(1, t * 4) + e["vuelo"] * t ** 1.15
            P = _en(_anillo(y, a + k, (f + k - ZC) if s > 0 else -(b + k + ZC), 4.2 - 1.6 * t), np.linspace(0, 1, nx + 1))
            if e["pliegues"]:
                P[1:-1, 2] += s * min(1, t * 3) * e["pliegues"] * np.where(np.arange(1, nx) % 2, 1, -1)
            for i in range(nx + 1):
                if s < 0 and i in (0, nx):
                    G[j, i] = ids[1][j, i]
                    continue
                G[j, i] = pat.punto(P[i], e["separacion"], .02 if j >= nf - 1 else 0.)
        ids[s] = G
    ev = np.full(nf, 1 + e["largo_extra"])
    eu = np.full(nf + 1, 1 + e["ancho_extra"])
    ev[-2:], eu[-3:] = 1., .97
    pat.panel("delantero", ids[1], eu[:, None], ev[:, None], tipo="falda", lado=1)
    pat.panel("trasero", ids[-1][:, ::-1], eu[:, None], ev[:, None], tipo="falda", lado=-1)
    pat.info = {}
    return pat.cerrar()
