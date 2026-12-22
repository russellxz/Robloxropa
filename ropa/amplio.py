"""Pantalón de tiro holgado con dos perneras independientes y fuelle central."""
import numpy as np

from .cuerpo import esta_abierta
from .malla import Patron
from .solido import _pesos, abrir


def _s(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def _pierna(e, lado, t, y, u):
    """De costado a costado, pasando por el interior de la pierna en u=1."""
    a = np.pi * u
    fase = .85 if lado > 0 else 3.3
    ola = (e.get("fuelles", 4) * (.68 * t + .32 * t * t)
           + e.get("fuelle_giro", .4) * (.68 * np.sin(a + fase) + .33 * np.cos(2*a - t*4))
           + .09 * np.sin(3*a + 5*t + fase))
    pliegue = np.sin(np.pi * (ola % 1)**1.38)**.72 - .52
    alto = e.get("fuelle_alto", .16) * _s(t / .19) * _s((1-t) / .085)
    pliegue *= alto * (1 + .23 * np.cos(6*t + fase + a))
    vuelo = e.get("vuelo_lateral", .25)
    aire = vuelo + (e["holgura_bajo"] - vuelo) * t**e.get("curva_bajo", .8)
    aire *= 1 - e.get("cierra_bajo", .15) * _s((t - .91) / .09)
    # Ensanchar sólo hacia fuera, sin invadir el otro muslo en reposo.
    c, s = np.cos(a), np.sin(a)
    r = (c**4 + s**4)**(-.25)
    exterior = (1 + c * r) * .5
    interior = e.get("hueco", .012)
    x = interior + (.705 + aire - interior) * exterior
    x += pliegue * _s(exterior * 2) * np.maximum(c * r, .16)
    z = s * r * (.405 + e.get("fondo", .60) * (.16 + .38 * aire) + .91 * pliegue)
    y = y - .026 * np.sin(2*a + fase + 3*t) * _s(t/.20) * _s((1-t)/.10)
    return np.stack([lado * x, y, z], 1)


def ajustar_tiro(S):
    """Da fondo a la entrepierna y reparte la torsión entre columnas vecinas.

    Opera en reposo. Los pares de la cara y el forro reciben el mismo giro.
    """
    from .cuerpo import PARTES
    izq, der = [PARTES.index(l + "UpperLeg") for l in ("Left", "Right")]
    n, V, W = len(S.ori), S.V, S.W
    x, y, z = V[:n].T.copy()
    pie = W[:n, izq] + W[:n, der]
    zona = _s((y + 1.02) / .38) * _s((.58 - abs(x)) / .28)
    avance = np.sign(z) * .138 * zona * _s((abs(z) - .17) / .22) * _s((.07 - y) / .32)
    s = _s(.5 + x / .66)
    w = W[:n]
    w[:, izq] += zona * (pie * s - w[:, izq])
    w[:, der] = pie - w[:, izq]
    # Los bordes internos necesitan más fondo que el costado. Mantener los
    # dos paños separados en reposo, también en la última fila de la bota.
    lado = S.pat.lado[S.ori]
    centro = _s((.22 - abs(x)) / .17) * (lado != 0)
    interior = centro * _s((.63 - abs(z)) / .19)
    V[:n, 0] += (lado * S.e.get("hueco", .012) - x) * interior
    V[:n, 2] += avance + centro * .104 * np.sin(np.clip(z / .52, -1, 1) * np.pi)
    V[:n, 1] -= interior * .065
    W[n:2*n] = w
    from .gl import normales
    V[n:2*n] = V[:n] - normales(V[:n], S.F[:S.n_cara]) * min(S.e["grosor"], .010)


def pantalon(e):
    pat = Patron()
    m, nh, nl = e["columnas"] // 2, e["filas_cadera"], e["filas_pierna"]
    nc = 4
    yc, yw, rb = -.42 - e["tiro_extra"], e["cintura"], e["pretina"]
    ys = np.r_[np.linspace(yc, yw - rb, nh - 1), yw - rb * .5, yw]
    offset = e["separacion"]
    fr = np.linspace(-np.pi/2, np.pi/2, 2*m + 1)
    f = (np.sin(fr)**4 + np.cos(fr)**4)**(-.25)
    for signo, nom in ((1, "delantero"), (-1, "trasero")):
        G = np.empty((nh + 1, 2*m + 1), int)
        for j, y in enumerate(ys):
            k = np.clip((yw - rb - y) / (yw - rb - yc), 0, 1)
            ancho = .687 + e["ajuste_cintura"] + e.get("vuelo_lateral", .25) * k**.77
            fondo = (.405 if signo == 1 else .386) + e["ajuste_cintura"] + e["holgura"] * _s(k * 2)
            for i, (x, z) in enumerate(zip(ancho * np.sin(fr) * f, fondo * np.cos(fr) * f)):
                if signo < 0 and i in (0, 2*m):
                    G[j, i] = D[j, i]
                    continue
                caida = .045 * np.cos(fr[i])**2 * (1-k) if signo > 0 else 0
                G[j, i] = pat.punto([x, y-caida, signo*z], offset, .06 if j >= nh-2 else .004)
        if signo > 0:
            D = G
        else:
            S = G
        pat.panel(nom, G if signo > 0 else G[:, ::-1], tipo="cadera", lado=signo)

    # Los tres nudos del fuelle son comunes, sin lado preferente.
    a, b = pat.P[D[0, m]], pat.P[S[0, m]]
    puente = [pat.punto((1-r)*a + r*b - [0, .052*np.sin(np.pi*r), 0], .012, .06)
              for r in np.arange(1, nc)/nc]
    n = 2*m + nc
    u = np.linspace(0, 2, n, endpoint=False)
    for lado, nom in ((-1, "pierna_d"), (1, "pierna_i")):
        g = np.empty((nl+1, n+1), int)
        idx = np.arange(2*m, m-1, -1) if lado > 0 else np.arange(m+1)
        g[0] = [*D[0, idx], *puente, *S[0, idx[::-1]]]
        arriba = np.asarray([pat.P[i] for i in g[0, :-1]])
        for j in range(1, nl+1):
            t = j / nl
            y = yc + t * (e["largo_y"] - yc)
            aro = _pierna(e, lado, t, y, u)
            r = _s(t / .16)
            aro = (arriba + [0, y-yc, 0]) * (1-r) + aro * r
            for i, v in enumerate(aro):
                interno = abs(u[i] - 1) < .23
                g[j, i] = pat.punto(v, .010 if interno else offset,
                                    .10 if interno else .045 if j == nl else .008, lado)
            g[j, -1] = g[j, 0]
        pat.panel(nom, g[::-1, ::-1] if lado > 0 else g[::-1],
                  1 + e["ancho_extra"], 1 + e["largo_extra"], tipo="pierna", lado=lado,
                  puno=0, centros=(.75*n, .25*n) if lado > 0 else (.25*n, .75*n))
    pat.info = dict(nh=nh, m=m, nc=nc)
    pat.cerrar()
    if esta_abierta():
        pat.P = abrir(pat.P, _pesos(pat.P, "pantalon", pierna=pat.lado))
    return pat
