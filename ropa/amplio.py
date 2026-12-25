"""Pantalón de tiro holgado con dos perneras independientes y fuelle central."""
import numpy as np

from .cuerpo import esta_abierta
from .malla import Patron
from .solido import _pesos, abrir


def _s(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def vista_interior(e, lado):
    """Tira de tejido doblada por el interior de cada pernera.

    La cara de fuera sigue a la pierna. El pliegue de dentro cede hacia la
    pelvis cuando se abre el paso, sin engancharse a la pierna contraria.
    """
    from .cuerpo import PARTES
    from .solido import podar
    # Los dos márgenes se solapan sólo dentro del tiro. Cada uno sigue
    # exclusivamente su muslo. Desde la rodilla se deja libre el centro.
    bajo = e["largo_y"]
    if bajo >= -1.78:
        raise ValueError("La vista interior requiere un pantalón largo")
    caida = e.get("caida_interior", 0.)
    corta = bool(e.get("vista_corta"))                   # sólo tapa la ingle, hasta medio muslo: más abajo colgaría al sentarse
    alturas = np.array([-.335, -.50, -.66, -.80, -.94, -1.06, -1.17, -1.156] if corta else
                       [-.335, -.585, -.859, -1.17, -1.39, (-1.39 + bajo)/2, bajo - caida, bajo - caida + .014])
    z = np.array([-.507, -.265, 0., .265, .507])
    i, j = np.indices((len(alturas), len(z)))
    y = alturas[i]
    retorno = .068 if e.get("vuelta_bajo") else .268
    x = np.array([-.108, -.108, -.108, -.085, -.05, -.015, .004, .03] if corta else [-.108, -.108, -.108, .004, .004, .004, .004, retorno])[i]
    x += np.array([0., 0., 0., .03, .05, .07, .09, .09] if corta else [0., 0., 0., .09, .13, .14, .15, .13])[i] * (z[j]/z[-1])**4
    cara = np.stack([lado * x, y, z[j]], -1).reshape(-1, 3)
    doblez = np.zeros_like(cara).reshape(i.shape + (3,))
    doblez[:-1, :, 0] = lado * .021
    # Retorno del margen doblado al eje del tiro. Sólo el canto libre se
    # prolonga bajo el otro paño durante la zancada.
    doblez[:3, :, 0] = lado * .113
    doblez[-2:, :, 1] = .017
    V = np.vstack([cara, cara + doblez.reshape(-1, 3)])
    w = _pesos(V, "pantalon", pierna=np.full(len(V), lado))
    freno = np.array([.0, .0, .0, *([.0] * 4 if corta else [.046, .105, .19, .224]), .0])[i] * np.array([.24, .84, 1., .84, .24])[j]
    f = np.r_[freno.ravel(), np.zeros(len(cara))]
    w *= 1 - f[:, None]
    w[:, PARTES.index("LowerTorso")] += f
    n = len(cara)
    t = np.arange(n).reshape(i.shape)
    borde = np.r_[t[0, :-1], t[:-1, -1], t[-1, :0:-1], t[:0:-1, 0]]
    a, b = t[:-1, :-1].ravel(), t[1:, :-1].ravel()
    cara = np.vstack([np.c_[a, a+1, b], np.c_[a+1, b+1, b]])
    a, b = borde, np.roll(borde, -1)
    F = np.vstack([cara, cara[:, ::-1]+n, np.c_[b, a, a+n], np.c_[b, a+n, b+n]]).astype(np.int32)
    if lado > 0:
        F = F[:, ::-1]
    uv = np.c_[z[j].ravel() - z[0], y.ravel() - y.min() + .31]
    uv[-len(z):, 1] = .01
    uv = np.vstack([uv, uv + [.005, .005]])
    uv[:, 0] += .02
    return dict(V=abrir(V, w) if esta_abierta() else V, F=F, FU=F.copy(), uv=uv, caja=(np.ptp(z)+.04, np.ptp(y)+.34),
                ancla=V[0], pesos=podar(w), clave="base", rugosidad=.82)


def vuelta(e, lado):
    """Puño interior con una boca para el pie y un retorno hasta el forro."""
    from .cuerpo import PARTES
    n = 12
    # Centro, semianchos, altura y centro de profundidad de los cuatro aros.
    # El pie queda libre. El borde interior sigue al tobillo en la flexión.
    perfiles = np.array([[.656, .650, .598, .168, .00],
                         [.623, .619, .604, -.063, .01],
                         [.451, .444, .531, -.035, .045],
                         [.474, .463, .554, .102, .034]])
    i, j = np.indices((len(perfiles), n))
    c, s = np.cos(j*2*np.pi/n), np.sin(j*2*np.pi/n)
    r = (c**4+s**4)**(-.25)
    cx, rx, rz, h, cz = perfiles.T[..., None]
    y = e["largo_y"] + h - e.get("caida_interior", 0.) * _s(-c)
    V = np.stack([lado * (cx + rx*c*r), y, cz + rz*s*r], -1).reshape(-1, 3)
    W = _pesos(V, "pantalon", pierna=np.full(len(V), lado))
    k = np.where(i >= 2, .44, 0.).ravel()
    W *= 1 - k[:, None]
    W[:, PARTES.index(("Left" if lado > 0 else "Right") + "Foot")] += k
    a = np.arange(V.shape[0]).reshape(i.shape)
    b, d = np.roll(a, -1, axis=1), np.roll(a, -1, axis=0)
    f = np.stack([a,b,np.roll(d,-1,axis=1),d], -1).reshape(-1,4)
    F = f[:, [[0,1,2],[0,2,3]]].reshape(-1,3).astype(np.int32)
    x, y, z = V[F].transpose(1,0,2)
    if np.sum(x * np.cross(y,z)) < 0:
        F = F[:, ::-1]
    radio = np.array([.444, .49, .203, .248])[i]
    uv = np.c_[(.5 + c*radio).ravel(), (.5 + s*radio).ravel()]
    return dict(V=abrir(V,W) if esta_abierta() else V, F=F, FU=F.copy(), uv=uv, caja=(1.,1.),
                ancla=V[0], pesos=W, clave="base", rugosidad=.82)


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
    # Continuar el doblez hasta la tela exterior sin alargar la parte
    # delantera sobre el empeine. El centro del fuelle baja con el paño.
    caida = S.e.get("caida_interior", 0.)
    if caida:
        V[:n, 1] -= caida * _s((S.e["largo_y"] + .24 - y) / .20) * _s((.53 - abs(x)) / .30) * _s((.59 - abs(z)) / .24)
        V[:n, 1] -= caida * .8 * _s((.25 - abs(x)) / .20) * _s((y + 1.) / .25) * _s((-.26 - y) / .28)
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
