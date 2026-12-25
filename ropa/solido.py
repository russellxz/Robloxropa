"""De la tela simulada a la malla de Roblox: reducción, forro, bordes, UV y pesos."""
import numpy as np
from scipy.sparse import coo_matrix, identity
from scipy.sparse.csgraph import dijkstra
from scipy.sparse.linalg import splu

from . import geom, simul
from .cuerpo import APERTURA, PARTES, cuerpo, cuerpo_base, esta_abierta
from .gl import normales
from .malla import aristas_quads, suavizar


def _suave(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def hasta_sisa(P, Q, manga):
    """Distancia sobre la tela a la costura de la sisa: positiva en la manga, negativa en el torso.
    La posición no basta: el costado de una prenda ancha está pegado al brazo y se iría con él."""
    en, fu = np.zeros(len(P), bool), np.zeros(len(P), bool)
    en[Q[manga].ravel()] = True
    fu[Q[~manga].ravel()] = True
    if not en.any():
        return np.full(len(P), -9.)
    a = np.vstack([aristas_quads(Q), Q[:, [0, 2]], Q[:, [1, 3]]])
    G = coo_matrix((np.linalg.norm(P[a[:, 0]] - P[a[:, 1]], axis=1) + 1e-9, (a[:, 0], a[:, 1])), (len(P),) * 2).tocsr()
    d = np.minimum(dijkstra(G, False, np.where(en & fu)[0], min_only=True), 9.)
    return np.where(en, d, -d)


def reposo(X, W):
    """De la postura abierta a la de la plantilla."""
    from .pose import giros
    R, t = giros(APERTURA, cuerpo_base().huesos)
    M = np.einsum("nk,kij->nij", W, R)
    return np.linalg.solve(M, (X - W @ t)[..., None])[..., 0]


def abrir(X, W):
    from .pose import giros
    R, t = giros(APERTURA, cuerpo_base().huesos)
    return np.einsum("nk,kij,nj->ni", W, R, X) + W @ t


def pesos(P, base, sisa=None, pierna=None):
    """Pesos R15 por vértice; si se está cosiendo con las piernas abiertas, los busca en la postura de la plantilla."""
    if base != "pantalon" or not esta_abierta():
        return _pesos(P, base, sisa, pierna)
    X = P
    for _ in range(6):
        W = _pesos(X, base, sisa, pierna)
        X = X + (reposo(P, W) - X) * .8
    return _pesos(X, base, sisa, pierna)


def _pesos(P, base, sisa=None, pierna=None):
    """Pesos R15 por vértice (n×15), suaves en hombro, codo, cintura, cadera y rodilla.
    sisa: ver hasta_sisa.  pierna: ±1 en los vértices cosidos a una pernera."""
    J = cuerpo_base().huesos
    W = np.zeros((len(P), len(PARTES)))
    k = {p: i for i, p in enumerate(PARTES)}
    x, y = P[:, 0], P[:, 1]
    up = _suave((y - J["UpperTorso"][1] + .10) / .20)
    if base == "superior":
        brazo = np.zeros(len(P))
        # arriba el hombro gira en seco con el brazo; en la axila la tela cede poco a poco
        ax = _suave((J["LeftUpperArm"][1] + .15 - y) / .45)
        br = _suave((sisa + .06 + .06 * ax) / (.18 + .39 * ax))
        for l, s in (("Left", 1), ("Right", -1)):
            a, c, m = J[l + "UpperArm"], J[l + "LowerArm"], J[l + "Hand"]
            d1, d2 = (c - a) / np.linalg.norm(c - a), (m - c) / np.linalg.norm(m - c)
            s1 = br * (x * s > 0)
            dm = (d1 + d2) / np.linalg.norm(d1 + d2)
            s2 = _suave(((P - c) @ dm + .12) / .24) * (s1 > 0)
            W[:, k[l + "UpperArm"]] += s1 * (1 - s2)
            W[:, k[l + "LowerArm"]] += s1 * s2
            brazo += s1
        resto = 1 - brazo
        W[:, k["UpperTorso"]] += resto * up
        bajo = resto * (1 - up)
    else:
        W[:, k["UpperTorso"]] = 0
        bajo = np.ones(len(P))
    falda = base != "pantalon"
    pie = _suave((J["LeftUpperLeg"][1] + .10 - y) / (.55 if falda else .30)) * bajo * (.92 if falda else 1)
    lado = _suave(x / (.24 if falda else .44) + .5)     # ancho: con un cambio brusco la entrepierna se vuelve del revés al cerrar las piernas
    if pierna is not None:
        lado = np.where(pierna == 0, lado, pierna > 0)
    rod = _suave((J["LeftLowerLeg"][1] + .13 - y) / .26)
    if falda:
        rod = rod * .8
    for l, s in (("Left", lado), ("Right", 1 - lado)):
        W[:, k[l + "UpperLeg"]] += pie * s * (1 - rod)
        W[:, k[l + "LowerLeg"]] += pie * s * rod
    W[:, k["LowerTorso"]] += bajo - pie
    return podar(W)


def podar(W, n=4):
    """Máximo n huesos por vértice y suma exacta 1."""
    o = np.argsort(W, 1)[:, :-n]
    np.put_along_axis(W, o, 0, 1)
    W[W < .01] = 0
    return W / W.sum(1, keepdims=True)


def aplanar(p):
    """Desarrolla un panel en 2D respetando sus longitudes de costura (en studs)."""
    x = np.hstack([np.zeros((p.nv + 1, 1)), np.cumsum(p.Lu, 1)])
    x -= x[:, -1:] / 2
    y = np.vstack([np.zeros((1, p.nu + 1)), np.cumsum(p.Lv, 0)])
    X = np.stack([x, y], -1)
    n = (p.nu + 1) * (p.nv + 1)
    G = np.arange(n).reshape(p.nv + 1, -1)
    E = np.vstack([np.stack([G[:, :-1], G[:, 1:]], -1).reshape(-1, 2), np.stack([G[:-1], G[1:]], -1).reshape(-1, 2)])
    L = np.r_[p.Lu.ravel(), p.Lv.ravel()]
    X = X.reshape(-1, 2)
    g = np.bincount(E.ravel(), minlength=n)[:, None]
    for _ in range(250):
        d = X[E[:, 0]] - X[E[:, 1]]
        l = np.linalg.norm(d, axis=1)
        c = (d * ((l - L) / np.maximum(l, 1e-9) * .5)[:, None])
        m = np.zeros_like(X)
        for a in range(2):
            m[:, a] = np.bincount(E[:, 1], c[:, a], n) - np.bincount(E[:, 0], c[:, a], n)
        X = X + m / g * 1.2
    X -= X.min(0)
    return X.reshape(p.nv + 1, p.nu + 1, 2)


def empacar(cajas, margen):
    """Coloca rectángulos (w,h) en un cuadrado 1×1; devuelve escala, posiciones y giros."""
    def intento(e):
        o = sorted(range(len(cajas)), key=lambda i: -max(cajas[i]))
        libres, pos = [(0., 0., 1., 1.)], {}
        for i in o:
            best = None
            for g in (0, 1):
                w, h = (cajas[i][::-1] if g else cajas[i])
                w, h = w * e + 2 * margen, h * e + 2 * margen
                for (x, y, a, b) in libres:
                    if w <= a + 1e-9 and h <= b + 1e-9:
                        c = (min(a - w, b - h), max(a - w, b - h), y, x)
                        if best is None or c < best[0]:
                            best = c, x, y, w, h, g
            if best is None:
                return None
            _, x, y, w, h, g = best
            pos[i] = x + margen, y + margen, g
            nue = []
            for (a, b, c, d) in libres:
                if x >= a + c or x + w <= a or y >= b + d or y + h <= b:
                    nue.append((a, b, c, d))
                    continue
                if x > a: nue.append((a, b, x - a, d))
                if x + w < a + c: nue.append((x + w, b, a + c - x - w, d))
                if y > b: nue.append((a, b, c, y - b))
                if y + h < b + d: nue.append((a, y + h, c, b + d - y - h))
            libres = [r for k, r in enumerate(nue) if r[2] > .004 and r[3] > .004 and not any(
                k != m and s[0] <= r[0] + 1e-9 and s[1] <= r[1] + 1e-9 and s[0] + s[2] >= r[0] + r[2] - 1e-9 and s[1] + s[3] >= r[1] + r[3] - 1e-9
                and (s != r or m < k) for m, s in enumerate(nue))]
        return pos
    lo, hi, mejor = .01, 2., None
    for _ in range(18):
        m = (lo + hi) / 2
        r = intento(m)
        if r:
            lo, mejor = m, (m, r)
        else:
            hi = m
    return mejor


def despinzar(P, ori, Q):
    """Separa los vértices donde se tocan dos bordes (si no, el canto quedaría con aristas de cuatro caras)."""
    Q = Q.copy()
    F = np.vstack([Q[:, [0, 1, 2]], Q[:, [0, 2, 3]]])
    v, c = np.unique(geom.aristas_borde(F).ravel(), return_counts=True)
    for x in v[c > 2]:
        filas = np.where((Q == x).any(1))[0]
        grupo = {q: i for i, q in enumerate(filas)}
        for a in filas:                                  # caras vecinas alrededor del vértice = mismo abanico
            for b in filas:
                if a < b and len(set(Q[a]) & set(Q[b])) >= 2 and grupo[a] != grupo[b]:
                    g, h = grupo[a], grupo[b]
                    grupo = {q: g if i == h else i for q, i in grupo.items()}
        for g in sorted(set(grupo.values()))[1:]:
            for q in filas:
                if grupo[q] == g:
                    Q[q][Q[q] == x] = len(P)
            P, ori = np.vstack([P, P[x]]), np.r_[ori, ori[x]]
    return P, ori, Q


class Piernas:
    """Busca el punto más cercano sin saltar de una pernera a la otra, que se tocan."""

    def __init__(self, lp):
        self.lp = lp                                     # por vértice: ±1 en cada pernera, 0 en el resto; None si no hay perneras

    def lado(self, F):
        s = self.lp[F].sum(1)
        return np.sign(s)

    def __call__(self, X, V, F, lx=None):
        """lx: lado de cada punto (0 = el de su x).  Devuelve como geom.cercano."""
        F = F.astype(np.int32)
        if self.lp is None:
            return geom.cercano(X, V, F, np.full(len(X), -1), np.zeros(len(F), np.int64))
        s = self.lado(F)
        i = np.r_[np.where(s >= 0)[0], np.where(s <= 0)[0]]
        g = np.r_[np.ones((s >= 0).sum(), np.int64), np.full((s <= 0).sum(), 2)]
        lx = np.where(lx == 0, np.sign(X[:, 0]), lx)
        q, c, h = geom.cercano(X, V, F[i], np.where(lx >= 0, 1, 2), g)
        return q, i[c], h


class Solido:
    """Malla final.  Vértices V con pesos W; triángulos F con UV (FU→UV) y normales (FN→N)."""

    def __init__(self, pat, alta, x, e, extras=(), presupuesto=3950):
        self.e, self.pat, self.alta, self.x = e, pat, alta, x
        base = e["base"]
        B = cuerpo()
        # 1. malla baja que mejor aproxima la tela (mínimos cuadrados): conserva los pliegues grandes
        M = alta.M
        eps = .06 * alta.k ** 2
        lu = splu((M.T @ M + eps * identity(M.shape[1])).tocsc())
        xs = suavizar(x, alta.E, np.where(alta.borde, 0, .5)[:, None], int(alta.k * e.get("suavidad", 2)))
        P = lu.solve(M.T @ xs + eps * xs[:M.shape[1]])
        off = np.minimum(pat.offset, .03) * .85
        Eb, Fq = aristas_quads(pat.Q), np.vstack([pat.Q[:, [0, 1, 2]], pat.Q[:, [0, 2, 3]]]).astype(np.int32)
        lib = np.ones(len(P))
        lib[geom.aristas_borde(Fq).ravel()] = 0
        abre = np.zeros(len(P))                          # las perneras se solapan a propósito: se miran con las piernas abiertas
        if getattr(pat, "medio", 0) < 0:
            hip = np.unique(np.concatenate([p.idx.ravel() for p in pat.paneles if p.info.get("tipo") != "pierna"]))
            for p in pat.paneles:
                if p.info.get("tipo") == "pierna":
                    abre[p.idx] = p.info["lado"]
            abre[hip] = 0
            abre *= np.clip(P[hip, 1].min() - P[:, 1], 0, None) * .5
        for _ in range(14):              # deshace pliegues que se atraviesan
            m = geom.cruces(P + abre[:, None] * [1, 0, 0], Fq)
            if m.mean() < .004:
                break
            c = np.zeros(len(P))
            c[Fq[m].ravel()] = .6
            P = suavizar(P, Eb, (np.maximum(c, suavizar(c[:, None], Eb, .5, 1)[:, 0]) * lib)[:, None], 1)
        for _ in range(4):
            d, g = simul.distancia(B.sdf, B.org, B.PASO, P)
            P = P + g * np.maximum(off - d, 0)[:, None]
        for s in (1, -1):
            m = pat.lado == s
            P[m, 0] = s * np.maximum(P[m, 0] * s, getattr(pat, "medio", .008))
        # 2. los cuellos doblados son pieza aparte: su cara buena es la que queda a la vista
        Q, qp, ori = pat.Q.copy(), pat.qp, np.arange(len(P))
        self.nodo = [p.idx.copy() for p in pat.paneles]
        self.volteado = [bool(p.info.get("suelto")) for p in pat.paneles]
        for k, p in enumerate(pat.paneles):
            if self.volteado[k]:
                u = np.unique(p.idx)
                mapa = np.full(len(ori) + 1, -1)
                mapa[u] = len(P) + np.arange(len(u))
                P = np.vstack([P, P[u]])
                ori = np.r_[ori, ori[u]]
                self.nodo[k] = mapa[p.idx]
                Q[qp == k] = mapa[Q[qp == k]][:, ::-1]
        usados = np.unique(Q)
        re = np.full(len(P), -1)
        re[usados] = np.arange(len(usados))
        P, ori, Q = P[usados], ori[usados], re[Q]
        self.nodo = [re[n] for n in self.nodo]
        P, ori, Q = despinzar(P, ori, Q)
        self._quads, self._qp = Q, qp
        # la diagonal de cada cuadrilátero sigue el pliegue
        d1, d2 = np.linalg.norm(P[Q[:, 0]] - P[Q[:, 2]], axis=1), np.linalg.norm(P[Q[:, 1]] - P[Q[:, 3]], axis=1)
        F = np.where((d1 <= d2)[:, None, None], Q[:, [[0, 1, 2], [0, 2, 3]]], Q[:, [[0, 1, 3], [1, 2, 3]]]).reshape(-1, 3)
        CU = np.where((d1 <= d2)[:, None, None], np.array([[0, 1, 2], [0, 2, 3]]), np.array([[0, 1, 3], [1, 2, 3]])).reshape(-1, 3)
        ft = np.repeat(np.arange(len(Q)), 2)
        n0 = len(P)
        if e.get("despejar", True):
            antes = P
            P = self._despejar(P, F, base, ori)
            D = np.zeros((M.shape[1], 3))
            D[ori] = P - antes
            self.x = x = x + M @ D                       # la tela fina sigue el arreglo: de ella salen los adornos y las texturas
        if any(self.volteado) and e.get("forro_doble"):      # la solapa va por encima del pecho, sin que la tela de debajo la atraviese
            antes = P
            P = self._levantar_solapa(P, F)
            D = np.zeros((M.shape[1], 3))
            D[ori] = P - antes
            self.x = x = x + M @ D
        if e.get("espalda_lisa") and base == "superior":
            antes = P
            P = self._alisar_espalda(P, F, off[ori], e["espalda_lisa"], e.get("ajuste", "avatar") == "avatar")
            D = np.zeros((M.shape[1], 3))
            D[ori] = P - antes
            self.x = x = x + M @ D
        if callable(extras):
            extras = extras(x)
        amplio = e.get("corte_amplio") and base == "pantalon"
        if amplio and esta_abierta():
            # La plantilla cerrada también manda. Los pesos de la tira común
            # deben ser simétricos incluso tras una simulación asimétrica.
            lado = pat.lado[ori]
            P[(lado == 0) & (np.abs(pat.P[ori, 0]) < 1e-6), 0] = 0
            W = pesos(P, base, pierna=lado)
            X = reposo(P, W)
            k = lado != 0
            X[k, 0] = lado[k] * np.maximum(lado[k] * X[k, 0], e.get("hueco", .012))
            P = abrir(X, W)
        N = normales(P, F)
        self.manga = np.array([p.info.get("tipo") == "manga" for p in pat.paneles])
        sisa = hasta_sisa(P, Q, self.manga[qp])
        lp = None
        if base == "pantalon":
            lp, cu_, pi_ = np.zeros(n0), np.zeros(n0, bool), np.zeros((2, n0), bool)
            for k, p in enumerate(pat.paneles):
                if p.info.get("tipo") == "pierna":
                    lp[self.nodo[k]] = p.info["lado"]
                    pi_[int(p.info["lado"] > 0)][self.nodo[k]] = True
                else:
                    cu_[self.nodo[k]] = True
            lp[cu_ | pi_.all(0)] = 0                     # la tira de la entrepierna es de las dos
        cerca = Piernas(lp)
        # 3. forro: copia hacia dentro, más ligera, unida por los bordes
        g = e["grosor"]
        E = aristas_quads(Q)
        bd = geom.aristas_borde(F)
        fijo = np.zeros(n0, bool)
        fijo[bd.ravel()] = True
        # las piezas dobladas (capucha, solapas) son finas: su forro va a grosor constante
        fina = np.zeros(n0, bool)
        for k, v in enumerate(self.volteado):
            if v:
                fina[self.nodo[k]] = True
        d0, gr = simul.distancia(B.sdf, B.org, B.PASO, P)
        # en el resto el forro se pega al cuerpo, así nunca asoma entre los pliegues
        an = fijo.astype(float)
        for _ in range(3):
            an = np.maximum(an, suavizar(an[:, None], E, 1., 1)[:, 0] * .9)
        hondo = np.clip(d0 * .75, min(g, .022), .13)
        hondo = hondo * (1 - an) + np.minimum(hondo, g) * an
        dirn = np.where((d0 < .25)[:, None], gr, N)
        Pi = np.where(fina[:, None], P - N * g, P - dirn * hondo[:, None])
        libre = np.where(fijo | fina, 0, .5)[:, None]
        Pi = suavizar(Pi, E, libre, 5)

        def ajustar(V_, F_, mueve, n):
            """Mete hacia dentro lo que atraviese la cara y saca lo que toque el cuerpo."""
            Fp = F[~fina[F[:, 0]]].astype(np.int32)
            Np = normales(P, F)
            for _ in range(n):
                f_ = F_[mueve[F_].any(1)]
                bar = np.vstack([np.eye(3), np.full((1, 3), 1 / 3), [[.5, .5, 0], [0, .5, .5], [.5, 0, .5]]])
                X = np.einsum("sk,fka->fsa", bar, V_[f_]).reshape(-1, 3)
                q, c, _ = cerca(X, P, Fp, None if lp is None else np.repeat(cerca.lado(f_), len(bar)))
                m = Np[Fp[c]].mean(1)
                m /= np.linalg.norm(m, axis=1, keepdims=True)
                h = np.maximum(((X - q) * m).sum(1) + .008, 0)
                h = np.where(h > .15, 0, h).reshape(-1, len(bar), 1)
                ac, w = np.zeros_like(V_), np.zeros((len(V_), 1))
                for k in range(3):
                    np.add.at(ac, f_[:, k], (-m.reshape(-1, len(bar), 3) * h * bar[None, :, k:k + 1]).sum(1))
                    np.add.at(w, f_[:, k], ((h > 0) * bar[None, :, k:k + 1]).sum(1))
                V_ = V_ + np.where(mueve[:, None], ac / np.maximum(w, 1e-9) * 1.3, 0)
                d, r_ = simul.distancia(B.sdf, B.org, B.PASO, V_)
                V_ = V_ + r_ * np.maximum(.008 - d, 0)[:, None]
            return V_

        nb_ = len(bd)
        ex = sum(len(z["F"]) for z in extras)
        obj = max(presupuesto - len(F) - 2 * nb_ - ex, 2 * nb_)
        # en la entrepierna y la axila el forro calca la tela: con triángulos grandes cortaría por el aire al abrir piernas o brazos
        calca = np.zeros(n0, bool)
        if lp is not None:
            yc = P[cu_, 1].min()
            calca = (np.abs(P[:, 0]) < .30) & (np.abs(P[:, 1] - yc) < .24) & (np.abs(P[:, 2]) < .34)
        elif base == "superior":
            calca = (np.abs(sisa) < .16) & (P[:, 1] < cuerpo().huesos["LeftUpperArm"][1] - .10) & (P[:, 1] > cuerpo().huesos["LeftUpperArm"][1] - .62)
        calca &= ~fina
        doble = bool(amplio or e.get("pelo") or e.get("refuerzo_sisa")) and len(F) <= obj
        if e.get("forro_doble") is not None:             # se puede forzar por prenda
            doble = bool(e["forro_doble"]) and len(F) <= obj
        if doble:
            # Misma diagonal, mismos pesos y espesor corto en todos los pliegues.
            # Así el forro no tiende puentes entre vértices de poses distintas.
            Vi, Fi = P - N * np.where(fina, min(g, .018 if e.get("forro_tela") else .012), min(g, .012))[:, None], F[:, ::-1]
            if e.get("forro_tela"):
                d, gr_ = simul.distancia(B.sdf, B.org, B.PASO, Vi)
                Vi = Vi + gr_ * np.maximum(.006 - d, 0)[:, None]
            calca[:] = True
        else:
            Pi = ajustar(Pi, F, ~fijo & ~fina, 6)
            for s in (1, -1):
                m = pat.lado[ori] == s
                Pi[m, 0] = s * np.maximum(Pi[m, 0] * s, getattr(pat, "medio", .008) + .004)
            Vi, Fi = geom.reducir(Pi, F[:, ::-1], min(obj, int(len(F) * .75)), fijo | calca)
        us = np.unique(Fi)
        re = np.full(n0, -1)
        re[us] = n0 + np.arange(len(us))
        if not doble:
            Vi = ajustar(Vi, Fi, ~fijo & ~fina, 10)[us]
        Fi = re[Fi]
        a, b = bd[:, 0], bd[:, 1]
        Fb = np.vstack([np.stack([b, a, re[a]], 1), np.stack([b, re[a], re[b]], 1)])
        self.V = np.vstack([P, Vi])
        # 4. UV: cada panel es un recorte de tela, más una zona para el forro y los extras
        self.planos = [aplanar(p) for p in pat.paneles]
        lado_f = .55 * np.sqrt(sum(np.prod(np.ptp(q.reshape(-1, 2), axis=0)) for q in self.planos)) * .45
        cajas = [tuple(np.ptp(q.reshape(-1, 2), axis=0)) for q in self.planos] + [(lado_f, lado_f)]
        cajas += [tuple(z["caja"]) for z in extras]
        esc, pos = empacar(cajas, 7 / 1024)
        self.escala = esc
        self.cajas, self.pos = cajas, pos

        def coloca(i, q):
            x_, y_, g_ = pos[i]
            q = np.asarray(q) * esc
            if g_:
                q = np.stack([cajas[i][1] * esc - q[..., 1], q[..., 0]], -1)
            return q + [x_, y_]

        self.coloca = coloca
        self.uvn = [coloca(i, q) for i, q in enumerate(self.planos)]
        UV, FU, ini = [], [], 0
        ref = {}
        for k, u in enumerate(self.uvn):
            nv, nu = u.shape[0] - 1, u.shape[1] - 1
            G = ini + np.arange((nv + 1) * (nu + 1)).reshape(nv + 1, nu + 1)
            c = np.stack([G[:-1, :-1], G[:-1, 1:], G[1:, 1:], G[1:, :-1]], -1).reshape(-1, 4)
            if self.volteado[k]:
                c = c[:, ::-1]
            FU.append(c)
            UV.append(u.reshape(-1, 2))
            ini += G.size
        cu = np.vstack(FU)
        FUo = cu[ft[:, None], CU]
        UV = np.vstack(UV)
        # borde: reutiliza los píxeles del dobladillo
        paso = {}
        cen = UV[FUo].mean(1)
        for t in range(len(F)):
            for s in range(3):
                paso[F[t, s], F[t, (s + 1) % 3]] = (FUo[t, s], FUo[t, (s + 1) % 3], t)
        ub, fub = [], []
        m = len(UV)
        for q, (i, j) in enumerate(bd):
            ua, ub_, t = paso[i, j]
            d = cen[t] - (UV[ua] + UV[ub_]) / 2
            d = d / max(np.linalg.norm(d), 1e-9) * g * esc
            ub += [UV[ua] + d, UV[ub_] + d]
            fub.append((ub_, ua, m + 2 * q, m + 2 * q + 1))
        fub = np.array(fub)
        FUb = np.vstack([fub[:, [0, 1, 2]], fub[:, [0, 2, 3]]])
        UV = np.vstack([UV, ub])
        # forro: proyección por el eje dominante sobre su zona
        lo, hi = self.V.min(0), self.V.max(0)
        T = float((hi - lo).max())
        nf = np.cross(self.V[Fi[:, 1]] - self.V[Fi[:, 0]], self.V[Fi[:, 2]] - self.V[Fi[:, 0]])
        ej = np.abs(nf).argmax(1)
        ab = np.array([[2, 1], [0, 2], [0, 1]])[ej]
        pl = np.stack([np.take_along_axis(self.V[Fi[:, s]], ab, 1) - lo[ab] for s in range(3)], 1) / T * lado_f
        uvi = coloca(len(self.planos), pl)
        cl, inv = np.unique(np.c_[Fi.ravel(), np.repeat(ej, 3)], axis=0, return_inverse=True)
        uu = np.zeros((len(cl), 2))
        uu[inv] = uvi.reshape(-1, 2)
        FUi = inv.reshape(-1, 3) + len(UV)
        UV = np.vstack([UV, uu])
        if doble and e.get("forro_tela"):                # el forro lleva el dibujo de la tela que tiene delante: si asoma en un pliegue, no se ve
            FUi = FUo[:, ::-1]
        # 5. normales por zona
        Ni = normales(self.V, Fi)[n0:]
        nb1 = np.cross(self.V[b] - self.V[a], self.V[re[a]] - self.V[a]) * -1
        ac = np.zeros((len(self.V), 3))
        for c, w in ((a, 1), (b, 1), (re[a], 1), (re[b], 1)):
            np.add.at(ac, c, nb1)
        ac /= np.maximum(np.linalg.norm(ac, axis=1, keepdims=True), 1e-12)
        self.N = np.vstack([N, Ni, ac])
        nv = len(self.V)
        FN = np.vstack([F, Fb + nv, Fi])
        self.F, self.FU, self.UV = np.vstack([F, Fb, Fi]), np.vstack([FUo, FUb, FUi]), UV
        self.FN = FN
        self.n_cara, self.n_borde = len(F), len(Fb)
        self.zona = np.r_[np.zeros(len(F), int), np.ones(len(Fb), int), np.full(len(Fi), 2)]
        self.panel_tri = qp[ft]
        # el forro copia los pesos de la cara que tiene delante (manga con manga, torso con torso): se doblan a la vez
        W = pesos(P, base, sisa, pat.lado[ori])
        if e.get("refuerzo_sisa") and base == "superior":
            ax = _suave((cuerpo_base().huesos["LeftUpperArm"][1] + .06 - P[:, 1]) / .33)
            br = _suave((sisa + .06) / .29)
            for lado, signo in (("Left", 1), ("Right", -1)):
                i = PARTES.index(lado + "UpperArm")
                j = PARTES.index("UpperTorso")
                d = ((W[:, i] + W[:, j]) * br - W[:, i]) * ax * (P[:, 0] * signo > .43)
                W[:, i] += d
                W[:, j] -= d
            W = podar(W)
        if e.get("hombro_movil") and base == "superior":
            from .hombro import repartir
            W = podar(repartir(P, F, W))
        Wi = W[us]
        ft_m = self.manga[qp[ft]]
        for lado in (True, False):
            m, c_ = np.where((sisa[us] > 0) == lado)[0], F[ft_m == lado].astype(np.int32)
            if len(m) and len(c_):
                q_, t_, _ = cerca(self.V[n0:][m], P, c_, None if lp is None else lp[us[m]])
                Wi[m] = (geom.baricentricas(q_, P[c_[t_]])[:, :, None] * W[c_[t_]]).sum(1)
        Wi[(fijo | calca)[us]] = W[us[(fijo | calca)[us]]]
        self.W = np.vstack([W, podar(Wi)])
        self.cerca = Piernas(None if lp is None else np.r_[lp, lp[us]])
        self.doble = doble
        if not doble:
            self._forro_doblado(P, F[~fina[F[:, 0]]].astype(np.int32), Fi, np.r_[np.zeros(n0, bool), ~(fijo | fina)[us]])
        self.ori = ori
        # 6. extras rígidos cosidos encima (tirador, botones, cordones)
        for q, z in enumerate(extras):
            nv, nu, nn = len(self.V), len(self.UV), len(self.N)
            self.V = np.vstack([self.V, z["V"]])
            self.F = np.vstack([self.F, z["F"] + nv])
            self.UV = np.vstack([self.UV, coloca(len(self.planos) + 1 + q, z["uv"])])
            self.FU = np.vstack([self.FU, z["FU"] + nu])
            self.N = np.vstack([self.N, normales(z["V"], z["F"]) if z.get("N") is None else z["N"]])
            self.FN = np.vstack([self.FN, z["F"] + nn])
            self.zona = np.r_[self.zona, np.full(len(z["F"]), 3 + q)]
            if "pesos" in z:
                self.W = np.vstack([self.W, z["pesos"]])
                continue
            if z.get("hueso"):
                w = np.zeros((len(z["V"]), len(PARTES)))
                w[:, PARTES.index(z["hueso"])] = 1.
                self.W = np.vstack([self.W, w])
                continue
            if z.get("pelo"):
                from .pelo import pesos as pesos_cuello
                self.W = np.vstack([self.W, podar(pesos_cuello(z["V"]))])
                continue
            if z.get("pegado"):                          # piezas largas: cada punto sigue a la tela que tiene debajo
                q_, t_, _ = geom.cercano(np.asarray(z["V"], float), self.V[:n0], F.astype(np.int32), np.full(len(z["V"]), -1), np.zeros(len(F), np.int64))
                self.W = np.vstack([self.W, podar((geom.baricentricas(q_, self.V[F[t_]])[:, :, None] * self.W[F[t_]]).sum(1))])
                continue
            w = self.W[[np.linalg.norm(self.V[:n0] - z["ancla"], axis=1).argmin()]]
            self.W = np.vstack([self.W, np.repeat(w, len(z["V"]), 0)])
        self.extras = list(extras)

    def _levantar_solapa(self, P, F, aire=.034):
        fina = np.zeros(len(P), bool)
        for nodo, v in zip(self.nodo, self.volteado):
            if v:
                fina[nodo[nodo >= 0]] = True
        Fs, Fp = F[fina[F].all(1)], F[~fina[F[:, 0]]].astype(np.int32)
        bar = np.vstack([np.eye(3), np.full((1, 3), 1 / 3), [[.5, .5, 0], [0, .5, .5], [.5, 0, .5]]])
        cerca, P = Piernas(None), P.copy()
        for _ in range(10):
            Np = normales(P, F)
            X = np.einsum("sk,fka->fsa", bar, P[Fs]).reshape(-1, 3)
            q, c, _ = cerca(X, P, Fp, None)
            m = Np[Fp[c]].mean(1)
            m /= np.linalg.norm(m, axis=1, keepdims=True)
            h = aire - ((X - q) * m).sum(1)
            h = np.where((np.linalg.norm(X - q, axis=1) < .12) & (h > 0), h, 0).reshape(-1, len(bar), 1)
            ac, w = np.zeros_like(P), np.zeros((len(P), 1))
            for k in range(3):
                np.add.at(ac, Fs[:, k], (m.reshape(-1, len(bar), 3) * h * bar[None, :, k:k + 1]).sum(1))
                np.add.at(w, Fs[:, k], ((h > 0) * bar[None, :, k:k + 1]).sum(1))
            P += ac / np.maximum(w, 1e-9)
        B = cuerpo()
        for _ in range(3):
            d, g = simul.distancia(B.sdf, B.org, B.PASO, P)
            P = P + g * (np.maximum(.030 - d, 0) * fina)[:, None]
        return P

    def _alisar_espalda(self, P, F, off, fuerza, avatar):
        """Quita los pliegues de la espalda, donde va el dibujo.  Con el avatar de la persona, además compensa el escalón que hace su cuerpo
        (medido en Studio: avatar/relieve_superior.npz, saliente por |x| e y de la plantilla)."""
        from . import calibra
        w = np.zeros(len(P))
        for p, nodo in zip(self.pat.paneles, self.nodo):
            if p.info["tipo"] == "torso" and p.info["lado"] < 0:
                n = nodo[nodo >= 0]
                w[n] = 1
        E, B = aristas_quads(self._quads), cuerpo()
        w[geom.aristas_borde(F).ravel()] = 0
        w *= np.clip((.70 - np.abs(P[:, 0])) / .16, 0, 1) * fuerza
        P = suavizar(P, E, (w * .7)[:, None], 14)
        if avatar:
            P = P - np.outer(w * calibra.relieve(P), [0, 0, 1])
        for _ in range(3):
            d, g = simul.distancia(B.sdf, B.org, B.PASO, P)
            P = P + g * (np.maximum(off - d, 0) * (w > 0))[:, None]
        return P

    def _despejar(self, P, F, base, ori, holgura=.014):
        """Dobla prenda y cuerpo en varias posturas y aparta la tela (en reposo) allí donde el cuerpo la atravesaría."""
        from .pose import ANIMACIONES, POSES, de_animacion, giros
        pat, B = self.pat, cuerpo()
        nodo = np.full(len(pat.P), -1)
        nodo[ori] = np.arange(len(ori))
        manga = np.array([p.info.get("tipo") == "manga" for p in pat.paneles])
        lp = None
        if base == "pantalon":
            lp, cu, pi = np.zeros(len(P)), np.zeros(len(P), bool), np.zeros((2, len(P)), bool)
            for p in pat.paneles:
                i = nodo[p.idx.ravel()]
                if p.info.get("tipo") == "pierna":
                    lp[i] = p.info["lado"]
                    pi[int(p.info["lado"] > 0)][i] = True
                else:
                    cu[i] = True
            lp[cu | pi.all(0)] = 0
        sisa = hasta_sisa(P, self._quads, manga[self._qp]) if base == "superior" else None
        W = pesos(P, base, sisa, pat.lado[ori])
        cerca, Fc = Piernas(lp), F.astype(np.int32)
        bar = np.vstack([np.eye(3), np.full((1, 3), 1 / 3), [[.5, .5, 0], [0, .5, .5], [.5, 0, .5]]])
        C = np.einsum("sk,fka->fsa", bar, B.V[B.F]).reshape(-1, 3)              # puntos de la piel
        cp = np.repeat(B.parte[B.F[:, 0]], len(bar))
        C, i = np.unique(np.round(C, 3), axis=0, return_index=True)
        cp = cp[i]
        pierna = np.where(np.isin(cp, [PARTES.index("Left" + k) for k in ("UpperLeg", "LowerLeg", "Foot")]), 1, np.where(np.isin(cp, [PARTES.index("Right" + k) for k in ("UpperLeg", "LowerLeg", "Foot")]), -1, 0))
        no = [PARTES.index(k) for k in (("Head", "LeftHand", "RightHand") + (("LeftUpperArm", "LeftLowerArm", "RightUpperArm", "RightLowerArm") if base != "superior" else ()))]
        dentro = ~np.isin(cp, no)
        q, c, h = cerca(C, P, Fc, None if lp is None else pierna)
        n = normales(P, F)[Fc[c]].mean(1)
        s = ((C - q) * n).sum(1)
        bo = P[np.unique(geom.aristas_borde(F))]
        lejos = np.min(np.stack([np.linalg.norm(C - b, axis=1) for b in bo]), 0) > .05
        m = dentro & lejos & (s < 0) & (h < .75)          # piel tapada en reposo
        C, cp, pierna = C[m], cp[m], pierna[m]
        G = [giros(k) for k in POSES if k != "sentado"] + [de_animacion(a, t) for a, t in (("caminar", .26), ("caminar", .79), ("correr", .16), ("correr", .5), ("bailar", .12), ("bailar", .62)) if a in ANIMACIONES]
        E = aristas_quads(self._quads)

        def liso(V):
            """Hacia fuera sin seguir cada pliegue: así el empuje no abre picos."""
            n = suavizar(normales(V, F), E, np.full((len(V), 1), .6), 4)
            return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
        P0 = P.copy()
        for _ in range(4):
            D = np.zeros_like(P)
            for R, t in G:
                M = np.einsum("nk,kij->nij", W, R)
                V = np.einsum("nij,nj->ni", M, P) + W @ t
                X = np.einsum("nij,nj->ni", R[cp], C) + t[cp]
                q, c, h = cerca(X, V, Fc, None if lp is None else pierna)
                n = normales(V, F)[Fc[c]].mean(1)
                n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
                s = ((X - q) * n).sum(1)
                k = np.where((s > -holgura) & (s > -.98 * h) & (h < .20) & (np.abs(s) > .55 * h - .004))[0]
                if not len(k):
                    continue
                b = geom.baricentricas(q[k], V[Fc[c[k]]])
                u = np.zeros(len(P))                     # empuje de cada vértice: el mayor que le pidan
                for j in range(3):
                    np.maximum.at(u, Fc[c[k], j], np.minimum(s[k] + holgura, .05) * np.minimum(1, b[:, j] * 2))
                d = np.einsum("nji,nj->ni", M, liso(V)) * u[:, None]
                D = np.where((np.linalg.norm(d, axis=1) > np.linalg.norm(D, axis=1))[:, None], d, D)
            if not D.any():
                break
            S = suavizar(D, E, np.full((len(P), 1), .7), 5)          # reparte el arreglo entre los vecinos para no dejar bultos
            a, b_ = np.linalg.norm(D, axis=1).max(), np.linalg.norm(S, axis=1).max()
            P = P + S * min(a / max(b_, 1e-9), 2.2)
            d = P - P0
            l = np.linalg.norm(d, axis=1, keepdims=True)
            P = P0 + d * np.minimum(1, .13 / np.maximum(l, 1e-9))
        return P

    def _forro_doblado(self, P, Fo, Fi, mueve, vueltas=6):
        """Los triángulos del forro son grandes y al doblar la prenda cortarían la cara: los mete lo justo, mirando cada pose."""
        from .pose import POSES, giros
        B, n0 = cuerpo(), len(P)
        Fi = Fi[mueve[Fi].any(1)]
        if not len(Fi):
            return
        bar = np.vstack([np.eye(3), np.full((1, 3), 1 / 3), [[.6, .2, .2], [.2, .6, .2], [.2, .2, .6], [.5, .5, 0], [0, .5, .5], [.5, 0, .5]]])
        G = [(np.stack([np.eye(3)] * len(PARTES)), np.zeros((len(PARTES), 3)))] + [giros(p) for p in POSES]

        def asoma(V, F_, tol):
            """Cuánto sobresale de la cara cada punto de muestra del forro."""
            X = np.einsum("sk,fka->fsa", bar, V[F_]).reshape(-1, 3)
            q, c, _ = self.cerca(X, V[:n0], Fo, None if self.cerca.lp is None else np.repeat(self.cerca.lado(F_), len(bar)))
            m = normales(V[:n0], Fo)[Fo[c]].mean(1)
            m /= np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-9)
            h = ((X - q) * m).sum(1) + tol
            return np.where((h > .08) | (h < 0), 0, h).reshape(-1, len(bar), 1), m.reshape(-1, len(bar), 3)

        bo = np.vstack([np.eye(3), np.full((1, 3), 1 / 3), [[.5, .5, 0], [0, .5, .5], [.5, 0, .5]]])

        def hundida(V, tol):
            """Al revés: puntos de la cara (fondo de los pliegues) que quedan por detrás del forro.  Devuelve triángulo, pesos, empuje y dirección."""
            X = np.einsum("sk,fka->fsa", bo, V[Fo]).reshape(-1, 3)
            q, c, _ = self.cerca(X, V, Fi, None if self.cerca.lp is None else np.repeat(self.cerca.lado(Fo), len(bo)))
            T = V[Fi[c]]
            m = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])          # el forro mira al cuerpo
            m /= np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-9)
            nf = normales(V[:n0], Fo)[np.repeat(Fo[:, 0], len(bo))]
            h = ((X - q) * m).sum(1) + tol
            ok = (h > 0) & (h < .08) & ((nf * m).sum(1) < -.3)
            return c[ok], geom.baricentricas(q[ok], T[ok]), h[ok], m[ok]

        def malos(V):
            r = asoma(V, Fi, 0)[0].max((1, 2))
            c, _, h, _ = hundida(V, 0)
            np.maximum.at(r, c, h)
            return r

        def hundir(V, n):
            for _ in range(n):
                c, w, h, m = hundida(V, .005)
                ac, p = np.zeros_like(V), np.zeros((len(V), 1))
                for k in range(3):
                    np.add.at(ac, Fi[c, k], m * (h * w[:, k])[:, None])
                    np.add.at(p, Fi[c, k], w[:, k:k + 1])
                V = V + np.where(mueve[:, None], ac / np.maximum(p, 1e-9) * 1.3, 0)
                dc, g = simul.distancia(B.sdf, B.org, B.PASO, V[n0:])
                V[n0:] += np.where(mueve[n0:, None], g * np.clip(-.006 - dc, 0, .05)[:, None], 0)
            return V

        self.V = hundir(self.V, 12)
        antes = self.V.copy()
        for _ in range(vueltas):
            for R, t in G[1:] + G[:1]:
                M = np.einsum("nk,kij->nij", self.W, R)
                V = np.einsum("nij,nj->ni", M, self.V) + self.W @ t
                h, m = asoma(V, Fi, .006)
                ac, w = np.zeros_like(V), np.zeros((len(V), 1))
                for k in range(3):
                    np.add.at(ac, Fi[:, k], (-m * h * bar[None, :, k:k + 1]).sum(1))
                    np.add.at(w, Fi[:, k], ((h > 0) * bar[None, :, k:k + 1]).sum(1))
                d = np.einsum("nji,nj->ni", M, ac / np.maximum(w, 1e-9))         # de vuelta a la postura de reposo
                self.V = self.V + np.where(mueve[:, None], d, 0)
                dc, g = simul.distancia(B.sdf, B.org, B.PASO, self.V[n0:])
                self.V[n0:] += np.where(mueve[n0:, None], g * np.clip(-.006 - dc, 0, .05)[:, None], 0)
        # la prenda quieta manda: donde el arreglo haga asomar el forro en reposo, se vuelve atrás
        self.V = hundir(self.V, 6)
        ref = malos(antes)
        for _ in range(12):
            mal = malos(self.V) > np.maximum(ref, .002)
            v = np.unique(Fi[mal])
            v = v[mueve[v] & (self.V[v] != antes[v]).any(1)]
            if not len(v):
                break
            self.V[v] = antes[v]

    def esquinas(self):
        """Vértices desdoblados (posición+normal+uv+tangente) para dibujar y hornear."""
        ll = np.c_[self.F.ravel(), self.FN.ravel(), self.FU.ravel()]
        u, inv = np.unique(ll, axis=0, return_inverse=True)
        self.de = u[:, 0]                               # vértice de la malla al que corresponde cada esquina
        F = inv.reshape(-1, 3).astype(np.int32)
        V, N, uv = self.V[u[:, 0]], self.N[u[:, 1]], self.UV[u[:, 2]]
        return V, F, N, uv, tangentes(V, F, N, uv)


def tangentes(V, F, N, uv):
    e1, e2 = V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]
    d1, d2 = uv[F[:, 1]] - uv[F[:, 0]], uv[F[:, 2]] - uv[F[:, 0]]
    r = d1[:, 0] * d2[:, 1] - d2[:, 0] * d1[:, 1]
    r = np.where(np.abs(r) < 1e-14, 1e-14, r)[:, None]
    t, b = (e1 * d2[:, 1:] - e2 * d1[:, 1:]) / r, (e2 * d1[:, :1] - e1 * d2[:, :1]) / r
    ar = np.linalg.norm(np.cross(e1, e2), axis=1, keepdims=True)
    t, b = (q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12) * ar for q in (t, b))
    T, Bt = np.zeros_like(V), np.zeros_like(V)
    for k in range(3):
        np.add.at(T, F[:, k], t)
        np.add.at(Bt, F[:, k], b)
    T -= N * (T * N).sum(1, keepdims=True)
    T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-12)
    s = np.where((np.cross(N, T) * Bt).sum(1) < 0, -1., 1.)
    return np.c_[T, s]
