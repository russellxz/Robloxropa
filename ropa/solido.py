"""De la tela simulada a la malla de Roblox: reducción, forro, bordes, UV y pesos."""
import numpy as np
from scipy.sparse import coo_matrix, identity
from scipy.sparse.csgraph import dijkstra
from scipy.sparse.linalg import splu

from . import geom, simul
from .cuerpo import PARTES, cuerpo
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


def pesos(P, base, sisa=None, pierna=None):
    """Pesos R15 por vértice (n×15), suaves en hombro, codo, cintura, cadera y rodilla.
    sisa: ver hasta_sisa.  pierna: ±1 en los vértices cosidos a una pernera."""
    J = cuerpo().huesos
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
    lado = _suave(x / (.24 if falda else .06) + .5)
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
        for _ in range(14):              # deshace pliegues que se atraviesan
            m = geom.cruces(P, Fq)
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
            P[m, 0] = s * np.maximum(P[m, 0] * s, .008)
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
        # la diagonal de cada cuadrilátero sigue el pliegue
        d1, d2 = np.linalg.norm(P[Q[:, 0]] - P[Q[:, 2]], axis=1), np.linalg.norm(P[Q[:, 1]] - P[Q[:, 3]], axis=1)
        F = np.where((d1 <= d2)[:, None, None], Q[:, [[0, 1, 2], [0, 2, 3]]], Q[:, [[0, 1, 3], [1, 2, 3]]]).reshape(-1, 3)
        CU = np.where((d1 <= d2)[:, None, None], np.array([[0, 1, 2], [0, 2, 3]]), np.array([[0, 1, 3], [1, 2, 3]])).reshape(-1, 3)
        ft = np.repeat(np.arange(len(Q)), 2)
        N = normales(P, F)
        n0 = len(P)
        self.manga = np.array([p.info.get("tipo") == "manga" for p in pat.paneles])
        sisa = hasta_sisa(P, Q, self.manga[qp])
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
                q, c, _ = geom.cercano(X, P, Fp, np.full(len(X), -1), np.zeros(len(Fp), np.int64))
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

        Pi = ajustar(Pi, F, ~fijo & ~fina, 6)
        for s in (1, -1):
            m = pat.lado[ori] == s
            Pi[m, 0] = s * np.maximum(Pi[m, 0] * s, .012)
        nb_ = len(bd)
        ex = sum(len(z["F"]) for z in extras)
        obj = max(presupuesto - len(F) - 2 * nb_ - ex, 2 * nb_)
        Vi, Fi = geom.reducir(Pi, F[:, ::-1], min(obj, int(len(F) * .75)), fijo)
        us = np.unique(Fi)
        re = np.full(n0, -1)
        re[us] = n0 + np.arange(len(us))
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
        Wi = W[us]
        ft_m = self.manga[qp[ft]]
        for lado in (True, False):
            m, c_ = np.where((sisa[us] > 0) == lado)[0], F[ft_m == lado].astype(np.int32)
            if len(m) and len(c_):
                q_, t_, _ = geom.cercano(self.V[n0:][m], P, c_, np.full(len(m), -1), np.zeros(len(c_), np.int64))
                Wi[m] = (geom.baricentricas(q_, P[c_[t_]])[:, :, None] * W[c_[t_]]).sum(1)
        Wi[fijo[us]] = W[us[fijo[us]]]
        self.W = np.vstack([W, podar(Wi)])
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
            w = self.W[[np.linalg.norm(self.V[:n0] - z["ancla"], axis=1).argmin()]]
            self.W = np.vstack([self.W, np.repeat(w, len(z["V"]), 0)])
        self.extras = list(extras)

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
            q, c, _ = geom.cercano(X, V[:n0], Fo, np.full(len(X), -1), np.zeros(len(Fo), np.int64))
            m = normales(V[:n0], Fo)[Fo[c]].mean(1)
            m /= np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-9)
            h = ((X - q) * m).sum(1) + tol
            return np.where((h > .08) | (h < 0), 0, h).reshape(-1, len(bar), 1), m.reshape(-1, len(bar), 3)

        bo = np.vstack([np.eye(3), np.full((1, 3), 1 / 3), [[.5, .5, 0], [0, .5, .5], [.5, 0, .5]]])

        def hundida(V, tol):
            """Al revés: puntos de la cara (fondo de los pliegues) que quedan por detrás del forro.  Devuelve triángulo, pesos, empuje y dirección."""
            X = np.einsum("sk,fka->fsa", bo, V[Fo]).reshape(-1, 3)
            q, c, _ = geom.cercano(X, V, Fi.astype(np.int32), np.full(len(X), -1), np.zeros(len(Fi), np.int64))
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
