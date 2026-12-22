"""El avatar de la persona como maniquí: viste sobre él la prenda cortada con la plantilla oficial.

Roblox exige patrón y jaulas de su plantilla, y estira la prenda para cada cuerpo; aquí se imita ese estirado.
Las mallas del avatar suelen ser de otros creadores y no se pueden leer: el cuerpo se modela aquí con sus medidas
y articulaciones (avatar/medidas.json, que se toma con studio/medir_avatar.lua y no se sube al repositorio)."""
import json

import numpy as np

from .cuerpo import PARTES, RAIZ, cuerpo_base as cuerpo

MEDIDAS = RAIZ / "avatar" / "medidas.json"
NT, NA = 21, 48                                         # alturas y ángulos de cada tabla de radios
CAIDA = .24                                             # del cuello al hombro
ESPALDA = .36                                           # ancho que conserva el centro de la espalda
VUELO = 2.2                                             # cuánto agranda Roblox el vuelo de las perneras en este cuerpo (medido en Studio)
BAJO = -.12, .27                                        # pico del borde de una prenda corta: centro y subida en los lados


def _s(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def _u(v):
    return v / np.linalg.norm(v)


def _marco(a, b):
    """Eje del hueso, dirección de costado (x) y de frente (z)."""
    d = _u(b - a)
    f = _u(np.array([0, 0, 1.]) - d * d[2])
    e = np.cross(f, d)
    return np.stack([d, e if e[0] > 0 else -e, f])


def _radios(V, F, a, b, M, t):
    """Radio de una parte de la plantilla para cada altura y ángulo (rayos desde el eje hacia fuera)."""
    an = np.arange(NA) * 2 * np.pi / NA
    D = np.cos(an)[:, None] * M[1] + np.sin(an)[:, None] * M[2]
    O = a + t[:, None] * (b - a)
    p, q, r = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    e1, e2 = q - p, r - p
    R = np.full((len(t), NA), np.nan)
    for j, d in enumerate(D):
        h = np.cross(d, e2)
        det = (e1 * h).sum(1)
        ok = np.abs(det) > 1e-10
        inv = np.where(ok, 1 / np.where(ok, det, 1), 0)
        for i, o in enumerate(O):
            s = o - p
            u = (s * h).sum(1) * inv
            k = np.cross(s, e1)
            v = (k @ d) * inv
            w = (e2 * k).sum(1) * inv
            m = ok & (u >= -1e-6) & (v >= -1e-6) & (u + v <= 1 + 1e-6) & (w > 0)
            if m.any():
                R[i, j] = w[m].max()
    for j in range(NA):                                 # tapas abiertas: se copia la altura más cercana
        m = np.isfinite(R[:, j])
        R[:, j] = np.interp(t, t[m], R[m, j]) if m.any() else np.nanmean(R)
    return R


class Avatar:
    def __init__(self, ruta=MEDIDAS):
        m = json.loads(ruta.read_text(encoding="utf8"))
        g = lambda v: np.array([-v[0], v[1], -v[2]], float)            # Studio mira a -z; el programa, a +z
        self.nombre = m.get("nombre", "avatar")
        h = m.get("piel", "#8b6348").lstrip("#")
        self.piel = tuple((int(h[i:i + 2], 16) / 255) ** 2.2 for i in (0, 2, 4)) + (1,)
        self.tam = {k: np.array(v[0], float) for k, v in m["partes"].items()}
        self.cen = {k: g(v[1]) for k, v in m["partes"].items()}
        p = {k: g(v) for k, v in m["puntos"].items()}
        self.anclas = {k: g(v) for k, v in m["anclajes"].items()}
        J = {"LowerTorso": p["Waist"] * [1, 0, 1] + [0, self.cen["LowerTorso"][1], 0], "UpperTorso": p["Waist"], "Head": p["Neck"]}
        for l in ("Left", "Right"):
            for a, b in (("UpperArm", "Shoulder"), ("LowerArm", "Elbow"), ("Hand", "Wrist"), ("UpperLeg", "Hip"), ("LowerLeg", "Knee"), ("Foot", "Ankle")):
                J[l + a] = p[l + b]
        self.huesos = J
        self._tablas()
        self._cuerpo()

    # ------------------------------------------------- de la plantilla al avatar
    def _extremos(self, J, base):
        """Principio y final de cada tramo; el torso va recto de abajo arriba."""
        E = {}
        if base:
            E["LowerTorso"] = np.array([0, .173, 0.]), np.array([0, -.157, 0.])
            E["UpperTorso"] = np.array([0, .173, 0.]), np.array([0, 1.49, 0.])
        else:
            c = self.cen["UpperTorso"]
            E["LowerTorso"] = np.array([0, J["UpperTorso"][1], self.cen["LowerTorso"][2]]), np.array([0, J["LeftUpperLeg"][1], self.cen["LowerTorso"][2]])
            E["UpperTorso"] = np.array([0, J["UpperTorso"][1], self.cen["LowerTorso"][2]]), np.array([0, J["Head"][1] - .25, c[2]])
        for l in ("Left", "Right"):
            for a, b in (("UpperArm", "LowerArm"), ("LowerArm", "Hand"), ("UpperLeg", "LowerLeg"), ("LowerLeg", "Foot")):
                E[l + a] = J[l + a], J[l + b]
        return E

    def _perfil(self, p, a, b, M, t):
        """Medio ancho y medio fondo del avatar a lo largo del tramo, a partir del tamaño de la pieza."""
        T = self.tam[p]
        if p == "UpperTorso":
            q = [0, .25, .5, .7, .85, .94, 1]
            return T[0] / 2 * np.interp(t, q, [.66, .72, .85, .97, .94, .84, .66]), T[2] / 2 * np.interp(t, q, [.73, .78, .90, .98, .88, .70, .46])
        if p == "LowerTorso":
            return T[0] / 2 * np.interp(t, [0, .5, 1], [.97, 1, .98]), T[2] / 2 * np.interp(t, [0, .5, 1], [1, 1, 1])
        d = np.abs(M[0] / M[0][1]) * T[1]               # lo que el hueso inclinado añade a la caja
        rx, rz = np.maximum((T[0] - d[0]) / 2, .1), np.maximum((T[2] - d[2]) / 2, .1)
        if "Arm" in p:
            rx, rz = max(rx, .9 * rz) * 1.08, max(rz, .9 * rx) * 1.08
            k = [1.08, 1.05, .86] if "Upper" in p else [1.08, 1.02, .78]
        else:
            k = [1, .98, .80] if "Upper" in p else [.98, .95, .62]
        k = np.interp(t, [0, .4, 1], k)
        return rx * k, rz * k

    def _tablas(self):
        B = cuerpo()
        E0, E1 = self._extremos(B.huesos, True), self._extremos(self.huesos, False)
        t = np.linspace(0, 1, NT)
        an = np.arange(NA) * 2 * np.pi / NA
        self.tramos = {}
        for p, (a, b) in E0.items():
            f = B.F[B.parte[B.F[:, 0]] == PARTES.index(p)]
            M0, (c, d) = _marco(a, b), E1[p]
            M1 = _marco(c, d)
            if "Leg" in p:                             # por rebanadas horizontales, como casan las dos jaulas
                M0 = M1 = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.]])
            if "Torso" in p:
                M0, M1 = (np.array([_u(b - a), [1, 0, 0], [0, 0, 1.]]), np.array([[0, np.sign(d[1] - c[1]), 0], [1, 0, 0], [0, 0, 1.]]))
            R0 = _radios(B.V, f, a, b, M0, np.clip(t, .04, .66 if p == "LowerTorso" else .985 if p == "UpperTorso" else .96))
            hx, hz = self._perfil(p, c, d, M1, t)
            n = 2.5
            R1 = (np.abs(np.cos(an) / hx[:, None]) ** n + np.abs(np.sin(an) / hz[:, None]) ** n) ** (-1 / n)
            self.tramos[p] = a, b, M0, R0, c, d, M1, R1

    @staticmethod
    def _tabla(R, t, th):
        i, j = np.clip(t, 0, 1) * (NT - 1), (th / (2 * np.pi) % 1) * NA
        i0, j0 = np.minimum(i.astype(int), NT - 2), j.astype(int) % NA
        fi, fj, j1 = i - i0, j - np.floor(j), (j0 + 1) % NA
        return (R[i0, j0] * (1 - fj) + R[i0, j1] * fj) * (1 - fi) + (R[i0 + 1, j0] * (1 - fj) + R[i0 + 1, j1] * fj) * fi

    def _parte(self, p, P):
        """Lleva puntos del espacio de la plantilla al del avatar siguiendo una pieza: dentro escala, fuera conserva la holgura."""
        if p not in self.tramos:
            h = {"Head": "Head", "LeftHand": "LeftHand", "RightHand": "RightHand", "LeftFoot": "LeftFoot", "RightFoot": "RightFoot"}[p]
            B = cuerpo()
            v = B.V[B.parte == PARTES.index(h)]
            lo, hi = v.min(0), v.max(0)
            return self.cen[h] + (P - (lo + hi) / 2) / (hi - lo) * self.tam[h]
        a, b, M0, R0, c, d, M1, R1 = self.tramos[p]
        L0, L1 = np.linalg.norm(b - a), np.linalg.norm(d - c)
        q = (P - a) @ M0.T
        if "Leg" in p:
            L0, L1 = a[1] - b[1], c[1] - d[1]
            q[:, 1:] -= (q[:, :1] / L0) * (b - a)[[0, 2]]
        t, x, z = q[:, 0] / L0, q[:, 1], q[:, 2]
        th, r = np.arctan2(z, x), np.hypot(x, z)
        r0 = self._tabla(R0, t, th)
        if "Torso" in p:                                # la espalda se estrecha hacia el centro (medido en Studio con nuestra chaqueta)
            u = np.cos(th)
            k = np.where(z < 0, 1 - _s((t - .82) / .16) if p == "UpperTorso" else 1 - _s(t), 0)
            u = u * (1 - k) + k * u * (ESPALDA + (1 - ESPALDA) * u ** 4)
            th = np.where(z < 0, -np.arccos(np.clip(u, -1, 1)), th)
        r1 = self._tabla(R1, t, th)
        vu = 1.
        if "Leg" in p:                                  # el vuelo crece hacia fuera; por dentro las perneras no se agrandan
            vu = 1 + (VUELO - 1) * _s((np.cos(th) * (1 if "Left" in p else -1) + .75) / .9)
        rr = np.where(r < r0, r * r1 / r0, r1 + (r - r0) * vu)
        if p == "UpperTorso":                           # el cuello del avatar es más fino que el hueco de la plantilla
            k = np.interp(r, [0, .30, .48, .62], [.76, .78, .84, 1])
            rr = rr * (1 - _s((t - .80) / .2)) + np.where(r < .62, r * k, rr) * _s((t - .80) / .2)
        s = np.where(t < 0, t * L0 * (.40 if "Arm" in p else 1), np.where(t > 1, L1 + (t - 1) * L0, t * L1))
        o = c + s[:, None] * M1[0]
        k = np.clip(t, 0, 1)[:, None] * (d - c)         # en el torso el eje va recto pero su centro se desplaza hacia atrás
        if "Torso" in p or "Leg" in p:
            o = o + (np.clip(t, -.3, 1.3)[:, None] * (d - c) if "Leg" in p else k) * [1, 0, 1]
        X = o + rr[:, None] * (np.cos(th)[:, None] * M1[1] + np.sin(th)[:, None] * M1[2])
        if p == "UpperTorso":                           # hombros caídos
            X[:, 1] -= CAIDA * _s((np.abs(X[:, 0]) - .28) / .62) * _s((t - .55) / .45)
        elif "UpperArm" in p:                           # hombro redondo: la esquina de fuera baja
            f = np.maximum(np.abs(X[:, 0]) - abs(c[0]) + .08, 0)
            X[:, 1] -= .95 * f * f * (1 - _s(t / .45))
        return X

    def vestir(self, V, W):
        """Prenda (vértices y pesos de la plantilla) sobre el avatar."""
        corta = V[:, 1].min() > -.6
        S, W = np.zeros_like(V, dtype=float), W.copy()
        k = 1 - _s((-.12 - V[:, 1]) / .45)              # el bajo de una prenda corta sigue a la cadera, no a cada pierna
        for p in ("LeftUpperLeg", "RightUpperLeg", "LeftLowerLeg", "RightLowerLeg"):
            q = W[:, PARTES.index(p)] * k
            W[:, PARTES.index(p)] -= q
            W[:, 0] += q
        i, d = PARTES.index("LeftUpperLeg"), PARTES.index("RightUpperLeg")
        ambas = (W[:, i] > 0) & (W[:, d] > 0)           # tela que se reparten los dos muslos: cada punto se estira con el de su lado
        s = _s(V[:, 0] / .04 + .5)
        t = W[:, i] + W[:, d]
        W[:, i], W[:, d] = np.where(ambas, t * s, W[:, i]), np.where(ambas, t * (1 - s), W[:, d])
        for k, p in enumerate(PARTES):
            m = W[:, k] > 0
            if m.any():
                X = self._parte(p, V[m])
                if k == 0 and corta:
                    u = np.minimum(np.abs(X[:, 0]) / (self.tam[p][0] / 2), 1)
                    X[:, 1] += (BAJO[0] + BAJO[1] * u * u) * _s((.173 - V[m, 1]) / .33)
                S[m] += W[m, k:k + 1] * X
        return S

    def acomodar(self, V, Fo, vueltas=3, W=None):
        """El cuerpo es aproximado: donde roza la cara de la prenda (V, Fo) se mete justo debajo.  W: pesos, para no confundir una pernera con la otra."""
        from . import geom
        from .gl import normales
        X, Fo = self.V.copy(), Fo.astype(np.int32)
        N = normales(V, Fo)
        lo, hi = V.min(0) - .1, V.max(0) + .1
        m = np.where(((X > lo) & (X < hi)).all(1) & (self.parte != PARTES.index("Head")) & ~np.isin(self.parte, [PARTES.index("LeftHand"), PARTES.index("RightHand")]))[0]
        gp, gf, ix = np.full(len(m), -1), np.zeros(len(Fo), np.int64), np.arange(len(Fo))
        if W is not None:
            de = lambda l: [PARTES.index(l + p) for p in ("UpperLeg", "LowerLeg", "Foot")]
            s = (W[:, de("Left")].sum(1) - W[:, de("Right")].sum(1))[Fo].mean(1)
            a, b = np.where(s > -.5)[0], np.where(s < .5)[0]
            ix, gf = np.r_[a, b], np.r_[np.ones(len(a), np.int64), np.full(len(b), 2)]
            pa = self.parte[m]
            gp = np.where(np.isin(pa, de("Left")), 1, np.where(np.isin(pa, de("Right")), 2, np.where(X[m, 0] > 0, 1, 2)))
        for _ in range(vueltas):
            q, c, h = geom.cercano(X[m], V, Fo[ix], gp, gf)
            c = ix[c]
            n = N[Fo[c]].mean(1)
            n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
            s = ((X[m] - q) * n).sum(1)
            X[m] -= n * np.where((s > -.03) & (h < .22), s + .03, 0)[:, None]
        return X

    # ------------------------------------------------- cuerpo visible
    def _cuerpo(self):
        """Tubos con el perfil del avatar para tronco y extremidades; cabeza, manos y pies con la forma de la plantilla."""
        B = cuerpo()
        VV, FF, PP, n = [], [], [], 0

        def pon(V, F, k):
            nonlocal n
            VV.append(V), FF.append(F + n), PP.append(np.full(len(V), k))
            n += len(V)
        an = np.arange(NA) * 2 * np.pi / NA

        def tubo(C, R, M, k):
            """C: centros; R: radios (filas×ángulos).  Tapas redondeadas."""
            V = C[:, None] + R[..., None] * (np.cos(an)[:, None] * M[1] + np.sin(an)[:, None] * M[2])
            f = len(C)
            i, j = np.meshgrid(np.arange(f - 1), np.arange(NA), indexing="ij")
            a, b, c, d = i * NA + j, i * NA + (j + 1) % NA, (i + 1) * NA + (j + 1) % NA, (i + 1) * NA + j
            F = np.vstack([np.stack([a, b, c], -1).reshape(-1, 3), np.stack([a, c, d], -1).reshape(-1, 3)])
            V = V.reshape(-1, 3)
            v = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
            cc = C[np.minimum(F[:, 0] // NA, f - 1)]
            if ((V[F].mean(1) - cc) * v).sum() < 0:
                F = F[:, ::-1]
            return V, F
        for p, (_, _, _, _, c, d, M, R) in self.tramos.items():
            t = np.linspace(0, 1, NT)
            R = R * (.96 if "Torso" in p else .95)       # un pelo más delgado que la tabla: la tela nunca queda a ras
            if "UpperArm" in p:
                t = .07 + .93 * t
            if "UpperLeg" in p:                          # la cabeza del muslo es más fina: gira dentro de la cadera sin asomar
                R = R * (.80 + .20 * _s(t / .16))[:, None]
            C, L = c + t[:, None] * (d - c), np.linalg.norm(d - c)
            f = np.sin(np.linspace(0, np.pi / 2, 8))
            g = np.maximum(np.cos(np.linspace(0, np.pi / 2, 8)), 1e-4)
            if p == "UpperTorso":
                q = np.clip(t, 0, 1)
                V, F = tubo(C, R, M, 0)
                V = V.reshape(NT, NA, 3)
                # tapa superior hacia el cuello
                tapa = np.stack([V[-1] * (1 - u) + (d + [0, 0, 0]) * u for u in (.25, .5, .75, 1.)])
                V = np.vstack([V, tapa]).reshape(-1, 3)
                tt = np.r_[np.repeat(q, NA), np.ones(4 * NA)]
                V[:, 1] -= CAIDA * _s((np.abs(V[:, 0]) - .28) / .62) * _s((tt - .55) / .45)
                i, j = np.meshgrid(np.arange(NT + 3), np.arange(NA), indexing="ij")
                a, b, e, h = i * NA + j, i * NA + (j + 1) % NA, (i + 1) * NA + (j + 1) % NA, (i + 1) * NA + j
                F2 = np.vstack([np.stack([a, b, e], -1).reshape(-1, 3), np.stack([a, e, h], -1).reshape(-1, 3)])
                F = F2 if (F[0] == F2[0]).all() else F2[:, ::-1]
                pon(V, F, PARTES.index(p))
                cu = self.huesos["Head"]
                C = cu + np.linspace(-.25, .22, 6)[:, None] * [0, 1, 0]
                V, F = tubo(C, np.full((6, NA), .235), M, 0)
                pon(V, F, PARTES.index(p))
                continue
            r = R.min(1).mean() * (.25 if "Torso" in p else .16 if "UpperLeg" in p else .8)
            C = np.vstack([C[:1] - (f[::-1, None] * r) * M[0], C, C[-1:] + (f[:, None] * r) * M[0]])
            R = np.vstack([R[:1] * g[::-1, None], R, R[-1:] * g[:, None]])
            V, F = tubo(C, R, M, 0)
            pon(V, F, PARTES.index(p))
        for p in ("Head", "LeftHand", "RightHand", "LeftFoot", "RightFoot"):
            k = PARTES.index(p)
            m = B.parte == k
            re = np.cumsum(m) - 1
            V = self._parte(p, B.V[m])
            if p == "Head":                             # mandíbula más estrecha
                y = (V[:, 1] - self.cen[p][1]) / self.tam[p][1]
                V[:, 0] *= 1 - .34 * _s((-y - .05) / .45)
            pon(V, re[B.F[m[B.F[:, 0]]]], k)
        self.V, self.F, self.parte = np.vstack(VV), np.vstack(FF).astype(np.int32), np.concatenate(PP)


_cache = None


def avatar():
    """El avatar guardado, o None si aún no se han tomado sus medidas."""
    global _cache
    if not MEDIDAS.exists():
        return None
    f = MEDIDAS.stat().st_mtime
    if _cache is None or _cache[0] != f:
        _cache = f, Avatar()
    return _cache[1]
