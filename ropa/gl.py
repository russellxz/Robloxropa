"""Dibujo con OpenGL: lo comparten la ventana en vivo y las capturas."""
import math

import moderngl
import numpy as np

VS = """#version 330
uniform mat4 mvp; uniform mat4 luz;
in vec3 pos; in vec3 nor; in vec2 uv; in vec4 tan;
out vec3 P,N; out vec2 T; out vec4 G; out vec4 L;
void main(){P=pos;N=nor;T=uv;G=tan;L=luz*vec4(pos,1);gl_Position=mvp*vec4(pos,1);}"""

FS = """#version 330
uniform sampler2D t_alb,t_nor,t_rgh,t_mtl; uniform sampler2DShadow t_som;
uniform vec3 ojo; uniform vec4 color; uniform int texturas; uniform int modo;
in vec3 P,N; in vec2 T; in vec4 G; in vec4 L; out vec4 salida;
float ggx(float nh,float a){float a2=a*a;float d=nh*nh*(a2-1.)+1.;return a2/(3.1416*d*d);}
float smith(float x,float k){return x/(x*(1.-k)+k);}
float sombra(){vec3 q=L.xyz/L.w*.5+.5;if(q.z>1.)return 1.;float s=0.;
 for(int i=-2;i<=2;i++)for(int j=-2;j<=2;j++)s+=texture(t_som,vec3(q.xy+vec2(i,j)*.0006,q.z-.0022));return s/25.;}
void main(){
 vec3 n=normalize(N);vec3 V=normalize(ojo-P);
 vec3 alb=color.rgb;float r=.85,m=0.;
 if(texturas==1){alb=pow(texture(t_alb,T).rgb,vec3(2.2));r=max(.12,texture(t_rgh,T).r);m=texture(t_mtl,T).r;
  if(length(G.xyz)>.1){vec3 t=normalize(G.xyz-n*dot(n,G.xyz));vec3 b=cross(n,t)*G.w;vec3 q=texture(t_nor,T).xyz*2.-1.;n=normalize(q.x*t+q.y*b+q.z*n);}}
 if(!gl_FrontFacing){n=-n; if(modo==0)alb*=.55;}
 if(modo==2){alb=vec3(.62);r=.8;m=0.;}
 if(modo==1){salida=vec4(n*.5+.5,1);return;}
 vec3 F0=mix(vec3(.04),alb,m);vec3 c=vec3(0);float som=sombra();
 vec3 D[3]=vec3[](normalize(vec3(-.55,.85,.75)),normalize(vec3(.95,.35,.45)),normalize(vec3(.1,.5,-1.)));
 vec3 E[3]=vec3[](vec3(2.55,2.45,2.3),vec3(.55,.62,.75),vec3(1.1,1.12,1.2));
 for(int i=0;i<3;i++){vec3 l=D[i];vec3 h=normalize(l+V);float nl=max(dot(n,l),0.),nv=max(dot(n,V),.02),nh=max(dot(n,h),0.);
  vec3 f=F0+(1.-F0)*pow(1.-max(dot(h,V),0.),5.);float k=(r+1.)*(r+1.)/8.;
  vec3 s=f*ggx(nh,r*r)*smith(nl,k)*smith(nv,k)/(4.*nv*max(nl,.02));
  c+=((1.-f)*(1.-m)*alb/3.1416+s)*E[i]*nl*(i==0?som:1.)*1.35;}
 vec3 cielo=mix(vec3(.30,.27,.25),vec3(.62,.67,.76),n.y*.5+.5);
 c+=alb*cielo*(1.-m*.6)*.62+F0*m*cielo*.9;
 c=c/(1.+c*.22); salida=vec4(pow(c,vec3(1./2.2)),color.a);}"""

VS_S = "#version 330\nuniform mat4 luz;in vec3 pos;void main(){gl_Position=luz*vec4(pos,1);}"
VS_L = "#version 330\nuniform mat4 mvp;in vec3 pos;void main(){gl_Position=mvp*vec4(pos,1);gl_Position.z-=.0004*gl_Position.w;}"
FS_L = "#version 330\nuniform vec4 color;out vec4 s;void main(){s=color;}"
VS_F = "#version 330\nout vec2 q;void main(){vec2 p=vec2((gl_VertexID<<1)&2,gl_VertexID&2);q=p;gl_Position=vec4(p*2.-1.,.9999,1);}"
FS_F = """#version 330
in vec2 q;out vec4 s;void main(){float d=length((q-vec2(.5,.55))*vec2(1.,.9));vec3 c=mix(vec3(.93,.93,.945),vec3(.70,.71,.75),smoothstep(.1,.85,d));s=vec4(c,1);}"""


def mirar(ojo, foco, arriba=(0, 1, 0)):
    f = np.subtract(foco, ojo)
    f = f / np.linalg.norm(f)
    s = np.cross(f, arriba)
    s = s / np.linalg.norm(s)
    u = np.cross(s, f)
    m = np.eye(4)
    m[0, :3], m[1, :3], m[2, :3] = s, u, -f
    m[:3, 3] = -m[:3, :3] @ np.asarray(ojo, float)
    return m


def perspectiva(fov, asp, a=.05, b=60.):
    t = 1 / math.tan(math.radians(fov) / 2)
    m = np.zeros((4, 4))
    m[0, 0], m[1, 1], m[2, 2], m[2, 3], m[3, 2] = t / asp, t, (a + b) / (a - b), 2 * a * b / (a - b), -1
    return m


def orto(r, a, b):
    m = np.eye(4)
    m[0, 0] = m[1, 1] = 1 / r
    m[2, 2], m[2, 3] = -2 / (b - a), -(b + a) / (b - a)
    return m


def normales(V, F):
    n = np.zeros_like(V, dtype=np.float64)
    c = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    for k in range(3):
        for a in range(3):
            n[:, a] += np.bincount(F[:, k], c[:, a], len(V))
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


class Dibujante:
    """Guarda objetos con nombre (maniquí, prenda, jaulas) y los dibuja."""

    def __init__(self, ctx):
        self.ctx = ctx
        self.pr = ctx.program(VS, FS)
        self.ps = ctx.program(VS_S, "#version 330\nvoid main(){}")
        self.pl = ctx.program(VS_L, FS_L)
        self.pf = ctx.program(VS_F, FS_F)
        self.fondo = ctx.vertex_array(self.pf, [])
        self.som = ctx.depth_texture((4096, 4096))
        self.som.compare_func = "<="
        self.fsom = ctx.framebuffer(depth_attachment=self.som)
        self.obj, self.tex = {}, {}
        for k, c in dict(alb=(190, 190, 195), nor=(128, 128, 255), rgh=(215,) * 3, mtl=(0,) * 3).items():
            self.textura(k, np.full((2, 2, 3), c, np.uint8))

    def textura(self, k, img):
        if k in self.tex:
            self.tex[k].release()
        img = np.ascontiguousarray(img[::-1])
        t = self.ctx.texture((img.shape[1], img.shape[0]), 3, img.tobytes(), alignment=1)
        t.build_mipmaps()
        t.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
        t.anisotropy = 8.
        self.tex[k] = t

    def malla(self, k, V, F, N=None, uv=None, tan=None, color=(.8, .8, .82, 1), texturas=False, lineas=False, tx=""):
        """tx: prefijo de las texturas de esta malla (cada prenda de un conjunto lleva las suyas)."""
        self.quitar(k)
        V = np.asarray(V, np.float32)
        F = np.asarray(F, np.int32)
        n = len(V)
        N = normales(V, F) if N is None else N
        uv = np.zeros((n, 2)) if uv is None else uv
        tan = np.zeros((n, 4)) if tan is None else tan
        b = self.ctx.buffer(np.hstack([V, N, uv, tan]).astype("f4").tobytes())
        ib = self.ctx.buffer(F.tobytes())
        pos = self.ctx.buffer(V.tobytes())
        e = np.unique(np.sort(np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1), axis=0) if lineas else np.zeros((1, 2), int)
        ie = self.ctx.buffer(e.astype(np.int32).tobytes())
        self.obj[k] = dict(
            va=self.ctx.vertex_array(self.pr, [(b, "3f 3f 2f 4f", "pos", "nor", "uv", "tan")], ib),
            vs=self.ctx.vertex_array(self.ps, [(pos, "3f", "pos")], ib),
            vl=self.ctx.vertex_array(self.pl, [(pos, "3f", "pos")], ie),
            bufs=(b, ib, pos, ie), color=color, texturas=texturas, lineas=lineas, tx=tx, datos=np.hstack([V, N, uv, tan]).astype("f4"))

    def mover(self, k, V, N, tan=None):
        """Cambia posiciones y normales de una malla ya cargada (animación)."""
        o = self.obj[k]
        d = o["datos"]
        d[:, :3], d[:, 3:6] = V, N
        if tan is not None:
            d[:, 8:11] = tan
        o["bufs"][0].write(d.tobytes())
        o["bufs"][2].write(d[:, :3].tobytes())

    def quitar(self, k):
        o = self.obj.pop(k, None)
        if o:
            for x in (o["va"], o["vs"], o["vl"], *o["bufs"]):
                x.release()

    def dibujar(self, fbo, tam, ojo, foco, fov=28, modo=0, visibles=None, ortografica=0.):
        c = self.ctx
        ks = [k for k in self.obj if visibles is None or k in visibles]
        solidos = [k for k in ks if self.obj[k]["color"][3] >= 1 and not self.obj[k]["lineas"]]
        a = np.min([self.obj[k]["datos"][:, :3].min(0) for k in solidos], 0) if solidos else np.full(3, -3.)
        b = np.max([self.obj[k]["datos"][:, :3].max(0) for k in solidos], 0) if solidos else np.full(3, 3.)
        cen, ra = (a + b) / 2, max(float(np.linalg.norm(b - a)) / 2, 1.)
        d = np.array([-.55, .85, .75])
        luz = orto(ra * 1.02, .1, 2 * ra + 2) @ mirar(cen + d / np.linalg.norm(d) * (ra + 1), cen)
        c.enable(moderngl.DEPTH_TEST)
        c.disable(moderngl.BLEND | moderngl.CULL_FACE)
        self.fsom.use()
        self.fsom.clear(depth=1.)
        self.ps["luz"].write(luz.T.astype("f4").tobytes())
        for k in solidos:
            self.obj[k]["vs"].render()
        fbo.use()
        c.viewport = (0, 0, *tam)
        fbo.clear(.9, .9, .92, 1, depth=1.)
        c.disable(moderngl.DEPTH_TEST)
        self.fondo.render(vertices=3)
        c.enable(moderngl.DEPTH_TEST)
        asp = tam[0] / max(tam[1], 1)
        P = perspectiva(fov, asp)
        if ortografica:
            P = orto(ortografica, -30, 30)
            P[0, 0] /= asp
        mvp = P @ mirar(ojo, foco)
        self.pr["mvp"].write(mvp.T.astype("f4").tobytes())
        self.pr["luz"].write(luz.T.astype("f4").tobytes())
        self.pr["ojo"] = tuple(map(float, ojo))
        self.pr["modo"] = modo
        self.som.use(5)
        self.pr["t_som"] = 5
        for k in solidos:
            o = self.obj[k]
            self.pr["color"] = o["color"]
            self.pr["texturas"] = int(o["texturas"])
            for i, q in enumerate(("alb", "nor", "rgh", "mtl")):
                self.tex[o["tx"] + q if o["texturas"] else q].use(i)
                self.pr["t_" + q] = i
            o["va"].render()
        self.pl["mvp"].write(mvp.T.astype("f4").tobytes())
        c.enable(moderngl.BLEND)
        for k in ks:
            o = self.obj[k]
            if o["lineas"]:
                self.pl["color"] = o["color"]
                o["vl"].render(moderngl.LINES)
        c.disable(moderngl.BLEND)


class Camara:
    """Fotografía fuera de pantalla con suavizado 4x."""

    def __init__(self):
        self.ctx = moderngl.create_standalone_context(require=330)
        self.d = Dibujante(self.ctx)
        self.f = {}

    def foto(self, w, h, giro=0., alto=8., dist=9., foco=(0, 0, 0), **kw):
        if (w, h) not in self.f:
            ms = self.ctx.framebuffer([self.ctx.renderbuffer((w, h), 3, samples=4)], self.ctx.depth_renderbuffer((w, h), samples=4))
            self.f[w, h] = ms, self.ctx.framebuffer([self.ctx.renderbuffer((w, h), 3)])
        ms, fin = self.f[w, h]
        a, b = math.radians(giro), math.radians(alto)
        ojo = np.array(foco) + dist * np.array([math.sin(a) * math.cos(b), math.sin(b), math.cos(a) * math.cos(b)])
        self.d.dibujar(ms, (w, h), ojo, foco, **kw)
        self.ctx.copy_framebuffer(fin, ms)
        return np.frombuffer(fin.read(components=3, alignment=1), np.uint8).reshape(h, w, 3)[::-1]

    def oclusion(self, V, F, N, X=None, n=110, alcance=.55, res=768):
        """Fracción de cielo visible en cada punto X (0..1), por mapas de profundidad desde n direcciones."""
        X = V if X is None else X
        c, tex = self.ctx, self.ctx.depth_texture((res, res))
        fb = c.framebuffer(depth_attachment=tex)
        pos, ib = c.buffer(np.asarray(V, "f4").tobytes()), c.buffer(np.asarray(F, "i4").tobytes())
        va = c.vertex_array(self.d.ps, [(pos, "3f", "pos")], ib)
        cen = (V.min(0) + V.max(0)) / 2
        r = np.linalg.norm(V - cen, axis=1).max() * 1.02
        ac, tot = np.zeros(len(X)), np.zeros(len(X))
        c.enable(moderngl.DEPTH_TEST)
        fb.use()
        c.viewport = (0, 0, res, res)
        H = np.c_[X, np.ones(len(X))]
        for i in range(n):
            z = 1 - 2 * (i + .5) / n
            a = i * 2.399963
            d = np.array([math.cos(a) * math.sqrt(1 - z * z), z, math.sin(a) * math.sqrt(1 - z * z)])
            co = N @ d
            m = orto(r, .1, 2 * r + 1.) @ mirar(cen + d * (r + .5), cen, (0, 1, 0) if abs(d[1]) < .95 else (1, 0, 0))
            fb.clear(depth=1.)
            self.d.ps["luz"].write(m.T.astype("f4").tobytes())
            va.render()
            D = np.frombuffer(tex.read(), "f4").reshape(res, res)
            q = H @ m.T
            u = np.clip(((q[:, :2] * .5 + .5) * res).astype(int), 0, res - 1)
            dz = (q[:, 2] * .5 + .5 - D[u[:, 1], u[:, 0]]) * (2 * r + .9)
            tapado = np.where((dz > .012) & (dz < alcance), 1 - dz / alcance * .6, 0)
            w = np.maximum(co, 0)
            ac += w * (1 - tapado)
            tot += w
        for o in (va, pos, ib, fb, tex):
            o.release()
        return ac / np.maximum(tot, 1e-9)
