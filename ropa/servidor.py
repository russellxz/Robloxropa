"""Servidor MCP local (stdio).  Lo arranca Claude Code, Codex/ChatGPT o cualquier cliente MCP:  python -m ropa.servidor"""
import asyncio
import json
from concurrent.futures import ThreadPoolExecutor

from mcp.server.mcpserver import Context, Image, MCPServer
from mcp.server.mcpserver.exceptions import ToolError

mcp = MCPServer("robloxropa", instructions=(
    "Programa local para diseñar ropa 3D en capas y accesorios rígidos para Roblox. Llama primero a `ayuda`. "
    "Crea con `crear_prenda`, mira siempre las imágenes que devuelve, corrige con `modificar_prenda`, revisa de cerca con `capturar`, "
    "y termina con `validar` y `exportar`. Diseños originales, sin marcas ni logotipos. La persona ve el modelado en una ventana aparte."))
_hilo = ThreadPoolExecutor(1)                          # OpenGL y la simulación viven siempre en el mismo hilo
_taller = None


def taller():
    global _taller
    if _taller is None:
        from .motor import Taller                      # carga pesada: se deja para el primer uso
        _taller = Taller()
    return _taller


def jpg(a):
    from .motor import jpg as f
    return f(a)


async def _hacer(ctx, f):
    """Ejecuta f(taller) en el hilo del motor y va informando del progreso."""
    bucle, avisos = asyncio.get_running_loop(), asyncio.Queue()

    def trabajo():
        T = taller()
        T.progreso = lambda t: t and bucle.call_soon_threadsafe(avisos.put_nowait, t)
        return f(T)
    fut = bucle.run_in_executor(_hilo, trabajo)
    n, antes = 0, None
    while not fut.done() or not avisos.empty():
        try:
            t = await asyncio.wait_for(avisos.get(), .25)
        except asyncio.TimeoutError:
            continue
        if t != antes:
            antes, n = t, n + 1
            try:
                await ctx.report_progress(n, None, t)
            except Exception:
                pass
    try:
        return await fut
    except Exception as e:                             # la IA necesita leer qué ha fallado para corregirlo
        raise ToolError(str(e) if isinstance(e, ValueError) else f"{type(e).__name__}: {e}") from e


def _tira(fs):
    import numpy as np
    m = (len(fs) + 1) // 2 if len(fs) > 4 else len(fs)
    fs = list(fs) + [np.full_like(fs[0], 235)] * (-len(fs) % m)
    return Image(data=jpg(np.vstack([np.hstack(fs[i:i + m]) for i in range(0, len(fs), m)])), format="jpeg")


def _resumen(P, t):
    S = P.S
    return json.dumps(dict(nombre=P.nombre, tipo=P.d["tipo"], triangulos=len(S.F), segundos=t, medidas=[round(float(v), 2) for v in S.V.max(0) - S.V.min(0)],
                           siguiente="Mira la imagen. Corrige con modificar_prenda o sigue con capturar, validar y exportar."), ensure_ascii=False)


VISTAS4 = ("tres_cuartos", "frente", "izquierda", "espalda")


@mcp.tool()
async def ayuda(tema: str = "general") -> str:
    """Guía de diseño y opciones. Temas: general, superior, pantalon, falda, texturas, rigidos, exportar."""
    from . import guia
    return await asyncio.get_running_loop().run_in_executor(_hilo, guia.tema, tema)


@mcp.tool()
async def crear_prenda(ctx: Context, nombre: str, tipo: str, cambios: dict | None = None, reemplazar: bool = False) -> list:
    """Crea una prenda completa (patrón, simulación de la tela, malla cerrada y texturas) y devuelve una imagen con cuatro vistas. Tarda unos 25 s.

    nombre: letras, números y _ (será el nombre en Roblox).
    tipo: camiseta, camisa, sueter, sudadera, chaqueta, vestido, pantalon, short, falda; o rígidos: gorro, gorra, pescador, mochila, rinonera, cadena, gafas, bufanda, libre.
    cambios: opciones que se apartan de las de partida (ver `ayuda`), p. ej. {"colores": {"base": "#344"}, "holgura": 0.2}."""
    def f(T):
        P, t = T.crear(nombre, tipo, cambios, reemplazar)
        return [_resumen(P, t), _tira(T.captura(nombre, VISTAS4))]
    return await _hacer(ctx, f)


@mcp.tool()
async def modificar_prenda(ctx: Context, nombre: str, cambios: dict) -> list:
    """Cambia opciones de una prenda y rehace solo lo necesario (colores y tela: solo texturas; medidas: patrón y simulación). Devuelve cuatro vistas."""
    def f(T):
        P, t = T.modificar(nombre, cambios)
        return [_resumen(P, t) if t else "Nada que cambiar: esos valores ya estaban puestos.", _tira(T.captura(nombre, VISTAS4))]
    return await _hacer(ctx, f)


@mcp.tool()
async def simular(ctx: Context, nombre: str, semilla: int | None = None, segundos: float | None = None, rigidez: float | None = None) -> list:
    """Vuelve a dejar caer la tela sobre el maniquí. Otra semilla da otros pliegues; más segundos, tela más asentada; menos rigidez, más arrugas."""
    c = {k: v for k, v in dict(semilla=semilla, segundos=segundos, rigidez=rigidez).items() if v is not None}

    def f(T):
        c_ = c or {"semilla": int(T.abrir(nombre).d["semilla"]) + 1}
        P, t = T.modificar(nombre, c_)
        return [_resumen(P, t), _tira(T.captura(nombre, VISTAS4))]
    return await _hacer(ctx, f)


@mcp.tool()
async def texturizar(ctx: Context, nombre: str, cambios: dict | None = None) -> list:
    """Cambia tela, colores, estampados, bolsillos o gráficos y devuelve la prenda y su hoja de texturas (color, normales, rugosidad, metal)."""
    def f(T):
        from .motor import SOLO_TEXTURA, Fallo
        P = T.abrir(nombre)
        mal = set(cambios or {}) - SOLO_TEXTURA
        if mal and not P.rigida:
            raise Fallo(f"No son opciones de textura: {', '.join(sorted(mal))}. Usa modificar_prenda")
        P, t = T.modificar(nombre, cambios or {})
        return [_resumen(P, t), _tira(T.captura(nombre, VISTAS4)), Image(data=jpg(T.hoja_texturas(nombre)), format="jpeg")]
    return await _hacer(ctx, f)


@mcp.tool()
async def capturar(ctx: Context, nombre: str, vistas: list[str] | None = None, modo: str = "textura", acercar: float = 1.0, altura: float | None = None,
                   jaula: bool = False, maniqui: bool = True, pose: str | None = None,
                   sobre: str = "avatar") -> list:
    """Fotografía la prenda desde varios ángulos.

    vistas: frente, espalda, izquierda, derecha, tres_cuartos, tres_cuartos_atras, arriba, abajo, o "giro,altura" en grados (hasta 8).
    modo: textura, arcilla (solo volumen), malla (triángulos), normales. acercar: 2 = primer plano. altura: Y a la que apunta la cámara.
    jaula: dibuja encima la jaula exterior. maniqui: false para ver solo la prenda (interior incluido).
    pose: brazos_arriba, brazos_en_cruz, correr, sentado; dobla la ropa como al animar el avatar (piel rosa: lo que asome es un fallo).
    sobre: avatar (el de la persona, si se guardaron sus medidas) o clasico (maniquí oficial de Roblox)."""
    v = (vistas or ["frente", "espalda", "izquierda", "derecha"])[:8]
    return await _hacer(ctx, lambda T: [_tira(T.captura(nombre, v, modo, acercar, altura, jaula, maniqui, pose=pose, sobre=sobre))])


@mcp.tool()
async def validar(ctx: Context, nombre: str) -> str:
    """Comprueba las reglas de Roblox (triángulos, malla cerrada, tamaño, huesos, jaulas, UV, texturas) sin exportar."""
    return await _hacer(ctx, lambda T: json.dumps(T.abrir(nombre).validar(), ensure_ascii=False, indent=1))


@mcp.tool()
async def exportar(ctx: Context, nombre: str) -> str:
    """Valida y, si no hay errores, escribe el FBX (malla, esqueleto R15, pesos, jaulas y texturas), los PNG y las capturas en prendas/<nombre>/."""
    def f(T):
        I, o = T.exportar(nombre)
        av = [r for r in I["reglas"] if r["estado"] != "ok"]
        if o is None:
            return json.dumps(dict(exportada=False, motivo="No pasa la validación", reglas=av), ensure_ascii=False, indent=1)
        return json.dumps(dict(exportada=True, **o, avisos=av, falta="Probarla en Roblox Studio (ayuda tema=exportar)"), ensure_ascii=False, indent=1)
    return await _hacer(ctx, f)


@mcp.tool()
async def listar_prendas(ctx: Context) -> str:
    """Prendas guardadas, su tipo y si ya se exportaron."""
    return await _hacer(ctx, lambda T: json.dumps(T.lista(), ensure_ascii=False))


@mcp.tool()
async def ver_diseno(ctx: Context, nombre: str | None = None, tipo: str | None = None) -> str:
    """Todas las opciones de una prenda guardada (nombre) o los valores de partida de un tipo (tipo)."""
    def f(T):
        from .motor import OPCIONALES, PRENDAS, Fallo, especificacion
        if nombre:
            T.nombre(nombre)
            r = PRENDAS / nombre / "diseño.json"
            if not r.exists():
                raise Fallo(f"No existe «{nombre}»")
            d = json.loads(r.read_text(encoding="utf8"))
        elif tipo:
            d = especificacion(tipo)
        else:
            raise Fallo("Indica nombre o tipo")
        return json.dumps(dict(diseno=d, opcionales={} if d["base"] == "rigido" else {k: v for k, v in OPCIONALES.items() if k not in d}), ensure_ascii=False)
    return await _hacer(ctx, f)


@mcp.tool()
async def abrir_ventana(ctx: Context, nombre: str | None = None, prendas: list[str] | None = None) -> str:
    """Abre la ventana con una prenda (nombre) o con un conjunto (prendas, de dentro afuera)."""
    def f(T):
        T.enlace.cerrada = False
        T.enlace.enviar(dict(que="mostrar"))
        if prendas is not None:
            T.conjunto(prendas)
        elif nombre:
            P = T.abrir(nombre)
            P.mostrar(f"{len(P.S.F)} triángulos")
        return "Ventana abierta"
    return await _hacer(ctx, f)


@mcp.tool()
async def guardar_conjunto(ctx: Context, titulo: str, prendas: list[str]) -> str:
    """Guarda un conjunto (prendas de dentro afuera, p. ej. ["PantalonX", "ChaquetaX"]) como pestaña de la ventana, para que la persona cambie de diseño y lo pruebe con las animaciones."""
    def f(T):
        T.guardar_conjunto(titulo, prendas)
        from . import conjuntos
        return "Pestañas de la ventana: " + ", ".join(conjuntos.leer())
    return await _hacer(ctx, f)


def main():
    mcp.run("stdio")


if __name__ == "__main__":
    main()
