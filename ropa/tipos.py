"""Valores de partida de cada tipo de prenda.  Todo se puede cambiar desde el MCP."""
import copy

_SUP = dict(holgura=.10, holgura_bajo=.10, columnas=18, filas_sisa=8, filas_cuerpo=8, puno_bajo=0., ajuste_bajo=.03,
            bajo=-.12, hombro=.04, cuello_ancho=.03, cierre="ninguno", separacion=.032, escote_delante=.20, escote_detras=.06,
            escote_pico=False, largo_extra=.05, ancho_extra=.02, manga=1., puno_manga=0., filas_manga=12, holgura_manga=.05,
            holgura_puno=.03, ajuste_puno=.0, globo=0., manga_extra=.12, cuello="redondo", cuello_alto=.07, vuelo=0.,
            rigidez=.5, grosor=.03)
_PAN = dict(holgura=.06, holgura_bajo=.05, columnas=18, filas_cadera=6, filas_pierna=12, tiro_extra=0., cintura=.26,
            pretina=.10, ajuste_cintura=.03, puno_pierna=0., ajuste_puno=.0, largo_y=-2.02, globo=0., largo_extra=.10,
            ancho_extra=.02, separacion=.032, rigidez=.55, grosor=.03)
_FAL = dict(holgura=.05, vuelo=.35, columnas=24, filas=11, cintura=.26, pretina=.09, ajuste_cintura=.03, largo_y=-.85,
            pliegues=.03, largo_extra=.02, ancho_extra=.04, separacion=.035, rigidez=.35, grosor=.03)

TIPOS = {
    "camiseta": dict(base="superior", categoria="TShirt", **{**_SUP, "manga": .42, "filas_manga": 6, "holgura_puno": .10,
                     "holgura_manga": .08, "manga_extra": .05, "rigidez": .4, "filas_cuerpo": 9, "columnas": 20, "escote_delante": .33, "cuello_ancho": .05}),
    "camisa": dict(base="superior", categoria="Shirt", **{**_SUP, "cuello": "camisa", "cuello_alto": .10, "cierre": "botones",
                   "puno_manga": .12, "ajuste_puno": .015, "rigidez": .38, "escote_delante": .16, "manga_extra": .14}),
    "sueter": dict(base="superior", categoria="Sweater", **{**_SUP, "puno_bajo": .15, "puno_manga": .13, "holgura": .13,
                   "holgura_bajo": .16, "manga_extra": .18, "largo_extra": .12, "rigidez": .6, "cuello_alto": .09, "holgura_manga": .08, "globo": .03, "escote_delante": .33, "cuello_ancho": .05}),
    "sudadera": dict(base="superior", categoria="Sweater", **{**_SUP, "puno_bajo": .15, "puno_manga": .13, "holgura": .15,
                     "holgura_bajo": .17, "manga_extra": .18, "largo_extra": .14, "rigidez": .62, "cuello": "capucha",
                     "holgura_manga": .06, "globo": .02, "hombro": .09, "escote_delante": .22}),
    "chaqueta": dict(base="superior", categoria="Jacket", **{**_SUP, "puno_bajo": .15, "puno_manga": .13, "holgura": .16,
                     "holgura_bajo": .19, "manga_extra": .16, "largo_extra": .13, "rigidez": .6, "cuello": "alto", "cuello_alto": .17,
                     "cierre": "cremallera", "holgura_manga": .06, "globo": .02, "hombro": .08, "escote_delante": .16, "separacion": .04}),
    "vestido": dict(base="superior", categoria="DressSkirt", **{**_SUP, "bajo": -.95, "vuelo": .45, "filas_cuerpo": 15, "manga": .3,
                    "filas_manga": 4, "holgura": .05, "holgura_bajo": .05, "columnas": 22, "manga_extra": .04, "rigidez": .32,
                    "holgura_puno": .10, "holgura_manga": .06, "largo_extra": .03, "escote_delante": .38, "cuello_ancho": .07}),
    "pantalon": dict(base="pantalon", categoria="Pants", **_PAN),
    "short": dict(base="pantalon", categoria="Shorts", **{**_PAN, "largo_y": -1.05, "filas_pierna": 7, "holgura": .08, "holgura_bajo": .14,
                  "largo_extra": .06, "columnas": 22}),
    "falda": dict(base="falda", categoria="DressSkirt", **_FAL),
}


def partida(tipo):
    if tipo not in TIPOS:
        raise ValueError(f"Tipo desconocido: {tipo}. Hay: {', '.join(TIPOS)}")
    return copy.deepcopy(TIPOS[tipo])
