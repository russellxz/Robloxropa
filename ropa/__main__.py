"""Uso sin MCP:  python -m ropa crear Nombre sudadera '{"holgura":0.2}'
python -m ropa conjunto Interior Exterior
python -m ropa pestana "Título" Interior Exterior   (la añade a la ventana) · python -m ropa pestanas (rehace las que hayan cambiado)
python -m ropa coleccion archivo.json   (abre otra ventana con los conjuntos de ese archivo, uno por pestaña)
(también modificar, capturar, validar, exportar, lista, ayuda)"""
import json
import sys


def main(a):
    if not a or a[0] == "ayuda":
        from .guia import tema
        print(__doc__, tema(a[1] if len(a) > 1 else "general"), sep="\n\n")
        return
    from PIL import Image
    import numpy as np
    from .motor import Fallo, Taller
    if a[0] == "coleccion":
        from . import conjuntos, ventana
        if len(a) < 2:
            sys.exit("Indica el archivo de la colección")
        conjuntos.usar(a[1])
        if not conjuntos.leer():
            sys.exit("No se pudo leer la colección")
        ventana.main(a[1])
        return
    T = Taller()
    try:
        js = lambda i: json.loads(a[i]) if len(a) > i else {}
        ver = True
        if a[0] == "conjunto":
            T.conjunto(a[1:])
            T.enlace.enviar(dict(que="mostrar"))
            if not T.enlace.esperar():
                raise Fallo("No se pudo enviar el conjunto a la ventana")
            return
        if a[0] == "pestana":
            T.guardar_conjunto(a[1], a[2:])
            T.enlace.esperar()
            return
        if a[0] == "pestanas":
            print("Rehechas:", ", ".join(T.rehacer_conjuntos("todas" in a[1:])) or "ninguna, estaban al día")
            return
        if a[0] == "crear":
            print(T.crear(a[1], a[2], js(3))[1])
        elif a[0] == "modificar":
            print(T.modificar(a[1], js(2))[1])
        elif a[0] == "capturar":
            T.abrir(a[1])
        else:
            ver = False
            print(json.dumps({"validar": lambda: T.abrir(a[1]).validar(), "exportar": lambda: T.exportar(a[1]), "lista": T.lista}[a[0]](), ensure_ascii=False, indent=1))
        if ver:
            f = T.abrir(a[1]).carpeta / "captura.png"
            Image.fromarray(np.hstack(T.captura(a[1], ("tres_cuartos", "frente", "izquierda", "espalda")))).save(f)
            print("Imagen:", f)
    except (Fallo, KeyError, IndexError, json.JSONDecodeError) as e:
        sys.exit(f"Error: {e}")


if __name__ == "__main__":
    if sys.stdout is not None:
        sys.stdout.reconfigure(encoding="utf8")
    main(sys.argv[1:])
