"""Uso sin MCP:  python -m ropa crear Nombre sudadera '{"holgura":0.2}'
python -m ropa conjunto Interior Exterior  (también modificar, capturar, validar, exportar, lista, ayuda)
python -m ropa coleccion archivo.json  (objeto con un nombre por lista de prendas, de dentro afuera)"""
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
        from .ventana import main as mostrar
        try:
            with open(a[1], encoding="utf-8-sig") as f:
                conjuntos = json.load(f)
            mostrar(conjuntos)
        except (Fallo, IndexError, OSError, json.JSONDecodeError) as e:
            sys.exit(f"No se pudo abrir la colección. {e}")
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
