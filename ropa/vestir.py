"""Lo lanza la ventana: viste los conjuntos guardados sobre el avatar de la persona, uno a uno."""
import sys

from .motor import Taller

if __name__ == "__main__":
    T = Taller(ventana=False)
    T.rehacer_conjuntos(primero=sys.argv[1] if len(sys.argv) > 1 else None)
    from . import conjuntos
    sys.exit(1 if conjuntos.pendientes() else 0)
