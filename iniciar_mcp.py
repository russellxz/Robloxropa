"""Punto de entrada del servidor MCP: funciona desde cualquier carpeta."""
import os
import sys

RAIZ = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, RAIZ)
os.chdir(RAIZ)

if __name__ == "__main__":
    from ropa.servidor import main
    main()
