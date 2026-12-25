# Robloxropa

Programa propio (Python, sin Blender) para crear **ropa 3D en capas** y **accesorios rígidos** para Roblox. Lo maneja una IA (Claude, ChatGPT/Codex o cualquier cliente MCP) desde el mismo ordenador; la persona solo mira una ventana en vivo.

- Patrones cosidos → simulación de tela sobre el maniquí oficial → malla cerrada de menos de 4,000 triángulos con forro → texturas (color, normales, rugosidad, metal) → jaulas → FBX.
- Prendas: camiseta, camisa, suéter, sudadera, chaqueta (cerrada o abierta), vestido, pantalón, short, falda.
- Rígidos: gorro, gorra, pescador, mochila, riñonera, cadena, gafas, bufanda y «libre» (por piezas).

## Instalar (Windows)

```powershell
python instalar.py
```

Crea el entorno en `~/.robloxropa`, descarga las plantillas oficiales de Roblox, registra el servidor MCP `robloxropa` en Claude Code y en Codex/ChatGPT, y pone un acceso directo en el escritorio. Después hay que reiniciar la sesión de la IA.

Otros clientes MCP (stdio): `~/.robloxropa/venv/Scripts/python.exe <carpeta>/iniciar_mcp.py`. Sin MCP: `python -m ropa ayuda`.

## Ventana

Arrastra para girar, rueda para acercar. Abajo hay una pestaña por conjunto guardado (también con las teclas ← → o 1, 2, 3) y los botones de animación. Si cambia la ropa o el avatar, la pestaña se vuelve a vestir sola. Desde consola: `python -m ropa pestana "Título" Pantalon Chaqueta`.

## Usar

Pídele a la IA una prenda. Las terminadas quedan en `prendas/<nombre>/` (FBX, PNG, capturas y validación). Esa carpeta, las plantillas y las claves no se suben al repositorio.

Pruebas: `python -m unittest discover tests` con el Python del entorno.
