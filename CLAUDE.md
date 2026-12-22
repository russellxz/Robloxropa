Quiero que crees desde cero tu propio programa para hacer ropa 3D en capas (layered clothing) para Roblox, sin depender de Blender. El programa es para que lo uses TÚ a través de MCP; yo solo quiero una ventana para verte modelar en tiempo real. La ropa es para subirla y venderla en el Marketplace.

REPOSITORIO
- Trabaja en https://github.com/russellxz/Robloxropa.git (rama main, solo tiene un README).
- Si esta carpeta no es un clon, conéctala al repositorio sin borrar nada de lo que ya tenga.
- Guarda el código con commits y push a medida que avances.
- El repositorio puede estar público: no subas las prendas terminadas, las plantillas de Roblox ni claves. Ponlas en .gitignore.

ANTES DE PROGRAMAR
1. Revisa mi sistema operativo, si tengo Python, Git y Roblox Studio, y mi tarjeta gráfica.
2. Comprueba que puedes hacer push al repositorio.
3. Lee la documentación oficial actual de Roblox y no te fíes de tu memoria:
   - https://create.roblox.com/docs/en-us/avatar/layered-accessories/specifications.md
   - https://create.roblox.com/docs/en-us/avatar/layered-accessories/export.md
   - https://create.roblox.com/docs/en-us/avatar/layered-accessories/caging-best-practices.md
   - https://create.roblox.com/docs/en-us/avatar/layered-accessories/project-files.md
   - https://create.roblox.com/docs/en-us/avatar/rigid-accessories/specifications.md
   - https://create.roblox.com/docs/en-us/marketplace/marketplace-policy.md
4. Descarga las plantillas oficiales (estos enlaces ya se comprobaron):
   - https://prod.docsiteassets.roblox.com/assets/modeling/meshes/reference-files/Clothing_Cage_Templates.zip
   - https://prod.docsiteassets.roblox.com/assets/art/reference-files/ClassicMannequin_With-Cages.fbx
5. Explícame el plan en pocas líneas y empieza.

EL PROGRAMA (en Python)
- Motor 3D: crea camisetas, camisas, suéteres, chaquetas, pantalones, shorts, vestidos, faldas y accesorios rígidos.
- Tela: nada de ropa lisa. Simula la caída sobre el maniquí para que salgan pliegues y arrugas creíbles. Los pliegues grandes van en la malla y las arrugas finas en el mapa de normales. Incluye costuras, dobladillos, cuellos, bolsillos, cierres y texturas de tela. El estilo debe ser ropa de moda.
- Servidor MCP: herramientas para crear, modificar, simular, texturizar, validar y exportar prendas, y para sacar capturas, así tú mismo revisas cómo van quedando desde varios ángulos.
- Ventana para mí: muestra la prenda en tiempo real mientras trabajas. Solo necesito ver, minimizar, cambiar el tamaño y cerrar, sin menús ni herramientas de edición.
- Exportador: FBX con la prenda, el esqueleto R15, los pesos y las jaulas, más las texturas. Guarda todo en la carpeta robloxropa de mi escritorio, con una subcarpeta por prenda.

REGLAS DE ROBLOX QUE EL PROGRAMA DEBE VALIDAR ANTES DE EXPORTAR
- Una sola malla de hasta 4,000 triángulos, cerrada y sin huecos.
- Tamaño máximo de 8x8x8 studs y texturas de hasta 2048x2048.
- Máximo 4 huesos por vértice.
- Jaulas con el nombre de la prenda más _InnerCage y _OuterCage. Parte de las plantillas oficiales, no borres vértices ni UV, y ajusta solo la exterior para que cubra la prenda.
- Los accesorios rígidos no llevan jaulas y tienen sus propias especificaciones.
- Si la documentación actual dice otra cosa, manda la documentación.

INSTALACIÓN
- Encárgate tú de instalar todo lo necesario y de registrar el servidor MCP en Claude Code. Si hay que reiniciar la sesión para que aparezca, dímelo y deja en el repositorio un archivo CLAUDE.md con el estado del proyecto y cómo continuar.
- Deja un acceso rápido en mi escritorio para abrir la ventana.

PRUEBA FINAL
- Haz una primera prenda completa, por ejemplo una chaqueta o sudadera con arrugas, expórtala y enséñame capturas de frente, espalda y lados.
- Guíame para importarla y probarla en Roblox Studio con mi cuenta. No la des por buena hasta probarla ahí.
- Los diseños deben ser originales, sin marcas, logos ni copias de otras prendas.
- Háblame siempre en español y dime con claridad qué funciona, qué no y qué falta probar.


---

# ESTADO DEL PROYECTO (22 de diciembre de 2026)

Añadido por la IA; lo de arriba son las instrucciones originales. Además: el MCP es **local**, también lo usa ChatGPT/Codex, y no se usan agentes sin permiso.

## Hecho y comprobado en este equipo
- Las 9 prendas y los 8 accesorios rígidos se generan; las prendas pasan el validador propio.
- FBX: se escribe y se relee (17 huesos, pesos completos, jaulas idénticas a la plantilla en caras y UV, 4 texturas incrustadas).
- Servidor MCP probado con un cliente real; `claude mcp list` lo da por conectado. En Codex está en `~/.codex/config.toml` (copia previa: `config.toml.copia-robloxropa`), sin probar todavía dentro de ChatGPT.
- Ventana en vivo y acceso directo «Robloxropa».
- Primera prenda: `prendas/ChaquetaOcaso` (solo en el equipo, no en Git).

## Falta
1. **Importar la chaqueta en Roblox Studio** y pasar el Accessory Fitting Tool. Hasta entonces nada está confirmado por Roblox.
2. Con el Accessory en Workspace, usar el MCP de Roblox Studio: habilidad `rbx-ugc-validation` (`ValidateUGCAccessoryAsync`) y corregir aquí lo que salga.
3. Probar un accesorio rígido en Studio.

## Puntos débiles conocidos
- La jaula exterior deja fuera entre el 5% y el 20% de los vértices (Roblox rechaza desde 65%) y añade algunos cruces en las axilas.
- La malla tiene entre 0% y 10% de caras que se atraviesan (forro y pliegues); Roblox no publica el límite.
- La cabeza del maniquí tapa el escote de los cuellos redondos.

## Mapa del código (`ropa/`)
cuerpo (maniquí, huesos, campo de distancias) · malla y prendas (patrones) · tipos (valores de partida) · simul (tela XPBD) · solido (malla cerrada, forro, UV, pesos) · geom · telas y textura (horneado) · extras (tirador, cordones) · rigido (accesorios) · jaula · valida · exporta y fbx · gl (dibujo) · ventana y enlace (vista en vivo, 127.0.0.1:47853) · motor (sesión de trabajo) · guia (texto de `ayuda`) · servidor (MCP).

Entorno: `~/.robloxropa/venv` (fuera de OneDrive). Reinstalar: `python instalar.py`. Pruebas: `python -m unittest discover tests`.
