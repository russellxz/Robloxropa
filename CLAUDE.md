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

# ESTADO DEL PROYECTO (25 de diciembre de 2026)

Añadido por la IA; lo de arriba son las instrucciones originales. Además: el MCP es **local**, también lo usa ChatGPT/Codex, y no se usan agentes sin permiso.

## Tres conjuntos Santo Vice (25 dic 2026) — LO ACTUAL
- Pedido de la persona: Fuego, Varsity y Ocaso (chaqueta y pantalón cada uno), iguales a sus fotos y **con sus logotipos** (Santo Vice y Vice Club son suyos), una pestaña por conjunto en la ventana y copias de su avatar en el mapa de prueba con la ropa puesta. Autorizó importar en privado para probar; publicar, vender y gastar Robux lo hace la persona.
- **Cada prenda tiene dos versiones**: la de tienda (`ajuste: "plantilla"`: FuegoChaqueta, FuegoPantalon, VarsityChaqueta, VarsityPantalon, Ocaso2Chaqueta, Ocaso2Pantalon) y la R15 (`ajuste: "avatar"`: `<Fuego|Varsity|Ocaso><Chaqueta|Pantalon>R15`), con los dibujos colocados para su cuerpo. La R15 es la que enseñan la ventana y las copias de su avatar. OcasoChaqueta y OcasoPantalon (sin el 2) son de ChatGPT.
- **Comprobado en Studio el 25 dic**: las 12 pasan `ValidateUGCAccessoryAsync`. Las R15 se vieron sobre su avatar y las de tienda sobre un cuerpo bloque y uno delgado, en Play, con las animaciones oficiales (caminar, correr, saltar, saludar, bailar, sentarse). Hombros enteros y logotipos legibles. El botón «Ponerme este conjunto» viste al jugador.
- Lo que arregló los hombros: `hombro_movil` (`ropa/hombro.py`, pesos calculados con once posturas). Lo que arregló el logotipo de la espalda: `espalda_lisa` más `calibra.relieve` (la jaula de su cuerpo hace dos pliegues en la espalda) y el renglón «NIGHT CLUB» condensado en `referencias/espalda*_r15.png`.
- Escena: `studio/probar_conjuntos.lua`. En edición las prendas de `PruebaRopa.Prendas` van **sin anclar** (el validador rechaza las ancladas); el guion las ancla en Play, porque si no caen al vacío.
- Si una prenda sale gris en Studio, puede ser una imagen que Roblox aceptó pero no sirve: volver a subir el mismo archivo no cambia nada (reutiliza la imagen). Hay que cambiar un píxel y subirlo otra vez.
- Puntos débiles: chaquetas cortas, así que al inclinarse asoma cintura por detrás; costura de la sisa algo angulosa con el brazo en alto; al bailar la punta del codo toca el costado; FuegoPantalon tiene 20.7% de caras que se atraviesan; la jaula deja fuera entre el 10% y el 15% de los vértices.
- Riesgo de moderación: las tres rayas blancas paralelas de las mangas de Fuego recuerdan a Adidas, y «Night Club» puede llamar la atención.
- Falta: que la persona lo vea, guarde el mapa y publique (lista en `prendas/PUBLICAR_Santo_Vice.md`, fuera de Git).

## Hecho y comprobado en su equipo
- Las 9 prendas y los 8 accesorios rígidos se generan; las prendas pasan el validador propio.
- FBX: se escribe y se relee (17 huesos, pesos completos, jaulas idénticas a la plantilla en caras y UV, 4 texturas incrustadas).
- Servidor MCP probado con un cliente real; `claude mcp list` lo da por conectado. En Codex está en `~/.codex/config.toml` (copia previa: `config.toml.copia-robloxropa`), sin probar todavía dentro de ChatGPT.
- Ventana en vivo y acceso directo «Robloxropa».
- Primera prenda: `prendas/ChaquetaOcaso` (solo en el equipo, no en Git).

## Probado en Roblox Studio (22 dic 2026)
- La primera versión de ChaquetaOcaso se subió como modelo de prueba (sin ponerla a la venta): llegan bien tamaño, huesos, 4 mapas y las dos jaulas (WrapLayer), y `ValidateUGCAccessoryAsync` da **PASSED**.
- Se adapta a cuerpos bloque, clásicos y al avatar grande (R15) de la persona.
- Fallo encontrado y corregido: los pesos se calculaban por posición y el costado se iba con el brazo. Ahora salen de las costuras (`solido.hasta_sisa`). El reparto nuevo se comprobó en Studio en memoria (EditableMesh), sin subirlo.
- Los FBX deben llevar la fecha fija `exporta.FECHA`: con otra, Roblox no los lee.
- Studio gira la malla 180° al importar (izquierda = -x).

## El avatar de la persona es el maniquí de trabajo
- Pidió trabajar toda la ropa sobre su avatar R15. `ropa/avatar.py` lo construye con sus medidas y articulaciones (`avatar/medidas.json`, fuera de Git; se toman con `studio/medir_avatar.lua`). Si cambia de avatar, volver a medir. Sin ese archivo se usa el maniquí oficial.
- **Es una aproximación**: Roblox niega leer las mallas y jaulas del cuerpo porque son de otros creadores, y ese bloqueo no se rodea.
- El corte, la simulación, las jaulas y el FBX siguen con la plantilla oficial (Roblox lo exige); la prenda se estira al avatar solo para enseñarla.
- `ESPALDA` y `BAJO` se midieron en Studio con ChaquetaOcaso: la espalda se estrecha al 36% en el centro y el borde de las prendas cortas cae en pico. Con otras prendas está sin comparar.
- En Studio, con pantalón ancho debajo, el bajo de la chaqueta se abre por el centro de la espalda; el programa no simula otras prendas debajo.

## Falta
1. Importar el FBX corregido de ChaquetaOcaso y repetir el validador oficial. **La persona pidió no subir nada más: preguntar antes.**
2. Probar en Studio un accesorio rígido y las demás prendas; probar el MCP desde ChatGPT.
3. ChaquetaOcaso: ensanchar el dibujo de la espalda y alargar algo el bajo para que luzcan en su avatar.

## Puntos débiles conocidos
- Con el brazo muy adelantado (correr) asoma algo de hombro por delante de la axila; con la pierna muy levantada se ve piel en la ingle (pantalón, short) y se cuela entre la tela (vestido, falda). `capturar(pose=...)` lo enseña y `validar` avisa si la tela se estira de más.
- La jaula exterior deja fuera entre el 5% y el 20% de los vértices (Roblox rechaza desde 65%) y añade cruces en las axilas.
- La malla tiene entre 0% y 11% de caras que se atraviesan (forro y pliegues); Roblox no publica el límite.
- La ventana abierta por el MCP se cierra si se cierra el cliente; con el acceso directo, no.
- En cuerpos estrechos los dibujos de la espalda se estrechan con la tela.

## Mapa del código (`ropa/`)
cuerpo (maniquí, huesos, campo de distancias) · malla y prendas (patrones) · tipos (valores de partida) · simul (tela XPBD) · solido (malla cerrada, forro, UV, pesos) · geom · telas y textura (horneado) · zonas (bloques, vivos, acolchados, bolsillo cargo, lazo) · dibujos y calco (logotipos desde fotos) · extras (tirador, cordones) · rigido (accesorios) · pose (dobla la prenda con el esqueleto) · hombro (pesos del hombro en movimiento) · avatar (maniquí de la persona) · calibra (dónde cae cada dibujo en un cuerpo) · jaula · valida · exporta y fbx · gl (dibujo) · ventana y enlace (vista en vivo, 127.0.0.1:47853) · conjuntos y vestir (pestañas de la ventana) · motor (sesión de trabajo) · guia (texto de `ayuda`) · servidor (MCP).

Entorno: `~/.robloxropa/venv` (fuera de OneDrive). Reinstalar: `python instalar.py`. Pruebas: `python -m unittest discover tests`.
