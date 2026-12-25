"""Lo que una IA necesita saber para diseñar con el programa."""
from . import rigido, telas, tipos

GENERAL = """# Robloxropa: ropa 3D en capas y accesorios rígidos para Roblox

Flujo: `crear_prenda` → mirar la imagen → `modificar_prenda` las veces que haga falta → `capturar` de cerca → `validar` → `exportar` → probar en Roblox Studio.
Medidas en studs (la persona mide 5). Y es arriba, el frente mira a +Z. El centro del pecho está en y≈0.75, la cintura en y≈0, los tobillos en y≈-2.0.
Los diseños deben ser originales: sin marcas, logotipos ni imitaciones de prendas conocidas. La única excepción son los logotipos propios de la persona, cuando ella los pide.

Prendas en capas: {t}
Accesorios rígidos: {r}
Telas: {tl}

Temas de `ayuda`: general, superior, pantalon, falda, texturas, rigidos, exportar. `ver_diseno` enseña todas las opciones de una prenda con su valor actual.

Consejos de estilo:
- La caída sale de la simulación. Más arrugas: sube `manga_extra`, `largo_extra` o `ancho_extra` (tela de más que se amontona), baja `rigidez`, o cambia `semilla`.
- Más holgada: `holgura`, `holgura_bajo`, `holgura_manga`. Recta y corta (boxy): `bajo` más alto y `hombro` caído.
- `suavidad` alisa los pliegues grandes de la malla (2 normal, 4 muy liso); `fuerza_pliegues`, `fuerza_relieve` y `arrugas_finas` controlan el mapa de normales.
- Combina 2 o 3 colores: `colores` base/puno/manga/cuello/espalda/forro/hilo/metal/cierre/cordon/boton en '#rrggbb'.
- Conjuntos: `guardar_conjunto` los viste juntos y los deja como pestaña de la ventana, para que la persona cambie de diseño y lo pruebe con las animaciones.
- Mira siempre también la espalda, los lados y un primer plano antes de exportar, y dobla la prenda: `capturar` con pose="brazos_en_cruz", "correr" o "sentado".
- La prenda se corta y se exporta siempre con la plantilla oficial, pero las capturas y la ventana la enseñan sobre el avatar de la persona, que es el que manda para juzgarla. Con sobre="clasico" se ve en el maniquí oficial. Lo que haya en el centro de la espalda se estrecha mucho en ese avatar: evita dibujos centrados pequeños atrás o hazlos anchos."""

SUPERIOR = """# Parte de arriba (camiseta, camisa, sueter, sudadera, chaqueta, vestido)
- cuello: redondo, pico, alto, cisne, camisa, solapa, capucha, ninguno · cuello_alto · cuello_ancho · escote_delante · escote_detras · escote_pico (true/false)
- cierre: ninguno, cremallera, botones, abierta (chaqueta sin abrochar; `apertura` = separación) · num_botones · tirador
- bajo: altura Y del borde inferior (-0.12 cadera, 0.15 corta, -0.95 vestido) · vuelo: ensancha hacia abajo
- puno_bajo / puno_manga: alto del puño elástico (0 = dobladillo) · ajuste_bajo / ajuste_puno: separación del puño respecto al cuerpo
- manga: 0.2 muy corta, 0.42 corta, 0.7 tres cuartos, 1 larga · holgura_manga · holgura_puno · globo (0-0.2 manga abullonada) · hombro (caída del hombro)
- holgura, holgura_bajo: separación del cuerpo · manga_extra, largo_extra, ancho_extra: proporción de tela de más
- rigidez 0-1 (seda .25, algodón .45, lona .7) · grosor .02-.05 · presion (0-1, aire dentro: plumífero) · semilla · segundos (simulación)
- cordones (true/false) y cordon_largo para capuchas
- hombro_movil: true en chaquetas; reparte los pesos del hombro mirando once posturas de brazo para que no se rompa al alzarlo, correr o bailar
- forro_doble, forro_tela (forro de la misma tela, pegado), forro_luz: por dentro de chaquetas abiertas
- columnas, filas_*: resolución de la malla; súbelas solo si `validar` deja margen hasta 4000 triángulos"""

PANTALON = """# Pantalon y short
- cintura: altura Y de la cintura · largo_y: altura Y del bajo (-2.02 tobillo, -1.5 pirata, -1.05 short) · tiro_extra: tiro caído
- holgura, holgura_bajo (campana si es mucho mayor), globo (abombado, cargo o jogger) · puno_pierna (alto del puño, jogger .12) · ajuste_puno
- vista_corta: true en pantalones muy anchos (el forro solo entra un poco por el bajo) · caida_interior: hueco entre las perneras
- pretina: alto · pretina_elastica (true/false) · bragueta (true/false) · largo_extra, ancho_extra: arrugas · rigidez, grosor, semilla"""

FALDA = """# Falda
- cintura, pretina, ajuste_cintura · largo_y (-0.85 mini, -1.3 rodilla, -1.9 larga) · vuelo (0 tubo, .35 normal, .8 capa) · pliegues (0-.1 tablas)
- largo_extra, ancho_extra, rigidez, grosor, semilla · columnas, filas"""

TEXTURAS = """# Texturas (cambiarlas no repite la simulación)
- tela y tela_puno: {tl}
- estampado: {{"tipo": T, "colores": [...], "escala": .25, "grosor": .25, "fuerza": .8, "donde": ["torso","manga","cadera","pierna","falda","cuello"]}}
  T = liso, rayas, rayas_verticales, cuadros, jaspeado, lavado, degradado (desde, hasta), lunares, manchas
- franjas: [{{"color": "#..", "de": .5, "a": .8, "donde": ["torso","manga"], "desde_borde": "bajo"|"alto", "costura": true}}] bloques de color medidos en studs
- graficos: [{{"tipo": ocaso|ondas|orbita|flor|bloques, "colores": [...], "tam": .3, "x": 0, "y": .75, "lado": 1 delante | -1 espalda, "donde": ["torso"], "gastado": true}}]
  (y se mide desde el borde inferior; tam es el radio en studs)
- bolsillos: [{{"tipo": canguro|parche|cargo|trasero|ribete|vaquero, "x", "y", "ancho", "alto", "simetrico", "lado": 1|-1, "donde": ["torso"], "color"}}]. En pantalones donde=["cadera"] o ["pierna"] (cargo).
  Una lista reemplaza a la anterior entera.
- zonas: bloques de color cosidos, vivos, acolchados y tiras. Lista de {{"donde": ["torso"|"manga"|"cadera"|"pierna"|"falda"], "lado": 1 delante | -1 detrás | 0 los dos, "color", y una forma}}:
  "poli": [[x, t], ...] (x de -1 a 1 de costura a costura, t de 0 abajo a 1 arriba) · "tira": [a, b] (studs desde el centro, a lo largo) · "costado": [a, b] (desde la costura lateral) · "banda": [a, b] (desde el bajo; "desde": "alto")
  y además vivo (color del cordoncillo), acolchado {{"paso", "eje": x|y}}, relieve, metal, t: [de, a], encima (sobre los puños)
- puno_rayas: [[de, a, "#.."], ...] rayas del canalé (0 a 1) · tela_manga, tela_cuello · botones_presion (true/false) · mate (0-1, quita brillo) · colores.puno_manga
- graficos con "tipo": "imagen" y "archivo" (PNG con transparencia, ruta dentro del proyecto; `python -m ropa.calco` recorta uno de una foto propia) y "neon": "#.." (tubo encendido)
  Con "vista": true, x, y, ancho y alto son fracciones del alto de la prenda tal como se ve puesta, y "cara" es frente o detras. En detras un texto necesita "espejo": true
- ajuste: "avatar" coloca los dibujos según el cuerpo de la persona (avatar/calibra_*.npz); "plantilla", según el cuerpo oficial: usa esta para lo que se vende
- espalda_lisa: 0 a 1; alisa la espalda para que un logotipo grande se lea (con ajuste "avatar" descuenta además los pliegues que hace la jaula de ese cuerpo)
- piezas con volumen: cargo (bolsillo con solapa), lazo (cordón de la cintura), remaches, broche_radio
- pespunte (true/false), fuerza_pliegues, fuerza_relieve, fuerza_sombra, arrugas_finas: 0 a 2
- textura: 256, 512, 1024 (recomendado) o 2048"""

RIGIDOS = """# Accesorios rígidos (sin jaulas ni huesos)
- gorro: altura, vuelta, borde (grados: baja o sube en la cabeza), pompon, etiqueta, arrugas; colores base/vuelta/pompon/etiqueta
- gorra: altura, borde, visera, curva_visera, graficos; colores base/visera/hilo · pescador: altura, borde, ala, caida; colores base/interior/hilo
- mochila: ancho, alto, fondo, centro_y, arrugas; colores base/bolsillo/correa/metal/cierre · rinonera: ancho, alto, fondo, centro_y
- cadena: largo, eslabon, grosor, colgante (disco, rombo, barra o vacío), rugosidad; colores.metal
- gafas: ancho, alto, separacion_lentes, grosor, montura (cuadrada, redonda, ovalada), centro_y, metal; colores base/lente/lente2
- bufanda: grosor, largo, estampado
- libre: construye lo que quieras con `piezas`; también `ancla` ({an}) y `categoria` (Hat, Hair, Face, Neck, Shoulder, Front, Back, Waist)
  {{"forma":"bloque","centro":[x,y,z],"tam":[x,y,z],"cuadratura":2 esfera … 6 caja,"rotacion":[gx,gy,gz],"nu":16,"nv":10}}
  {{"forma":"tubo","puntos":[[x,y,z],...],"ancho":.1,"alto":.1,"cuadratura":2,"nu":6,"nv":16,"pegado":.05 (se ciñe al cuerpo a esa distancia),"normal":[x,y,z] o "cuerpo"}}  · "aro" es igual pero cerrado
  {{"forma":"casco","filas":[[elevación en grados, separación de la cabeza, subida],...]}} de 90 (coronilla, por fuera) hasta el borde y de vuelta a 90 por dentro
  Cada pieza admite color, metal (0-1), rugosidad (0-1), arruga y, con "tela": estampado, costuras [{{"eje":"v"|"u","en":0..1}}], bolsillos y graficos.
  La cabeza ocupa x ±.57, y 1.45 a 2.60, z ±.57; el torso x ±.65, y .17 a 1.42, z -.36 a .46."""

EXPORTAR = """# Exportar y probar
`exportar` valida, escribe `prendas/<nombre>/` (FBX con texturas incrustadas, PNG, capturas, validacion.json) y vuelve a leer el FBX para comprobarlo.
Que pase la validación local no garantiza que Roblox la acepte: hay que probarla en Studio.
Prenda en capas:
1. Studio → Home → Import → elegir el FBX → en el importador: Rig Type R15 y sin errores en rojo → Import.
2. Avatar → Accessory Fitting Tool → elegir la malla de la prenda → Next → Clothing y el tipo que indica `exportar` (categoria) → comprobar en varios cuerpos y animaciones → Generate MeshPart Accessory.
3. Clic derecho en el Accessory → Save to Roblox / Publish as Avatar Item. Subir cuesta Robux y pide cuenta verificada: eso lo decide y lo hace la persona, nunca la IA.
Accesorio rígido: igual, pero en el Fitting Tool se elige Accessory → Rigid, el tipo y el punto de anclaje; la malla va centrada y `exportar` dice su posición respecto al anclaje."""


def tema(t="general"):
    f = dict(t=", ".join(tipos.TIPOS), r=", ".join(rigido.TIPOS), tl=", ".join(telas.TELAS), an=", ".join(rigido.ANCLAS))
    T = dict(general=GENERAL.format(**f), superior=SUPERIOR, pantalon=PANTALON, falda=FALDA, texturas=TEXTURAS.format(**f), rigidos=RIGIDOS.format(**f), exportar=EXPORTAR)
    if t not in T:
        return f"Temas: {', '.join(T)}"
    return T[t]
