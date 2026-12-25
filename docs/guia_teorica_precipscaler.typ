#set document(
  title: "Guía Teórica y de Implementación: precipscaler",
  author: "Juan David Guerrero Delgado",
)

#set page(
  paper: "a4",
  margin: (x: 2.1cm, y: 2.2cm),
  header: context {
    if counter(page).get().first() > 1 [
      #set text(size: 8.5pt, fill: luma(110))
      Guía Teórica y de Implementación: `precipscaler`
      #h(1fr)
      Downscaling Probabilístico Espacio-Temporal en Alemania
      #line(length: 100%, stroke: 0.4pt + luma(200))
    ]
  },
  footer: context {
    if counter(page).get().first() > 1 [
      #set text(size: 8.5pt, fill: luma(110))
      #line(length: 100%, stroke: 0.4pt + luma(200))
      #v(2pt)
      ECMWF AIFS / ERA5 $arrow.r$ DWD RADOLAN (PyTorch)
      #h(1fr)
      Página #counter(page).display("1 de 1", both: true)
    ]
  },
)

#set text(
  font: "DejaVu Sans",
  size: 10pt,
  lang: "es",
  fill: rgb("#1a202c"),
)

#set par(
  justify: true,
  leading: 0.65em,
)

#set heading(numbering: "1.1")
#show heading.where(level: 1): it => {
  v(14pt, weak: true)
  block(
    width: 100%,
    below: 8pt,
    stroke: (bottom: 1pt + rgb("#2b6cb0")),
    inset: (bottom: 4pt),
  )[
    #set text(size: 14pt, weight: "bold", fill: rgb("#1a365d"))
    #it
  ]
}
#show heading.where(level: 2): it => {
  v(10pt, weak: true)
  set text(size: 11.5pt, weight: "bold", fill: rgb("#2c5282"))
  it
}
#show heading.where(level: 3): it => {
  v(7pt, weak: true)
  set text(size: 10.2pt, weight: "bold", fill: rgb("#2d3748"))
  it
}

#show raw.where(block: true): it => block(
  width: 100%,
  fill: rgb("#f7fafc"),
  stroke: 0.6pt + rgb("#cbd5e0"),
  radius: 4pt,
  inset: 9pt,
  breakable: true,
)[
  #set text(font: "DejaVu Sans Mono", size: 8.3pt, fill: rgb("#1a202c"))
  #it
]

#show raw.where(block: false): it => box(
  fill: rgb("#edf2f7"),
  inset: (x: 3pt, y: 0pt),
  outset: (y: 2pt),
  radius: 2pt,
)[
  #set text(font: "DejaVu Sans Mono", size: 8.8pt, fill: rgb("#2b6cb0"))
  #it
]

#let callout(title, body, accent: rgb("#2b6cb0"), bg: rgb("#ebf8ff")) = block(
  width: 100%,
  fill: bg,
  stroke: (left: 3pt + accent, top: 0.4pt + luma(220), right: 0.4pt + luma(220), bottom: 0.4pt + luma(220)),
  radius: (right: 4pt),
  inset: 10pt,
  breakable: true,
)[
  #text(weight: "bold", fill: accent)[#title]
  #v(3pt)
  #body
]

// ==================== PORTADA ====================
#align(center)[
  #v(2.2cm)
  #text(size: 11pt, weight: "bold", fill: rgb("#2b6cb0"), tracking: 1.5pt)[
    DOCUMENTO DE REFERENCIA TEÓRICA Y TÉCNICA
  ]
  #v(0.6cm)
  #text(size: 24pt, weight: "bold", fill: rgb("#1a365d"))[
    `precipscaler`
  ]
  #v(0.3cm)
  #text(size: 14pt, fill: rgb("#2d3748"))[
    Downscaling Probabilístico Espacio-Temporal de Precipitación sobre Alemania en PyTorch
  ]
  #v(0.5cm)
  #line(length: 60%, stroke: 1.5pt + rgb("#2b6cb0"))
  #v(0.8cm)
  #text(size: 10.5pt, fill: luma(80))[
    De salidas globales cada 6 horas y $0.25 degree$ (ECMWF AIFS / ERA5) \
    a campos horarios kilométricos ajustados por radar-pluviómetro (DWD RADOLAN / RADKLIM)
  ]
  #v(1.6cm)
  #block(
    width: 85%,
    fill: rgb("#f7fafc"),
    stroke: 0.7pt + rgb("#cbd5e0"),
    radius: 6pt,
    inset: 14pt,
  )[
    #align(left)[
      #text(weight: "bold", fill: rgb("#1a365d"))[Propósito de esta guía]
      #v(4pt)
      Este manual reúne, desde cero y en un solo documento, los fundamentos físicos, estadísticos y de ingeniería en PyTorch que sustentan el proyecto `precipscaler`. Está diseñado para ser leído antes de escribir los módulos de datos, arquitectura y entrenamiento: cubre proyecciones cartográficas, interpolación espacial y temporal, fundamentos de PyTorch desde NumPy, comparación entre familias de modelos generativos, inyección de ruido gaussiano, arquitectura 3D U-Net con modulación FiLM, funciones de pérdida CRPS multiescala y todas las métricas de verificación meteorológica e hidrológica relevantes para la tesis y para EGU27 (sesión HS3.3).
    ]
  ]
  #v(2.0cm)
  #text(size: 10pt, fill: luma(90))[
    Proyecto `precipscaler` (Alemania) \
    Diciembre de 2026
  ]
]

#pagebreak()

#show figure.where(kind: table): set block(breakable: true)
#show table: set text(size: 8.6pt)

#outline(title: [Índice de Contenidos], indent: 1.5em, depth: 2)

#pagebreak()

// ==================== CAPÍTULO 1 ====================
= El Problema Científico del Downscaling de Precipitación

== Qué es el downscaling y por qué la precipitación es tan difícil

En meteorología e hidrología, hacer *downscaling* (reducción de escala) significa traducir información atmosférica de baja resolución espacial o temporal a una malla mucho más fina que resuelva fenómenos locales. Existen tres enfoques clásicos: el downscaling dinámico (correr un modelo numérico físico regional como ICON-D2 o WRF dentro de un dominio limitado, muy costoso en cómputo), el downscaling estadístico clásico (regresiones, análogos o mapeo de cuantiles, rápido pero limitado para relaciones no lineales en 2D y tiempo) y el downscaling con aprendizaje profundo (redes neuronales que aprenden la relación no lineal entre campos atmosféricos gruesos y observaciones locales de alta resolución).

Entre todas las variables meteorológicas, la precipitación es la más compleja de modelar por cuatro propiedades físicas que aparecen al mismo tiempo:

+ *Intermitencia extrema (ceros exactos):* En una hora cualquiera en Alemania, entre el 75% y el 90% de los píxeles de radar registran exactamente $0.0$ mm/h. Una red neuronal normal tiende a predecir valores positivos muy pequeños (como $0.08$ mm/h en todo el mapa) o incluso negativos si no se diseña bien la capa de salida.
+ *Distribución con cola pesada:* La lluvia horaria va desde lloviznas de $0.2$ mm/h hasta aguaceros convectivos de $50$ o $80$ mm/h (como en inundaciones relámpago). Si la función de pérdida eleva el error al cuadrado, un único evento extremo pesa tanto como miles de horas normales.
+ *Naturaleza caótica a escala sub-malla:* A una escala de $28$ km (el tamaño aproximado de una celda de AIFS), la atmósfera puede indicar con claridad que hay inestabilidad y humedad para generar tormentas, pero la ubicación exacta de una célula convectiva de $2$ km dentro de esa caja de $28 times 28$ km es físicamente impredecible.
+ *Control orográfico fuerte:* En Alemania, cadenas montañosas como los Alpes Bávaros, la Selva Negra (Schwarzwald), el Harz o los montes Erzgebirge fuerzan el ascenso de masas de aire húmedo y producen lluvia persistente en barlovento y sombra pluviométrica en sotavento a escalas que una malla de $28$ km suaviza por completo.

== El doble hueco de los modelos globales de IA (ECMWF AIFS)

Los modelos globales modernos de predicción meteorológica basados en inteligencia artificial, como *ECMWF AIFS* (Artificial Intelligence Forecasting System), *GraphCast* o *Aurora*, operan habitualmente a una resolución espacial cercana a $0.25 degree$ (unos $28$ km en latitud y $18$ km en longitud sobre Alemania) y con saltos temporales de *6 horas*. La razón de usar saltos de 6 horas es evitar que los errores se acumulen rápido al iterar el modelo paso a paso durante 10 o 15 días.

Para aplicaciones hidrológicas (crecidas rápidas, alcantarillado urbano, gestión de embalses y deslizamientos), esa salida tiene un doble vacío: le falta detalle espacial (necesitamos $1$ a $4$ km en lugar de $28$ km) y le falta detalle temporal (necesitamos precipitación *horaria* en lugar de un único acumulado cada $6$ horas).

== Roles de los datos en aprendizaje supervisado: Forzamiento frente a Verdad Terreno

En downscaling supervisado conviene mantener muy clara la dirección de los datos:

- *Entrada de baja resolución (forzamiento o predictor $X$):* Es el campo grueso que llega cada 6 horas a $0.25 degree$. En producción o evaluación operativa será *ECMWF AIFS* (descargable en Python mediante `dynamical-catalog`). Durante el entrenamiento base conviene usar *ERA5* muestreado cada 6 horas porque cubre décadas completas con la misma malla y variables sobre las que fue entrenado AIFS, y después realizar ajuste fino o evaluación directa sobre pronósticos históricos reales de AIFS.
- *Verdad terreno de alta resolución (target o referencia $Y$):* Es la observación fina contra la que medimos el error durante el entrenamiento. Para Alemania, el estándar de referencia es *DWD RADOLAN / RADKLIM RW* ($1$ km, horario, abierto en DWD Open Data), que combina 17 radares meteorológicos de banda C ajustados cada hora con más de 1000 pluviómetros.

#figure(
  table(
    columns: (21%, 15%, 32%, 32%),
    inset: 6pt,
    align: left,
    stroke: 0.5pt + rgb("#cbd5e0"),
    fill: (_, row) => if row == 0 { rgb("#edf2f7") } else { white },
    [*Producto*], [*Resolución*], [*Ventajas en Alemania*], [*Limitaciones*],
    [*DWD RADOLAN / RADKLIM RW* (Principal)], [$1$ km, $1$ h], [Compuesto radar ajustado con pluviómetros desde 2001. Captura tormentas convectivas y crecidas rápidas. Factor espacial real de $14 times$ a $28 times$.], [Tiene una máscara circular fuera del alcance radar (celdas con `NaN`) y posibles bloqueos parciales de haz en los Alpes (corregidos en RADKLIM).],
    [*NASA GPM IMERG V07* (Extensión futura)], [$0.1 degree$ (~$11$ km), $30$ min / $1$ h], [Cobertura casi global y uniforme sin bordes radar; útil si luego se extiende el proyecto fuera de Alemania.], [En latitudes medias ($47 degree$ a $55 degree$ N) tiene sesgos conocidos en lluvia invernal, nieve y lluvia orográfica; además $0.25 degree arrow.r 0.1 degree$ solo es un salto de $2.5 times$.],
    [*CERRA* (Apoyo estático)], [$5.5$ km, $1$ h / $3$ h], [Excelente fuente de covariables estáticas europeas (elevación, pendientes, máscara tierra-mar).], [Es un reanálisis numérico regional, por lo que suaviza picos convectivos locales respecto a RADOLAN.],
  ),
  caption: [Comparativa de productos de referencia para Alemania.],
)

== Posicionamiento en la literatura reciente (2023–2026)

El proyecto `precipscaler` se apoya en ocho artículos recientes (descargados en `papers/`) y en el experimento regional de Emma Scharfmann (2026). La siguiente tabla resume qué resuelve cada trabajo y qué hueco cubre nuestra propuesta:

#figure(
  table(
    columns: (21%, 14%, 12%, 17%, 36%),
    inset: 5pt,
    align: left,
    stroke: 0.5pt + rgb("#cbd5e0"),
    fill: (_, row) => if row == 0 { rgb("#edf2f7") } else { white },
    [*Trabajo*], [*Espacial*], [*Temporal*], [*Familia*], [*Brecha que deja abierta*],
    [*HourGlass* (Ingstad et al., 2026)], [Misma malla], [$6$ h $arrow.r 1$ h], [CRPS + ruido], [No hace superresolución espacial; se queda en $0.25 degree$ en AIFS global.],
    [*SwAIther-Precip* (Assouline et al., 2026)], [$0.25 degree arrow.r 1$ km], [Se queda en $6$ h], [Bias + CorrDiff], [Agrega el radar suizo a acumulados de $6$ h; pierde picos horarios de crecida.],
    [*spateGAN-ERA5* (Glawion et al., 2024)], [$24$ km $arrow.r 2$ km], [$1$ h $arrow.r 10$ min], [cGAN], [Parte de ERA5 ya horario (sin puenteo de $6$ h ni pronósticos AIFS) y usa GAN.],
    [*Scharfmann (2026)* (Blog HF)], [$0.25 degree arrow.r 0.1 degree$], [$6$ h $arrow.r 1$ h], [3D U-Net + fCRPS], [Prototipo a $0.1 degree$ sobre reconstrucción sintética (`PARDIG-NRT`), sin radar ni *lead time*.],
    [*AIFS-CRPS* (Lang et al., 2024)], [Global $0.25 degree$], [$6$ h], [GNN + afCRPS], [Establece la pérdida `afCRPS` insesgada para pocos miembros en GPU.],
    [*EnScale* (Schillinger et al., 2025)], [GCM $arrow.r$ RCM], [Diario / multi-paso], [Energy Score], [Demuestra downscaling generativo ligero con reglas de puntuación propias.],
    [*CorrDiff / STVD / Addison (2023–2026)*], [Km-escala], [Espacial o vídeo], [Difusión], [Muy buena calidad visual pero 20 a 50 pasos iterativos por miembro (caro en GPU).],
    [*`precipscaler`* (Este proyecto)], [$0.25 degree arrow.r 4$ / $2$ km], [$6$ h $arrow.r 1$ h], [3D U-Net + FiLM + afCRPS], [Une puenteo temporal tipo HourGlass, escala radar RADOLAN en Alemania, generador *single-pass* rápido y condicionamiento en *lead time* de AIFS.],
  ),
  caption: [Mapa comparativo de la literatura reciente en downscaling probabilístico de precipitación.],
)

// ==================== CAPÍTULO 2 ====================
= Datos, Proyecciones e Interpolación Espacial y Temporal

Un error muy común al empezar un proyecto de aprendizaje profundo en geociencias es alinear mal las proyecciones o interpolar la precipitación con un método inadecuado. En esta sección detallamos exactamente cómo viajan los datos desde el disco hasta los tensores de PyTorch.

== Proyecciones cartográficas: WGS84 frente a Polar Estereográfica (RADOLAN)

Los datos de *ECMWF AIFS* y *ERA5* vienen en una malla regular geográfica de latitud y longitud (*EPSG:4326*, WGS84) con espaciado de $0.25 degree$. En el ecuador $0.25 degree$ equivalen a unos $27.8$ km en ambos ejes, pero en Alemania (alrededor de $51 degree$ N) los meridianos convergen y un paso de $0.25 degree$ en longitud mide solo $27.8 cos(51 degree) approx 17.5$ km.

En cambio, *DWD RADOLAN / RADKLIM* se distribuye en una *proyección polar estereográfica* centrada en $60 degree$ N y $10 degree$ E (esfera de radio $6370.04$ km), diseñada para que cada celda tenga casi exactamente $1 times 1$ km en toda Alemania. La malla estándar `RW` tiene $900 times 900$ píxeles (y la versión extendida `RADKLIM` tiene $1100 times 900$ píxeles). Fuera del alcance combinado de los 17 radares alemanes, las celdas contienen valores faltantes (`NaN` o bandera `-9999`), formando una máscara irregular alrededor del país.

Para entrenar una red neuronal convolucional necesitamos que todas las variables de entrada ($X$, estáticos $S$) y el target ($Y$) compartan una *misma malla común* de píxeles regulares $(H, W)$. Como las convoluciones aplican el mismo filtro $3 times 3$ en toda la imagen, trabajar sobre la *malla proyectada de RADOLAN en kilómetros* (agregada a $4$ km o $2$ km) tiene una ventaja geométrica importante: cada píxel representa la misma distancia física en todo el dominio, sin distorsión norte-sur.

== Interpolación espacial: qué método usar en cada variable

Al llevar campos de una malla a otra existen tres métodos principales, y elegir el correcto depende de la física de la variable:

=== Interpolación bilineal (para variables atmosféricas continuas)

Se usa para llevar las variables suaves de AIFS/ERA5 (`t2m`, `d2m`, `u10`, `v10`, `msl`, `z500`, `t850`, `q850`) desde $0.25 degree$ hasta la malla fina objetivo. Dado un punto destino con coordenadas fraccionarias $(u, v) in [0, 1]^2$ dentro de una celda gruesa cuyos cuatro vértices valen $f_(00), f_(10), f_(01), f_(11)$, el valor interpolado es un promedio ponderado lineal en ambos ejes:

$ f(u, v) = (1 - u)(1 - v) f_(00) + u(1 - v) f_(10) + (1 - u) v f_(01) + u v f_(11) $

La interpolación bilineal es continua y no introduce oscilaciones falsas (a diferencia de la bicúbica, que puede producir sobreimpulsos o valores negativos de humedad). También sirve para proyectar la precipitación gruesa de entrada `tp_6h` como pista de contexto para la red neuronal (recordando que la red corregirá después los detalles finos).

=== Vecino más cercano (para máscaras binarias y categóricas)

Se usa exclusivamente para variables discretas como la *máscara de cobertura radar* (`True`/`False`) o clases de uso del suelo. Simplemente copia el valor del centro de celda más cercano sin inventar valores intermedios como $0.37$.

=== Remuestreo conservativo de área (obligatorio al agregar RADOLAN de 1 km a 2 km o 4 km)

Cuando agregamos la verdad terreno *RADOLAN* de $1$ km a $4$ km (para prototipar rápido) o a $2$ km (para entrenamiento principal), *no se debe usar interpolación bilineal ni tomar un píxel de cada cuatro*. La precipitación es un flujo integrado por área (litros por metro cuadrado en una hora). Si cada celda gruesa $j$ de área $A_j$ solapa un conjunto de celdas finas $i$ con área de intersección $A_(i j)$, el remuestreo conservativo calcula:

$ overline(P)_j = frac(1, A_j) sum_i A_(i j) P_i $

En el caso sencillo de pasar dentro de la misma proyección RADOLAN de $1$ km a $4$ km (agrupando bloques exactos de $4 times 4$ celdas), la fórmula se reduce exactamente al promedio aritmético de los 16 subpíxeles (un `coarsen` o `AvgPool2d(4)`), ignorando bloques donde más de la mitad de los subpíxeles caen fuera del alcance radar. Esto garantiza que la *masa total de agua caída sobre Alemania se conserva con exactitud*.

== Interpolación temporal y puenteo de trayectorias (estilo HourGlass)

El manejo del tiempo es el núcleo que distingue a `precipscaler` de un downscaler espacial tradicional. En AIFS recibimos dos tipos distintos de variables cada 6 horas:

- *Variables instantáneas* ($X_(t_0)$ y $X_(t_0 + 6)$): temperatura a 2 m, punto de rocío, viento a 10 m, presión a nivel del mar y niveles de presión en el instante exacto de inicio y fin de la ventana.
- *Variable acumulada* ($P^("coarse")_(t_0 arrow.r t_0+6)$): precipitación total caída a lo largo de todo el intervalo $(t_0, t_0+6]$.

=== Por qué puenteamos entre dos extremos en lugar de extrapolar

Si intentáramos predecir las horas $t_0+1, dots, t_0+6$ viendo únicamente el estado inicial $X_(t_0)$ de forma autorregresiva (hora a hora hacia adelante), cualquier pequeño error en la velocidad de un frente en la hora 1 se amplificaría en la hora 2, 3, 4, 5 y 6. En cambio, como AIFS ya nos entregó tanto el estado en $t_0$ como el estado en $t_0+6$, planteamos un problema de *puenteo de trayectorias* (*trajectory bridging*):

$ p_theta (Y_(t_0+1 : t_0+6) mid(|) X_(t_0), X_(t_0+6), P^("coarse")_(t_0 arrow.r t_0+6), S, tau) $

Al ver ambos extremos simultáneamente, la red observa dónde estaba la baja presión o el frente de viento en $t_0$ y dónde llegó en $t_0+6$, pudiendo reconstruir la trayectoria horaria intermedia de las bandas de lluvia.

=== Cómo construimos el tensor temporal de entrada

Para alimentar la red 3D sobre los $T = 6$ pasos horarios ($k = 1, 2, 3, 4, 5, 6$), construimos la entrada dinámica en cada hora $k$ combinando tres señales:

+ *Interpolación lineal temporal de las variables instantáneas:*
  $ X_("lin")(t_0 + k) = (1 - alpha_k) X_(t_0) + alpha_k X_(t_0 + 6), quad alpha_k = frac(k, 6) $
  Además podemos incluir la *tendencia en 6 horas* $Delta X = X_(t_0+6) - X_(t_0)$ como canal constante en la ventana, lo que da a la red una señal directa de calentamiento, caída de presión o entrada de humedad.
+ *Tasa media de precipitación gruesa:* Repetimos $P^("coarse")_(t_0 arrow.r t_0+6) / 6$ (en mm/h) en los $T=6$ fotogramas para que la red conozca el presupuesto medio de agua que predijo AIFS en ese intervalo.
+ *Codificación cíclica del tiempo:* La convección en Alemania tiene un ciclo diurno marcado (las tormentas de verano ocurren sobre todo entre las 14:00 y las 20:00 hora local) y un ciclo estacional (lluvia estratiforme en invierno frente a convección en verano). Para que la red entienda que las 23:00 y las 00:00 son vecinas, codificamos la hora del día $h in [0, 24)$, el día del año $d in [1, 365]$ y la fase dentro de la ventana de 6 h mediante senos y cosenos:
  $ (sin(2 pi h / 24), cos(2 pi h / 24), sin(2 pi d / 365), cos(2 pi d / 365), k / 6) $

=== Empalme sin costuras entre ventanas: solape de 12 horas y pesos de Hann

Si generamos predicciones en bloques independientes de 6 horas (`00–06`, `06–12`, `12–18`), puede aparecer una discontinuidad brusca justo en los bordes (`06 UTC` o `12 UTC`), especialmente porque cada bloque usaría su propio ruido. Siguiendo la técnica de Scharfmann (2026), podemos entrenar o inferir sobre *ventanas de 12 horas* (que cubren dos intervalos de 6 h con tres estados frontera: $t_0, t_0+6, t_0+12$) desplazándolas cada 6 horas y fundiendo la zona de solape mediante una ventana suave de *Hann*:

$ w(t) = frac(1, 2) (1 - cos(frac(2 pi t, L))) quad "para" t in [0, L], quad L = 12 "h" $

Esta función tiene la propiedad matemática exacta de que $w(t) + w(t - 6) = 1$ en toda la zona de solape $[6, 12]$, por lo que la transición entre dos ventanas consecutivas conserva la amplitud y elimina saltos artificiales.

#figure(
  image("figures/fig1_spatial_temporal_bridge.png", width: 100%),
  caption: [Izquierda: diferencia entre repartir uniformemente el acumulado de 6 h de AIFS y reconstruir la evolución horaria real anclada en los extremos. Derecha: mezcla suave de ventanas solapadas de 12 h mediante pesos de Hann cuya suma es exactamente 1.],
)

== Covariables estáticas y transformación de variables

Para que la red reconozca la geografía alemana, añadimos canales estáticos $S$ en la malla fina objetivo (derivados de un modelo digital de elevación o de la topografía de CERRA): elevación absoluta $z_("HR")$, anomalía orográfica ($z_("HR") - z_("LR")$, que resalta crestas y valles invisibles para AIFS), pendientes locales en dirección este-oeste ($partial z / partial x$) y norte-sur ($partial z / partial y$), máscara tierra-mar y distancia a la costa del Mar del Norte y Báltico.

Todas las variables de entrada continuas se estandarizan con media y desviación estándar calculadas *exclusivamente sobre el conjunto de entrenamiento* (para evitar fuga de información): $tilde(x) = (x - mu_("train")) / sigma_("train")$. Para la precipitación de entrada y salida, que es estrictamente no negativa y muy asimétrica, aplicamos la transformación estabilizadora de varianza:

$ tilde(p) = ln(1 + frac(max(p, 0), p_0)), quad "con" p_0 = 1.0 "mm/h" $

Esta transformación comprime el rango dinámico manteniendo el cero en cero ($ln(1 + 0) = 0$) y siendo casi lineal para lluvias pequeñas ($ln(1 + p) approx p$ cuando $p << 1$).

// ==================== CAPÍTULO 3 ====================
= Fundamentos de PyTorch (Desde NumPy hasta GPU)

Esta sección resume lo esencial de PyTorch partiendo de lo que ya conoces en NumPy, para que cada clase y función que implementemos resulte transparente.

== Tensores frente a arreglos de NumPy

Un `torch.Tensor` es prácticamente un `np.ndarray` con soporte para aceleración en GPU y diferenciación automática. Las convenciones de dimensiones en `precipscaler` serán siempre consistentes:

- Entrada determinista espacio-temporal: `(B, C, T, H, W)`, donde `B` es el tamaño del lote (*batch*), `C` el número de variables o canales, `T` el número de horas (`6` o `12`), y `(H, W)` el alto y ancho espacial sobre Alemania.
- Salida probabilística de precipitación: `(B, M, T, H, W)`, donde `M` es el número de miembros del ensamble generados con distintos mapas de ruido $z$ (típicamente $M=4$ en entrenamiento y $M=16$ a $50$ en inferencia).

#figure(
  table(
    columns: (auto, 1fr, 1fr),
    inset: 6pt,
    align: left,
    fill: (_, row) => if row == 0 { rgb("#edf2f7") } else { white },
    [*Operación*], [*NumPy*], [*PyTorch*],
    [Crear matriz aleatoria normal], [`np.random.randn(2, 4, 6)`], [`torch.randn(2, 4, 6)`],
    [Añadir eje de tamaño 1], [`a[:, np.newaxis, :]`], [`a.unsqueeze(1)`],
    [Cambiar forma], [`a.reshape(B * M, T, H, W)`], [`a.reshape(B * M, T, H, W)`],
    [Media sobre eje 1], [`a.mean(axis=1)`], [`a.mean(dim=1)`],
    [Recortar negativos a 0], [`np.clip(a, 0, None)`], [`torch.clamp(a, min=0.0)`],
    [Mover a GPU], [(No aplica, solo CPU)], [`a = a.to("cuda")`],
  ),
  caption: [Equivalencias directas entre NumPy y PyTorch.],
)

== Grafo computacional y diferenciación automática (`autograd`)

Entrenar una red neuronal consiste en encontrar los valores de sus parámetros $theta$ (pesos y sesgos de las capas) que minimizan una función de pérdida escalar $cal(L)(theta)$. Para actualizar $theta$ mediante descenso de gradiente necesitamos el vector de derivadas parciales $nabla_theta cal(L)$.

En PyTorch, cualquier tensor entrenable tiene el atributo `requires_grad=True`. Cada vez que realizas una operación matemática (suma, multiplicación, convolución, `ReLU`, `CRPS`), PyTorch construye silenciosamente un *grafo acíclico dirigido* que recuerda qué operación produjo cada tensor. Al ejecutar `loss.backward()`, PyTorch recorre ese grafo hacia atrás aplicando la regla de la cadena y deposita el gradiente exacto de cada parámetro en `param.grad`. Durante la evaluación o inferencia envolvemos el código en `with torch.no_grad():` para que PyTorch no guarde ese grafo, ahorrando más de la mitad de la memoria VRAM.

== Anatomía de `nn.Module` y del ciclo de entrenamiento

Toda red neuronal en PyTorch hereda de `nn.Module` y define dos métodos: `__init__` (donde se registran las capas entrenables) y `forward` (donde se define el flujo de tensores). El ciclo de entrenamiento repite cinco pasos sobre cada lote:

```python
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)

for x_batch, y_batch, mask_batch in train_loader:
    x_batch = x_batch.to(device)
    y_batch = y_batch.to(device)
    mask_batch = mask_batch.to(device)

    optimizer.zero_grad()                        # 1. Borrar gradientes acumulados
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        ens_pred = model(x_batch, n_members=4)   # 2. Pasada hacia adelante (B, M, T, H, W)
        losses = criterion(ens_pred, y_batch, mask=mask_batch)
        loss = losses["total"]                   # 3. Calcular pérdida escalar

    loss.backward()                              # 4. Calcular gradientes (backprop)
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    optimizer.step()                             # 5. Actualizar pesos
```

Dos detalles prácticos muy importantes para *Colab Pro (T4, L4, A100)*:
- *Precisión mixta (`autocast`):* En L4 y A100 usar `bfloat16` (o `float16` con `GradScaler` en T4) casi duplica la velocidad de entrenamiento y reduce a la mitad el consumo de VRAM sin perder estabilidad numérica en el cálculo del CRPS (que mantenemos en `float32`).
- *Recorte de gradientes (`clip_grad_norm_`):* Limita la norma máxima del gradiente en cada paso para evitar que un lote con una tormenta extrema provoque un salto descontrolado en los pesos.

// ==================== CAPÍTULO 4 ====================
= Por Qué Modelos Probabilísticos: Comparativa de Familias

== El problema del doble castigo (*double penalty*) en modelos deterministas

Supongamos que entrenamos una red determinista $f_theta (X)$ minimizando el error cuadrático medio (MSE):

$ cal(L)_("MSE")(theta) = EE[norm(f_theta (X) - Y)_2^2] $

Por una propiedad básica de la teoría de probabilidad, la función que minimiza el error cuadrático esperado es exactamente la *media condicional* $hat(Y) = EE[Y mid(|) X]$. Si una tormenta convectiva intensa tiene igual probabilidad de ocurrir en la mitad norte o en la mitad sur de una celda de AIFS, el promedio condicional coloca *media tormenta suave en ambas mitades*.

Este fenómeno se conoce como el *problema del doble castigo*: si un modelo determinista intenta predecir una tormenta nítida pero falla su ubicación por apenas $4$ km, el MSE lo castiga dos veces (primero por predecir lluvia donde no cayó, y segundo por no predecir lluvia donde sí cayó). Para evitar ese doble castigo, la red aprende a difuminar todas sus predicciones. El resultado obtiene un RMSE aceptable en papel, pero *es inútil en hidrología*, porque subestima gravemente los picos horarios (cuantiles P95 y P99) que disparan las inundaciones.

== Comparativa entre familias de modelos para downscaling

Para superar el suavizado de los modelos deterministas existen hoy cuatro familias arquitectónicas principales. Entender sus ventajas y compromisos explica por qué elegimos un generador de un solo paso entrenado con *proper scoring rules*:

#figure(
  table(
    columns: (20%, 26%, 36%, 18%),
    inset: 5.5pt,
    align: left,
    stroke: 0.5pt + rgb("#cbd5e0"),
    fill: (_, row) => if row == 0 { rgb("#edf2f7") } else { white },
    [*Familia*], [*Cómo funciona*], [*Ventajas y desventajas*], [*Coste en inferencia (20 miembros)*],
    [*U-Net determinista* (MSE / MAE)], [Mapeo directo $X arrow.r hat(Y)$ sin ruido.], [Muy rápida y estable, pero produce campos borrosos sin extremos. Es nuestro *baseline* obligatorio.], [1 pasada (solo 1 mapa)],
    [*cGAN* (`spateGAN-ERA5`)], [Un generador compite contra un discriminador entrenado para distinguir lluvia real de lluvia generada.], [Produce mapas muy nítidos en 1 pasada, pero el entrenamiento min-max es frágil (colapso de modos) y no garantiza calibración probabilística.], [20 pasadas (muy rápido)],
    [*Difusión condicional* (`CorrDiff`, `STVD`)], [Aprende a quitar ruido paso a paso durante $K = 20$ a $50$ iteraciones partiendo de ruido puro.], [Máxima fidelidad visual en texturas finas, pero entrenar y muestrear secuencias 3D `(T, H, W)` requiere $20 times 30 = 600$ evaluaciones de red por pronóstico.], [400 a 1000 pasadas (lento)],
    [*Generador *single-pass* con CRPS* (`AIFS-CRPS`, `HourGlass`, `EnScale`, `Scharfmann`)], [Inyecta ruido $z$ en una red U-Net y optimiza directamente una regla de puntuación propia (`afCRPS` multiescala).], [Entrenamiento estable sin discriminador, calibración probabilística garantizada por teoría estadística y 20 a 50 veces más rápido que difusión. Ideal para Colab Pro.], [20 pasadas (muy rápido)],
  ),
  caption: [Comparativa técnica de familias de modelos para downscaling de precipitación.],
)

#callout(
  "Por qué esta elección encaja con la tesis y con Colab Pro",
  [Un modelo de difusión espacio-temporal en vídeo (`CorrDiff` + tiempo) suele exigir múltiples GPUs A100 durante días. Un generador *single-pass* entrenado con `afCRPS` multiescala logra un equilibrio excelente: entrena en horas en una sola L4 o A100, genera ensambles de 20 a 50 miembros en segundos y permite hacer estudios de ablación limpios (por ejemplo, comparar con y sin término de acumulado de 6 h, o con y sin *lead time* de AIFS) dentro de un presupuesto realista de cómputo.]
)

// ==================== CAPÍTULO 5 ====================
= El Mapa de Ruido Gaussiano $z$ y su Inyección mediante FiLM

== Qué es el mapa de ruido $z$ y cómo genera un ensamble

Una red neuronal $f_theta (X)$ sin entrada estocástica es una función determinista: a la misma entrada $X$ siempre le corresponde la misma salida. Para que la red represente una *distribución condicional de mapas posibles* $p_theta (Y mid(|) X)$, le entregamos como argumento adicional un tensor de ruido aleatorio $z tilde cal(N)(0, I)$ muestreado de una distribución normal estándar (media 0, desviación estándar 1).

Cuando evaluamos la red $M$ veces con el mismo forzamiento atmosférico $X$ pero con $M$ realizaciones independientes de ruido $z^((1)), dots, z^((M))$, obtenemos $M$ escenarios horarios coherentes entre sí:

$ hat(Y)^((m)) = f_theta (X, S, tau, z^((m))), quad m = 1, dots, M $

Durante el entrenamiento, la pérdida `afCRPS` obliga a la red a *usar* realmente ese ruido $z$: si la red intenta ignorar $z$, todos sus miembros salen idénticos, el término de dispersión del CRPS cae a cero y la pérdida empeora. Si la red amplifica demasiado $z$, los miembros se alejan de la lluvia real y el término de error MAE empeora. El equilibrio exacto se alcanza cuando la variabilidad generada por $z$ iguala la incertidumbre física real de las tormentas a escala kilométrica.

== Ruido independiente frente a ruido correlacionado y continuo

Si el ruido $z$ se genera como píxeles completamente independientes (`torch.randn(B, C_z, T, H, W)`), las primeras capas convolucionales tienen que trabajar mucho para construir estructuras coherentes a escala de mesoescala (de 10 a 40 km). Existen dos mejoras sencillas y muy efectivas:

+ *Ruido multiescala:* Se inyecta ruido tanto en la escala fina como en escalas más gruesas dentro del encoder y del cuello de botella (*bottleneck*). El ruido inyectado en el *bottleneck* (donde cada píxel abarca decenas de kilómetros) controla el desplazamiento global de una banda frontal o una línea de turbonada; el ruido en las escalas finas controla los núcleos convectivos locales de 2 a 4 km.
+ *Continuidad temporal del ruido en inferencia:* Al empalmar ventanas de 12 horas sobre un pronóstico largo de varios días (p. ej. de 0 a 72 h), cada miembro $m$ mantiene un campo de ruido temporalmente correlacionado (evolucionando suavemente como un proceso autorregresivo $z_t = rho z_(t-1) + sqrt(1 - rho^2) epsilon_t$ con $rho approx 0.85$), evitando que las tormentas "salten" o parpadeen al cambiar de ventana.

== Por qué usamos FiLM en lugar de solo concatenar ruido a la entrada

La forma más ingenua de meter ruido $z$ o el horizonte de pronóstico (*lead time* $tau$) en una U-Net es pegarlos como canales extra al principio. El problema es que, tras varias capas de convolución y normalización, la red puede atenuar esos canales y colapsar parcialmente la varianza.

Para evitarlo usamos *FiLM (Feature-wise Linear Modulation)* en cada bloque residual de la red. Dado un vector o mapa de condicionamiento $e$ (que combina el ruido latente $z$, el embedding sinusoidal del *lead time* $tau$ y la fase temporal), una pequeña capa lineal predice dos tensores de modulación por canal, una escala $gamma(e)$ y un desplazamiento $beta(e)$, que transforman las activaciones normalizadas $h$:

$ "FiLM"(h; e) = (1 + gamma(e)) dot.o "GroupNorm"(h) + beta(e) $

El término $(1 + gamma(e))$ se inicializa con $gamma approx 0, beta approx 0$ al principio del entrenamiento para que cada bloque comience comportándose como la identidad y el aprendizaje sea estable desde la primera época. Gracias a FiLM, tanto el ruido $z$ como el *lead time* $tau$ de AIFS modulan directamente la física aprendida en todas las resoluciones espaciales de la U-Net.

// ==================== CAPÍTULO 6 ====================
= Arquitectura Detallada: `HourGlass-3D-UNet`

== Qué es una U-Net y por qué funciona tan bien en meteorología

Una *U-Net* es una red neuronal convolucional con forma de letra U compuesta por tres partes:

+ *Encoder (rama descendente):* Aplica bloques de convoluciones y reduce la resolución espacial a la mitad en cada nivel ($H times W arrow.r H/2 times W/2 arrow.r H/4 times W/4 arrow.r H/8 times W/8$) mientras aumenta el número de canales (por ejemplo $32 arrow.r 64 arrow.r 128 arrow.r 256$). Al reducir el tamaño espacial, cada neurona ve una región geográfica cada vez más grande (*campo receptivo*), capturando la estructura de frentes y borrascas sobre toda Alemania.
+ *Cuello de botella (bottleneck):* En la resolución más baja la red integra contexto sinóptico global de toda la región y mezcla la información de los extremos $t_0$ y $t_0+6$.
+ *Decoder (rama ascendente) con conexiones de salto (*skip connections*):* Vuelve a subir la resolución paso a paso hasta recuperar $(H, W)$. En cada nivel concatena las activaciones que guardó el encoder en esa misma escala. Sin las *skip connections*, la red perdería los contornos precisos de montañas, valles y costas; gracias a ellas, combina el contexto sinóptico del cuello de botella con el detalle topográfico local.

== Convoluciones factorizadas `(2+1)D`: espacio y tiempo eficientes

Nuestra entrada tiene tres ejes de estructura física: tiempo $T$ y espacio $(H, W)$. Usar una convolución 3D completa `nn.Conv3d(C, C, kernel_size=(3, 3, 3))` en todas las capas multiplica por 3 los parámetros y el coste de memoria respecto a una 2D.

En su lugar, cada bloque residual de `HourGlass-3D-UNet` factoriza la operación en dos pasos consecutivos llamados *(2+1)D*:
+ Una convolución puramente espacial con kernel `(1, 3, 3)` que procesa patrones horizontales (gradientes de humedad, orografía, forma de celdas convectivas) en cada hora.
+ Una convolución puramente temporal con kernel `(3, 1, 1)` que mezcla tres horas consecutivas en cada píxel para modelar el crecimiento, desplazamiento y disipación de la lluvia.

Al apilar varios bloques `(2+1)D` en múltiples escalas espaciales, la red aprende advección 3D real (una tormenta que se mueve 40 km por hora de oeste a este) consumiendo casi la mitad de VRAM que una 3D densa.

== Decisiones de ingeniería clave en PyTorch

Cuatro detalles prácticos evitan fallos típicos al entrenar redes de precipitación:

- *`GroupNorm` en lugar de `BatchNorm`:* Con tensores 5D `(B, M, T, H, W)` el tamaño de batch $B$ en GPU suele ser pequeño (2 a 8). `BatchNorm` estima medias y varianzas ruidosas cuando el batch es pequeño y mezcla estadísticas entre muestras distintas. `GroupNorm` normaliza grupos de canales dentro de cada muestra individual, siendo totalmente independiente del tamaño de batch.
- *Upsampling bilineal + Conv en lugar de `ConvTranspose`:* Las convoluciones transpuestas producen con frecuencia artefactos periódicos en forma de tablero de ajedrez (*checkerboard artifacts*) en campos físicos. Hacer `F.interpolate(..., mode="bilinear")` seguido de una convolución `(1, 3, 3)` elimina ese defecto por completo.
- *Cabeza de salida con ceros exactos:* Para la lluvia final en mm/h aplicamos $hat(y) = "ReLU"("raw" - b_0)$ o `ReLU` tras la última capa lineal. A diferencia de `Softplus` (que siempre es estrictamente mayor que cero y deja una llovizna residual en zonas secas), `ReLU` permite predecir *ceros exactos* en el 80% de píxeles secos. En la entrada de la capa de salida también podemos predecir un residuo sobre la precipitación gruesa interpolada o directamente en espacio $log(1 + y)$ y luego invertir con $"expm1"$.
- *Condicionamiento en el *lead time* $tau$:* Al evaluar o hacer ajuste fino sobre AIFS, los errores del pronóstico crecen del día 1 al día 6 (tal como muestra *SwAIther-Precip*, Assouline et al. 2026). Pasando $tau$ normalizado (por ejemplo $tau / 240$ h) mediante un embedding sinusoidal al bloque FiLM, la red aprende a abrir ligeramente la dispersión del ensamble y corregir el sesgo cuando el horizonte de pronóstico es más largo.

== Trazado completo de formas de tensores (ejemplo a 4 km sobre Alemania)

Para una malla de Alemania a $4$ km ($H = 224, W = 176$), ventana de $T = 6$ horas, lote $B = 2$ y $M = 4$ miembros por muestra:

#figure(
  table(
    columns: (28%, 32%, 40%),
    inset: 5.5pt,
    align: left,
    stroke: 0.5pt + rgb("#cbd5e0"),
    fill: (_, row) => if row == 0 { rgb("#edf2f7") } else { white },
    [*Etapa*], [*Forma del tensor*], [*Significado*],
    [Entrada alineada `[X_lin, ΔX, tp_6h/6, S, t_cyc]`], [`(2, C_in, 6, 224, 176)`], [Forzamiento AIFS/ERA5 + estáticos + tiempo.],
    [Repetición para $M=4$ miembros + ruido $z$], [`(8, C_in + C_z, 6, 224, 176)`], [Cada miembro $m$ recibe su propio mapa $z^((m))$ (`B * M = 8`).],
    [Encoder nivel 1 $arrow.r$ nivel 2 $arrow.r$ nivel 3], [`(8, 32, 6, 224, 176)` $arrow.r$ `(8, 64, 6, 112, 88)` $arrow.r$ `(8, 128, 6, 56, 44)`], [Compresión espacial $2 times$ por nivel manteniendo $T=6$ intacto.],
    [Bottleneck + FiLM($tau$, $z$)], [`(8, 256, 6, 28, 22)`], [Contexto sinóptico regional sobre toda Alemania.],
    [Decoder + Skip connections], [`(8, 32, 6, 224, 176)`], [Recupera la resolución de $4$ km con detalles orográficos.],
    [Cabeza final + reshape], [`(2, 4, 6, 224, 176)`], [Ensamble `(B, M, T, H, W)` en mm/h $gt.eq 0$, listo para `MultiscaleTrajectoryCRPSLoss`.],
  ),
  caption: [Evolución exacta de dimensiones de tensores dentro de `HourGlass-3D-UNet`.],
)

// ==================== CAPÍTULO 7 ====================
= Funciones de Pérdida Probabilísticas (`CRPS`, `Fair CRPS` y `afCRPS`)

== Definición matemática del CRPS y por qué es una regla estrictamente propia

Dada una distribución predictiva acumulada (CDF) $F(x) = P(hat(Y) lt.eq x)$ y una observación escalar real $y$, el *Continuous Ranked Probability Score (CRPS)* mide el área cuadrática entre la CDF predicha y la función escalón de la observación $bb(1)_(x gt.eq y)$:

$ "CRPS"(F, y) = integral_(-infinity)^(+infinity) (F(x) - bb(1)_(x gt.eq y))^2 dif x $

Tiene las mismas unidades que la variable física (mm/h) y se reduce exactamente al error absoluto $|hat(y) - y|$ cuando $F$ es una predicción determinista puntual. Su propiedad matemática fundamental (Gneiting y Raftery, 2007) es ser una *regla de puntuación estrictamente propia*: si $Y$ sigue una distribución verdadera $G$, entonces el valor esperado $EE_(Y tilde G)["CRPS"(F, Y)]$ alcanza su mínimo único cuando $F = G$.

Usando una identidad analítica conocida (representación de energía), el CRPS se reescribe en términos de valores esperados de muestras independientes $hat(Y), hat(Y)' tilde F$:

$ "CRPS"(F, y) = EE_F [ abs(hat(Y) - y) ] - frac(1, 2) EE_F [ abs(hat(Y) - hat(Y)') ] $

Esta forma es la que permite entrenar redes neuronales con PyTorch directamente sobre un ensamble finito de $M$ miembros $\{hat(y)^((1)), dots, hat(y)^((M))\}$, porque es diferenciable en casi todo punto respecto a cada miembro $hat(y)^((m))$.

== Del CRPS estándar al Fair CRPS y al Almost-Fair CRPS (`afCRPS`)

Si aproximamos la fórmula anterior con $M$ muestras finitas, la versión estándar empírica divide el término de dispersión por $2 M^2$:

$ "CRPS"_("est") = frac(1, M) sum_(m=1)^M |hat(y)^((m)) - y| - frac(1, 2 M^2) sum_(m=1)^M sum_(k=1)^M |hat(y)^((m)) - hat(y)^((k))| $

El problema de dividir por $M^2$ es que los $M$ pares diagonales ($m = k$) valen siempre cero ($|hat(y)^((m)) - hat(y)^((m))| = 0$). Cuando $M$ es grande (por ejemplo $M = 100$), esos $M$ ceros casi no afectan; pero en GPU solemos entrenar con $M = 2$ o $M = 4$. Con $M = 2$, la mitad de los términos del doble sumatorio son cero, lo que *subestima la dispersión a la mitad* e introduce un sesgo hacia ensambles demasiado estrechos.

La corrección exacta (Ferro, 2014) consiste en promediar únicamente sobre los $M(M - 1)$ pares distintos ($m eq.not k$), dando el *Fair CRPS*:

$ "fCRPS" = frac(1, M) sum_(m=1)^M |hat(y)^((m)) - y| - frac(1, 2 M (M - 1)) sum_(m=1)^M sum_(k=1)^M |hat(y)^((m)) - hat(y)^((k))| $

En el artículo de *AIFS-CRPS* (Lang et al., 2024), se observó que entrenar con `fCRPS` puro ($alpha = 1.0$) y $M$ muy pequeño puede producir ocasionalmente miembros extremos aislados (picos numéricos). Mezclar $95\%$ de `fCRPS` con $5\%$ de CRPS estándar resuelve esa inestabilidad manteniendo prácticamente intacta la insesgadez. Esa variante se llama *Almost-Fair CRPS (`afCRPS`)* y es la que ya implementamos en `src/precipscaler/losses/crps.py`:

$ "afCRPS"_alpha = frac(1, M) sum_(m=1)^M |hat(y)^((m)) - y| - (frac(alpha, 2 M (M - 1)) + frac(1 - alpha, 2 M^2)) sum_(m=1)^M sum_(k=1)^M |hat(y)^((m)) - hat(y)^((k))|, quad alpha = 0.95 $

#figure(
  image("figures/fig2_mse_vs_crps.png", width: 100%),
  caption: [Panel A y B: experimento real ejecutado con `almost_fair_crps` mostrando cómo MSE ignora el ruido $z$ y colapsa al promedio, mientras `afCRPS` recupera tanto el pico en 0 mm/h como la distribución de tormentas. Panel C: el CRPS estándar depende del tamaño $M$, mientras que `Fair CRPS` y `afCRPS` permanecen estables desde $M=2$.],
)

== Los cinco términos físicos de `MultiscaleTrajectoryCRPSLoss`

Aplicar `afCRPS` solo píxel a píxel y hora a hora calibra las distribuciones marginales individuales, pero no garantiza coherencia espacial entre píxeles vecinos ni conservación temporal dentro de las 6 horas. Por eso nuestra pérdida total suma cinco términos complementarios:

$ cal(L)_("total") = w_("pix") cal(L)_("afCRPS")^("pixel") + w_("log") cal(L)_("afCRPS")^("log1p") + w_("ms") frac(1, |cal(S)|) sum_(s in cal(S)) cal(L)_("afCRPS")^("pool"(s)) + w_("acc") cal(L)_("afCRPS")^(sum_(t=1)^6) + w_(Delta t) cal(L)_("afCRPS")^(Delta_t) $

+ *`pixel` (en mm/h físicos):* Calibra la intensidad local horaria y penaliza errores en lluvias intensas.
+ *`log_pixel` (en $ln(1 + y)$):* Evita que la red ignore lluvias ligeras y moderadas (0.5 a 5 mm/h) frente a aguaceros aislados de 40 mm/h.
+ *`multiscale` (pooling espacial $s in {2, 4, 8}$):* Promedia bloques de $2 times 2$, $4 times 4$ y $8 times 8$ píxeles antes de calcular `afCRPS`. Obliga a acertar el volumen de precipitación sobre subcuencas de varios tamaños y reduce el problema del doble castigo espacial.
+ *`accum` (acumulado de 6 horas):* Suma la predicción sobre cada bloque de 6 horas ($sum_(t=1)^6 hat(Y)_t^((m))$) y compara con el acumulado real de 6 h de RADOLAN. Garantiza que las 6 horas reconstruidas conserven el volumen total de lluvia.
+ *`delta_t` (evolución horaria):* Calcula `afCRPS` sobre las diferencias temporales $hat(Y)_t^((m)) - hat(Y)_(t-1)^((m))$ frente a $Y_t - Y_(t-1)$, premiando transiciones horarias físicamente suaves en lugar de campos que cambian de forma incoherente de una hora a otra.

Todos los términos reciben una *máscara booleana* que excluye automáticamente los píxeles fuera del alcance radar de RADOLAN (incluso si contienen `NaN` en el archivo original), asegurando que esos bordes nunca contaminen los gradientes.

// ==================== CAPÍTULO 8 ====================
= Métricas de Verificación Meteorológica e Hidrológica

En un artículo o tesis de hidrología (y en particular en la sesión *EGU27 HS3.3*), nunca basta con reportar una sola métrica. Evaluar un downscaler probabilístico de precipitación requiere comprobar cinco dimensiones distintas: exactitud determinista básica, habilidad probabilística global, calibración de la incertidumbre, realismo espacial a múltiples escalas y comportamiento en extremos hidrológicos.

== Métricas deterministas de referencia (sobre la media del ensamble o baselines)

Aunque no deben usarse como único criterio (por el doble castigo), se reportan siempre para comparar con literatura clásica sobre la media del ensamble $overline(y) = frac(1, M) sum_(m=1)^M hat(y)^((m))$:

- *MAE (Mean Absolute Error):* $"MAE" = frac(1, N) sum_(i=1)^N |overline(y)_i - y_i|$ (en mm/h; menos sensible a valores atípicos que RMSE).
- *RMSE (Root Mean Squared Error):* $"RMSE" = sqrt(frac(1, N) sum_(i=1)^N (overline(y)_i - y_i)^2)$ (en mm/h; penaliza fuertemente errores en picos).
- *Sesgo relativo (Relative Bias):* $"Bias" = (sum_i overline(y)_i - sum_i y_i) / sum_i y_i$ (en %; ideal igual a $0\%$). Comprueba si el modelo sobreestima o subestima el balance hídrico total sobre Alemania.

== Métricas probabilísticas puntuales

=== CRPS y CRPS Skill Score (CRPSS)

El *CRPS* promedio sobre el conjunto de prueba (calculado con $M = 16$ a $50$ miembros) resume simultáneamente exactitud y calibración (menor es mejor, óptimo $= 0$). Para expresar la mejora porcentual frente a un baseline de referencia (como AIFS interpolado bilinealmente y repartido uniformemente en 6 horas), usamos el *CRPS Skill Score (CRPSS)*:

$ "CRPSS" = 1 - frac("CRPS"_("modelo"), "CRPS"_("referencia")) $

Un $"CRPSS" = 0$ indica igual desempeño que el baseline; valores positivos (por ejemplo $0.35$, o $+35\%$ de mejora) cuantifican cuánto valor real aporta el downscaler; valores negativos indican que empeora respecto al baseline.

=== Brier Score (BS) y Brier Skill Score (BSS) por umbrales de lluvia

En hidrología suele interesar la probabilidad de superar umbrales concretos: lluvia detectable ($> 0.1$ mm/h), lluvia moderada ($> 1$ mm/h), lluvia fuerte ($> 5$ mm/h) y lluvia extrema ($> 10$ o $> 20$ mm/h). Para un umbral $u$, definimos la probabilidad predicha por el ensamble como la fracción de miembros que superan $u$, $p_i = frac(1, M) sum_(m=1)^M bb(1)_(hat(y)_i^((m)) > u)$, y el evento observado $o_i = bb(1)_(y_i > u) in {0, 1}$:

$ "BS"(u) = frac(1, N) sum_(i=1)^N (p_i - o_i)^2, quad "BSS"(u) = 1 - frac("BS"_("modelo")(u), "BS"_("referencia")(u)) $

Un Brier Score menor (óptimo $0$) y un BSS positivo muestran que las probabilidades de excedencia son útiles para alertas tempranas.

== Diagnósticos de calibración del ensamble

Un modelo puede tener buen CRPS y aun así ser demasiado confiado (subdisperso) o demasiado ruidoso (sobredisperso). Dos diagnósticos visuales estándar lo detectan de inmediato:

=== Relación Spread-Skill (*Spread-Skill Ratio*, SSR)

Para un ensamble bien calibrado de $M$ miembros, la desviación estándar promedio del ensamble (*Spread*) debe igualar al RMSE de la media del ensamble (*Skill*), con la corrección exacta por tamaño finito de muestra:

$ "Spread" = sqrt(frac(M + 1, M) dot frac(1, N) sum_(i=1)^N s_i^2), quad s_i^2 = frac(1, M - 1) sum_(m=1)^M (hat(y)_i^((m)) - overline(y)_i)^2, quad "SSR" = frac("Spread", "RMSE"(overline(y), y)) $

Un $"SSR" approx 1.0$ indica calibración ideal. Si $"SSR" < 1$, el ensamble es *subdisperso* (demasiado confiado: la realidad suele caer fuera del abanico de miembros). Si $"SSR" > 1$, es *sobredisperso* (demasiado ruidoso).

=== Histograma de rangos (*Rank Histogram* o diagrama de Talagrand)

En cada píxel y hora ordenamos los $M$ miembros predichos de menor a mayor y anotamos en cuál de los $M + 1$ intervalos cae la observación real $y$ (para empates en $0.0$ mm/h se asigna el rango al azar entre los miembros empatados para evitar sesgos artificiales). Si la observación y los miembros provienen de la misma distribución, todos los rangos ocurren con igual frecuencia (histograma *plano*): una forma de *U* revela subdispersión, una *campana* revela sobredispersión y una *inclinación* revela sesgo sistemático.

== Métricas espaciales y espectrales (evitando el doble castigo)

=== Fractions Skill Score (FSS)

El *FSS* (Roberts y Lean, 2008) es la métrica espacial estándar para verificar campos de lluvia kilométricos. En lugar de exigir que una tormenta caiga en el píxel exacto, fija un umbral de intensidad $u$ (por ejemplo $1$ o $5$ mm/h) y un tamaño de ventana cuadrada de $n times n$ píxeles (equivalente a escalas de $4, 8, 16, 32, 64$ km). En cada píxel $i$, calcula la *fracción* de píxeles dentro de la ventana $n times n$ que superan el umbral tanto en la observación ($O_i(n)$) como en la predicción ($M_i(n)$):

$ "FSS"(n, u) = 1 - frac(sum_i (M_i(n) - O_i(n))^2, sum_i M_i(n)^2 + sum_i O_i(n)^2) $

El FSS va de $0$ (sin acierto) a $1$ (acierto perfecto). Se considera que el pronóstico es hábil a la escala $n$ cuando supera el umbral útil $"FSS"_("uniform") = 0.5 + f_0 / 2$, donde $f_0$ es la fracción global del dominio que supera el umbral $u$. Graficar FSS en función de la escala en kilómetros muestra con precisión a partir de qué resolución espacial el modelo aporta valor real.

=== Espectro de potencia radial promedio (*RAPSD*)

Para comprobar si el modelo genera mapas con la textura física correcta en lugar de campos borrosos, calculamos la transformada de Fourier 2D de cada mapa de lluvia y promediamos su potencia espectral $|hat(P)(k_x, k_y)|^2$ en anillos de igual número de onda radial $k = sqrt(k_x^2 + k_y^2)$ (inverso de la longitud de onda espacial). En un gráfico log-log, una red entrenada con MSE cae bruscamente en los números de onda altos (escalas cortas de 2 a 10 km, señal de borrosidad), mientras que un buen generador probabilístico sigue de cerca la pendiente espectral de RADOLAN.

#figure(
  image("figures/fig3_verification_metrics.png", width: 100%),
  caption: [Tres diagnósticos esenciales de verificación: (A) interpretación del Rank Histogram, (B) mejora en Fractions Skill Score a través de escalas espaciales y (C) comparación del espectro de potencia radial (RAPSD) que delata el suavizado de los modelos MSE.],
)

== Métricas hidrológicas y de extremos

Para la sesión *HS3.3 (Deep Learning in Hydrology)* conviene incluir tres comprobaciones directamente relevantes para cuencas fluviales alemanas:

- *Sesgo en cuantiles extremos (P95, P99, P99.9 horario):* Compara la distribución de colas de cada miembro del ensamble (no de la media del ensamble, que siempre suaviza) frente a los cuantiles observados en RADOLAN.
- *Error de conservación del volumen de 6 horas:* Mide la diferencia entre $sum_(t=1)^6 hat(Y)_t^((m))$ promediado a la celda de $0.25 degree$ y el acumulado original $P^("coarse")_(6"h")$ de AIFS/ERA5.
- *Ciclo diurno estival y casos de estudio:* Promediar la precipitación horaria por hora del día (00 a 23 UTC) en verano (junio a agosto) verifica si el modelo reproduce el pico convectivo vespertino, y evaluar un evento extremo real (como la inundación del valle del Ahr de julio de 2021 o tormentas intensas recientes en el archivo de AIFS) proporciona la figura más convincente para un póster o artículo.

// ==================== CAPÍTULO 9 ====================
= Hoja de Ruta de Implementación y Receta Práctica para Colab Pro

== Organización modular del repositorio `src/precipscaler/`

Cada parte del proyecto se implementará en un módulo independiente acompañado de tests unitarios y de su notebook explicativo:

+ `src/precipscaler/losses/crps.py` *(completado en el Paso 1)*: `almost_fair_crps`, `log1p_precip` y `MultiscaleTrajectoryCRPSLoss`, junto con `notebooks/01_crps_loss.ipynb`.
+ `src/precipscaler/data/`: Conectores modulares para *ECMWF AIFS* (`dynamical-catalog`), *ERA5* (WeatherBench 2 / CDS) y *DWD RADOLAN / RADKLIM* (más una interfaz base `PrecipTargetSource` para poder añadir *IMERG V07* en el futuro sin cambiar el resto del código). Generará un almacén `Zarr` alineado sobre Alemania y un `Dataset` de PyTorch con ventanas de 6 h / 12 h (`notebooks/02_data_pipeline_germany.ipynb`).
+ `src/precipscaler/metrics/verification.py`: Implementación vectorizada de `CRPS`, `CRPSS`, `Brier Score`, `Spread-Skill Ratio`, `Rank Histogram`, `FSS` por escalas, `RAPSD` y cuantiles `P95/P99`, junto con los baselines (interpolación bilineal + reparto uniforme 6 h y U-Net determinista) en `notebooks/03_baselines_and_metrics.ipynb`.
+ `src/precipscaler/models/hourglass_unet.py`: Implementación de `HourGlass3DUNet` con bloques `(2+1)D`, modulación `FiLM` para ruido $z$ y *lead time* $tau$, y mezcla de ventanas de Hann (`notebooks/04_train_hourglass_unet_colab.ipynb`).
+ `notebooks/05_eval_aifs_germany.ipynb`: Evaluación completa sobre pronósticos históricos reales de AIFS, comparación frente a los baselines y figuras listas para el resumen de EGU27 y la tesis.

== Estrategia práctica de entrenamiento en Colab Pro (T4 / L4 / A100)

Para aprovechar al máximo tus unidades de cómputo sin desperdiciarlas en errores de configuración:

+ *Fase A (Depuración rápida a 4 km en T4 o L4):* La malla de Alemania a $4$ km mide aproximadamente $224 times 176$ píxeles. Permite entrenar el baseline determinista y la primera versión de `HourGlass3DUNet` (con $M = 4$ miembros, $T = 6$ horas y *mixed precision*) en menos de 1 a 2 horas por experimento, verificando que la pérdida baja, el `Spread-Skill Ratio` se acerca a $1$ y las curvas de `FSS` y `RAPSD` superan claramente a los baselines. Con esto tendrás resultados preliminares sólidos antes del cierre de abstracts de EGU27 (12 de enero de 2027).
+ *Fase B (Escalado a 2 km con recortes espaciales en L4 / A100):* Al pasar a $2$ km ($448 times 352$ píxeles), entrenamos muestreando recortes aleatorios de $128 times 128$ o $192 times 192$ píxeles (sobremuestreando horas con lluvia para que la red no pase el 85% del tiempo viendo mapas vacíos). Como la U-Net es completamente convolucional, en inferencia se aplica sobre todo el dominio de Alemania de una sola vez.
+ *Fase C (Ajuste fino en AIFS real con *lead time* $tau$):* Partiendo de los pesos preentrenados con ERA5 $arrow.r$ RADOLAN, realizamos *fine-tuning* con pares históricos de *AIFS (`dynamical.org`) $arrow.r$ RADOLAN* activando el condicionamiento en $tau$ (de $6$ h hasta $120$ h) para corregir el sesgo propio del pronóstico global.

#callout(
  "Nota sobre partición temporal (sin fuga de datos)",
  [En series meteorológicas nunca se deben mezclar horas aleatorias entre entrenamiento y prueba, porque dos horas consecutivas están altamente correlacionadas. Dividiremos siempre por años completos (por ejemplo: entrenamiento en 2016–2021, validación en 2022 y prueba independiente en 2023–2025, reservando además eventos específicos como julio de 2021 si se desea evaluar crecidas extremas fuera de muestra).]
)

// ==================== REFERENCIAS ====================
= Referencias Bibliográficas (Disponibles en `papers/`)

- *Addison, H., Kendon, E. J., y Watson, P. A. G. (2026).* Spatio-temporal precipitation downscaling at hourly resolution based on km-scale regional simulations. `arXiv:2610.26145`.
- *Assouline, D., Koch, E., Amato, F., Quarenghi, F., Nerini, D., Loiseau, T., van de Langemheen, K., y Beucler, T. (2026).* SwAIther-Precip: Lead-Time-Aware Bias Correction Enables Kilometer-Scale Downscaling of Global AI Precipitation Forecasts over Switzerland. `arXiv:2605.16163`.
- *Ferro, C. A. T. (2014).* Fair scores for ensemble forecasts. *Quarterly Journal of the Royal Meteorological Society*, 140(683), 1917–1923.
- *Glawion, L., Polz, J., Kunstmann, H., Fersch, B., y Chwala, C. (2024/2025).* Global spatio-temporal downscaling of ERA5 precipitation through generative AI (spateGAN-ERA5). *npj Climate and Atmospheric Science*, 8, 219 (`arXiv:2411.16098`).
- *Gneiting, T., y Raftery, A. E. (2007).* Strictly proper scoring rules, prediction, and estimation. *Journal of the American Statistical Association*, 102(477), 359–378.
- *Ingstad, M. S., et al. (2026).* HourGlass: A Probabilistic Data-Driven Temporal Downscaler for Global and Regional Weather Forecasting. `arXiv:2607.11457`.
- *Lang, S., et al. (2024).* AIFS-CRPS: Ensemble forecasting using a model trained with a loss function based on the Continuous Ranked Probability Score. `arXiv:2412.15832`.
- *Mardani, M., Brenowitz, N., Cohen, Y., Pathak, J., Chen, C.-Y., Liu, C.-C., Vahdat, A., Kashinath, K., Kautz, J., y Pritchard, M. (2023/2025).* Residual Corrective Diffusion Modeling for Km-Scale Atmospheric Downscaling (CorrDiff). `arXiv:2309.15214`.
- *Roberts, N. M., y Lean, H. W. (2008).* Scale-selective verification of rainfall accumulations from high-resolution forecasts of convective events. *Monthly Weather Review*, 136(1), 78–97.
- *Scharfmann, E. (2026).* Downscaling a Weather Forecasting Model (Hugging Face Blog y modelo `france-precipitation-downscaler`).
- *Schillinger, M., et al. (2025).* EnScale: Temporally-consistent multivariate generative downscaling via proper scoring rules. `arXiv:2509.26258`.
- *Srivastava, P., Yang, R., Kerrigan, G., Dresdner, G., McGibbon, J., Bretherton, C., y Mandt, S. (2024).* Precipitation Downscaling with Spatiotemporal Video Diffusion. `arXiv:2312.06071`.
