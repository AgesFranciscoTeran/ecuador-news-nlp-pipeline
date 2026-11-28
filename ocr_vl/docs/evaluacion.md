# Evaluación: qué se midió, contra qué, y qué no

Cuatro niveles, de más a menos controlado. Cada uno dice algo distinto, y conviene no
mezclarlos: un error por carácter sobre 13 párrafos no es lo mismo que una señal
automática sobre 747.540 páginas.

| Nivel | Muestra | Referencia | Qué mide |
|---|---|---|---|
| 1. Piloto | 15 páginas | transcripción hecha a mano | exactitud del texto, bloques y fechas |
| 2. Validación externa | 60 páginas de la muestra 1 | LLM juez, verificado por una persona | exactitud a mayor escala |
| 3. Estabilidad | 100 páginas, 15 corridas | otra corrida del mismo pipeline | reproducibilidad |
| 4. Población | 747.540 páginas | ninguna: señales automáticas | fechado, vacíos, texto inventado |

---

## 1. Piloto: elección del motor y de la configuración

**Muestra.** 15 páginas (`muestra_5x3`): 5 de cada diario, de 2004 a 2022, elegidas para
cubrir maquetas distintas. Referencia transcrita a mano: 13 párrafos, 163 elementos de
página y las 15 fechas del folio. Ninguna de estas páginas entra en el inventario.

### Motores comparados (error por carácter en los 13 párrafos)

| Motor | CER |
|---|---|
| **PP-DocLayoutV3 + PaddleOCR-VL-1.6, configuración final** | **0,42%** |
| Qwen2.5-VL | 5,73% |
| dots.mocr | 12,09% |
| Docling + Surya (el OCR de la versión 1 del corpus) | 26,23% |
| olmOCR 2 | 47,11% |

El resultado de Docling + Surya es el motivo de esta segunda versión: el corpus 1 se
construyó con ese motor.

### Configuración (ablación sobre la misma muestra)

| Cambio | Efecto |
|---|---|
| `layout_unclip_ratio` 1,0 → **1,1** | CER 1,21% → **0,42%**: con 1,0 el recorte corta caracteres de los extremos de línea |
| `repetition_penalty` 1,0 → 1,05 / 1,1 | CER sube a 0,71% / 0,81%: en prensa la repetición es legítima (clasificados) |
| `use_doc_unwarping` activado | mejora el cuerpo pero destruye la franja superior: fechas 13/15 → 5/15 |
| `temperature` 0 | sin efecto apreciable en exactitud; se fija por reproducibilidad |

### Fechas: por qué una segunda pasada

El detector reduce la página a 800 × 800 px sin conservar la proporción: una página de
3.268 × 5.541 px se comprime ×4,1 a lo ancho y ×6,9 a lo alto, y la franja del folio
(~20 px) llega con 3 px. La segunda pasada procesa solo el 20% superior recortado.

| Franja superior | Fechas exactas |
|---|---|
| 6% | 13 / 15 |
| 10% | 14 / 15 |
| 15% – 30% | **15 / 15** |
| página completa | 13 / 15 |

El mínimo lo fija la portada, donde la fecha va bajo el logotipo, al 11% de la altura;
se usa 20% por margen. Regla necesaria: la fecha se toma del **bloque más alto** de la
franja, porque en las páginas de avisos judiciales cada aviso trae su propia fecha.

**Resultado del piloto:** CER 0,42% · 149 / 163 elementos hallados · 15 / 15 fechas.

---

## 2. Validación externa sobre la muestra 1

Fernando Soto, que propuso usar PaddleOCR-VL a partir de su prueba de concepto, evaluó
la salida de la muestra 1 (1.800 páginas, septiembre 2026) en **60 páginas**, con
transcripciones de referencia producidas por un LLM juez y verificadas por una persona:

| Métrica | Resultado |
|---|---|
| Error por carácter | **0,29%** |
| Detección de secciones (bloques) | **93,5%** |

La referencia la produjo un modelo, no una persona desde cero: puede favorecer a los
lectores basados en visión. Es la cifra más amplia disponible, no una medida definitiva.

---

## 3. Estabilidad entre corridas

En el grid search (`rendimiento.md`) las mismas 100 páginas se procesaron 15 veces. El
número de bloques por página fue idéntico en todas; el texto, ~96% similar por líneas
entre cualquier par de corridas, incluida la de septiembre. El detector es determinista;
el lector varía levemente por el *batching* de vLLM.

---

## 4. Señales sobre la población completa

`scripts/resumen_poblacion.py` agrega el `meta.json` de las 747.540 páginas. Ninguna de
estas cifras es una medida de exactitud: son señales que se pueden calcular sin
referencia.

### Fechado

| Origen de la fecha | Páginas | % |
|---|---|---|
| Folio impreso, coherente con la ruta | 694.323 | **92,9%** |
| Solo la ruta (no se leyó el folio) | 36.132 | 4,8% |
| Folio y ruta en conflicto → `revisar` | 17.085 | 2,3% |

Granularidad final: **día exacto en el 94,5%**, quincena 1,6%, mes 3,9%.

Por diario, el folio se lee en el 95,7% de El Comercio, 96,5% de El Universo y 84,6% de
El Telégrafo. **El Telégrafo 2018–2019 es el punto débil:** el folio se lee en solo el
4–6% de esas páginas y el 18–22% queda en `revisar`; probablemente un rediseño de
maqueta que mueve o cambia el formato de la fecha. Esas páginas tienen fecha a nivel de
la ruta.

### Volumen y páginas vacías

8.840 millones de caracteres y 65,8 millones de bloques (mediana: 10.012 caracteres y
75 bloques por página). Páginas casi vacías (<200 caracteres): 1.637 (0,22%); con menos
de 5 bloques: 1.962 (0,26%).

### Caracteres imposibles: indicio de texto inventado

`procesar.py` cuenta en cada página los caracteres que no pueden aparecer en prensa en
español: árabe, CJK, cirílico, griego, hebreo, kana y el carácter de reemplazo.

| | |
|---|---|
| Páginas con al menos uno | 381.248 (51%) |
| Proporción sobre todos los caracteres | **0,09%** |
| Páginas con más del 1% | 3.302 (0,44%) |
| Páginas con más del 10% | 1.329 (0,18%) |

Sobre la muestra 2 (1.800 páginas, 160.680 bloques), los caracteres sospechosos son
sobre todo árabes (14.055) y CJK (10.771), luego cirílicos (2.183) y de reemplazo (948).
La lectura: el lector **inventa caracteres sueltos** con frecuencia en zonas sin texto
legible (fotos, ruido, bordes), lo que afecta a la mitad de las páginas pero a una
fracción ínfima del texto; y **entra en bucle** en una minoría, las 1.329 páginas con
más del 10%, que son las candidatas a revisión o a reprocesar. Estas señales no
detectan texto inventado con alfabeto latino.

### Etiquetas de bloque (muestra 2)

| Etiqueta | Bloques | % del texto |
|---|---|---|
| `text` | 105.076 | 83% |
| `paragraph_title` | 21.066 | 2% |
| `image` (texto dentro de anuncios y fotos) | 12.638 | 4% |
| `vision_footnote` (pies de foto) | 6.921 | 2% |
| `doc_title` (titulares) | 5.854 | 1% |
| `header` (folio) | 4.258 | 0,7% |
| `table` | 1.024 | 5% |

Las etiquetas, las cajas y el orden de lectura se guardan por bloque en `*_res.json`:
son la materia prima para reconstruir artículos (paso siguiente del proyecto).
