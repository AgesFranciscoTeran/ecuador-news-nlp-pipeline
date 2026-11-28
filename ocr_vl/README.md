# OCR de prensa, versión 2 — PP-DocLayoutV3 + PaddleOCR-VL

Procesa páginas de periódico escaneadas y devuelve, por página, el texto en bloques con
su etiqueta, su caja, su orden de lectura y la fecha de publicación resuelta.

**Estado (noviembre 2026): corrida completa.** 747.540 de 747.543 páginas procesadas en
12,4 días sobre dos GPU H200 compartidas. El resumen en inglés está en el
[README principal](../README.md); aquí van el método y la operación, en español.

---

## Qué hace

Dos modelos encadenados:

| Modelo | Papel |
|---|---|
| **PP-DocLayoutV3** | Detecta los bloques de la página, los etiqueta (titular, texto, foto, folio…) y les asigna orden de lectura |
| **PaddleOCR-VL-1.6** (0,9B) | Transcribe cada bloque recortado a resolución nativa; servido con vLLM |

Y dos pasadas por página: la página completa (bloques, texto y orden) y el 20% superior
recortado, solo para leer la fecha del folio, que en la página completa se pierde porque
el detector la reduce a 800 × 800 px. La fecha del folio se reconcilia con la que se
deduce de la ruta del archivo (`scripts/fechas.py`).

| Métrica | Resultado | Detalle |
|---|---|---|
| Error por carácter, piloto (13 párrafos transcritos a mano) | **0,42%** | frente a 26,23% de Docling + Surya |
| Error por carácter, 60 páginas de la muestra 1 | **0,29%** | referencia: LLM juez verificado por una persona |
| Fechas exactas desde el folio, piloto | **15 / 15** | con la pasada de cabecera |
| Fecha leída del folio, población | **92,9%** | 94,5% con día exacto |
| Caracteres imposibles, población | **0,09%** del texto | 0,18% de páginas con más del 10% |

Todo en [`docs/evaluacion.md`](docs/evaluacion.md).

---

## El flujo

0. **Reconocimiento** (`explorar.sh`, `diagnosticar.py`): describir el archivo sin abrir
   ninguna imagen y decidir si la fecha se puede deducir de las rutas. Solo lectura.
1. **Inventario** (`inventario.py`): diario, año y mes de cada ruta. 747.543 páginas,
   0 sin fecha, tras excluir la papelera, copias duplicadas y la revista Vistazo.
2. **Muestreo** (`muestrear.py`): proporcional por diario × año × mes, con mínimo uno
   por celda y semilla fija. `excluir.py` saca una muestra nueva disjunta de la anterior.
3. **Traslado** de las imágenes a la máquina con GPU.
4. **Proceso** (`procesar.py`): servidor del lector + las dos pasadas por página. A
   escala, `poblacion.sh` / `poblacion_ctl.sh` en contenedor.
5. **Verificación** (`verificar.py` para un lote, `resumen_poblacion.py` a escala).

[`docs/runbook.md`](docs/runbook.md) tiene los comandos y qué revisar en cada paso;
[`EMPEZAR.md`](EMPEZAR.md) es la guía corta para quien ejecuta una corrida.

---

## Muestras incluidas

| Archivo | Páginas | Semilla | Uso |
|---|---|---|---|
| `datos/muestra.csv` | 1.800 | 42 | validación (septiembre 2026) y grid search |
| `datos/muestra_2.csv` | 1.800 | 2026 | entrega para evaluación; disjunta de la 1, sin las 3 páginas con error |

Ambas cubren las 757 celdas diario × año × mes con un desvío de ≤ 1,3 puntos por diario
frente al archivo. Se versiona solo la lista de rutas, no las imágenes.

---

## Operación en el servidor compartido

Las corridas largas se hacen en un contenedor de la imagen del laboratorio, con los
entornos de Python montados desde el host (creados dentro de la imagen con
`instalar_contenedor.sh`, para heredar su GLIBC) y el archivo en solo lectura:

```bash
cp config.example.env config.env && set -a && . ./config.env && set +a
bash scripts/poblacion_ctl.sh lanzar     # prepara la lista y lanza el contenedor
bash scripts/poblacion_ctl.sh estado     # hechas / errores / ritmo / días restantes
bash scripts/poblacion_ctl.sh parar      # detiene; 'lanzar' retoma donde quedó
```

La configuración (4 procesos por GPU, CONC 10) salió de un grid search, y la decisión de
cuándo lanzar, de una semana de muestreo de uso de las GPU:
[`docs/rendimiento.md`](docs/rendimiento.md).

---

## Pruebas

```bash
python3 -m unittest discover -s ocr_vl/tests -v     # desde la raíz del repositorio
```

27 pruebas sin GPU ni imágenes: fecha desde la ruta (tomos numerados, quincenas, nombres
aplanados, la errata «octube»), fecha desde el folio (incluido el folio cortado en el
borde), reconciliación, y el muestreo (reparto, reproducibilidad, muestra disjunta).

---

## Estructura

```
EMPEZAR.md                   guía corta para ejecutar una corrida
config.example.env           rutas, alias SSH, GPU y parámetros
docs/runbook.md              los pasos 0–5, con comandos y verificaciones
docs/entorno.md              instalación, servidor del lector, configuración y trampas
docs/muestreo.md             cómo se define la muestra y por qué
docs/evaluacion.md           piloto, validación externa, estabilidad y señales de la población
docs/rendimiento.md          grid search, muestreo de GPU y la corrida completa
scripts/explorar.sh          paso 0, en el contenedor de origen (sh portable)
scripts/diagnosticar.py      paso 0, veredicto sobre si el archivo es fechable
scripts/inventario.py        paso 1
scripts/muestrear.py         paso 2
scripts/excluir.py           paso 2, muestra nueva sin repetir páginas
scripts/fechas.py            fecha desde la ruta y desde el folio, y su reconciliación
scripts/serve.sh             servidor del lector (vLLM) en el host
scripts/procesar.py          paso 4: las dos pasadas por página
scripts/verificar.py         paso 5, para un lote
scripts/resumen_poblacion.py paso 5, a escala
scripts/instalar.sh          entornos en el host
scripts/instalar_contenedor.sh  entornos dentro de la imagen del laboratorio
scripts/grid*.sh, grid_resumen.py  grid search de procesos × concurrencia
scripts/muestreo_gpu.sh      registro de uso de GPU, cada minuto
scripts/poblacion.sh         supervisor de la corrida completa (dentro del contenedor)
scripts/poblacion_ctl.sh     control de la corrida desde el host
datos/muestra*.csv           las dos muestras de 1.800 páginas
tests/                       pruebas con datos sintéticos
```

---

## Límites conocidos

- **La exactitud se midió en pocas páginas:** 15 con referencia hecha a mano y 60 con
  referencia de un LLM verificada por una persona. Sobre la población solo hay señales
  automáticas.
- **El Telégrafo 2018–2019:** el folio se lee en el 4–6% de las páginas; su fecha queda
  a nivel de la ruta.
- **Texto inventado:** el lector introduce caracteres sueltos de otros alfabetos en
  zonas sin texto y entra en bucle en ~0,2% de las páginas. Las señales no detectan
  texto inventado con alfabeto latino.
- **Texto dentro de anuncios y logotipos:** se captura de forma parcial.
- **3 páginas sin procesar** por cajas degeneradas del detector (`docs/rendimiento.md`).
- **Artículos:** la agrupación de bloques en artículos **no está incluida**; es el paso
  siguiente, con etiquetado humano.
- **Vistazo** (14.357 páginas) queda fuera: sus carpetas numeran ejemplares, no fechas.
