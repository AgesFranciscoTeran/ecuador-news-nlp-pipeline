# Runbook · de las 760.000 imágenes a 1.800 páginas procesadas

Seis pasos, del 0 al 5. Conviene revisar la salida de cada uno antes de pasar al
siguiente. Todas las rutas y alias salen de `config.env`.

```bash
set -a && source config.env && set +a
```

---

## Paso 0 · Reconocimiento

Objetivo: saber qué hay ahí dentro y, sobre todo, **si la fecha se puede deducir de
las rutas**. Es la pregunta que decide si el resto del pipeline tiene sentido, y se
responde sin mover ni una imagen.

`scripts/explorar.sh` está escrito en `sh` portable a propósito: no usa bash, ni
`shuf`, ni opciones de GNU, de modo que corre dentro de cualquier contenedor, por
mínimo que sea. Se canaliza desde aquí, así que **no hay que copiar nada allá**:

```bash
# imágenes dentro de un contenedor, en otra máquina
ssh $ORIGEN_SSH "docker exec -i $ORIGEN_CONTENEDOR sh -s $ORIGEN_RUTA" \
  < scripts/explorar.sh > datos/reconocimiento.txt

# dentro de un contenedor local
docker exec -i $ORIGEN_CONTENEDOR sh -s $ORIGEN_RUTA < scripts/explorar.sh > datos/reconocimiento.txt

# directamente en un servidor, sin contenedor
ssh $ORIGEN_SSH "sh -s $ORIGEN_RUTA" < scripts/explorar.sh > datos/reconocimiento.txt

# en esta misma máquina
sh scripts/explorar.sh $ORIGEN_RUTA > datos/reconocimiento.txt
```

El informe trae: total de archivos, extensiones, profundidad de carpetas, primer
nivel bajo la raíz, tamaño estimado (medido sobre 20 archivos, porque `du` sobre
760.000 tarda) y unas 500 rutas repartidas por todo el árbol.

Y después, el veredicto:

```bash
python scripts/diagnosticar.py datos/reconocimiento.txt
```

Dice qué porcentaje de esas rutas se puede fechar, con qué granularidad (`dia`,
`quincena`, `mes`…), y si algo falla, qué carpetas aparecen en las rutas fallidas y
qué diarios habría que añadir a `PERIODICOS`.

| Veredicto | Qué hacer |
|---|---|
| Fechable tal cual (≥99%) | seguir al paso 1 |
| Se fecha el 80–99% | mirar las rutas fallidas: puede ser material suelto que no valga la pena |
| Menos del 80% | **ajustar `scripts/fechas.py` antes de continuar** |

**Si el informe sale vacío o da error**, casi siempre es una de tres: la ruta no
existe dentro del contenedor (se ejecutó en el host por error), el contenedor no
está levantado, o las imágenes están en otro punto del árbol. El propio script lo
dice y lista el contenido del primer nivel para orientar.

---

## Paso 1 · Inventario

Objetivo: saber cuántas páginas hay por diario, año y mes, y comprobar que la fecha
se puede deducir del nombre de los archivos.

Si las imágenes están en otra máquina, primero se genera allí el listado (solo lee
nombres, no abre imágenes):

```bash
ssh $ORIGEN_SSH "find $ORIGEN_RUTA -type f \( -iname '*.jpg' -o -iname '*.jpeg' -o -iname '*.png' \)" > datos/rutas.txt
wc -l datos/rutas.txt
```

Si viven dentro de un contenedor:

```bash
ssh $ORIGEN_SSH "docker exec $ORIGEN_CONTENEDOR find $ORIGEN_RUTA -type f -iname '*.jpg'" > datos/rutas.txt
```

Y luego:

```bash
python scripts/inventario.py --desde-listado datos/rutas.txt datos/inventario.csv
```

**Qué revisar antes de seguir.** El script imprime cuántas rutas quedaron sin diario,
sin año o sin mes reconocido. **Si esas cifras no son cero, hay que ajustar
`scripts/fechas.py`** antes de muestrear: procesar 1.800 páginas cuya fecha no se
puede resolver no sirve de nada. Para ayudar a corregirlo, imprime también ejemplos
de rutas fallidas y las carpetas que más se repiten en ellas.

Qué entiende el parser tal como está:

- Las dos disposiciones del archivo: **carpetas reales**
  (`.../El Comercio 2008/03 marzo/2008 03 marzo 16-31/00640.jpg`) y **nombre aplanado**
  (`El Comercio 2001-2022_El Comercio 2008_03 marzo_..._00640.jpg`).
- El diario, ignorando espacios y signos: `El Comercio`, `ElComercio` y `el_comercio`
  son lo mismo. Un diario que no esté en la lista `PERIODICOS` no se reconoce — ahí es
  donde hay que añadirlo.
- El mes **por su nombre**, no por el número de carpeta: en este archivo carpetas como
  `03 julio-septiembre` numeran tomos, no meses, y fiarse del número daría fechas
  falsas. Un mes en dígitos solo se acepta cuando va justo después del año y en
  ninguna parte de la ruta hay un mes escrito con letras.
- El rango de la colección (`2001-2022`) se descarta para que no se confunda con el año.
- Granularidad resultante por página: `dia`, `quincena`, `mes`, `anio` o `desconocida`.
  Las páginas con granularidad `mes` o peor dependen del folio impreso (paso 4) para
  tener fecha exacta.

---

## Paso 2 · Muestra

```bash
python scripts/muestrear.py datos/inventario.csv datos/muestra.csv $MUESTRA_N --semilla $MUESTRA_SEMILLA
```

Reparto proporcional al volumen real de cada (diario, año, mes), con un mínimo de una
página por celda para que ninguna época quede fuera. La semilla fija hace la muestra
reproducible: misma semilla, mismas imágenes.

**Qué revisar:** el reparto por diario y año que imprime. Si un año concentra una
proporción llamativa, suele indicar que el archivo tiene más material de ese año —
conviene confirmarlo contra el inventario antes de aceptarlo.

---

## Paso 3 · Traslado a la máquina con GPU

La lista de rutas sale de `datos/muestra.csv`, **relativas a la raíz del archivo**:
así el árbol se reconstruye igual del otro lado, y el árbol es justamente lo que
lleva el diario, el año y el mes.

```bash
tail -n +2 datos/muestra.csv | cut -d, -f1 | sed "s|^$ORIGEN_RUTA/||" > datos/muestra_rutas.txt
wc -l datos/muestra_rutas.txt          # deben ser 1.800
head -2 datos/muestra_rutas.txt        # no deben empezar por "/"
```

Y se copia en una sola tubería, sin escribir nada en el origen:

```bash
# imágenes dentro de un contenedor
ssh $ORIGEN_SSH "docker exec -i $ORIGEN_CONTENEDOR tar -czf - -C $ORIGEN_RUTA -T -" \
  < datos/muestra_rutas.txt \
  | ssh $GPU_SSH "mkdir -p $GPU_RUTA/entrada && tar -xzf - -C $GPU_RUTA/entrada"

# sin contenedor
ssh $ORIGEN_SSH "tar -czf - -C $ORIGEN_RUTA -T -" < datos/muestra_rutas.txt \
  | ssh $GPU_SSH "mkdir -p $GPU_RUTA/entrada && tar -xzf - -C $GPU_RUTA/entrada"
```

Comprobación, que debe dar **1800**:

```bash
ssh $GPU_SSH "find $GPU_RUTA/entrada -type f | wc -l"
ssh $GPU_SSH "du -sh $GPU_RUTA/entrada"
```

**No aplanar los nombres.** `00979.jpg` se repite en decenas de carpetas: el árbol es
lo que distingue una página de otra y lo que permite fecharla. `scripts/procesar.py`
recorre subcarpetas y nombra cada salida con la ruta relativa aplanada, de modo que
ninguna pisa a otra.

Si `tar` se queja de algún nombre con tildes, es cosa de la codificación del
contenedor: comprobar que ambos lados usan UTF-8 (`locale`) antes de darlo por bueno.

---

## Paso 4 · Proceso

Primero el servidor del lector (una sola vez, se queda corriendo). Ver
`docs/entorno.md` para la instalación y las trampas.

```bash
ssh $GPU_SSH "cd $GPU_RUTA && nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader"
```

Elegir una GPU libre y ajustar `GPU_DISPOSITIVO` en `config.env`. Luego:

```bash
ssh $GPU_SSH "cd $GPU_RUTA && GPU_MEM=$GPU_MEMORIA bash scripts/serve.sh \
  PaddlePaddle/PaddleOCR-VL-1.6 $PUERTO PaddleOCR-VL-1.6-0.9B $GPU_DISPOSITIVO --max-model-len 32768"
```

Esperar a que responda (no más de dos minutos):

```bash
ssh $GPU_SSH "until curl -s -m 2 http://127.0.0.1:$PUERTO/v1/models >/dev/null; do sleep 5; done; echo listo"
```

Y lanzar el proceso, repartido entre varios procesos en paralelo:

```bash
ssh $GPU_SSH "cd $GPU_RUTA && for i in \$(seq 0 \$(($PROCESOS-1))); do \
  CONC=$CONCURRENCIA FRANJA=$FRANJA_CABECERA SHARD=\$i/$PROCESOS \
  setsid nohup python scripts/procesar.py entrada salida http://127.0.0.1:$PUERTO/v1 \
  > logs/proceso_\$i.log 2>&1 < /dev/null & done"
```

Seguimiento:

```bash
ssh $GPU_SSH "cd $GPU_RUTA && tail -3 logs/proceso_*.log; ls salida | wc -l"
```

Es reanudable: si algo se corta, el mismo comando retoma donde quedó.

**Tiempo esperado:** ~7 s por página y proceso. Con 3 procesos, 1.800 páginas salen
en algo más de una hora.

### A escala: el archivo completo

Para cientos de miles de páginas no se trasladan imágenes: el contenedor monta el
archivo en solo lectura y procesa la lista del inventario (`LISTA=`, sin recorrer
carpetas, así se respetan las exclusiones). Un supervisor levanta un servidor del
lector por GPU, reparte la lista entre los procesos y los vigila.

```bash
bash scripts/poblacion_ctl.sh lanzar     # crea datos/poblacion_rutas.txt y lanza el contenedor
bash scripts/poblacion_ctl.sh estado     # hechas / errores / ritmo de la última hora / días restantes
bash scripts/poblacion_ctl.sh logs       # supervisor: relanzamientos y caídas
bash scripts/poblacion_ctl.sh parar      # detiene; 'lanzar' retoma donde quedó
```

La configuración por defecto (4 procesos por GPU, CONC 10) salió del grid search de
`docs/rendimiento.md`. Antes de cambiarla en otra máquina, repetir el grid con
`scripts/grid_lanzar.sh`: el óptimo depende de la CPU del host y de la carga de otros
usuarios.

---

## Paso 5 · Verificación

```bash
ssh $GPU_SSH "cd $GPU_RUTA && python scripts/verificar.py salida"
```

Qué mirar:

| Señal | Qué esperar | Si se desvía |
|---|---|---|
| Fecha desde la cabecera | la mayoría en `cabecera`; el resto en `ruta` | muchos `revisar` → la convención de nombres no coincide con el folio |
| Caracteres imposibles | alguno en ~la mitad de las páginas, ~0,1% del texto | páginas con más del 10% → el lector entró en bucle; revisarlas |
| Páginas casi vacías | casi ninguna | varias → comprobar si son publicidad a página completa o un fallo |
| Páginas con error | ninguna | leer `salida/<pagina>/error.txt` |

Además, **revisar a mano una decena de páginas al azar** comparando el texto con la
imagen. Es la única forma de detectar texto inventado que no contenga caracteres raros.

A escala, `verificar.py` lista demasiados casos; `scripts/resumen_poblacion.py` agrega
las mismas señales en distribuciones y, con `--muestra`, clasifica los caracteres
sospechosos por sistema de escritura (ver `docs/evaluacion.md`).

---

## Qué entregar

- `salida/<pagina>/*_res.json` — bloques con etiqueta, coordenadas, orden y texto.
- `salida/<pagina>/meta.json` — fecha resuelta, recuentos y señales de calidad.
- `datos/inventario.csv` y `datos/muestra.csv` — para poder reproducir la muestra.
- Los logs de la corrida.
