# Rendimiento: grid search, disponibilidad de GPU y la corrida completa

Antes de lanzar las 747.543 páginas se midieron dos cosas: con qué configuración
rinden más las dos GPU asignadas, y cuándo están realmente libres en un servidor
compartido. Aquí están los métodos, las cifras y lo que no se pudo explicar.

---

## 1. Grid search de procesos y concurrencia

**Pregunta.** El pipeline tiene dos palancas: cuántos procesos cliente corren por GPU
contra el mismo servidor del lector (`PROCESOS`) y cuántas peticiones simultáneas
abre cada uno (`CONC`). ¿Qué combinación da más páginas por minuto sin errores ni
pérdida de texto?

**Diseño.** 100 páginas fijas (semilla 42) de la muestra 1, de modo que el texto se
puede comparar contra la corrida de septiembre. Un servidor vLLM por GPU (GPU 2 y 3),
y cada combinación procesa las 100 páginas desde cero. Se mide el ritmo **en régimen**
(páginas / ventana entre el inicio de la primera y el final de la última), que no
cuenta la carga de modelos.

- `scripts/grid_lanzar.sh` — prepara las 100 imágenes y lanza el contenedor
- `scripts/grid.sh` — dentro del contenedor: servidores + combinaciones
- `scripts/grid_resumen.py` — ritmo, segundos por página y fidelidad del texto

### Ronda 1 · 2, 3 y 4 procesos por GPU × CONC 10, 15 y 20

| Procesos por GPU | CONC 10 | CONC 15 | CONC 20 |
|---|---|---|---|
| 2 | 29,4 pág/min | 38,1 | 39,3 |
| 3 | 47,4 | 47,7 | 48,1 |
| **4** | **59,8** | 57,9 | 55,3 |

Las 9 combinaciones: 900 páginas, **0 errores**.

### Ronda 2 · 4, 5 y 6 procesos por GPU, CONC 10, dos repeticiones

| Procesos por GPU | Repetición 1 | Repetición 2 |
|---|---|---|
| 4 | 39,0 | 56,7 |
| 5 | 58,4 | 51,4 |
| 6 | 61,9 | 49,0 |

600 páginas, **0 errores**.

### Lectura

- **Los procesos pesan; la concurrencia, casi nada.** De 2 a 4 procesos por GPU el ritmo
  se duplica. CONC solo ayuda con 2 procesos; con 3 y 4 no cambia nada o empeora.
- **La meseta está en ~55–60 pág/min desde 4 procesos.** 5 y 6 no mejoran de forma
  consistente: la variación entre repeticiones (±10 pág/min) es mayor que la diferencia
  entre configuraciones.
- **La GPU no es el cuello de botella.** Durante la ronda 2 el uso de las GPU osciló
  entre 3% y 76%, casi siempre 30–60%. El límite está en los procesos cliente
  (detección de bloques, recortes, preparación de peticiones).
- **La primera combinación tras levantar los servidores siempre sale lenta** (29 y 39
  pág/min en cada ronda): es el calentamiento del servidor, no la configuración.
- **Ruido externo medido.** Durante la repetición 2 de 5 procesos apareció en la GPU 2
  un proceso de otro usuario que ocupó ~30 GB; el muestreador (sección 2) lo registró.

**Configuración elegida:** 4 procesos por GPU, CONC 10.

### ¿Cambia el texto con la concurrencia?

Con `temperature=0` cabría esperar texto idéntico entre corridas, y no lo es: solo el
12–30% de las páginas sale idéntico entre dos combinaciones. Pero:

| Comparación | Similitud por líneas (media) | p10 | Bloques por página |
|---|---|---|---|
| 2 procesos CONC 10 vs septiembre | 0,961 | 0,917 | idénticos |
| 4 procesos CONC 10 vs septiembre | 0,960 | 0,923 | idénticos |
| 2 procesos CONC 10 vs 4 procesos CONC 10 | 0,959 | 0,943 | idénticos |
| 4 procesos CONC 10 vs CONC 20 | 0,974 | 0,953 | idénticos |

Las combinaciones difieren **entre sí** tanto como contra septiembre, y el número de
bloques coincide en todas las páginas: el detector es determinista y las diferencias
están dentro del texto de cada bloque. La explicación más probable es el **no
determinismo numérico del *batching* de vLLM**: la composición del lote cambia el
resultado aun con temperatura 0. No depende de la concurrencia elegida. Esto mide
**estabilidad**, no exactitud; la exactitud se mide contra referencias (ver
`evaluacion.md`).

---

## 2. Muestreador de disponibilidad de GPU

**Pregunta.** En un servidor compartido por decenas de personas, ¿hay horas en las que
las GPU asignadas estén libres?

`scripts/muestreo_gpu.sh` registró cada minuto, durante 7 días (26 oct – 2 nov 2026),
memoria, uso y número de procesos de las 8 GPU. Solo lee `nvidia-smi` y `ps`. Para la
lectura se separan las muestras con y sin procesos de otros usuarios.

| | GPU 2 | GPU 3 |
|---|---|---|
| Muestras sin otros usuarios | 54% | 0% |
| Entre semana, por franja (0–6 h / 6–12 / 12–18 / 18–24) | 80% / 77% / 59% / 65% | 0% en todas |
| Fin de semana | 0–41%: otro proceso la ocupó casi todo el tiempo | 0% |
| Memoria que ocupan otros (media) | ~14 GB | ~56 GB |
| Uso de cómputo de otros (media) | 1,8% | 0,3% |

**Conclusión.** Los demás usuarios **reservan memoria pero casi no calculan**. La hora
de arranque importa poco: lo que limita es la memoria libre, y en ambas GPU sobraba para
el lector (~36 GB) y 4 procesos. Se decidió no esperar una ventana y lanzar.
Limitación: una sola semana, con un solo fin de semana.

---

## 3. La corrida completa

| | |
|---|---|
| Páginas en la lista | 747.543 (inventario sin Vistazo, duplicados ni papelera) |
| Procesadas | **747.540** |
| Con error | 3 (ver abajo) |
| Inicio → fin | 28 oct 2026 16:03 → 10 nov 2026 01:38 (UTC) · **12,4 días** |
| Configuración | 2 GPU H200 compartidas · 4 procesos por GPU · CONC 10 |
| Ritmo medio | **41,9 pág/min** |
| Tiempo por página (mediana / p90 / p99) | 7,5 s / 23,4 s / 45,3 s |
| Salida | 115 GB (~160 KB por página) |
| Reinicios del contenedor o relanzamientos de procesos | 0 |

`scripts/poblacion.sh` (supervisor dentro del contenedor) y `scripts/poblacion_ctl.sh`
(control desde el host: `lanzar`, `estado`, `logs`, `parar`). El diseño apunta a que una
corrida de dos semanas sobreviva sin intervención:

- **Reanudable:** una página con `meta.json` se salta; `lanzar` retoma donde quedó.
- **Tolerante a fallos:** una página que falla deja `error.txt` y el proceso sigue.
- **Supervisada:** un proceso caído se relanza (hasta 20 veces); si un servidor del
  lector deja de responder 3 veces seguidas, el supervisor sale con error y Docker
  (`--restart=on-failure`) reinicia el contenedor entero.
- **Aislada:** el contenedor no publica puertos (los servidores escuchan en su propia
  red), el archivo se monta en solo lectura y solo ve las GPU asignadas.

### Las 3 páginas que fallaron

En las tres el detector propuso una caja degenerada —27 × 5.447 px, 27 × 5.613 px y
2.705 × 10 px: un filete o el borde de una columna— y el procesador de imágenes del
lector la rechaza (error 400). Un bloque así hace fallar la página entera. Reintentar
no sirve: el detector es determinista. La corrección sería descartar bloques con esa
proporción antes de enviarlos; por 3 páginas de 747.543 se dejaron documentadas.

### Lo que no se explicó

El ritmo sostenido (41,9 pág/min) quedó un 25–30% por debajo de la meseta del grid
(55–60). No se diagnosticó la causa. Candidatas: carga de otros usuarios sostenida
durante dos semanas (el fin de semana la GPU 2 estuvo ocupada), la cola larga de
páginas lentas (p99 de 45 s, que en 100 páginas casi no aparece) o la contención de
CPU del host. El grid sirvió para elegir la configuración, pero **su cifra absoluta
sobreestimó el ritmo de una corrida larga**.
