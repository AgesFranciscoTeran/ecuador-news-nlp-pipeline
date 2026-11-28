# Empezar aquí

Vas a procesar con OCR **1.800 páginas de prensa** y devolver el texto de cada una,
por bloques, con su fecha de publicación. Es una muestra representativa de las
747.543 páginas digitalizadas de El Comercio, El Telégrafo y El Universo (2001–2022).

**La muestra ya está elegida.** Viene en `datos/muestra.csv`. No hay que inventariar
ni muestrear nada: empiezas en el paso 3.

Tiempo: unos 20 minutos de preparación y algo más de una hora de cómputo.

---

## Lo que necesitas antes

| | |
|---|---|
| En tu máquina | Python 3.12 y Claude Code |
| Acceso | SSH al servidor con el H200, con tu usuario |
| Acceso | a tus imágenes, estén en el contenedor o sueltas en disco |
| En el H200 | una GPU con 16 GB libres (es compartido: hay que mirar antes) |

No hace falta instalar nada del lado de las imágenes: todo lo que se ejecuta allá va
por una tubería SSH.

---

## Paso A · Configurar (5 minutos, a mano)

```bash
unzip ocr-prensa-pipeline.zip && cd ocr-prensa-pipeline
cp config.example.env config.env
```

Abre `config.env` y completa las variables. Cada una está comentada; las que importan:

- `ORIGEN_SSH` y `ORIGEN_RUTA` — dónde están las imágenes. Si la muestra se sacó de
  `/home/fteran/dhub`, esa es la ruta.
- `ORIGEN_CONTENEDOR` — el nombre del contenedor, o vacío si las imágenes se ven
  directamente.
- `GPU_SSH` y `GPU_RUTA` — tu alias del H200 y tu carpeta de trabajo allí.

---

## Paso B · Lo demás, con Claude Code

Abre Claude Code en esta carpeta y pídele los pasos **de uno en uno**, revisando la
salida de cada uno antes de seguir. El detalle de cada paso está en
`docs/runbook.md`; Claude lo lee solo.

**1. Comprobar que las imágenes están donde dice la configuración**

> Lee `docs/runbook.md`. Antes de copiar nada, comprueba que las 1.800 rutas de
> `datos/muestra.csv` existen en el origen configurado en `config.env`.

Si falta alguna, para aquí y avisa: la muestra se sacó de un listado que puede estar
desactualizado.

**2. Copiar la muestra al H200** (paso 3 del runbook)

> Ejecuta el paso 3: copia al H200 las imágenes de `datos/muestra.csv` conservando su
> árbol de carpetas, y confirma que llegaron 1.800.

El árbol importa: es lo que lleva el diario, el año y el mes. No hay que aplanar los
nombres —`00979.jpg` se repite en decenas de carpetas—.

**3. Instalar el entorno en el H200** (`docs/entorno.md`)

> Lee `docs/entorno.md` e instala el entorno en el H200. Comprueba antes la versión
> del driver, que decide qué vLLM toca.

Se descargan dos modelos, ~1 GB. Es la parte más lenta y solo se hace una vez.

**4. Levantar el lector**

> Mira qué GPU está libre con `nvidia-smi`, ajusta `GPU_DISPOSITIVO` en `config.env` y
> levanta el servidor del lector. Espera a que responda.

**5. Procesar** (paso 4 del runbook)

> Ejecuta el paso 4 con 3 procesos en paralelo y ve informando del avance.

Poco más de una hora. Es reanudable: si algo se corta, el mismo comando retoma donde
quedó.

**6. Verificar** (paso 5 del runbook)

> Ejecuta el paso 5 y enséñame el informe.

---

## Qué mirar al final

| Señal | Qué esperar |
|---|---|
| Fecha resuelta | la mayoría desde la cabecera impresa; el resto, desde la ruta |
| Caracteres imposibles | unas pocas páginas; muchas indicarían texto inventado |
| Páginas casi vacías | casi ninguna |
| Páginas con error | ninguna |

Y **revisa a mano una decena de páginas al azar** comparando el texto con la imagen.
Es la única forma de detectar texto inventado que no contenga caracteres raros.

---

## Tres cosas que cuestan tiempo si no se saben

1. **No subas la concurrencia** de 10. El pipeline abre una petición por bloque y una
   página de clasificados tiene ~280; sin límite el servidor cierra conexiones y una
   página pasa de 7 segundos a 10 minutos.
2. **Elige una GPU libre.** El H200 lo comparten decenas de personas. Nunca toques
   procesos, entornos ni carpetas de otros usuarios.
3. **Lanza en segundo plano con `setsid nohup ... < /dev/null &`**, o la sesión SSH se
   queda colgada esperando.

El resto de trampas conocidas están en `docs/entorno.md`, y Claude las tiene en cuenta
si le dejas leer esa guía.

---

## Qué devolver

- `salida/` — una carpeta por página, con los bloques en JSON y su `meta.json`.
- Los logs de la corrida.
- Cualquier página que te haya parecido mal leída, con su nombre.
