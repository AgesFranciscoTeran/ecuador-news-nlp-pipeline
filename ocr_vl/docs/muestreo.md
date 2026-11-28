# Muestreo: cómo se eligen las 1.800 páginas

## El criterio

**Proporcional al volumen real del archivo**, por celda (diario, año, mes), con un
mínimo de una página por celda con material.

Cada celda recibe páginas en proporción a las que aporta al total; las plazas que
sobran por redondeo van a las celdas con mayor resto decimal. Dentro de cada celda la
elección es aleatoria con semilla fija, de modo que la muestra es reproducible: misma
semilla, mismas imágenes.

```
cuota(celda) = mínimo + (N − mínimo × nº celdas) × páginas(celda) / páginas(total)
```

## Por qué proporcional y no uniforme

Un reparto uniforme daría el mismo peso a un mes con 40 páginas digitalizadas que a
uno con 4.000, y la muestra dejaría de parecerse al archivo. El proporcional conserva
la forma real del material; el mínimo por celda evita el efecto secundario de que las
épocas con poco material desaparezcan por completo.

## El coste del mínimo

Las dos cosas tiran en direcciones opuestas y conviene saber cuánto. Con tres diarios
y ~22 años hay unas **756 celdas** (diario × año × mes), de modo que el mínimo de 1
consume 756 de las 1.800 plazas: el **42% de la muestra se reparte de forma uniforme**
y solo el 58% restante sigue el volumen real. El script lo imprime y muestra el desvío
resultante por diario:

```
plazas fijadas por el mínimo: 756 de 1800 (42%)
diario            archivo   muestra   desvío
  El Comercio       44.0%     40.2%    -3.8 pts
  El Telégrafo      22.0%     25.4%    +3.4 pts
  El Universo       34.0%     34.3%    +0.3 pts
```

Unos pocos puntos de desvío son aceptables —y deseables, porque garantizan que cada
mes del archivo aparezca al menos una vez—, pero si el desvío llegara a dos dígitos
conviene decidir explícitamente:

- `--minimo 0` → proporcional puro; algunos meses quedan sin representar.
- `--celda diario_anio` → 63 celdas en vez de 756, el mínimo pasa a costar el 3,5%
  de la muestra y el reparto queda casi exactamente proporcional, a cambio de no
  garantizar cobertura mensual.

## Lo que el muestreo NO garantiza

No se puede estratificar por **tipo de página** (noticias, clasificados, avisos
judiciales, publicidad) porque eso no se conoce hasta después de procesar. Con 1.800
páginas repartidas por todo el archivo, los tipos deberían aparecer en proporción
parecida a la real, pero conviene comprobarlo después.

Tampoco garantiza cubrir todos los **rediseños de maqueta**: si un diario cambió de
formato a mitad de año, ambos formatos entran solo si el azar los toca.

## Verificación posterior recomendada

Una vez procesada la muestra, revisar:

- Reparto real por diario y año frente al del archivo completo (`datos/inventario.csv`).
- Cuántas páginas resultaron de clasificados o publicidad: si son muy pocas, la
  muestra quedó sesgada hacia páginas de noticias y conviene ampliarla.
- Páginas por década: si 2001–2005 aporta muy poco, puede deberse a que hay menos
  material digitalizado, lo que es información útil por sí misma.

## Variantes

```bash
# celda por diario y año, en vez de diario/año/mes
python scripts/muestrear.py datos/inventario.csv datos/muestra.csv 1800 --celda diario_anio

# más peso a las épocas con poco material
python scripts/muestrear.py datos/inventario.csv datos/muestra.csv 1800 --minimo 2

# otra muestra independiente, para validar sobre páginas no usadas antes
python scripts/muestrear.py datos/inventario.csv datos/muestra_b.csv 300 --semilla 7
```

Esta última variante es útil: **la muestra con la que se ajusta un pipeline no debería
ser la misma con la que se mide su calidad final**.
