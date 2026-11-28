"""Paso 2 · Muestra proporcional al volumen real del archivo.

Reparte las N imágenes entre las celdas (diario, año, mes) en proporción al número
de páginas que cada celda aporta al archivo, con un mínimo por celda para que
ninguna época quede sin representar. Dentro de cada celda elige al azar con semilla
fija, de modo que la muestra es reproducible.

Uso:
  python scripts/muestrear.py datos/inventario.csv datos/muestra.csv 1800 --semilla 42
Opciones:
  --minimo N        páginas mínimas por celda con material (por defecto 1)
  --celda diario_anio_mes | diario_anio    granularidad del estrato
"""

import csv
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path


def reparto(conteo: dict, n: int, minimo: int) -> dict:
    """Reparto proporcional con mínimo garantizado y ajuste por restos."""
    celdas = {k: v for k, v in conteo.items() if v > 0}
    total = sum(celdas.values())
    if total == 0:
        return {}
    if minimo * len(celdas) > n:
        print(f"⚠️  El mínimo de {minimo} por celda exige {minimo * len(celdas)} imágenes "
              f"y se pidieron {n}. Se baja el mínimo a 0 y el reparto queda puramente proporcional.")
        minimo = 0
    libres = n - minimo * len(celdas)
    cuota, restos = {}, {}
    for k, v in celdas.items():
        exacto = libres * v / total
        cuota[k] = minimo + int(exacto)
        restos[k] = exacto - int(exacto)
    # Las plazas que sobran por redondeo van a las celdas con mayor resto.
    faltan = n - sum(cuota.values())
    for k in sorted(restos, key=lambda x: -restos[x])[:max(0, faltan)]:
        cuota[k] += 1
    # Ninguna celda puede aportar más páginas de las que tiene.
    for k in cuota:
        cuota[k] = min(cuota[k], celdas[k])
    return cuota


def main(inventario: str, destino: str, n: str = "1800", *opts: str) -> None:
    n = int(n)
    semilla = int(opts[opts.index("--semilla") + 1]) if "--semilla" in opts else 42
    minimo = int(opts[opts.index("--minimo") + 1]) if "--minimo" in opts else 1
    celda_tipo = opts[opts.index("--celda") + 1] if "--celda" in opts else "diario_anio_mes"

    filas = [r for r in csv.DictReader(open(inventario)) if r["anio"]]
    def clave(r):
        return (r["periodico"], r["anio"], r["mes"]) if celda_tipo == "diario_anio_mes" \
            else (r["periodico"], r["anio"])

    por_celda = defaultdict(list)
    for r in filas:
        por_celda[clave(r)].append(r)
    conteo = {k: len(v) for k, v in por_celda.items()}
    cuota = reparto(conteo, n, minimo)

    rnd = random.Random(semilla)
    muestra = []
    for k, c in cuota.items():
        muestra += rnd.sample(por_celda[k], c)
    muestra.sort(key=lambda r: r["ruta"])

    Path(destino).parent.mkdir(parents=True, exist_ok=True)
    with open(destino, "w", newline="") as f:
        w = csv.DictWriter(f, list(filas[0].keys()))
        w.writeheader()
        w.writerows(muestra)

    print(f"muestra de {len(muestra)} imágenes sobre {len(filas)} del archivo "
          f"({100 * len(muestra) / len(filas):.2f}%)  ·  semilla {semilla}  ·  celda: {celda_tipo}")
    print(f"celdas con material: {len(conteo)}  ·  celdas representadas: {sum(1 for c in cuota.values() if c)}")
    # El mínimo por celda desvía el reparto hacia lo uniforme: conviene verlo.
    arch = Counter(r["periodico"] for r in filas)
    mues = Counter(r["periodico"] for r in muestra)
    piso = minimo * sum(1 for c in cuota.values() if c)
    print(f"plazas fijadas por el mínimo: {piso} de {n} ({100 * piso / n:.0f}%) — "
          f"cuanto mayor sea, más se acerca el reparto a uno uniforme")
    print("\ndiario            archivo   muestra   desvío")
    for k in sorted(arch, key=str):
        a, m = 100 * arch[k] / len(filas), 100 * mues[k] / len(muestra)
        print(f"  {str(k):<16} {a:5.1f}%    {m:5.1f}%   {m - a:+5.1f} pts")

    print("\nreparto por diario y año:")
    c = Counter((r["periodico"], r["anio"]) for r in muestra)
    for periodico in sorted({k[0] for k in c}, key=str):
        anios = sorted(((a, v) for (p, a), v in c.items() if p == periodico), key=lambda x: x[0])
        total = sum(v for _, v in anios)
        print(f"  {str(periodico):<16} {total:>5} · " + " ".join(f"{a}:{v}" for a, v in anios))
    print(f"\nmuestra escrita en {destino}")
    print("La columna 'ruta' es la lista de archivos a copiar a la máquina con GPU.")


if __name__ == "__main__":
    main(*sys.argv[1:])
