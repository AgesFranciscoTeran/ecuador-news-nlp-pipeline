"""Quita del inventario las páginas de una muestra anterior y las que fallaron.

Sirve para sacar una muestra NUEVA que no repita ninguna página ya entregada:
se filtra el inventario y sobre el resultado se corre `muestrear.py` con otra
semilla. Así se hizo la muestra 2 (semilla 2026), disjunta de la 1 (semilla 42).

Uso:
  python3 scripts/excluir.py datos/inventario.csv datos/inventario_para_muestra_2.csv \
      --muestra datos/muestra.csv --errores salida_poblacion --origen /ruta/al/archivo
  python3 scripts/muestrear.py datos/inventario_para_muestra_2.csv datos/muestra_2.csv 1800 --semilla 2026
"""

import csv
import sys
from pathlib import Path, PurePosixPath


def nombre_salida(ruta: str, origen: str) -> str:
    """Carpeta de salida de una página: ruta relativa, sin extensión, '/' → '_'.

    Es el mismo nombre que da procesar.py. Se usa PurePosixPath para que el
    resultado no dependa del sistema operativo.
    """
    pre = origen.rstrip("/") + "/"
    rel = ruta[len(pre):] if ruta.startswith(pre) else ruta
    return str(PurePosixPath(rel).with_suffix("")).replace("/", "_")


def main(argv: list[str]) -> None:
    entrada, salida = argv[0], argv[1]
    opc = dict(zip(argv[2::2], argv[3::2]))
    previas = set()
    if "--muestra" in opc:
        with open(opc["--muestra"], encoding="utf-8") as f:
            previas = {r["ruta"] for r in csv.DictReader(f)}
    con_error = set()
    if "--errores" in opc:
        con_error = {e.parent.name for e in Path(opc["--errores"]).glob("*/error.txt")}
    origen = opc.get("--origen", "")

    quedan = de_muestra = de_error = 0
    with open(entrada, encoding="utf-8") as f, open(salida, "w", newline="", encoding="utf-8") as o:
        rd = csv.DictReader(f)
        w = csv.DictWriter(o, rd.fieldnames)
        w.writeheader()
        for r in rd:
            if r["ruta"] in previas:
                de_muestra += 1
            elif nombre_salida(r["ruta"], origen) in con_error:
                de_error += 1
            else:
                w.writerow(r)
                quedan += 1
    print(f"quitadas: {de_muestra} de la muestra anterior, {de_error} con error | quedan {quedan}")


if __name__ == "__main__":
    main(sys.argv[1:])
