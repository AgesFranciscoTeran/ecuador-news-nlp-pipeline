"""Resume el grid search: rendimiento por combinación y fidelidad del texto
frente a la corrida de septiembre (salida/), que usó CONC=10 y 3 procesos.

  python3 scripts/grid_resumen.py                       # ronda 1: grid/resultados
  python3 scripts/grid_resumen.py grid/resultados2      # otra carpeta de resultados
  (desde $OCR_RAIZ, la carpeta de trabajo)

Columnas:
  pag_min        páginas por minuto en régimen (sin contar la carga de modelos)
  s_pag          segundos medios por página y proceso
  igual_sept     % de páginas con texto idéntico al de septiembre
  chars_vs_sept  caracteres totales / caracteres de septiembre (1.00 = igual)
"""

import csv
import json
import sys
from pathlib import Path

RES = Path(sys.argv[1] if len(sys.argv) > 1 else "grid/resultados")
REF = Path("salida")


def texto(pag: Path) -> str:
    partes = []
    for f in sorted(pag.glob("*_res.json")):
        d = json.loads(f.read_text())
        partes += [b.get("block_content", "") for b in d.get("parsing_res_list", [])]
    return "\n".join(partes)


filas = list(csv.DictReader((RES / "resumen.csv").open()))
print(f"{'combinación':<12}{'ok':>5}{'err':>5}{'pared_s':>9}{'pag_min':>9}{'s_pag':>7}{'igual_sept':>12}{'chars_vs_sept':>15}")
for r in filas:
    tag = r.get("tag") or f"p{r['procesos_por_gpu']}_c{r['conc']}"
    d = RES / tag / "salida"
    metas = list(d.glob("*/meta.json"))
    if not metas:
        continue
    fin = [m.stat().st_mtime for m in metas]
    seg = [json.loads(m.read_text())["segundos"] for m in metas]
    ventana = max(fin) - min(f - s for f, s in zip(fin, seg))
    iguales = comparadas = c_new = c_ref = 0
    for m in metas:
        ref = REF / m.parent.name
        if not (ref / "meta.json").exists():
            continue
        a, b = texto(m.parent), texto(ref)
        comparadas += 1
        iguales += a == b
        c_new += len(a); c_ref += len(b)
    print(f"{tag:<12}{r['ok']:>5}{r['errores']:>5}{r['segundos_pared']:>9}"
          f"{len(metas) / ventana * 60:>9.1f}{sum(seg) / len(seg):>7.1f}"
          f"{(100 * iguales / comparadas if comparadas else 0):>11.0f}%"
          f"{(c_new / c_ref if c_ref else 0):>15.3f}")
