"""Paso 5 · Verificación de un lote procesado.

No mide calidad de transcripción (eso exige referencias hechas a mano), sino las
señales que sí se pueden calcular solas: cobertura de fechas, indicios de que el
modelo inventó texto, páginas vacías y fallos.

Uso:
  python scripts/verificar.py <carpeta_salida>
"""

import json
import sys
from collections import Counter
from pathlib import Path


def main(salida: str) -> None:
    raiz = Path(salida)
    metas, errores = [], []
    for p in sorted(raiz.iterdir()):
        if not p.is_dir():
            continue
        if (p / "meta.json").exists():
            metas.append(json.loads((p / "meta.json").read_text()))
        elif (p / "error.txt").exists():
            errores.append((p.name, (p / "error.txt").read_text()[:120]))

    if not metas:
        print("no hay páginas procesadas en", raiz)
        return

    n = len(metas)
    fuentes = Counter(m["fecha_fuente"] for m in metas)
    corruptos = [m for m in metas if m["caracteres_corruptos"] > 0]
    vacias = [m for m in metas if m["caracteres"] < 200]
    pocos = [m for m in metas if m["bloques"] < 5]
    chars = sorted(m["caracteres"] for m in metas)
    segs = sorted(m["segundos"] for m in metas)

    print(f"páginas procesadas: {n}   ·   con error: {len(errores)}")
    print(f"\nfecha:")
    for k, v in fuentes.most_common():
        print(f"   {k:<10} {v:>6}  ({100 * v / n:.1f}%)")
    print(f"\ntexto: mediana {chars[n // 2]} caracteres por página  ·  "
          f"páginas casi vacías (<200): {len(vacias)}  ·  con menos de 5 bloques: {len(pocos)}")
    print(f"tiempo: mediana {segs[n // 2]:.1f} s por página  ·  total {sum(segs) / 3600:.1f} h de cómputo")

    print(f"\nindicios de texto inventado: {len(corruptos)} páginas con caracteres imposibles")
    for m in sorted(corruptos, key=lambda m: -m["caracteres_corruptos"])[:10]:
        print(f"   {m['caracteres_corruptos']:>5} caracteres  {m['imagen']}")

    if errores:
        print(f"\npáginas con error ({len(errores)}):")
        for nombre, e in errores[:10]:
            print(f"   {nombre}: {e}")

    print("\nQué revisar a mano: las páginas listadas arriba, y una decena al azar "
          "comparando el texto con la imagen.")


if __name__ == "__main__":
    main(*sys.argv[1:2])
