"""Paso 1 · Inventario del archivo completo.

Recorre el árbol de imágenes y extrae de cada ruta el diario, el año y el mes.
No abre las imágenes ni escribe nada en el origen: solo lista rutas.

Uso:
  python scripts/inventario.py /ruta/a/las/imagenes datos/inventario.csv
  python scripts/inventario.py --desde-listado rutas.txt datos/inventario.csv

La segunda forma sirve cuando las imágenes están en otra máquina: allí se genera
el listado con `find /ruta -iname '*.jpg' > rutas.txt` y aquí solo se analiza.
"""

import csv
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from fechas import parse_ruta  # noqa: E402

CAMPOS = ["ruta", "archivo", "periodico", "anio", "mes", "dia", "secuencia", "granularidad"]

# Carpetas que no deben entrar en el inventario. Se comparan contra cada componente
# de la ruta. Se excluyen por una razón concreta, no por precaución: duplicados que
# harían salir dos veces la misma página en la muestra, o material que no se puede
# fechar desde la ruta. Con --incluir-todo se desactivan.
EXCLUIR = {
    "$RECYCLE.BIN": "papelera de Windows: archivos borrados",
    "ImagesPeriodicosCompletoFaltantes": "copias con nombre aplanado, duplican el árbol principal",
    "muestra_5x3": "las 15 páginas del ground truth; ya se usaron para validar",
    "Vistazo ene 2001-abr 2006": "revista, y sus carpetas numeran ejemplares, no fechas",
}


def filas(rutas) -> list[dict]:
    out = []
    for r in rutas:
        p = Path(r)
        d = parse_ruta(str(p))
        out.append({"ruta": str(p), "archivo": p.name, "periodico": d.periodico,
                    "anio": d.anio, "mes": d.mes, "dia": d.dia,
                    "secuencia": d.secuencia, "granularidad": d.granularidad})
    return out


def resumen(fs: list[dict]) -> None:
    print(f"\n{len(fs)} imágenes")
    sin_periodico = sum(1 for f in fs if not f["periodico"])
    sin_anio = sum(1 for f in fs if not f["anio"])
    sin_mes = sum(1 for f in fs if not f["mes"])
    print(f"sin diario reconocido: {sin_periodico}  ·  sin año: {sin_anio}  ·  sin mes: {sin_mes}")
    if sin_periodico or sin_anio or sin_mes:
        print("⚠️  La convención de nombres no coincide con la esperada.")
        print("    Revisar scripts/fechas.py (listas PERIODICOS y MESES) ANTES de muestrear.")
        malas = [f["ruta"] for f in fs if not f["periodico"] or not f["anio"] or not f["mes"]]
        print("    ejemplos sin reconocer:")
        for r in malas[:: max(1, len(malas) // 5)][:5]:
            print(f"      {r}")
        # Los nombres de carpeta son la pista para arreglar el parser.
        niveles = Counter(p for r in malas[:2000] for p in Path(r).parts[1:-1])
        print("    carpetas más frecuentes en esas rutas: "
              + ", ".join(f"{n!r}" for n, _ in niveles.most_common(8)))
    print("\npáginas por diario y año:")
    c = Counter((f["periodico"], f["anio"]) for f in fs)
    for periodico in sorted({k[0] for k in c}, key=str):
        anios = sorted((a for (p, a) in c if p == periodico and a), key=int)
        total = sum(v for (p, a), v in c.items() if p == periodico)
        print(f"  {str(periodico):<16} {total:>7} páginas  ·  {len(anios)} años: "
              f"{anios[0] if anios else '—'}–{anios[-1] if anios else '—'}")
    faltan = [(p, a) for (p, a), v in sorted(c.items(), key=lambda x: str(x[0])) if v < 12]
    if faltan:
        print(f"\ncombinaciones diario/año con menos de 12 páginas: {len(faltan)}")


def descartar(rutas: list[str]) -> tuple[list[str], Counter]:
    """Aparta las rutas que caen bajo una carpeta excluida."""
    quedan, fuera = [], Counter()
    for r in rutas:
        partes = set(Path(r).parts)
        motivo = next((c for c in EXCLUIR if c in partes), None)
        if motivo:
            fuera[motivo] += 1
        else:
            quedan.append(r)
    return quedan, fuera


def main(*args: str) -> None:
    args = list(args)
    todo = "--incluir-todo" in args
    if todo:
        args.remove("--incluir-todo")
    if args and args[0] == "--desde-listado":
        rutas = [l.strip() for l in Path(args[1]).read_text().splitlines() if l.strip()]
        destino = Path(args[2])
    else:
        raiz = Path(args[0])
        rutas = [str(p) for p in sorted(raiz.rglob("*")) if p.suffix.lower() in (".jpg", ".jpeg", ".png")]
        destino = Path(args[1])

    if not todo:
        rutas, fuera = descartar(rutas)
        if fuera:
            print("excluidas del inventario:")
            for c, v in fuera.most_common():
                print(f"   {v:>7,}  {c}  —  {EXCLUIR[c]}")
            print("   (con --incluir-todo se inventarían igualmente)")

    fs = filas(rutas)
    destino.parent.mkdir(parents=True, exist_ok=True)
    with destino.open("w", newline="") as f:
        w = csv.DictWriter(f, CAMPOS)
        w.writeheader()
        w.writerows(fs)
    resumen(fs)
    print(f"\ninventario escrito en {destino}")


if __name__ == "__main__":
    main(*sys.argv[1:])
