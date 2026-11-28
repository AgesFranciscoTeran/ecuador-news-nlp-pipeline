"""Paso 0 (segunda mitad) · ¿Se puede fechar este archivo?

Toma el informe que produce `scripts/explorar.sh` —o cualquier listado de rutas— y
comprueba si `scripts/fechas.py` sabe extraer diario, año y mes de esas rutas. Es la
decisión que hay que tomar antes de mover una sola imagen: si la fecha no se puede
resolver, procesar 1.800 páginas no sirve de nada.

Uso:
  python scripts/diagnosticar.py reconocimiento.txt
"""

import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from fechas import MESES, PERIODICOS, parse_ruta  # noqa: E402

IMAGENES = (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp", ".bmp")


def rutas_del_informe(texto: str) -> list[str]:
    """Extrae el bloque '== RUTAS ==' del informe, o trata el archivo como listado."""
    m = re.search(r"^== RUTAS ==\n(.*?)^== FIN RUTAS ==", texto, re.S | re.M)
    cuerpo = m.group(1) if m else texto
    return [l.strip() for l in cuerpo.splitlines() if l.strip().startswith("/") or "/" in l.strip()]


def _bajo(ruta: str, raiz: str) -> bool:
    try:
        Path(ruta).relative_to(raiz)
        return True
    except ValueError:
        return False


def raiz_comun(texto: str, rutas: list[str]) -> str:
    """La raíz del archivo: la que declara el informe, o el tronco común."""
    m = re.search(r"^== RAIZ ==\n(.+)$", texto, re.M)
    if m and all(_bajo(r, m.group(1).strip()) for r in rutas):
        return m.group(1).strip()
    partes = [Path(r).parts for r in rutas]
    comun = []
    for trozos in zip(*partes):
        if len(set(trozos)) != 1:
            break
        comun.append(trozos[0])
    return str(Path(*comun)) if comun else "/"


def main(informe: str) -> None:
    texto = Path(informe).read_text(errors="replace")
    rutas = rutas_del_informe(texto)
    if not rutas:
        print("No se encontraron rutas en", informe)
        print("Si es un informe de explorar.sh, revisar que llegue completo "
              "(debe terminar en '== FIN RUTAS =='). Si es un listado, una ruta por línea.")
        return

    # Si el informe trae el total real, la muestra representa a todo el archivo.
    m = re.search(r"^== TOTAL DE ARCHIVOS ==\n(\d+)", texto, re.M)
    total = int(m.group(1)) if m else None

    raiz = raiz_comun(texto, rutas)
    parsed = [(r, parse_ruta(r)) for r in rutas]
    ok = [(r, d) for r, d in parsed if d.periodico and d.anio and d.mes]
    sin_diario = [r for r, d in parsed if not d.periodico]
    sin_anio = [r for r, d in parsed if not d.anio]
    sin_mes = [r for r, d in parsed if not d.mes]

    print(f"muestra analizada: {len(rutas)} rutas"
          + (f"  ·  archivo completo: {total:,} archivos" if total else ""))
    no_img = [r for r in rutas if Path(r).suffix.lower() not in IMAGENES]
    if no_img:
        print(f"⚠️  {len(no_img)} de la muestra no parecen imágenes "
              f"(ej.: {Path(no_img[0]).name}). Filtrar por extensión al inventariar.")

    pct = 100 * len(ok) / len(rutas)
    print(f"\nfechables (diario + año + mes): {len(ok)} de {len(rutas)}  ({pct:.1f}%)")
    print(f"  sin diario: {len(sin_diario)}  ·  sin año: {len(sin_anio)}  ·  sin mes: {len(sin_mes)}")

    if ok:
        print("\ngranularidad de la fecha que sale de la ruta:")
        for g, v in Counter(d.granularidad for _, d in parsed).most_common():
            print(f"   {g:<12} {v:>5}  ({100 * v / len(parsed):.0f}%)")
        print("   ('mes' o menos significa que la fecha exacta depende del folio impreso)")

        print("\nejemplos bien leídos:")
        for r, d in ok[:: max(1, len(ok) // 5)][:5]:
            print(f"   {d.periodico} · {d.anio}-{str(d.mes).zfill(2)}"
                  + (f"-{str(d.dia).zfill(2)}" if d.dia else "")
                  + f"  ←  …/{'/'.join(Path(r).parts[-3:])}")

        print("\ncobertura de la muestra:")
        c = Counter((d.periodico, d.anio) for _, d in ok)
        for p in sorted({k[0] for k in c}, key=str):
            anios = sorted(a for (q, a) in c if q == p)
            print(f"   {str(p):<16} {anios[0]}–{anios[-1]}  ({len(anios)} años)")

    malas = [r for r, d in parsed if not (d.periodico and d.anio and d.mes)]
    if malas:
        print(f"\n─── {len(malas)} rutas sin fecha completa ───")
        print(f"   (rutas relativas a {raiz})")
        for r in malas[:: max(1, len(malas) // 6)][:6]:
            print(f"   {Path(r).relative_to(raiz) if _bajo(r, raiz) else r}")

        # Las carpetas que se repiten son la pista, pero solo las que hay POR DEBAJO
        # de la raíz: las de encima son comunes a todo y no dicen nada.
        relativas = [Path(r).relative_to(raiz).parts[:-1] if _bajo(r, raiz) else Path(r).parts[1:-1]
                     for r in malas]
        carpetas = Counter(p for partes in relativas for p in partes)
        comunes = [n for n, _ in carpetas.most_common(15)]
        print("\n   carpetas frecuentes bajo la raíz: " + ", ".join(repr(n) for n in comunes[:10]))

        print("\n   qué reconoce hoy scripts/fechas.py:")
        print(f"     diarios: {', '.join(PERIODICOS)}")
        print(f"     meses:   por su nombre en español ({len(MESES)} variantes, con y sin tilde)")
        if sin_diario:
            primeros = Counter(partes[0] for partes in relativas if partes)
            cands = [n for n, _ in primeros.most_common(6)
                     if not re.fullmatch(r"[\d\s\-._]+", n)][:5]
            print(f"\n   ➜ Si alguno de estos es un diario, añadirlo a PERIODICOS: "
                  f"{', '.join(repr(c) for c in cands) or '—'}")
        if sin_mes and not sin_diario:
            print("   ➜ Los meses no se leen. Puede que vayan en dígitos: el parser solo los "
                  "acepta justo después del año, porque en este archivo las carpetas "
                  "numeradas son tomos.")

    print("\n" + "─" * 60)
    if pct >= 99:
        print("VEREDICTO: el archivo es fechable tal cual. Continuar con el paso 1.")
    elif pct >= 80:
        print(f"VEREDICTO: se fecha el {pct:.0f}%. Revisar las rutas fallidas de arriba: "
              "puede ser material suelto y no valer la pena, o un patrón que conviene añadir.")
    else:
        print(f"VEREDICTO: solo se fecha el {pct:.0f}%. Ajustar scripts/fechas.py ANTES "
              "de inventariar y muestrear. Sin fecha, el texto no sirve para series mensuales.")


if __name__ == "__main__":
    main(*sys.argv[1:2])
