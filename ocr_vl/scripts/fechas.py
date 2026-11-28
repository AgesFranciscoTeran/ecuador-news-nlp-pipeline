"""Fechas de publicación para las páginas del archivo de prensa.

Dos fuentes:
  1. Ruta/nombre del archivo: siempre trae periódico, año y mes; a veces
     quincena (1-15 / 16-31) o día exacto.
  2. Folio impreso en la cabecera de la página (texto OCR de la franja
     superior), p. ej. "Quito · Domingo 16 de marzo del 2008 · EL COMERCIO".

`reconciliar` combina ambas: la cabecera da el día exacto y la ruta sirve de
validación (la fecha de la cabecera debe caer dentro del rango de la ruta).

Uso:
  python3 scripts/fechas.py muestra_5x3/            # CSV con las fechas de ruta
  python3 scripts/fechas.py --test                  # pruebas con la muestra
"""

from __future__ import annotations

import csv
import re
import sys
import unicodedata
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path

MESES = {
    "enero": 1, "febrero": 2, "marzo": 3, "abril": 4, "mayo": 5, "junio": 6,
    "julio": 7, "agosto": 8, "septiembre": 9, "setiembre": 9, "octubre": 10,
    "octube": 10,  # errata real: "El Comercio 2022/10 octube" (1.008 páginas)
    "noviembre": 11, "diciembre": 12, "dicembre": 12,
}
PERIODICOS = ("El Comercio", "El Telégrafo", "El Universo")


def _norm(s: str) -> str:
    """Minúsculas y sin tildes (tolera OCR y nombres inconsistentes)."""
    s = unicodedata.normalize("NFKD", s)
    return "".join(c for c in s if not unicodedata.combining(c)).lower()


# --------------------------------------------------------------------------
# 1. Fecha desde la ruta
# --------------------------------------------------------------------------

@dataclass
class FechaRuta:
    archivo: str
    periodico: str | None
    anio: int | None
    mes: int | None
    dia: int | None          # día exacto, si la ruta lo trae
    dia_desde: int | None    # rango (quincena), si lo trae
    dia_hasta: int | None
    secuencia: int | None    # n.º de imagen dentro del tomo
    granularidad: str        # "dia" | "quincena" | "mes" | "anio" | "desconocida"


def parse_ruta(nombre: str) -> FechaRuta:
    """Extrae periódico, año, mes y día de una ruta o de un nombre de archivo.

    Acepta las dos formas que aparecen en el archivo:
      - carpetas reales:  .../El Comercio 2008/03 marzo/2008 03 marzo 16-31/00640.jpg
      - nombre aplanado:  El Comercio 2001-2022_El Comercio 2008_03 marzo_..._00640.jpg
    Se normalizan separadores de carpeta y guiones bajos al mismo símbolo.
    """
    ruta = unicodedata.normalize("NFC", str(nombre))
    stem = Path(ruta).stem
    partes = [x for x in re.split(r"[/\\_]", ruta.replace(Path(ruta).suffix, "")) if x.strip()]

    # Se comparan sin espacios ni signos: "El Comercio", "ElComercio" y
    # "el_comercio" son el mismo diario.
    plano = re.sub(r"[^a-z0-9]", "", _norm(ruta))
    periodico = next((p for p in PERIODICOS
                      if re.sub(r"[^a-z0-9]", "", _norm(p)) in plano), None)

    secuencia = None
    if partes and re.fullmatch(r"\d{4,6}", partes[-1]):
        secuencia = int(partes[-1])
        partes = partes[:-1]

    # Rango de la colección ("2001-2022"): no es el año de la página.
    partes = [x for x in partes if not re.fullmatch(r"\s*(19|20)\d{2}\s*-\s*(19|20)\d{2}\s*", x)]
    for x in list(partes):
        if re.search(r"(19|20)\d{2}\s*-\s*(19|20)\d{2}", x):
            partes[partes.index(x)] = re.sub(r"(19|20)\d{2}\s*-\s*(19|20)\d{2}", " ", x)

    anio = None
    for x in reversed(partes):
        m = re.search(r"\b(19|20)\d{2}\b", x)
        if m:
            anio = int(m.group(0))
            break

    # Mes por NOMBRE, nunca por número: las carpetas numeradas son índices de tomo.
    mes = None
    for x in partes:
        for palabra in re.findall(r"[a-záéíóúñü]+", _norm(x)):
            if palabra in MESES:
                mes = MESES[palabra]

    # Mes numérico: solo si en toda la ruta no hay ningún mes escrito con letras.
    # En este archivo las carpetas numeradas son índices de tomo ("03 julio-
    # septiembre"), por eso la regla no se aplica cuando hay nombre de mes.
    if mes is None and anio is not None:
        for x, sig in zip(partes, partes[1:]):
            if re.search(r"\b(19|20)\d{2}\b", x) and re.fullmatch(r"\s*(0[1-9]|1[0-2])\s*", sig):
                mes = int(sig)

    dia = dia_desde = dia_hasta = None
    for x in partes:
        x = x.strip()
        if re.fullmatch(r"\d{1,2}", x) and 1 <= int(x) <= 31:
            dia = int(x)
        m = re.search(r"\b(\d{1,2})\s*-\s*(\d{1,2})$", x)
        if m and int(m.group(1)) <= 31 and int(m.group(2)) <= 31:
            dia_desde, dia_hasta = int(m.group(1)), int(m.group(2))

    if dia and anio and mes:
        gran = "dia"
    elif dia_desde and anio and mes:
        gran = "quincena"
    elif anio and mes:
        gran = "mes"
    elif anio:
        gran = "anio"
    else:
        gran = "desconocida"

    return FechaRuta(Path(ruta).name, periodico, anio, mes, dia, dia_desde, dia_hasta, secuencia, gran)


# --------------------------------------------------------------------------
# 2. Fecha desde el texto de la cabecera (OCR)
# --------------------------------------------------------------------------

_DIAS_SEMANA = r"(?:lunes|martes|miercoles|jueves|viernes|sabado|domingo)"
_MES_RE = "|".join(sorted(MESES, key=len, reverse=True))
_FECHA_RE = re.compile(
    rf"(?:{_DIAS_SEMANA}[\s,.]*)?"
    rf"(\d{{1,2}})\s*(?:de\s+)?({_MES_RE})\s*(?:de[l]?\s+)?((?:19|20)\d{{2}})",
    re.IGNORECASE,
)


def fechas_en_texto(texto: str) -> list[date]:
    """Todas las fechas completas 'D de MES de[l] AAAA' en un texto."""
    out = []
    for d, m, a in _FECHA_RE.findall(_norm(texto)):
        try:
            out.append(date(int(a), MESES[m], int(d)))
        except ValueError:
            pass
    return out


# Día + mes sin año: solo con día de la semana delante. Sin esa condición se cuelan
# calles y avenidas con fecha (Av. 6 de Diciembre, 10 de Agosto, 9 de Octubre, 24 de Mayo…).
_DIA_MES_RE = re.compile(rf"{_DIAS_SEMANA}[\s,.]*(\d{{1,2}})\s*(?:de\s+)?({_MES_RE})\b", re.IGNORECASE)


def fecha_cabecera(texto_cabecera: str, anio_ruta: int | None = None) -> date | None:
    """Primera fecha de la franja superior de la página.

    Si la cabecera está cortada ("jueves 4 de noviembre de", "del 2"), se usa
    día de la semana + día + mes de la cabecera y el año de la ruta.
    """
    fechas = fechas_en_texto(texto_cabecera)
    if fechas:
        return fechas[0]
    m = _DIA_MES_RE.search(_norm(texto_cabecera))
    if m and anio_ruta:
        try:
            return date(anio_ruta, MESES[m.group(2)], int(m.group(1)))
        except ValueError:
            pass
    return None


# --------------------------------------------------------------------------
# 3. Reconciliación
# --------------------------------------------------------------------------

def reconciliar(ruta: FechaRuta, cabecera: date | None) -> tuple[date | None, str, str]:
    """Devuelve (fecha, granularidad, estado).

    estado: "ok" (la cabecera coincide con la ruta), "solo_ruta",
            "solo_cabecera", "conflicto" (revisar a mano).
    """
    if cabecera is None:
        if ruta.granularidad == "dia":
            return date(ruta.anio, ruta.mes, ruta.dia), "dia", "solo_ruta"
        if ruta.anio and ruta.mes:
            return date(ruta.anio, ruta.mes, 1), ruta.granularidad, "solo_ruta"
        return None, "desconocida", "sin_fecha"

    if not (ruta.anio and ruta.mes):
        return cabecera, "dia", "solo_cabecera"

    coincide = (cabecera.year, cabecera.month) == (ruta.anio, ruta.mes)
    if ruta.dia is not None:
        coincide = coincide and cabecera.day == ruta.dia
    elif ruta.dia_desde is not None:
        coincide = coincide and ruta.dia_desde <= cabecera.day <= ruta.dia_hasta

    if coincide:
        return cabecera, "dia", "ok"
    # En conflicto se confía en la ruta (a nivel mes) y se marca para revisión.
    return date(ruta.anio, ruta.mes, ruta.dia or 1), ruta.granularidad, "conflicto"


# --------------------------------------------------------------------------
# CLI / pruebas
# --------------------------------------------------------------------------

# Cabeceras transcritas a mano de muestra_5x3 (lo que debería devolver el OCR).
_CABECERAS_MUESTRA = {
    "00640": "Quito · Domingo 16 de marzo del 2008 | EL COMERCIO | CUADERNO 3 | 29",
    "00120": "Lunes 18 de agosto del 2008 | EL COMERCIO | CUADERNO 1 | 3",
    "00566": "CLASIFICADOS Quito · Domingo 14 de septiembre del 2008 | EL COMERCIO | CUADERNO 4 | 11",
    "00300": "EL COMERCIO Sábado 9 de agosto del 2014 | EL COMERCIO // 31",
    "00656": "REFORMAS TRIBUTARIAS Miércoles 20 de abril del 2022 | 5",
    "00727": "4-B Deportes Santiago de Guayaquil, lunes 30 de agosto del 2004 EL TELÉGRAFO",
    "00124": "Santiago de Guayaquil, domingo 6 de marzo del 2005",
    "01028": "El Telégrafo Ecuador, lunes 26 de mayo de 2008 ESPECTÁCULOS 35",
    "00103": "26 Gaceta El Teleg Ecuador, jueves 4 de noviembre de",  # cortada en el borde
    "00368": "SOCIEDAD El Telégrafo | lunes 10 de junio del 2013 | 23",
    "00715": "14A | EL UNIVERSO Domingo 18 de septiembre del 2005",
    "00759": "12B | EL UNIVERSO Sábado 19 de agosto del 2",  # cortada en el borde
    "00339": "8 EL UNIVERSO Sábado 9 de agosto del 2008 MIGRACIÓN",
    "00076": "EL UNIVERSO Jueves 3 de junio del 2010 EL PAÍS 9",
    "00966": "EL UNIVERSO Sábado 31 de diciembre de 2022 OPINIÓN 11",
}


def _test(carpeta: Path) -> int:
    fallos = 0
    print(f"{'secuencia':>9}  {'ruta':<22} {'cabecera':<12} {'final':<12} {'gran.':<9} estado")
    for f in sorted(carpeta.glob("*.jpg")):
        r = parse_ruta(f.name)
        cab = fecha_cabecera(_CABECERAS_MUESTRA.get(f"{r.secuencia:05d}", ""), r.anio)
        final, gran, estado = reconciliar(r, cab)
        ruta_txt = f"{r.anio}-{r.mes:02d}" + (
            f"-{r.dia:02d}" if r.dia else f" [{r.dia_desde}-{r.dia_hasta}]" if r.dia_desde else "")
        print(f"{r.secuencia:>9}  {ruta_txt:<22} {str(cab):<12} {str(final):<12} {gran:<9} {estado}")
        if estado in ("conflicto", "sin_fecha"):
            fallos += 1
    return fallos


def main(argv: list[str]) -> int:
    if argv and argv[0] == "--test":
        carpeta = Path(argv[1]) if len(argv) > 1 else Path(__file__).parent.parent / "muestra_5x3"
        return 1 if _test(carpeta) else 0
    if not argv:
        print(__doc__)
        return 2
    w = csv.DictWriter(sys.stdout, fieldnames=list(FechaRuta.__dataclass_fields__))
    w.writeheader()
    for arg in argv:
        p = Path(arg)
        for f in sorted(p.rglob("*.jpg") if p.is_dir() else [p]):
            w.writerow(asdict(parse_ruta(str(f.relative_to(p) if p.is_dir() else f))))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
