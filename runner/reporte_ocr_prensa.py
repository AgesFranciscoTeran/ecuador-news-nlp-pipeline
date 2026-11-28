#!/usr/bin/env python3
"""
reporte_ocr_prensa.py — Reporte de calidad del corpus OCR de prensa DESPUÉS de
la limpieza. Equivalente a reporte_calidad.py, adaptado al esquema del corpus
de periódicos.

Diferencias con las otras herramientas:
  * auditar_calidad.py compara DOS corpus entre sí (OCR contra webscraping).
    Aquí no hay comparación: se describe y se audita un solo corpus.
  * reporte_calidad.py espera el esquema de la Asamblea (un documento por
    fila). Aquí la unidad natural es la PÁGINA escaneada: las filas que
    comparten `path` son secciones de la misma imagen, así que se agrupan.

Entrada: csv_corpus/corpus_limpio.csv (solo OCR, ya limpio) o el corpus
maestro, del que se toman únicamente las filas con origen=ocr.

MÉTRICA. Sin transcripción de referencia, la calidad se estima por
plausibilidad léxica: qué porcentaje de los tokens con letras son palabras
posibles en español, descontando los caracteres fuera del repertorio del
idioma. Es la misma métrica usada en el resto del proyecto, de modo que las
cifras son comparables entre corpus.

Salidas en --out-dir:
  reporte_ocr.txt            resumen ejecutivo
  calidad_por_pagina.csv     una fila por página escaneada, de peor a mejor
  muestra_verificacion.csv   extractos al azar con semilla fija

Uso:
  python3 reporte_ocr_prensa.py --csv csv_corpus/corpus_limpio.csv \\
      --out-dir reporte_ocr
"""
import argparse
import csv
import random
import re
import statistics
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional

csv.field_size_limit(sys.maxsize)

PERMITIDOS = set(
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
    "ÁÉÍÓÚÜÑáéíóúüñ0123456789"
    " \t\n\r.,;:¡!¿?()[]{}\"'`´«»“”‘’%$€#@&+*=_/\\<>~^°ºª©®™·—–\u00ad…\u00a0-|"
)
VOCALES = set("aáeéiíoóuúü")
CONS5_RE = re.compile(r"[bcdfghjklmnñpqrstvwxyz]{5,}", re.IGNORECASE)
TOKEN_RE = re.compile(r"[A-Za-zÁÉÍÓÚÜÑáéíóúüñ0-9]+")
MONOSILABAS_1 = {"a", "e", "o", "u", "y"}
CAPA_ESTRICTA = {"header", "pagina_anterior", "retro"}
CAPA_EXTENDIDA = CAPA_ESTRICTA | {"cuerpo", "cuerpo_ant", "cuerpo_retro"}


def es_palabra_valida(tok: str) -> bool:
    if not tok.isalpha():
        return False
    if len(tok) == 1:
        return tok.lower() in MONOSILABAS_1
    if len(tok) > 24:
        return False
    if tok.isupper() and 2 <= len(tok) <= 6:
        return True
    low = tok.lower()
    if not any(c in VOCALES for c in low):
        return False
    if CONS5_RE.search(low):
        return False
    return True


class Pagina:
    __slots__ = ("path", "periodico", "fecha", "fuente", "flags", "secciones",
                 "chars", "raros", "digitos", "tok_alfa", "tok_num", "validas",
                 "mezcla", "uni_malas", "muestra")

    def __init__(self, path: str, periodico: str, fecha: str, fuente: str):
        self.path, self.periodico = path, periodico
        self.fecha, self.fuente = fecha, fuente
        self.flags: Counter = Counter()
        self.secciones = 0
        self.chars = self.raros = self.digitos = 0
        self.tok_alfa = self.tok_num = self.validas = 0
        self.mezcla = self.uni_malas = 0
        self.muestra = ""

    def sumar(self, texto: str, flags: str) -> None:
        self.secciones += 1
        for f in (flags or "").split(";"):
            if f:
                self.flags[f] += 1
        self.chars += len(texto)
        for c in texto:
            if c.isdigit():
                self.digitos += 1
            elif c not in PERMITIDOS:
                self.raros += 1
        for t in TOKEN_RE.findall(texto):
            if not any(c.isalpha() for c in t):
                self.tok_num += 1
                continue
            self.tok_alfa += 1
            if any(c.isdigit() for c in t):
                self.mezcla += 1
            elif es_palabra_valida(t):
                self.validas += 1
            elif len(t) == 1:
                self.uni_malas += 1
        if len(self.muestra) < 900:
            self.muestra += " " + texto

    @property
    def score(self) -> float:
        if not self.tok_alfa:
            return 0.0
        s = 100.0 * self.validas / self.tok_alfa
        if self.chars:
            s -= 3.0 * self.raros * 100.0 / self.chars
        return max(0.0, min(100.0, s))

    @property
    def anio(self) -> str:
        return self.fecha[:4] if len(self.fecha) >= 4 else ""


def barra(v: int, tope: int, ancho: int = 28) -> str:
    return "█" * max(1, round(ancho * v / tope)) if v else ""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True,
                    help="corpus_limpio.csv o corpus_maestro.csv")
    ap.add_argument("--out-dir", default="reporte_ocr")
    ap.add_argument("--capa", choices=["estricta", "extendida", "todo"],
                    default="extendida",
                    help="Capa de fechado a incluir (default extendida)")
    ap.add_argument("--min-palabras", type=int, default=50,
                    help="Mínimo de tokens con letras para puntuar una página")
    ap.add_argument("--muestras", type=int, default=30)
    ap.add_argument("--semilla", type=int, default=42)
    ap.add_argument("--limite", type=int, default=0, help="tope de filas")
    args = ap.parse_args()

    out = Path(args.out_dir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    capa = (None if args.capa == "todo" else
            CAPA_ESTRICTA if args.capa == "estricta" else CAPA_EXTENDIDA)

    paginas: List[Pagina] = []
    actual: Optional[Pagina] = None
    n_filas = n_ocr = 0
    fuera_capa = 0
    por_fuente: Counter = Counter()
    flags_tot: Counter = Counter()

    print("[..] leyendo el corpus", flush=True)
    with Path(args.csv).open("r", encoding="utf-8-sig", newline="") as fh:
        for i, r in enumerate(csv.DictReader(fh), 1):
            n_filas = i
            if args.limite and i > args.limite:
                break
            if r.get("origen", "ocr") != "ocr":
                continue
            n_ocr += 1
            fuente = r.get("fecha_fuente", "")
            por_fuente[fuente] += 1
            for f in (r.get("flags", "") or "").split(";"):
                if f:
                    flags_tot[f] += 1
            if capa is not None and fuente not in capa:
                fuera_capa += 1
                continue
            path = r.get("path", "")
            if actual is None or actual.path != path:
                if actual is not None and actual.tok_alfa >= args.min_palabras:
                    paginas.append(actual)
                actual = Pagina(path, r.get("periodico", ""),
                                r.get("fecha", ""), fuente)
            actual.sumar((r.get("titulo", "") or "") + " " +
                         (r.get("texto", "") or ""),
                         r.get("flags", ""))
            if i % 2000000 == 0:
                print(f"     {i:,} filas | {len(paginas):,} páginas",
                      flush=True)
    if actual is not None and actual.tok_alfa >= args.min_palabras:
        paginas.append(actual)

    if not paginas:
        print("No hay páginas que cumplan el mínimo.", file=sys.stderr)
        return 1
    paginas.sort(key=lambda p: p.score)
    n = len(paginas)

    # ── CSV por página ─────────────────────────────────────────────────────
    with (out / "calidad_por_pagina.csv").open("w", newline="",
                                               encoding="utf-8") as fo:
        w = csv.writer(fo)
        w.writerow(["path", "periodico", "fecha", "fecha_fuente", "secciones",
                    "n_caracteres", "n_tokens_alfabeticos",
                    "pct_palabras_validas", "pct_chars_raros",
                    "pct_chars_digitos", "mezcla_por_100", "una_letra_por_100",
                    "flags"])
        for p in paginas:
            pc = 100.0 / p.tok_alfa if p.tok_alfa else 0.0
            w.writerow([p.path, p.periodico, p.fecha, p.fuente, p.secciones,
                        p.chars, p.tok_alfa, f"{p.score:.2f}",
                        f"{100.0*p.raros/max(1,p.chars):.4f}",
                        f"{100.0*p.digitos/max(1,p.chars):.2f}",
                        f"{p.mezcla*pc:.3f}", f"{p.uni_malas*pc:.3f}",
                        ";".join(sorted(p.flags))])

    # ── Muestra reproducible ───────────────────────────────────────────────
    rnd = random.Random(args.semilla)
    muestra = rnd.sample(paginas, min(args.muestras, n))
    with (out / "muestra_verificacion.csv").open("w", newline="",
                                                 encoding="utf-8") as fo:
        w = csv.writer(fo)
        w.writerow(["periodico", "fecha", "fecha_fuente",
                    "pct_palabras_validas", "path", "extracto"])
        for p in muestra:
            w.writerow([p.periodico, p.fecha, p.fuente, f"{p.score:.2f}",
                        p.path, " ".join(p.muestra.split())[:700]])

    # ── Resumen ────────────────────────────────────────────────────────────
    val = [p.score for p in paginas]
    por_periodico: Dict[str, List[float]] = {}
    por_decada: Counter = Counter()
    for p in paginas:
        por_periodico.setdefault(p.periodico, []).append(p.score)
        if p.anio.isdigit():
            por_decada[f"{p.anio[:3]}0s"] += 1
    tot_chars = sum(p.chars for p in paginas)
    tot_tok = sum(p.tok_alfa for p in paginas)

    L: List[str] = []
    L.append("=" * 68)
    L.append("REPORTE DE CALIDAD — Corpus OCR de prensa ecuatoriana")
    L.append("(después de la limpieza)")
    L.append("=" * 68)
    L.append("")
    L.append("VOLUMEN")
    L.append(f"  Filas leídas del CSV            {n_filas:>14,}")
    L.append(f"  Filas de origen OCR             {n_ocr:>14,}")
    L.append(f"  Páginas escaneadas analizadas   {n:>14,}")
    L.append(f"  Tokens con letras               {tot_tok:>14,}")
    L.append(f"  Caracteres                      {tot_chars:>14,}")
    if fuera_capa:
        L.append(f"  Filas fuera de la capa '{args.capa}' {fuera_capa:>10,}")
    L.append("")
    L.append("  Por diario")
    for per, vs in sorted(por_periodico.items(),
                          key=lambda x: -len(x[1])):
        L.append(f"    {per:<26} {len(vs):>8,} páginas   "
                 f"mediana {statistics.median(vs):5.1f}%")
    L.append("")
    if por_decada:
        L.append("  Por década")
        tope = max(por_decada.values())
        for d in sorted(por_decada):
            L.append(f"    {d}  {por_decada[d]:>8,}  "
                     f"{barra(por_decada[d], tope)}")
        L.append("")
    L.append("CONFIANZA DEL FECHADO (todas las filas OCR)")
    for f, k in por_fuente.most_common():
        L.append(f"    {f or '(vacío)':<20} {k:>12,}  "
                 f"{100.0*k/max(1,n_ocr):5.1f}%")
    L.append("")
    if flags_tot:
        L.append("COMPOSICIÓN (marcas de la limpieza)")
        for f, k in flags_tot.most_common():
            L.append(f"    {f:<20} {k:>12,}  {100.0*k/max(1,n_ocr):5.1f}%")
        L.append("")
    L.append("CALIDAD DE EXTRACCIÓN")
    L.append("  Palabras válidas en español, por página escaneada:")
    L.append(f"    Media                       {statistics.fmean(val):>10.2f}%")
    L.append(f"    Mediana                     {statistics.median(val):>10.2f}%")
    for q, etiqueta in ((5, "Percentil 5"), (25, "Percentil 25"),
                        (75, "Percentil 75"), (95, "Percentil 95")):
        idx = min(n - 1, int(q / 100 * n))
        L.append(f"    {etiqueta:<26} {val[idx]:>10.2f}%")
    L.append(f"    Mínimo                      {val[0]:>10.2f}%")
    L.append(f"    Máximo                      {val[-1]:>10.2f}%")
    L.append("")
    for u in (95, 90, 85, 80, 70):
        k = sum(1 for v in val if v >= u)
        L.append(f"    Páginas ≥ {u}%   {k:>12,} de {n:,}  "
                 f"({100.0*k/n:5.1f}%)")
    L.append("")
    gr = statistics.fmean(100.0*p.raros/max(1, p.chars) for p in paginas)
    gd = statistics.fmean(100.0*p.digitos/max(1, p.chars) for p in paginas)
    gm = statistics.fmean(100.0*p.mezcla/max(1, p.tok_alfa) for p in paginas)
    gu = statistics.fmean(100.0*p.uni_malas/max(1, p.tok_alfa) for p in paginas)
    L.append(f"  Caracteres fuera del repertorio español    {gr:>8.4f}%")
    L.append(f"  Densidad de dígitos                        {gd:>8.2f}%")
    L.append(f"  Tokens letra+dígito por 100 palabras       {gm:>8.3f}")
    L.append(f"  Palabras de 1 letra inválidas por 100      {gu:>8.3f}")
    L.append("")
    L.append("PÁGINAS CON MENOR PUNTAJE (revisar primero)")
    for p in paginas[:10]:
        L.append(f"  {p.score:>6.2f}%  {p.fecha}  {p.tok_alfa:>6,} tok  "
                 f"{p.path[-58:]}")
    L.append("")
    L.append("CÓMO VERIFICAR ESTE REPORTE")
    L.append("  1. muestra_verificacion.csv trae extractos elegidos al azar")
    L.append(f"     con semilla {args.semilla}: reproducible ejecutando este")
    L.append("     script con el mismo valor. La columna `path` lleva a la")
    L.append("     imagen escaneada original.")
    L.append("  2. calidad_por_pagina.csv está ordenado de peor a mejor: las")
    L.append("     primeras filas son las candidatas a revisión manual.")
    L.append("")
    L.append("LIMITACIONES")
    L.append("  · No hay transcripción de referencia: la métrica estima la")
    L.append("    calidad por plausibilidad léxica, no mide la tasa de error.")
    L.append("  · Nombres propios, toponimia y lenguaje de época bajan el")
    L.append("    porcentaje sin que exista fallo de reconocimiento.")
    L.append("  · Las páginas con menos de "
             f"{args.min_palabras} tokens con letras quedan fuera del")
    L.append("    puntaje: son recortes, publicidad o páginas casi vacías.")
    L.append("  · El intercalado de columnas (párrafos de artículos distintos")
    L.append("    entrelazados por el orden de lectura) NO lo detecta esta")
    L.append("    métrica: las palabras son correctas, el orden no.")

    txt = "\n".join(L)
    (out / "reporte_ocr.txt").write_text(txt + "\n", encoding="utf-8")
    print("\n" + txt)
    print(f"\n[ok] escrito en {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
