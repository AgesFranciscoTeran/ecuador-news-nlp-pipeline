#!/usr/bin/env python3
"""
ejemplos_calidad.py — Selecciona páginas representativas del corpus de prensa
(mejor, mediana y peor extracción) y genera un HTML de presentación que pone
el ESCANEO ORIGINAL junto al TEXTO EXTRAÍDO.

Por qué a nivel de PÁGINA y no de artículo: la unidad de extracción del OCR es
la imagen escaneada, y es lo único que se puede comparar contra un original.
Las filas del corpus que comparten `path` son secciones de la misma página, así
que se agrupan antes de puntuar.

Criterio de selección. Se puntúa cada página con el mismo indicador usado en la
auditoría del corpus: qué porcentaje de los tokens con letras son palabras
plausibles en español. Para que los ejemplos sean comparables se exige un
mínimo de palabras (--min-palabras), porque si no la "mejor" página sería
siempre un fragmento de dos líneas y la "peor" un recorte sin texto.

  mejor    percentil más alto
  mediana  percentil 50 — la página representativa del corpus
  peor     percentil más bajo

Salida en --out-dir:
  index.html        comparación de los tres casos, con métricas
  <caso>.jpg        el escaneo original (si se encuentra con --img-base)
  <caso>.txt        el texto extraído, en plano

Uso:
  python3 ejemplos_calidad.py --maestro csv_corpus/corpus_maestro.csv \\
      --img-base ~/dhub --out-dir ejemplos
"""
import argparse
import csv
import html as _html
import re
import shutil
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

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
CAPA_DIARIA = {"header", "pagina_anterior", "retro", "cuerpo",
               "cuerpo_ant", "cuerpo_retro"}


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
    __slots__ = ("path", "periodico", "fecha", "fuente", "chars", "raros",
                 "tok_alfa", "validas")

    def __init__(self, path: str, periodico: str, fecha: str, fuente: str):
        self.path, self.periodico = path, periodico
        self.fecha, self.fuente = fecha, fuente
        self.chars = self.raros = self.tok_alfa = self.validas = 0

    def sumar(self, texto: str) -> None:
        self.chars += len(texto)
        self.raros += sum(1 for c in texto if c not in PERMITIDOS)
        for t in TOKEN_RE.findall(texto):
            if not any(c.isalpha() for c in t):
                continue
            self.tok_alfa += 1
            if es_palabra_valida(t):
                self.validas += 1

    @property
    def score(self) -> float:
        if not self.tok_alfa:
            return 0.0
        s = 100.0 * self.validas / self.tok_alfa
        if self.chars:
            s -= 3.0 * self.raros * 100.0 / self.chars
        return max(0.0, min(100.0, s))


def buscar_imagen(img_base: Optional[Path], path_rel: str) -> Optional[Path]:
    """El `path` del corpus espeja la ruta de la imagen de entrada, sin
    extensión: <periodico>/<año>/<mes>/<pagina>."""
    if img_base is None:
        return None
    base = img_base / path_rel
    for ext in (".jpg", ".JPG", ".jpeg", ".png"):
        p = base.with_suffix(ext)
        if p.exists():
            return p
    padre = base.parent
    if padre.is_dir():
        for p in padre.glob(base.name + ".*"):
            if p.suffix.lower() in (".jpg", ".jpeg", ".png"):
                return p
    return None


CSS = """
:root{--tinta:#1a1a1a;--suave:#666;--linea:#ddd;--fondo:#f7f6f3;
      --bien:#2e7d32;--medio:#b8860b;--mal:#c0392b;}
*{box-sizing:border-box;}
body{margin:0;background:var(--fondo);color:var(--tinta);
     font:15px/1.6 system-ui,-apple-system,sans-serif;}
.hoja{max-width:1500px;margin:0 auto;padding:40px 28px 80px;}
h1{font-size:26px;margin:0 0 6px;}
.sub{color:var(--suave);margin:0 0 32px;font-size:14px;}
.caso{background:#fff;border:1px solid var(--linea);border-radius:6px;
      margin-bottom:34px;overflow:hidden;}
.caso>header{padding:14px 18px;border-bottom:1px solid var(--linea);
             display:flex;align-items:baseline;gap:14px;flex-wrap:wrap;}
.etiqueta{font-weight:700;font-size:17px;}
.mejor .etiqueta{color:var(--bien);} .mediana .etiqueta{color:var(--medio);}
.peor .etiqueta{color:var(--mal);}
.chip{font-size:12px;background:#f0efe9;border-radius:20px;padding:3px 10px;
      color:var(--suave);}
.par{display:grid;grid-template-columns:1fr 1fr;gap:0;}
.par>div{padding:16px 18px;min-width:0;}
.par>div+div{border-left:1px solid var(--linea);}
.par h3{margin:0 0 10px;font-size:12px;letter-spacing:.08em;
        text-transform:uppercase;color:var(--suave);}
.par img{width:100%;height:auto;border:1px solid var(--linea);}
pre{white-space:pre-wrap;word-wrap:break-word;font:13px/1.55 ui-monospace,
    'Cascadia Code',Consolas,monospace;margin:0;max-height:620px;
    overflow-y:auto;background:#fbfaf7;padding:12px;border-radius:4px;}
.sin-img{color:var(--suave);font-style:italic;padding:40px 0;text-align:center;}
table.met{border-collapse:collapse;font-size:13px;margin-top:10px;width:100%;}
table.met td{padding:3px 8px;border-bottom:1px solid #eee;}
table.met td:last-child{text-align:right;font-variant-numeric:tabular-nums;}
.nota{font-size:13px;color:var(--suave);margin-top:26px;line-height:1.6;}
@media(max-width:1000px){.par{grid-template-columns:1fr;}
  .par>div+div{border-left:0;border-top:1px solid var(--linea);}}
"""


def bloque(caso: str, clase: str, p: Pagina, texto: str,
           img: Optional[str]) -> str:
    lado_img = (f'<img src="{_html.escape(img)}" alt="escaneo original">'
                if img else
                '<div class="sin-img">(no se localizó la imagen original)</div>')
    met = (f'<table class="met">'
           f'<tr><td>Palabras válidas</td><td>{p.score:.2f}%</td></tr>'
           f'<tr><td>Tokens con letras</td><td>{p.tok_alfa:,}</td></tr>'
           f'<tr><td>Caracteres</td><td>{p.chars:,}</td></tr>'
           f'<tr><td>Caracteres raros</td><td>'
           f'{100.0*p.raros/max(1,p.chars):.3f}%</td></tr></table>')
    return f"""<section class="caso {clase}">
<header><span class="etiqueta">{_html.escape(caso)}</span>
<span class="chip">{_html.escape(p.periodico)}</span>
<span class="chip">{_html.escape(p.fecha)}</span>
<span class="chip">fecha: {_html.escape(p.fuente)}</span>
<span class="chip">{p.score:.1f}% palabras válidas</span></header>
<div class="par">
  <div><h3>Escaneo original</h3>{lado_img}{met}</div>
  <div><h3>Texto extraído</h3><pre>{_html.escape(texto)}</pre></div>
</div></section>"""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--maestro", required=True)
    ap.add_argument("--img-base", default="",
                    help="Raíz de las imágenes originales (ej. ~/dhub)")
    ap.add_argument("--out-dir", default="ejemplos")
    ap.add_argument("--min-palabras", type=int, default=250,
                    help="Mínimo de tokens con letras por página (default 250)")
    ap.add_argument("--max-chars", type=int, default=6000,
                    help="Recorte del texto mostrado (default 6000)")
    ap.add_argument("--periodico", default="",
                    help="Limitar a un diario concreto")
    ap.add_argument("--limite", type=int, default=0,
                    help="Tope de filas leídas (pruebas)")
    args = ap.parse_args()

    out = Path(args.out_dir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    img_base = Path(args.img_base).expanduser().resolve() if args.img_base \
        else None

    # ── Pasada 1: puntuar cada página ──────────────────────────────────────
    print("[1/2] puntuando páginas...", flush=True)
    paginas: List[Pagina] = []
    actual: Optional[Pagina] = None
    with Path(args.maestro).open("r", encoding="utf-8-sig", newline="") as fh:
        for i, r in enumerate(csv.DictReader(fh), 1):
            if args.limite and i > args.limite:
                break
            if r.get("origen") != "ocr":
                continue
            if r.get("fecha_fuente") not in CAPA_DIARIA:
                continue
            if args.periodico and args.periodico.lower() not in \
                    (r.get("periodico") or "").lower():
                continue
            path = r.get("path", "")
            if actual is None or actual.path != path:
                if actual is not None and actual.tok_alfa >= args.min_palabras:
                    paginas.append(actual)
                actual = Pagina(path, r.get("periodico", ""),
                                r.get("fecha", ""), r.get("fecha_fuente", ""))
            actual.sumar((r.get("titulo", "") or "") + " " +
                         (r.get("texto", "") or ""))
            if i % 2000000 == 0:
                print(f"      {i:,} filas | {len(paginas):,} páginas",
                      flush=True)
    if actual is not None and actual.tok_alfa >= args.min_palabras:
        paginas.append(actual)

    if not paginas:
        print("No hay páginas que cumplan el mínimo de palabras.",
              file=sys.stderr)
        return 1
    paginas.sort(key=lambda p: p.score)
    n = len(paginas)
    print(f"      {n:,} páginas con >= {args.min_palabras} palabras")

    elegidas = {
        "Peor extracción": ("peor", paginas[0]),
        "Extracción mediana": ("mediana", paginas[n // 2]),
        "Mejor extracción": ("mejor", paginas[-1]),
    }
    quiero = {p.path: caso for caso, (_, p) in elegidas.items()}

    # ── Pasada 2: recuperar el texto de esas páginas ──────────────────────
    print("[2/2] extrayendo el texto de las páginas elegidas...", flush=True)
    textos: Dict[str, List[str]] = {p: [] for p in quiero}
    with Path(args.maestro).open("r", encoding="utf-8-sig", newline="") as fh:
        for r in csv.DictReader(fh):
            path = r.get("path", "")
            if path in textos and r.get("origen") == "ocr":
                t = (r.get("titulo", "") or "").strip()
                cuerpo = (r.get("texto", "") or "").strip()
                textos[path].append((f"## {t}\n" if t else "") + cuerpo)

    orden = ["Mejor extracción", "Extracción mediana", "Peor extracción"]
    bloques = []
    for caso in orden:
        clase, p = elegidas[caso]
        texto = "\n\n".join(textos.get(p.path, []))[:args.max_chars]
        (out / f"{clase}.txt").write_text(
            f"# {caso}\n# {p.periodico} — {p.fecha} — {p.path}\n"
            f"# {p.score:.2f}% palabras válidas\n\n"
            + "\n\n".join(textos.get(p.path, [])), encoding="utf-8")
        origen = buscar_imagen(img_base, p.path)
        destino_img = None
        if origen is not None:
            destino_img = f"{clase}{origen.suffix.lower()}"
            shutil.copy2(origen, out / destino_img)
        else:
            print(f"      [aviso] sin imagen para {p.path}")
        bloques.append(bloque(caso, clase, p, texto, destino_img))
        print(f"      {caso:<20} {p.score:6.2f}%  {p.path}")

    peor, med, mej = (elegidas["Peor extracción"][1],
                      elegidas["Extracción mediana"][1],
                      elegidas["Mejor extracción"][1])
    pagina = f"""<!DOCTYPE html><html lang="es"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Calidad de extracción — ejemplos</title><style>{CSS}</style></head>
<body><div class="hoja">
<h1>Calidad de extracción del corpus de prensa</h1>
<p class="sub">Tres páginas representativas de {n:,} analizadas, con el
escaneo original junto al texto que produjo el OCR. Rango observado:
{peor.score:.1f}% – {mej.score:.1f}% de palabras válidas; mediana
{med.score:.1f}%.</p>
{''.join(bloques)}
<p class="nota"><strong>Cómo se eligieron.</strong> Se puntuó cada página por
el porcentaje de tokens con letras que son palabras plausibles en español,
descontando los caracteres fuera del repertorio del idioma. Solo entraron
páginas con al menos {args.min_palabras} palabras, para que los tres casos
sean comparables entre sí. La métrica es una estimación por plausibilidad
léxica: no existe transcripción de referencia contra la cual medir el error
real, y los nombres propios o el vocabulario de época la penalizan sin que
haya fallo de reconocimiento.</p>
</div></body></html>"""
    (out / "index.html").write_text(pagina, encoding="utf-8")
    print(f"\n[ok] {out / 'index.html'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
