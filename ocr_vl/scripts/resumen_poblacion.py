"""Resumen de una corrida completa: lee el meta.json de cada página y agrega.

Es la versión a escala de `verificar.py`: con cientos de miles de páginas no se
listan casos, se resumen distribuciones. Opcionalmente, sobre una muestra, abre
los *_res.json para contar etiquetas de bloque y clasificar los caracteres
sospechosos por sistema de escritura (árabe, CJK, cirílico…), que es lo que
permite distinguir un carácter suelto inventado de un bucle de alucinación.

Uso:
  python3 scripts/resumen_poblacion.py salida_poblacion datos/resumen_poblacion.json
  python3 scripts/resumen_poblacion.py salida_poblacion datos/resumen.json \
      --muestra datos/muestra_2.csv --origen /ruta/al/archivo
"""

import csv
import json
import os
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

# El mismo conjunto que marca procesar.py como imposible en prensa en español.
SOSPECHOSOS = re.compile(r"[�؀-ۿЀ-ӿ一-鿿"
                         r"぀-ヿͰ-Ͽ֐-׿]")


def cuantil(xs: list, p: float):
    xs = sorted(xs)
    return xs[int(p * (len(xs) - 1))]


def agregar(salida: Path) -> dict:
    fuente, gran = Counter(), Counter()
    por_diario_anio = defaultdict(Counter)
    chars, segs, bloques, tasas = [], [], [], []
    sosp_total = sosp_paginas = vacias = pocos = bloques_vacios = 0
    with os.scandir(salida) as it:
        for e in it:
            try:
                d = json.loads(Path(e.path, "meta.json").read_text())
            except (FileNotFoundError, NotADirectoryError):
                continue
            fuente[d["fecha_fuente"]] += 1
            gran[d["fecha_granularidad"]] += 1
            anio = (d.get("fecha") or "????")[:4]
            por_diario_anio[f"{d['periodico']}|{anio}"][d["fecha_fuente"]] += 1
            c = d["caracteres"]
            chars.append(c); segs.append(d["segundos"]); bloques.append(d["bloques"])
            sosp_total += d["caracteres_corruptos"]
            sosp_paginas += d["caracteres_corruptos"] > 0
            if c:
                tasas.append(d["caracteres_corruptos"] / c)
            vacias += c < 200
            pocos += d["bloques"] < 5
            bloques_vacios += d["bloques_vacios"]
    n = len(chars)
    return {
        "paginas": n,
        "fecha_fuente": dict(fuente),
        "granularidad": dict(gran),
        "caracteres": {"total": sum(chars), "mediana": cuantil(chars, .5),
                       "p10": cuantil(chars, .1), "p90": cuantil(chars, .9)},
        "bloques": {"total": sum(bloques), "mediana": cuantil(bloques, .5),
                    "p90": cuantil(bloques, .9), "vacios": bloques_vacios},
        "segundos": {"mediana": cuantil(segs, .5), "p90": cuantil(segs, .9),
                     "p99": cuantil(segs, .99), "total_h": sum(segs) / 3600},
        "casi_vacias": vacias,
        "menos_5_bloques": pocos,
        "sospechosos": {"paginas_con_alguno": sosp_paginas, "caracteres": sosp_total,
                        "tasa_global": sosp_total / max(1, sum(chars)),
                        "paginas_mas_1pct": sum(t > 0.01 for t in tasas),
                        "paginas_mas_10pct": sum(t > 0.10 for t in tasas)},
        "fecha_por_diario_anio": {k: dict(v) for k, v in sorted(por_diario_anio.items())},
    }


def detalle_muestra(salida: Path, muestra: str, origen: str) -> dict:
    """Etiquetas de bloque y caracteres sospechosos por escritura, en una muestra."""
    pre = origen.rstrip("/") + "/"
    etiquetas, chars_etiqueta, escrituras, frecuentes = Counter(), Counter(), Counter(), Counter()
    with open(muestra, encoding="utf-8") as f:
        filas = list(csv.DictReader(f))
    for r in filas:
        rel = r["ruta"][len(pre):] if r["ruta"].startswith(pre) else r["ruta"]
        pag = salida / str(PurePosixPath(rel).with_suffix("")).replace("/", "_")
        for f in pag.glob("*_res.json"):
            for b in json.loads(f.read_text()).get("parsing_res_list", []):
                t, et = b.get("block_content", ""), b.get("block_label")
                etiquetas[et] += 1
                chars_etiqueta[et] += len(t)
                for ch in SOSPECHOSOS.findall(t):
                    escrituras[unicodedata.name(ch, "?").split()[0]] += 1
                    frecuentes[ch] += 1
    return {"etiquetas": dict(etiquetas.most_common()),
            "caracteres_por_etiqueta": dict(chars_etiqueta.most_common()),
            "sospechosos_por_escritura": dict(escrituras.most_common()),
            "sospechosos_frecuentes": dict(frecuentes.most_common(20))}


def main(argv: list[str]) -> None:
    salida, destino = Path(argv[0]), Path(argv[1])
    res = agregar(salida)
    if "--muestra" in argv:
        origen = argv[argv.index("--origen") + 1] if "--origen" in argv else ""
        res["muestra"] = detalle_muestra(salida, argv[argv.index("--muestra") + 1], origen)
    destino.write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "fecha_por_diario_anio"},
                     ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
