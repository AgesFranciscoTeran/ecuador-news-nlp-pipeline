"""Proceso masivo de páginas de prensa con la configuración validada.

Por cada imagen hace dos pasadas:
  1. Página completa  → bloques, texto y orden de lectura.
  2. Franja superior (20%) → fecha del folio, que la pasada completa a veces pierde
     porque el detector reduce la página a 800×800 px.

Recorre <carpeta_imagenes> en profundidad y escribe en <salida>/<ruta_aplanada>/,
donde la ruta relativa de cada imagen se aplana cambiando "/" por "_": así el nombre
de salida es único y conserva diario, año y mes.
  *_res.json   salida del pipeline (bloques con etiqueta, caja, orden y texto)
  meta.json    fecha resuelta, número de bloques, caracteres y señales de calidad

Es reanudable: las páginas ya procesadas se saltan. Para ir más rápido, lanzar
varios procesos con SHARD="i/n" (cada uno toma una parte de las imágenes).

Uso:
  python scripts/procesar.py <carpeta_imagenes> <carpeta_salida> http://127.0.0.1:18090/v1

Variables de entorno:
  CONC=10        peticiones simultáneas al servidor vLLM (no subir sin medir)
  FRANJA=0.20    alto de la franja superior para la fecha
  SHARD=0/3      reparto entre procesos paralelos
  LISTA=f.txt    procesar solo estas rutas (relativas a <carpeta_imagenes>, una por
                 línea) en vez de recorrer la carpeta; así se respetan las
                 exclusiones del inventario
"""

import json
import os
import re
import sys
import tempfile
import time
from pathlib import Path

from paddleocr import PaddleOCRVL
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from fechas import fecha_cabecera, parse_ruta, reconciliar  # noqa: E402

# Configuración validada en el piloto (ver informe): no cambiar sin volver a medir.
PARAMS = dict(
    layout_threshold=0.2,
    layout_unclip_ratio=[1.1, 1.1],
    use_ocr_for_image_block=True,
    temperature=0.0,
    top_p=1.0,
    repetition_penalty=1.0,
)
CORRUPTOS = re.compile(r"[�؀-ۿЀ-ӿ一-鿿"
                       r"぀-ヿͰ-Ͽ֐-׿]")


def bloques_de(res) -> list[dict]:
    d = res.json["res"] if hasattr(res, "json") else {}
    return d.get("parsing_res_list", [])


def main(entrada: str, salida: str, url: str) -> None:
    conc = int(os.environ.get("CONC", "10"))
    franja = float(os.environ.get("FRANJA", "0.20"))
    shard = os.environ.get("SHARD", "")
    i_sh, n_sh = (int(x) for x in shard.split("/")) if shard else (0, 1)

    dst = Path(salida); dst.mkdir(parents=True, exist_ok=True)
    src = Path(entrada)
    # rglob, no iterdir: las imágenes conservan su árbol de carpetas, y ahí es donde
    # están el diario, el año y el mes.
    lista = os.environ.get("LISTA", "")
    if lista:
        imagenes = sorted(src / l for l in Path(lista).read_text().splitlines() if l.strip())
    else:
        imagenes = sorted(p for p in src.rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    mias = [p for k, p in enumerate(imagenes) if k % n_sh == i_sh]
    print(f"{len(imagenes)} imágenes en total · {len(mias)} para este proceso", flush=True)

    pipe = PaddleOCRVL(vl_rec_backend="vllm-server", vl_rec_server_url=url, vl_rec_max_concurrency=conc)
    tmp = Path(tempfile.mkdtemp())
    hechas = saltadas = fallidas = 0
    t_ini = time.time()

    for n, img in enumerate(mias, 1):
        # La identidad de una página es su ruta relativa, no su nombre: "00979.jpg"
        # se repite en decenas de carpetas y unas salidas pisarían a otras.
        rel = img.relative_to(src)
        pag = dst / str(rel.with_suffix("")).replace("/", "_")
        if (pag / "meta.json").exists():
            saltadas += 1
            continue
        pag.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        try:
            # 1) página completa
            texto, bloques = [], 0
            for res in pipe.predict(str(img), **PARAMS):
                res.save_to_json(save_path=str(pag))
                bl = bloques_de(res)
                bloques += len(bl)
                texto.extend(b.get("block_content", "") for b in bl)
            cuerpo = "\n".join(texto)

            # 2) franja superior, solo para la fecha del folio
            im = Image.open(img)
            recorte = tmp / (pag.name + "_cab.jpg")
            im.crop((0, 0, im.width, int(im.height * franja))).save(recorte, quality=95)
            cab_bloques = []
            for res in pipe.predict(str(recorte), **PARAMS):
                cab_bloques += [(b["block_bbox"][1], b.get("block_content", "")) for b in bloques_de(res)]
            recorte.unlink(missing_ok=True)

            ruta = parse_ruta(str(rel))
            fecha_cab = None
            for _, contenido in sorted(cab_bloques):          # la fecha del folio es la más alta
                fecha_cab = fecha_cabecera(contenido, ruta.anio)
                if fecha_cab:
                    break
            if fecha_cab is None:                              # respaldo: buscarla en la página completa
                fecha_cab = fecha_cabecera(cuerpo[:1500], ruta.anio)
            fecha, granularidad, estado = reconciliar(ruta, fecha_cab)

            meta = {
                "imagen": str(rel),
                "periodico": ruta.periodico,
                "fecha": str(fecha) if fecha else None,
                "fecha_granularidad": granularidad,
                "fecha_fuente": {"ok": "cabecera", "solo_ruta": "ruta", "conflicto": "revisar"}.get(estado, estado),
                "bloques": bloques,
                "caracteres": len(cuerpo),
                "caracteres_corruptos": len(CORRUPTOS.findall(cuerpo)),
                "bloques_vacios": sum(1 for t in texto if not t.strip()),
                "segundos": round(time.time() - t0, 1),
                "config": PARAMS | {"franja_cabecera": franja},
            }
            (pag / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
            hechas += 1
            if n % 25 == 0 or n == len(mias):
                falta = (len(mias) - n) * (time.time() - t_ini) / max(1, hechas) / 60
                print(f"[{n}/{len(mias)}] {pag.name[-48:]:<48} {meta['segundos']:>5}s  "
                      f"fecha={meta['fecha']} ({meta['fecha_fuente']})  ~{falta:.0f} min restantes", flush=True)
        except Exception as e:                                  # una página mala no corta el lote
            fallidas += 1
            (pag / "error.txt").write_text(f"{type(e).__name__}: {e}")
            print(f"[{n}/{len(mias)}] ERROR en {rel}: {type(e).__name__}: {str(e)[:120]}", flush=True)

    print(f"\nlistas {hechas} · ya estaban {saltadas} · con error {fallidas} · "
          f"{(time.time() - t_ini) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:4])
