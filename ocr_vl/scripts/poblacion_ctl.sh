#!/usr/bin/env bash
# poblacion_ctl.sh — Control de la corrida de la población, desde el host.
#
#   bash scripts/poblacion_ctl.sh lanzar    # prepara la lista y lanza el contenedor
#   bash scripts/poblacion_ctl.sh estado    # avance, ritmo y tiempo restante
#   bash scripts/poblacion_ctl.sh logs [N]  # últimas líneas del supervisor
#   bash scripts/poblacion_ctl.sh parar     # detiene; se reanuda con 'lanzar'
#
# Contenedor ocr_prensa_poblacion: imagen $OCR_IMAGEN, GPU $OCR_GPUS (por defecto
# datahub-ocr:latest en las GPU 2 y 3), origen en solo lectura.
# --restart=on-failure: Docker lo relanza si se cae, no si termina bien ni si se
# detiene con 'parar'.
set -u
# Rutas: por defecto, las del servidor del laboratorio; se cambian por entorno.
OCR_RAIZ="${OCR_RAIZ:-/home/fteran/ocr_prensa}"        # carpeta de trabajo (este directorio)
OCR_ORIGEN="${OCR_ORIGEN:-/home/fteran/dhub}"          # raíz del archivo de imágenes
OCR_VENVS="${OCR_VENVS:-/home/fteran/Proyecto_DataHub/venvs}"  # venvs de instalar_contenedor.sh
OCR_IMAGEN="${OCR_IMAGEN:-datahub-ocr:latest}"
OCR_GPUS="${OCR_GPUS:-2,3}"                            # GPU físicas; dentro se ven como 0,1
cd "$OCR_RAIZ"
NOMBRE=ocr_prensa_poblacion
LISTA=datos/poblacion_rutas.txt
SALIDA=salida_poblacion

case "${1:-}" in
lanzar)
  if [ ! -s "$LISTA" ]; then
    python3 -c "
import csv
pre = '$OCR_ORIGEN'.rstrip('/') + '/'
with open('datos/inventario.csv') as f, open('$LISTA', 'w') as o:
    for r in csv.DictReader(f):
        assert r['ruta'].startswith(pre), r['ruta']
        o.write(r['ruta'][len(pre):] + '\n')"
  fi
  echo "lista: $(wc -l < "$LISTA") páginas"
  docker ps -a --format '{{.Names}}' | grep -qx "$NOMBRE" && docker rm "$NOMBRE" >/dev/null
  docker run -d --name "$NOMBRE" --restart on-failure:10 \
    --user "$(id -u):$(id -g)" --gpus "\"device=$OCR_GPUS\"" --shm-size 16g \
    -e HOME="$HOME" -e OCR_RAIZ="$OCR_RAIZ" -e OCR_ORIGEN="$OCR_ORIGEN" -e PROCS_GPU="${PROCS_GPU:-4}" -e CONC="${CONC:-10}" \
    -v "$HOME:$HOME" -v "$OCR_RAIZ:$OCR_RAIZ" \
    -v "$OCR_ORIGEN:$OCR_ORIGEN:ro" \
    -v "$OCR_VENVS:/venvs:ro" \
    --entrypoint bash "$OCR_IMAGEN" "$OCR_RAIZ/scripts/poblacion.sh"
  echo "lanzado: bash scripts/poblacion_ctl.sh estado"
  ;;
estado)
  docker ps -a --filter "name=^${NOMBRE}$" --format 'contenedor: {{.Status}}'
  total=$(wc -l < "$LISTA")
  hechas=$(find "$SALIDA" -mindepth 2 -maxdepth 2 -name meta.json 2>/dev/null | wc -l)
  errores=$(find "$SALIDA" -mindepth 2 -maxdepth 2 -name error.txt 2>/dev/null | wc -l)
  hora=$(find "$SALIDA" -mindepth 2 -maxdepth 2 -name meta.json -mmin -60 2>/dev/null | wc -l)
  echo "hechas $hechas / $total ($(( 100 * hechas / total ))%) | con error $errores | última hora $hora páginas"
  [ "$hora" -gt 0 ] && echo "a este ritmo faltan ~$(( (total - hechas) / hora / 24 )) días $(( (total - hechas) / hora % 24 )) h"
  ;;
logs)
  tail -n "${2:-30}" logs/poblacion/supervisor.log
  ;;
parar)
  docker stop "$NOMBRE"
  ;;
*)
  echo "uso: $0 {lanzar|estado|logs [N]|parar}"; exit 2
  ;;
esac
