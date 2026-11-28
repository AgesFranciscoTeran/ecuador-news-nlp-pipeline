#!/usr/bin/env bash
# grid_lanzar.sh — Prepara las 100 imágenes de prueba y lanza grid.sh en un
# contenedor de datahub-ocr:latest con las GPU 2 y 3, como Proyecto_DataHub:
# la imagen pone el sistema, los venvs y los scripts se montan desde el host.
#
#   bash scripts/grid_lanzar.sh
#   seguimiento: docker logs -f ocr_prensa_grid
#   parar:       docker stop ocr_prensa_grid   (se borra solo; reanuda al relanzar)
set -eu
# Rutas: por defecto, las del servidor del laboratorio; se cambian por entorno.
OCR_RAIZ="${OCR_RAIZ:-/home/fteran/ocr_prensa}"        # carpeta de trabajo (este directorio)
OCR_ORIGEN="${OCR_ORIGEN:-/home/fteran/dhub}"          # raíz del archivo de imágenes
OCR_VENVS="${OCR_VENVS:-/home/fteran/Proyecto_DataHub/venvs}"  # venvs de instalar_contenedor.sh
OCR_IMAGEN="${OCR_IMAGEN:-datahub-ocr:latest}"
OCR_GPUS="${OCR_GPUS:-2,3}"                            # GPU físicas; dentro se ven como 0,1
cd "$OCR_RAIZ"
N="${N:-100}"

# 100 imágenes fijas (semilla 42) de las 1.800 ya trasladadas: así el texto se
# puede comparar con la corrida de septiembre (salida/).
if [ ! -d grid/entrada ]; then
  mkdir -p grid/entrada
  (cd entrada && find . -type f \( -iname '*.jpg' -o -iname '*.jpeg' -o -iname '*.png' \) | sort) |
    python3 -c "import sys, random; l = sys.stdin.read().splitlines(); random.seed(42); print('\n'.join(sorted(random.sample(l, $N))))" \
    > grid/imagenes.txt
  (cd entrada && tar cf - -T ../grid/imagenes.txt) | (cd grid/entrada && tar xf -)
fi
echo "imágenes de prueba: $(find grid/entrada -type f | wc -l)"

docker run -d --rm --name ocr_prensa_grid \
  --user "$(id -u):$(id -g)" --gpus "\"device=$OCR_GPUS\"" --shm-size 16g \
  -e HOME="$HOME" -e OCR_RAIZ="$OCR_RAIZ" \
  -e PROCS="${PROCS:-2 3 4}" -e CONCS="${CONCS:-10 15 20}" -e REPS="${REPS:-1}" \
  -e OUT="${OUT:-grid/resultados}" \
  -v "$HOME:$HOME" -v "$OCR_RAIZ:$OCR_RAIZ" \
  -v "$OCR_VENVS:/venvs:ro" \
  --entrypoint bash "$OCR_IMAGEN" "$OCR_RAIZ/scripts/grid.sh"
echo "lanzado: docker logs -f ocr_prensa_grid"
