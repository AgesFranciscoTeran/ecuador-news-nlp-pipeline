#!/bin/sh
# Paso 0 · Reconocimiento del archivo de imágenes.
#
# Describe un árbol de imágenes sin abrir ninguna: cuántas hay, de qué tipo, cómo
# están organizadas y una muestra de rutas repartida por todo el árbol.
#
# Escrito en sh portable a propósito (sin bash, sin shuf, sin GNU find): así se
# puede canalizar dentro de un contenedor, por mínimo que sea:
#
#   docker exec -i CONTENEDOR sh -s /ruta/raiz < scripts/explorar.sh > reconocimiento.txt
#   ssh SERVIDOR "docker exec -i CONTENEDOR sh -s /ruta/raiz" < scripts/explorar.sh > reconocimiento.txt
#   sh scripts/explorar.sh /ruta/raiz > reconocimiento.txt
#
# Segundo argumento opcional: cuántas rutas de muestra devolver (500 por defecto).

RAIZ=${1:-.}
MUESTRA=${2:-500}
RAIZ=$(printf '%s' "$RAIZ" | sed 's:/*$::')   # sin barra final

if [ ! -d "$RAIZ" ]; then
  echo "ERROR: la ruta '$RAIZ' no existe o no es un directorio."
  echo "Comprobar que se está ejecutando DENTRO del contenedor donde viven las imágenes,"
  echo "y que la ruta es la de adentro, no la del host."
  exit 1
fi

LISTA=$(mktemp 2>/dev/null) || LISTA=/tmp/explorar.$$
trap 'rm -f "$LISTA"' EXIT INT TERM

echo "== RAIZ =="
echo "$RAIZ"

# Un solo recorrido: con cientos de miles de archivos, repetir find cuesta minutos.
find "$RAIZ" -type f > "$LISTA" 2>/dev/null
TOTAL=$(wc -l < "$LISTA" | tr -d ' ')

echo ""
echo "== TOTAL DE ARCHIVOS =="
echo "$TOTAL"

if [ "$TOTAL" -eq 0 ]; then
  echo ""
  echo "ERROR: el directorio existe pero no contiene archivos."
  echo "Contenido del primer nivel:"
  ls -la "$RAIZ" 2>&1 | head -20
  exit 1
fi

echo ""
echo "== EXTENSIONES =="
sed 's:.*/::' "$LISTA" \
  | awk -F. 'NF>1 {print tolower($NF); next} {print "(sin extension)"}' \
  | sort | uniq -c | sort -rn | head -15

echo ""
echo "== PROFUNDIDAD (niveles de carpeta bajo la raiz) =="
awk -F/ -v b=$(printf '%s' "$RAIZ" | awk -F/ '{print NF}') '{print NF-b-1}' "$LISTA" \
  | sort -n | uniq -c

echo ""
echo "== PRIMER NIVEL BAJO LA RAIZ =="
awk -v n=$((${#RAIZ} + 2)) '
  {s = substr($0, n); p = index(s, "/")
   print (p ? substr(s, 1, p - 1) : "(archivos sueltos en la raiz)")}
' "$LISTA" | sort | uniq -c | sort -rn | head -25

echo ""
echo "== TAMANO ESTIMADO =="
# Se miden 20 archivos repartidos y se extrapola: 'du' sobre 760.000 archivos tarda.
awk -v t="$TOTAL" 'BEGIN{p=int(t/20); if(p<1)p=1} NR%p==0' "$LISTA" | head -20 > "$LISTA.s"
SUMA=0; N=0
while IFS= read -r f; do
  B=$(wc -c < "$f" 2>/dev/null | tr -d ' ')
  [ -n "$B" ] && SUMA=$((SUMA + B)) && N=$((N + 1))
done < "$LISTA.s"
rm -f "$LISTA.s"
if [ "$N" -gt 0 ]; then
  MEDIA=$((SUMA / N))
  echo "media por archivo: $((MEDIA / 1024)) KB  (medida sobre $N archivos)"
  echo "total estimado:    $((MEDIA / 1024 * TOTAL / 1024 / 1024)) GB"
  M1800=$((MEDIA / 1024 * 1800 / 1024))
  if [ "$M1800" -gt 2048 ]; then
    echo "muestra de 1800:   $((M1800 / 1024)) GB  (lo que habria que copiar a la GPU)"
  else
    echo "muestra de 1800:   $M1800 MB  (lo que habria que copiar a la GPU)"
  fi
fi

echo ""
echo "== PRIMERAS Y ULTIMAS RUTAS =="
head -3 "$LISTA"
echo "   ..."
tail -3 "$LISTA"

echo ""
echo "== RUTAS =="
# Repartidas por todo el árbol, no las primeras: así aparecen todos los diarios y años.
awk -v t="$TOTAL" -v m="$MUESTRA" 'BEGIN{p=int(t/m); if(p<1)p=1} NR%p==0' "$LISTA"
echo "== FIN RUTAS =="
