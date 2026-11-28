"""Pruebas de scripts/fechas.py: fecha desde la ruta, desde el folio y su reconciliación.

Las rutas reproducen las formas reales del archivo (carpetas de tomo numeradas,
quincenas, nombres aplanados, la errata «octube»); los folios son transcripciones
de cabeceras reales, incluidas dos cortadas en el borde de la franja.

  python3 -m unittest discover -s ocr_vl/tests -v
"""

import sys
import unittest
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from fechas import fecha_cabecera, fechas_en_texto, parse_ruta, reconciliar  # noqa: E402


class FechaDesdeRuta(unittest.TestCase):

    def test_quincena(self):
        r = parse_ruta("El Comercio 2001-2022/El Comercio 2008/02 marzo-abril/2008 03 marzo 16-31/00640.jpg")
        self.assertEqual((r.periodico, r.anio, r.mes), ("El Comercio", 2008, 3))
        self.assertEqual((r.dia_desde, r.dia_hasta, r.granularidad), (16, 31, "quincena"))
        self.assertEqual(r.secuencia, 640)

    def test_dia_exacto(self):
        r = parse_ruta("El Universo 2001-2022/El Universo 2019/02 marzo-abril/2019 03 marzo/30/00358.jpg")
        self.assertEqual((r.anio, r.mes, r.dia, r.granularidad), (2019, 3, 30, "dia"))

    def test_carpeta_de_tomo_no_es_el_mes(self):
        # "05 septiembre-octubre" numera el tomo; el mes es el nombre de la última carpeta.
        r = parse_ruta("El Universo 2001-2022/El Universo 2019/05 septiembre-octubre/2019 10 octubre/01/00002.jpg")
        self.assertEqual((r.anio, r.mes, r.dia), (2019, 10, 1))

    def test_rango_de_coleccion_no_es_el_anio(self):
        r = parse_ruta("El Telégrafo 2001-2019/El Telégrafo 2009/05 junio/2009 06 junio/18/00679.jpg")
        self.assertEqual((r.periodico, r.anio, r.mes, r.dia), ("El Telégrafo", 2009, 6, 18))

    def test_solo_mes(self):
        r = parse_ruta("El Universo 2001-2022/El Universo 2004/09 septiembre/00270.jpg")
        self.assertEqual((r.anio, r.mes, r.dia, r.granularidad), (2004, 9, None, "mes"))

    def test_errata_octube(self):
        r = parse_ruta("El Comercio 2001-2022/El Comercio 2022/10 octube/00165.jpg")
        self.assertEqual((r.anio, r.mes), (2022, 10))

    def test_nombre_aplanado(self):
        r = parse_ruta("El Universo 2001-2022_El Universo 2010_05 junio_junio 1-15_00076.jpg")
        self.assertEqual((r.periodico, r.anio, r.mes), ("El Universo", 2010, 6))
        self.assertEqual((r.dia_desde, r.dia_hasta), (1, 15))

    def test_diario_sin_espacios(self):
        self.assertEqual(parse_ruta("ElComercio_2008_03 marzo_00001.jpg").periodico, "El Comercio")

    def test_desconocida(self):
        self.assertEqual(parse_ruta("escaneo_sin_nombre/00001.jpg").granularidad, "desconocida")


class FechaDesdeFolio(unittest.TestCase):

    def test_folio_completo(self):
        self.assertEqual(fecha_cabecera("Quito · Domingo 16 de marzo del 2008 | EL COMERCIO | CUADERNO 3 | 29"),
                         date(2008, 3, 16))

    def test_sin_tildes_ni_mayusculas(self):
        self.assertEqual(fecha_cabecera("EL UNIVERSO Sábado 31 de diciembre de 2022 OPINIÓN 11"),
                         date(2022, 12, 31))

    def test_folio_cortado_usa_el_anio_de_la_ruta(self):
        # La franja corta el año: día de la semana + día + mes, y el año sale de la ruta.
        self.assertEqual(fecha_cabecera("26 Gaceta El Teleg Ecuador, jueves 4 de noviembre de", 2004),
                         date(2004, 11, 4))
        self.assertEqual(fecha_cabecera("12B | EL UNIVERSO Sábado 19 de agosto del 2", 2006),
                         date(2006, 8, 19))

    def test_calles_con_fecha_no_son_fechas(self):
        # "Av. 10 de Agosto" no lleva día de la semana delante: no debe leerse como fecha.
        self.assertIsNone(fecha_cabecera("Av. 10 de Agosto y 6 de Diciembre, Quito", 2008))

    def test_fecha_imposible_se_descarta(self):
        self.assertEqual(fechas_en_texto("lunes 31 de febrero del 2005"), [])

    def test_primera_letra_cortada(self):
        # Caso real (El Universo, 7-sep-2004): la pasada completa lee "artes" por "Martes".
        self.assertEqual(fecha_cabecera("artes 7 de septiembre del 2004"), date(2004, 9, 7))


class Reconciliacion(unittest.TestCase):

    def test_folio_dentro_de_la_quincena(self):
        r = parse_ruta("El Comercio 2008/03 marzo/2008 03 marzo 16-31/00640.jpg")
        self.assertEqual(reconciliar(r, date(2008, 3, 16)), (date(2008, 3, 16), "dia", "ok"))

    def test_folio_fuera_de_la_quincena_es_conflicto(self):
        r = parse_ruta("El Comercio 2008/03 marzo/2008 03 marzo 16-31/00640.jpg")
        fecha, gran, estado = reconciliar(r, date(2008, 3, 2))
        self.assertEqual(estado, "conflicto")
        self.assertEqual((fecha, gran), (date(2008, 3, 1), "quincena"))   # se confía en la ruta

    def test_sin_folio_usa_la_ruta(self):
        r = parse_ruta("El Universo 2019/2019 03 marzo/30/00358.jpg")
        self.assertEqual(reconciliar(r, None), (date(2019, 3, 30), "dia", "solo_ruta"))
        r = parse_ruta("El Universo 2004/09 septiembre/00270.jpg")
        self.assertEqual(reconciliar(r, None), (date(2004, 9, 1), "mes", "solo_ruta"))

    def test_folio_da_el_dia_que_la_ruta_no_tiene(self):
        r = parse_ruta("El Universo 2004/09 septiembre/00270.jpg")
        self.assertEqual(reconciliar(r, date(2004, 9, 7)), (date(2004, 9, 7), "dia", "ok"))


if __name__ == "__main__":
    unittest.main()
