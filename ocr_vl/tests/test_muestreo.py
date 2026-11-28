"""Pruebas de scripts/muestrear.py y scripts/excluir.py con un inventario sintético.

  python3 -m unittest discover -s ocr_vl/tests -v
"""

import csv
import io
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import excluir  # noqa: E402
import muestrear  # noqa: E402

CAMPOS = ["ruta", "archivo", "periodico", "anio", "mes", "dia", "secuencia", "granularidad"]


def inventario(destino: Path, celdas: dict) -> None:
    """Escribe un inventario con `n` páginas por celda (diario, año, mes)."""
    with open(destino, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, CAMPOS)
        w.writeheader()
        for (p, a, m), n in celdas.items():
            for i in range(n):
                w.writerow({"ruta": f"/arch/{p} {a}/{m:02d}/{i:05d}.jpg", "archivo": f"{i:05d}.jpg",
                            "periodico": p, "anio": a, "mes": m, "dia": "", "secuencia": i,
                            "granularidad": "mes"})


def leer(ruta: Path) -> list[dict]:
    with open(ruta, encoding="utf-8") as f:
        return list(csv.DictReader(f))


class Reparto(unittest.TestCase):

    def test_suma_exacta_y_minimo(self):
        conteo = {("A", 2001, 1): 9000, ("A", 2001, 2): 900, ("B", 2001, 1): 90, ("B", 2001, 2): 10}
        cuota = muestrear.reparto(conteo, 100, minimo=1)
        self.assertEqual(sum(cuota.values()), 100)
        self.assertTrue(all(c >= 1 for c in cuota.values()))
        self.assertGreater(cuota[("A", 2001, 1)], cuota[("A", 2001, 2)])

    def test_proporcional_sin_minimo(self):
        cuota = muestrear.reparto({"x": 750, "y": 250}, 100, minimo=0)
        self.assertEqual(cuota, {"x": 75, "y": 25})

    def test_ninguna_celda_aporta_mas_de_lo_que_tiene(self):
        cuota = muestrear.reparto({"x": 2, "y": 1000}, 50, minimo=10)
        self.assertLessEqual(cuota["x"], 2)

    def test_minimo_imposible_se_relaja(self):
        with redirect_stdout(io.StringIO()):
            cuota = muestrear.reparto({i: 5 for i in range(30)}, 20, minimo=1)
        self.assertEqual(sum(cuota.values()), 20)


class Muestra(unittest.TestCase):

    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        inventario(self.dir / "inv.csv", {("El Comercio", 2001, 1): 300, ("El Comercio", 2001, 2): 100,
                                          ("El Universo", 2001, 1): 200, ("El Universo", 2002, 7): 5})

    def muestra(self, inv: str, dest: str, n: int, semilla: int) -> list[dict]:
        with redirect_stdout(io.StringIO()):
            muestrear.main(str(self.dir / inv), str(self.dir / dest), str(n), "--semilla", str(semilla))
        return leer(self.dir / dest)

    def test_reproducible_con_la_misma_semilla(self):
        a = self.muestra("inv.csv", "a.csv", 60, 42)
        b = self.muestra("inv.csv", "b.csv", 60, 42)
        self.assertEqual(a, b)
        self.assertEqual(len(a), 60)
        self.assertEqual(len({r["ruta"] for r in a}), 60)       # sin repetidos

    def test_todas_las_celdas_representadas(self):
        m = self.muestra("inv.csv", "a.csv", 60, 42)
        celdas = {(r["periodico"], r["anio"], r["mes"]) for r in m}
        self.assertEqual(len(celdas), 4)

    def test_segunda_muestra_disjunta(self):
        primera = self.muestra("inv.csv", "m1.csv", 60, 42)
        with redirect_stdout(io.StringIO()):
            excluir.main([str(self.dir / "inv.csv"), str(self.dir / "inv2.csv"),
                          "--muestra", str(self.dir / "m1.csv")])
        segunda = self.muestra("inv2.csv", "m2.csv", 60, 2026)
        self.assertEqual(len(segunda), 60)
        self.assertFalse({r["ruta"] for r in primera} & {r["ruta"] for r in segunda})

    def test_excluir_paginas_con_error(self):
        salida = self.dir / "salida"
        (salida / "El Comercio 2001_01_00007").mkdir(parents=True)
        (salida / "El Comercio 2001_01_00007" / "error.txt").write_text("RuntimeError: …")
        with redirect_stdout(io.StringIO()):
            excluir.main([str(self.dir / "inv.csv"), str(self.dir / "inv2.csv"),
                          "--errores", str(salida), "--origen", "/arch"])
        rutas = {r["ruta"] for r in leer(self.dir / "inv2.csv")}
        self.assertFalse("/arch/El Comercio 2001/01/00007.jpg" in rutas, "la página con error sigue")
        self.assertEqual(len(rutas), 604)


if __name__ == "__main__":
    unittest.main()
