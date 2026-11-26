"""Powierzchnie stabilne do QC (geodetect/stable.py) i ocena ksztaltu na nich (geodetect/qc.py)."""

import sqlite3
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

from geodetect.config import QcConfig
from geodetect.qc import NA, OK, check_surface_modes, explain, surface_stats
from geodetect.stable import (BUILDING, GROUND, ROAD, build_masks, classify, flat_water, gpkg_geometry,
                              read_gpkg)
from geodetect.surface import Grid


def _wkb_polygon(rings, z=False) -> bytes:
    t = 1003 if z else 3
    out = struct.pack("<BII", 1, t, len(rings))
    for r in rings:
        out += struct.pack("<I", len(r))
        for p in r:
            out += struct.pack("<ddd" if z else "<dd", *(list(p) + [0.0] if z else p))
    return out


def _wkb_line(pts) -> bytes:
    return struct.pack("<BII", 1, 2, len(pts)) + b"".join(struct.pack("<dd", *p) for p in pts)


def _gp(wkb: bytes, envelope: bool = True) -> bytes:
    flags = (1 << 1) | 1 if envelope else 1                 # envelope xy + little endian
    head = b"GP" + bytes([0, flags]) + struct.pack("<i", 2180)
    return head + (struct.pack("<4d", 0, 1, 0, 1) if envelope else b"") + wkb


def _make_gpkg(path: Path, table: str, geoms: list[bytes], attrs: list[dict] | None = None) -> None:
    con = sqlite3.connect(path)
    cols = sorted({k for a in (attrs or []) for k in a})
    con.execute("CREATE TABLE gpkg_geometry_columns (table_name, column_name, geometry_type_name, srs_id, z, m)")
    con.execute("CREATE TABLE gpkg_contents (table_name, min_x, min_y, max_x, max_y, srs_id)")
    con.execute(f'CREATE TABLE "{table}" (id INTEGER PRIMARY KEY, geometria BLOB'
                + "".join(f', "{c}"' for c in cols) + ")")
    con.execute("INSERT INTO gpkg_geometry_columns VALUES (?, 'geometria', 'GEOMETRY', 2180, 0, 0)", (table,))
    con.execute("INSERT INTO gpkg_contents VALUES (?, 0, 0, 1000, 1000, 2180)", (table,))
    for i, g in enumerate(geoms):
        a = (attrs or [{}] * len(geoms))[i]
        con.execute(f'INSERT INTO "{table}" (geometria' + "".join(f', "{c}"' for c in cols) + ") VALUES (?"
                    + ", ?" * len(cols) + ")", [g] + [a.get(c) for c in cols])
    con.commit()
    con.close()


class StableTest(unittest.TestCase):
    cfg = QcConfig(bdot10k_download=False)

    def test_gpkg_geometry_parsing(self):
        sq = [(0, 0), (10, 0), (10, 10), (0, 10), (0, 0)]
        g = gpkg_geometry(_gp(_wkb_polygon([sq], z=True)))
        self.assertEqual(g["type"], "Polygon")
        self.assertEqual(g["coordinates"][0][2], [10.0, 10.0])
        self.assertEqual(gpkg_geometry(_gp(_wkb_line([(1, 2), (3, 4)]), envelope=False)),
                         {"type": "LineString", "coordinates": [[1.0, 2.0], [3.0, 4.0]]})
        multi = struct.pack("<BII", 1, 6, 2) + _wkb_polygon([sq]) + _wkb_polygon([sq])
        self.assertEqual(len(gpkg_geometry(_gp(multi))["coordinates"]), 2)

    def _bdot(self, d: Path) -> None:
        p = d / "2417_GPKG"
        p.mkdir()
        bld = [(10, 10), (30, 10), (30, 30), (10, 30), (10, 10)]
        water = [(60, 0), (80, 0), (80, 100), (60, 100), (60, 0)]
        _make_gpkg(p / "X.2417__OT_BUBD_A.gpkg", "OT_BUBD_A", [_gp(_wkb_polygon([bld]))])
        _make_gpkg(p / "X.2417__OT_PTWP_A.gpkg", "OT_PTWP_A", [_gp(_wkb_polygon([water]))])
        _make_gpkg(p / "X.2417__OT_SKJZ_L.gpkg", "OT_SKJZ_L", [_gp(_wkb_line([(0, 50), (50, 50)]))],
                   [{"SZEROKOSCNAWIERZCHNI": 6.0}])

    def test_masks_from_bdot10k(self):
        with tempfile.TemporaryDirectory() as t:
            self._bdot(Path(t))
            feats = read_gpkg(Path(t) / "2417_GPKG" / "X.2417__OT_SKJZ_L.gpkg", (0, 0, 100, 100),
                              ("SZEROKOSCNAWIERZCHNI",))
            self.assertEqual(feats[0][1], {"SZEROKOSCNAWIERZCHNI": 6.0})
            cfg = QcConfig(bdot10k_dir=Path(t), bdot10k_download=False)
            m = build_masks(cfg, (0.0, 0.0, 100.0, 100.0))
            b, r, w = m.at([20, 10.5, 25, 25, 70, 58], [20, 20, 50, 52, 50, 50])
            self.assertTrue(b[0])
            self.assertFalse(b[1])                  # krawedz budynku (odsuniecie 1 m)
            self.assertTrue(r[2] and r[3])          # jezdnia 6 m: pas +/- 2 m od osi (z odsunieciem)
            self.assertTrue(w[4] and w[5])          # woda i jej bufor 3 m
            self.assertIn("BDOT10k", m.source)

    def test_classify_rules(self):
        with tempfile.TemporaryDirectory() as t:
            self._bdot(Path(t))
            m = build_masks(QcConfig(bdot10k_dir=Path(t), bdot10k_download=False), (0.0, 0.0, 100.0, 100.0))
        x = np.array([20, 20, 25, 25, 45, 45, 70])
        y = np.array([20, 22, 50, 50, 80, 80, 50])
        nmt = np.full(7, 100.0)
        nmpt = np.array([108, 100.5, 100.1, 112, 100, 115, 100])   # budynek bez wysokosci w NMPT, droga pod drzewem
        dd = np.array([5, 5, 0.0, 0.0, 0.1, 0.05, 0.0])
        sp = classify(x, y, dd, nmpt, nmt, m, self.cfg)
        kinds = dict(zip(sp.idx.tolist(), sp.kind.tolist()))
        self.assertEqual(kinds[0], BUILDING)
        self.assertNotIn(1, kinds)                  # budynku nie ma w NMPT
        self.assertEqual(kinds[2], ROAD)
        self.assertEqual(kinds[3], GROUND)          # droga pod korona drzew (NMPT), grunt wg ODM -> vs NMT
        self.assertEqual(kinds[4], GROUND)
        self.assertEqual(kinds[5], GROUND)          # pod drzewem w NMPT, ale grunt w DSM ODM (sezon)
        self.assertNotIn(6, kinds)                  # woda
        self.assertTrue(sp.ref_nmt[list(sp.idx).index(3)])
        self.assertEqual(sp.counts["woda (pominięte)"], 1)

    def test_flat_water_from_nmt(self):
        z = np.tile(np.linspace(100, 110, 50), (50, 1))
        z[:, 20:30] = 99.0                              # wypelnienie lustra wody w NMT
        g = Grid(z=z, x0=0.0, y0=50.0, res_x=1.0, res_y=1.0, crs="EPSG:2180")
        w = flat_water(g, (0.0, 0.0, 50.0, 50.0), 1.0, 0.03)
        self.assertTrue(w[25, 25])
        self.assertFalse(w[25, 5])

    def test_surface_check_on_stable_points(self):
        rng = np.random.default_rng(0)
        xy = rng.uniform(-30, 30, (2000, 2))
        allp = surface_stats(xy, rng.normal(0, 0.2, 2000) + np.where(xy[:, 0] > 0, rng.uniform(0, 15, 2000), 0))
        stab = surface_stats(xy[:400], rng.normal(0, 0.2, 400))
        stab["counts"] = {"grunt": 400}
        surf, _ = check_surface_modes(allp, allp, self.cfg, stable_after=stab, stable_before=stab)
        self.assertEqual(surf.status, OK)
        self.assertIn("powierzchnie stabilne", surf.text)
        few = {"n": 50, "counts": {"grunt": 50}}
        surf, tilt = check_surface_modes(allp, allp, self.cfg, stable_after=few)
        self.assertEqual(surf.status, NA)               # brak danych, nie ZLY
        self.assertIn("Za mało powierzchni stabilnych", explain(surf))
        self.assertIsNotNone(tilt.value)


if __name__ == "__main__":
    unittest.main()
