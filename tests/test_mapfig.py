"""Rysunki map (geodetect/mapfig.py): podzialka, zbieznosc, przeliczenie rastra do EPSG:2180."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from geodetect.mapfig import (add_north_arrow, add_scalebar, convergence_deg, nice_length, raster_to_2180,
                              world_file_image)


class MapFigTest(unittest.TestCase):
    def test_nice_length(self):
        self.assertEqual(nice_length(25.2), 5)
        self.assertEqual(nice_length(100), 20)
        self.assertEqual(nice_length(3.0), 0.5)
        self.assertEqual(nice_length(40), 10)

    def test_convergence(self):
        self.assertAlmostEqual(convergence_deg(500000, 300000), 0.0, delta=0.01)   # poludnik 19 E
        self.assertLess(convergence_deg(700000, 600000), -0.5)     # na wschod od 19 E: N geogr. na zachod od N siatki
        self.assertGreater(convergence_deg(300000, 600000), 0.5)

    def test_raster_to_2180_with_affine(self):
        import rasterio
        from rasterio.transform import from_origin
        img = np.zeros((3, 100, 100), np.uint8)
        img[0, 40:60, 40:60] = 255                       # czerwony kwadrat 2 x 2 m w srodku
        with tempfile.TemporaryDirectory() as t:
            p = Path(t) / "o.tif"
            with rasterio.open(p, "w", driver="GTiff", width=100, height=100, count=3, dtype="uint8",
                               crs="EPSG:2180", transform=from_origin(1000, 2010, 0.1, 0.1)) as ds:
                ds.write(img)
            out = raster_to_2180(p, (1000, 1010, 2000, 2010), 0.1)
            self.assertEqual(out.shape, (100, 100, 3))
            self.assertGreater(out[50, 50, 0], 200)
            shift = np.array([[1, 0, 2.0], [0, 1, 0], [0, 0, 1]])   # obraz przesuniety o 2 m na wschod
            out2 = raster_to_2180(p, (1000, 1010, 2000, 2010), 0.1, shift)
            self.assertGreater(out2[50, 65, 0], 200)
            self.assertLess(out2[50, 45, 0], 50)

    def test_world_file_and_decorations(self):
        import cv2
        from geodetect.expplots import _plt
        with tempfile.TemporaryDirectory() as t:
            p = Path(t) / "o.jpg"
            cv2.imwrite(str(p), np.full((20, 40, 3), 128, np.uint8))
            p.with_suffix(".jgw").write_text("0.5\n0\n0\n-0.5\n100.25\n209.75\n")
            img, ext = world_file_image(p)
            self.assertEqual(img.shape, (20, 40, 3))
            self.assertEqual(ext, (100.0, 120.0, 200.0, 210.0))
            plt = _plt()
            fig, ax = plt.subplots()
            ax.set_xlim(ext[0], ext[1])
            ax.set_ylim(ext[2], ext[3])
            self.assertEqual(add_scalebar(ax, (ext[0], ext[1], ext[2], ext[3])), 5)
            add_north_arrow(ax, (ext[0], ext[1], ext[2], ext[3]))
            plt.close(fig)


if __name__ == "__main__":
    unittest.main()
