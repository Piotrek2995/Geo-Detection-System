"""Statyczne rysunki map do dokumentacji (matplotlib, EPSG:2180): podklad rastrowy przeliczony do
siatki 2180, podzialka metryczna, strzalka polnocy, okregi niepewnosci.

Uklad PUWG 1992 jest odwzorowaniem siatki: os Y siatki odchyla sie od polnocy geograficznej
o zbieznosc poludnikow (0 deg na 19 E, do ~3 deg na krancach Polski);
strzalka wskazuje polnoc siatki, a zbieznosc jest podawana w opisie (convergence_deg).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Optional

import numpy as np


def nice_length(span_m: float, frac: float = 0.25) -> float:
    """Dlugosc podzialki ~frac szerokosci mapy, zaokraglona do 1/2/5 x 10^k [m]."""
    target = max(span_m * frac, 1e-6)
    k = 10 ** math.floor(math.log10(target))
    return max(m * k for m in (1, 2, 5, 10) if m * k <= target * 1.0001)


def convergence_deg(x_2180: float, y_2180: float) -> float:
    """Zbieznosc poludnikow PUWG 1992 w punkcie: kierunek polnocy geograficznej wzgledem polnocy
    siatki [deg], zgodnie z ruchem wskazowek zegara (na wschod od 19 E ujemny, na zachod dodatni)."""
    from pyproj import Transformer
    to_ll = Transformer.from_crs(2180, 4326, always_xy=True)
    to_xy = Transformer.from_crs(4326, 2180, always_xy=True)
    lon, lat = to_ll.transform(x_2180, y_2180)
    x2, y2 = to_xy.transform(lon, lat + 0.001)
    return math.degrees(math.atan2(x2 - x_2180, y2 - y_2180))


def add_scalebar(ax, extent: tuple, length_m: Optional[float] = None, color: str = "#0b0b0b",
                 loc: str = "lower left") -> float:
    """Podzialka metryczna (dwa segmenty, biale tlo). extent = (xmin, xmax, ymin, ymax) w metrach."""
    from matplotlib.patches import Rectangle
    x0, x1, y0, y1 = extent
    w, h = x1 - x0, y1 - y0
    L = length_m or nice_length(w)
    pad = 0.04 * min(w, h)
    bx = x0 + pad if "left" in loc else x1 - pad - L
    by = y0 + pad if "lower" in loc else y1 - pad - 0.06 * h
    th = 0.012 * h
    ax.add_patch(Rectangle((bx - 0.25 * pad, by - 0.3 * pad), L + 0.5 * pad, th + 0.075 * h + 0.3 * pad,
                           facecolor="white", edgecolor="none", alpha=0.85, zorder=20))
    for i in range(2):
        ax.add_patch(Rectangle((bx + i * L / 2, by), L / 2, th, facecolor=color if i == 0 else "white",
                               edgecolor=color, linewidth=0.8, zorder=21))
    fmt = (lambda v: f"{v:g}")
    for xv, lab in ((bx, "0"), (bx + L / 2, fmt(L / 2)), (bx + L, f"{fmt(L)} m")):
        ax.text(xv, by + th + 0.012 * h, lab, ha="center", va="bottom", fontsize=7.5, color=color, zorder=22)
    return L


def add_north_arrow(ax, extent: tuple, color: str = "#0b0b0b", loc: str = "upper right",
                    rotation_deg: float = 0.0) -> None:
    """Strzalka polnocy (N siatki; rotation_deg — zbieznosc, gdy strzalka ma wskazywac N geograficzna)."""
    x0, x1, y0, y1 = extent
    w, h = x1 - x0, y1 - y0
    s = 0.07 * min(w, h)
    cx = x1 - 0.06 * w if "right" in loc else x0 + 0.06 * w
    cy = y1 - 0.06 * h - s if "upper" in loc else y0 + 0.06 * h
    a = math.radians(rotation_deg)
    rot = np.array([[math.cos(a), math.sin(a)], [-math.sin(a), math.cos(a)]])
    tri_l = np.array([[0, s], [-0.38 * s, -0.35 * s], [0, 0]]) @ rot.T + [cx, cy]
    tri_r = np.array([[0, s], [0.38 * s, -0.35 * s], [0, 0]]) @ rot.T + [cx, cy]
    from matplotlib.patches import Circle, Polygon
    ax.add_patch(Circle((cx, cy + 0.25 * s), 0.85 * s, facecolor="white", edgecolor="none", alpha=0.85, zorder=20))
    ax.add_patch(Polygon(tri_l, closed=True, facecolor=color, edgecolor=color, linewidth=0.8, zorder=21))
    ax.add_patch(Polygon(tri_r, closed=True, facecolor="white", edgecolor=color, linewidth=0.8, zorder=21))
    tip = np.array([0, s * 1.08]) @ rot.T + [cx, cy]
    ax.text(tip[0], tip[1], "N", ha="center", va="bottom", fontsize=9, fontweight="bold", color=color, zorder=22)


def raster_to_2180(path: Path, extent: tuple, res_m: float, affine_2180: Optional[np.ndarray] = None,
                   bands: int = 3, fill: int = 230) -> np.ndarray:
    """Raster (dowolny CRS, np. ortofotomapa ODM w UTM) na siatke EPSG:2180 o rozdzielczosci res_m
    w extent = (xmin, xmax, ymin, ymax); wiersz 0 = polnoc. affine_2180 (3x3): przeksztalcenie
    wspolrzednych 2180 rastra -> docelowych (np. poziome przyblizenie 7p); probkowanie odwrotne.
    Zwraca uint8 (h, w, bands)."""
    import cv2
    import rasterio
    from pyproj import Transformer
    from rasterio.windows import from_bounds
    x0, x1, y0, y1 = extent
    nx, ny = int(round((x1 - x0) / res_m)), int(round((y1 - y0) / res_m))
    X, Y = np.meshgrid(x0 + (np.arange(nx) + 0.5) * res_m, y1 - (np.arange(ny) + 0.5) * res_m)
    pts = np.vstack([X.ravel(), Y.ravel(), np.ones(X.size)])
    if affine_2180 is not None:
        pts = np.linalg.inv(affine_2180) @ pts
    with rasterio.open(path) as ds:
        tr = Transformer.from_crs("EPSG:2180", ds.crs, always_xy=True)
        u, v = tr.transform(pts[0], pts[1])
        pad = 4 * max(abs(ds.res[0]), abs(ds.res[1]))
        win = from_bounds(u.min() - pad, v.min() - pad, u.max() + pad, v.max() + pad, ds.transform)
        win = win.round_offsets().round_lengths()
        data = ds.read(list(range(1, min(bands, ds.count) + 1)), window=win, boundless=True, fill_value=fill)
        alpha = ds.read(4, window=win, boundless=True, fill_value=0) if ds.count >= 4 else None
        wt = ds.window_transform(win)
    cols, rows = ~wt * (u, v)
    img = np.transpose(data, (1, 2, 0)).astype(np.uint8)
    if img.shape[2] == 1:
        img = np.repeat(img, 3, axis=2)
    mx, my = (np.asarray(cols, np.float32).reshape(ny, nx) - 0.5, np.asarray(rows, np.float32).reshape(ny, nx) - 0.5)
    out = cv2.remap(np.ascontiguousarray(img), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                    borderValue=(fill, fill, fill))
    if alpha is not None:
        a = cv2.remap(np.ascontiguousarray(alpha.astype(np.uint8)), mx, my, cv2.INTER_NEAREST,
                      borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        out[a == 0] = fill
    return out


def world_file_image(img_path: Path) -> tuple[np.ndarray, tuple]:
    """Obraz z plikiem georeferencji (.jgw/.pgw/.tfw, bez obrotu) -> (RGB, extent krawedzi pikseli)."""
    import cv2
    img = cv2.cvtColor(cv2.imread(str(img_path)), cv2.COLOR_BGR2RGB)
    wf = next(img_path.with_suffix(s) for s in (".jgw", ".pgw", ".tfw", ".wld") if img_path.with_suffix(s).exists())
    a, _, _, e, cx, cy = (float(v) for v in wf.read_text().split())
    x0, y1 = cx - a / 2, cy - e / 2
    return img, (x0, x0 + img.shape[1] * a, y1 + img.shape[0] * e, y1)
