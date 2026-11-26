"""Powierzchnie stabilne do kontroli zgodnosci ksztaltu DSM ODM z NMPT (geodetect/qc.py).

NMPT GUGiK jest z innej pory roku niz lot (drzewa w lisciach / bez, uprawy), a nad woda
lidar nie ma odbic, wiec reszty DSM ODM - NMPT na roslinnosci i wodzie mowia o zmianie terenu,
nie o deformacji modelu. Ksztalt oceniany jest tylko na punktach stabilnych:

  budynek  — wnetrze budynku EGiB (warstwa BUBD_A BDOT10k, z odsunieciem od krawedzi) obecnego
             w NMPT (NMPT - NMT > building_min_height_m): DSM - NMPT;
  droga    — jezdnia BDOT10k (SKJZ_L buforowana polowa szerokosci, PTKM_A) bez koron drzew
             w NMPT (|NMPT - NMT| <= open_max_m): DSM - NMPT;
  grunt    — punkt gruntu wg klasyfikacji ODM (DSM - DTM ODM <= ground_max_m): DSM - NMT
             (NMT nie zalezy od pory roku).
Woda (PTWP_A z buforem albo — bez BDOT10k — plaskie obszary NMT) jest zawsze wykluczona.

BDOT10k (GUGiK, bez autoryzacji): paczka GPKG powiatu wskazana przez usluge WMS
PobieranieBDOT10k (GetFeatureInfo), pobierana raz do qc.bdot10k_dir.
"""

from __future__ import annotations

import logging
import re
import sqlite3
import struct
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

log = logging.getLogger(__name__)

BUILDING, ROAD, GROUND = "budynki", "drogi", "grunt"
LAYERS = ("BUBD_A", "SKJZ_L", "PTKM_A", "PTWP_A")


# ───────────── GeoPackage bez GDAL/shapely: geometria z WKB ─────────────

def _wkb(buf: bytes, o: int = 0):
    """Parsuje WKB od offsetu o -> (geometria GeoJSON-like, nowy offset). Obsluguje Z/M (ISO i EWKB)."""
    bo = "<" if buf[o] == 1 else ">"
    (t,) = struct.unpack_from(bo + "I", buf, o + 1)
    o += 5
    dims = 2
    if t & 0x80000000 or t & 0x40000000:            # EWKB: Z / M jako flagi
        dims += bool(t & 0x80000000) + bool(t & 0x40000000)
        if t & 0x20000000:
            o += 4                                  # SRID
        t &= 0xFFFF
    else:
        dims += {1: 1, 2: 1, 3: 2}.get(t // 1000, 0)
        t %= 1000

    def pts(o):
        (n,) = struct.unpack_from(bo + "I", buf, o)
        a = np.frombuffer(buf, dtype=np.dtype(float).newbyteorder(bo), count=n * dims, offset=o + 4)
        return a.reshape(n, dims)[:, :2].tolist(), o + 4 + 8 * n * dims

    def rings(o):
        (n,) = struct.unpack_from(bo + "I", buf, o)
        o += 4
        out = []
        for _ in range(n):
            r, o = pts(o)
            out.append(r)
        return out, o

    if t == 2:
        c, o = pts(o)
        return {"type": "LineString", "coordinates": c}, o
    if t == 3:
        c, o = rings(o)
        return {"type": "Polygon", "coordinates": c}, o
    if t in (5, 6):
        (n,) = struct.unpack_from(bo + "I", buf, o)
        o += 4
        parts = []
        for _ in range(n):
            g, o = _wkb(buf, o)
            parts.append(g["coordinates"])
        return {"type": "MultiLineString" if t == 5 else "MultiPolygon", "coordinates": parts}, o
    raise ValueError(f"nieobslugiwany typ WKB {t}")


def gpkg_geometry(blob: bytes) -> dict:
    """Blob GeoPackage (naglowek GP + WKB) -> geometria GeoJSON-like."""
    if blob[:2] != b"GP":
        raise ValueError("to nie jest geometria GeoPackage")
    env = (blob[3] >> 1) & 0x07
    return _wkb(blob, 8 + {0: 0, 1: 32, 2: 48, 3: 48, 4: 64}[env])[0]


def read_gpkg(path: Path, bounds: tuple, columns: tuple = ()) -> list[tuple[dict, dict]]:
    """Obiekty warstwy GPKG przecinajace bbox (xmin, ymin, xmax, ymax): [(geometria, atrybuty)]."""
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        t, g = con.execute("SELECT table_name, column_name FROM gpkg_geometry_columns").fetchone()
        cols = "".join(f', "{c}"' for c in columns)
        x0, y0, x1, y1 = bounds
        rt = f"rtree_{t}_{g}"
        has_rtree = con.execute("SELECT 1 FROM sqlite_master WHERE name = ?", (rt,)).fetchone()
        if has_rtree:
            q = (f'SELECT f."{g}"{cols.replace(", ", ", f.")} FROM "{t}" f JOIN "{rt}" r ON f.rowid = r.id '
                 f"WHERE r.maxx >= ? AND r.minx <= ? AND r.maxy >= ? AND r.miny <= ?")
            rows = con.execute(q, (x0, x1, y0, y1)).fetchall()
        else:
            rows = con.execute(f'SELECT "{g}"{cols} FROM "{t}"').fetchall()
    finally:
        con.close()
    return [(gpkg_geometry(r[0]), dict(zip(columns, r[1:]))) for r in rows if r[0]]


def gpkg_extent(path: Path) -> Optional[tuple]:
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        r = con.execute("SELECT min_x, min_y, max_x, max_y FROM gpkg_contents").fetchone()
    finally:
        con.close()
    return tuple(r) if r and None not in r else None


# ───────────── BDOT10k: lokalne paczki powiatow, pobieranie ─────────────

def _layer_files(folder: Path) -> dict[str, Path]:
    out = {}
    for p in folder.glob("*.gpkg"):
        for lay in LAYERS:
            if p.stem.endswith(f"OT_{lay}"):
                out[lay] = p
    return out


def _extract(zip_path: Path, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as z:
        for n in z.namelist():
            if any(n.endswith(f"OT_{lay}.gpkg") for lay in LAYERS) and not (dest / Path(n).name).exists():
                with z.open(n) as src, open(dest / Path(n).name, "wb") as dst:
                    dst.write(src.read())


def find_bdot10k(folder: Path, bounds: tuple) -> Optional[dict[str, Path]]:
    """Warstwy BDOT10k (powiat) obejmujace srodek bbox z lokalnego folderu (rozpakowuje *_GPKG.zip)."""
    if not folder or not Path(folder).is_dir():
        return None
    folder = Path(folder)
    for z in folder.glob("*_GPKG.zip"):
        d = folder / z.stem
        if not _layer_files(d):
            _extract(z, d)
    cx, cy = (bounds[0] + bounds[2]) / 2, (bounds[1] + bounds[3]) / 2
    for d in sorted(p for p in folder.iterdir() if p.is_dir()):
        files = _layer_files(d)
        if "BUBD_A" in files:
            e = gpkg_extent(files["BUBD_A"])
            if e and e[0] <= cx <= e[2] and e[1] <= cy <= e[3]:
                return files
    return None


def download_bdot10k(folder: Path, bounds: tuple, index_url: str, timeout_s: float = 600) -> Optional[Path]:
    """Paczka GPKG powiatu z punktu srodkowego bbox (WMS GetFeatureInfo -> link) do folderu."""
    import requests
    cx, cy = (bounds[0] + bounds[2]) / 2, (bounds[1] + bounds[3]) / 2
    params = {"SERVICE": "WMS", "VERSION": "1.3.0", "REQUEST": "GetFeatureInfo", "LAYERS": "Powiaty",
              "QUERY_LAYERS": "Powiaty", "CRS": "EPSG:2180", "WIDTH": 10, "HEIGHT": 10, "I": 5, "J": 5,
              "BBOX": f"{cy - 50},{cx - 50},{cy + 50},{cx + 50}",       # EPSG:2180 w WMS 1.3.0: N, E
              "INFO_FORMAT": "text/html"}
    html = requests.get(index_url, params=params, timeout=60).text
    links = re.findall(r'href="([^"]*schemat2021/GPKG/[^"]*_GPKG\.zip)"', html)
    if not links:
        log.warning("BDOT10k: brak linku do paczki GPKG dla (%.0f, %.0f)", cx, cy)
        return None
    url = links[0]
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    out = folder / url.rsplit("/", 1)[-1]
    if not out.exists():
        log.info("BDOT10k: pobieranie %s", url)
        with requests.get(url, stream=True, timeout=timeout_s) as r:
            r.raise_for_status()
            tmp = out.with_suffix(".part")
            with open(tmp, "wb") as f:
                for chunk in r.iter_content(1 << 20):
                    f.write(chunk)
            tmp.replace(out)
    return out


def bdot10k_layers(cfg, bounds: tuple) -> Optional[dict[str, Path]]:
    """cfg: QcConfig. Lokalnie albo (bdot10k_download) pobrane; None gdy niedostepne."""
    if not cfg.bdot10k_dir:
        return None
    files = find_bdot10k(cfg.bdot10k_dir, bounds)
    if files is None and cfg.bdot10k_download:
        try:
            if download_bdot10k(cfg.bdot10k_dir, bounds, cfg.bdot10k_index_url):
                files = find_bdot10k(cfg.bdot10k_dir, bounds)
        except Exception as exc:                     # brak sieci: QC bez BDOT10k
            log.warning("BDOT10k niedostepny (%s)", exc)
    return files


# ───────────── maski ─────────────

@dataclass
class StableMasks:
    """Rastry masek w EPSG:2180 (wiersz 0 = polnoc); x0, y0 = lewy gorny rog."""
    x0: float
    y0: float
    res: float
    building: np.ndarray
    road: np.ndarray
    water: np.ndarray
    source: str = ""                  # opis zrodel (raport)

    def at(self, x, y) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        x, y = np.asarray(x, float), np.asarray(y, float)
        c = np.floor((x - self.x0) / self.res).astype(int)
        r = np.floor((self.y0 - y) / self.res).astype(int)
        h, w = self.building.shape
        ok = (c >= 0) & (c < w) & (r >= 0) & (r < h)
        cc, rr = np.clip(c, 0, w - 1), np.clip(r, 0, h - 1)
        return (ok & self.building[rr, cc], ok & self.road[rr, cc], ok & self.water[rr, cc])


def _rasterize(shapes, shape, transform) -> np.ndarray:
    from rasterio.features import rasterize
    shapes = list(shapes)
    if not shapes:
        return np.zeros(shape, bool)
    return rasterize(((g, 1) for g in shapes), out_shape=shape, transform=transform, fill=0,
                     all_touched=False, dtype="uint8").astype(bool)


def _disk(r_px: int) -> np.ndarray:
    yy, xx = np.mgrid[-r_px:r_px + 1, -r_px:r_px + 1]
    return xx ** 2 + yy ** 2 <= r_px ** 2


def build_masks(cfg, bounds: tuple, nmt_grid=None) -> StableMasks:
    """cfg: QcConfig. Maski budynkow / drog / wody w bbox (EPSG:2180). Bez BDOT10k: tylko woda
    z NMT (plaskie obszary), budynki i drogi puste."""
    from rasterio.transform import from_origin
    from scipy.ndimage import binary_dilation, binary_erosion
    res = cfg.stable_mask_res_m
    x0, y0, x1, y1 = bounds
    w, h = int(np.ceil((x1 - x0) / res)), int(np.ceil((y1 - y0) / res))
    tr = from_origin(x0, y1, res, res)
    empty = np.zeros((h, w), bool)
    files = bdot10k_layers(cfg, bounds)
    if files:
        bld = _rasterize((g for g, _ in read_gpkg(files["BUBD_A"], bounds)), (h, w), tr) \
            if "BUBD_A" in files else empty
        e = int(round(cfg.stable_edge_m / res))
        if e > 0:
            bld = binary_erosion(bld, _disk(e))
        roads = empty.copy()
        if "SKJZ_L" in files:
            from rasterio.features import rasterize
            feats = read_gpkg(files["SKJZ_L"], bounds, ("SZEROKOSCNAWIERZCHNI",))
            # bufor polowy szerokosci jezdni: rasteryzacja osi i dylatacja wg klas szerokosci
            byw: dict[int, list] = {}
            for g, a in feats:
                try:
                    hw = float(a.get("SZEROKOSCNAWIERZCHNI") or 0) / 2
                except (TypeError, ValueError):
                    hw = 0.0
                hw = (hw if hw > 0 else cfg.road_half_width_m) - cfg.stable_edge_m
                byw.setdefault(max(0, int(round(hw / res))), []).append(g)
            for r_px, gs in byw.items():
                ax = rasterize(((g, 1) for g in gs), out_shape=(h, w), transform=tr, fill=0,
                               all_touched=True, dtype="uint8").astype(bool)
                roads |= binary_dilation(ax, _disk(r_px)) if r_px > 0 else ax
        if "PTKM_A" in files:
            pk = _rasterize((g for g, _ in read_gpkg(files["PTKM_A"], bounds)), (h, w), tr)
            roads |= binary_erosion(pk, _disk(e)) if e > 0 else pk
        water = _rasterize((g for g, _ in read_gpkg(files["PTWP_A"], bounds)), (h, w), tr) \
            if "PTWP_A" in files else empty
        src = f"BDOT10k ({files['BUBD_A'].parent.name})"
    else:
        bld, roads, water = empty, empty.copy(), empty.copy()
        src = "bez BDOT10k"
    if nmt_grid is not None and (not files or "PTWP_A" not in files):
        water = water | flat_water(nmt_grid, bounds, res, cfg.water_flat_range_m)
        src += ", woda z NMT"
    b = int(round(cfg.water_buffer_m / res))
    if b > 0 and water.any():
        water = binary_dilation(water, _disk(b))
    return StableMasks(x0, y1, res, bld & ~water, roads & ~water & ~bld, water, src)


def flat_water(grid, bounds: tuple, res: float, range_m: float, win_m: float = 5.0) -> np.ndarray:
    """Woda z NMT: lidar nie ma odbic od wody, NMT jest tam wypelniony plaszczyzna — zakres
    wysokosci w oknie win_m ponizej range_m. Wynik na siatce masek (bbox, res)."""
    from scipy.ndimage import maximum_filter, minimum_filter
    z = grid.z
    k = max(3, int(round(win_m / grid.res_x)) | 1)
    zz = np.where(np.isfinite(z), z, np.nan)
    rng = maximum_filter(np.nan_to_num(zz, nan=-1e9), k) - minimum_filter(np.nan_to_num(zz, nan=1e9), k)
    flat = (rng < range_m) & np.isfinite(zz)
    x0, y0, x1, y1 = bounds
    w, h = int(np.ceil((x1 - x0) / res)), int(np.ceil((y1 - y0) / res))
    xs = x0 + (np.arange(w) + 0.5) * res
    ys = y1 - (np.arange(h) + 0.5) * res
    c = np.floor((xs - grid.x0) / grid.res_x).astype(int)
    r = np.floor((grid.y0 - ys) / grid.res_y).astype(int)
    okc, okr = (c >= 0) & (c < z.shape[1]), (r >= 0) & (r < z.shape[0])
    out = np.zeros((h, w), bool)
    sub = flat[np.clip(r, 0, z.shape[0] - 1)][:, np.clip(c, 0, z.shape[1] - 1)]
    out[np.ix_(okr, okc)] = sub[np.ix_(okr, okc)]
    return out


# ───────────── klasyfikacja punktow DSM ─────────────

@dataclass
class StablePoints:
    """Punkty stabilne: indeksy w tablicy punktow DSM, rodzaj i powierzchnia odniesienia."""
    idx: np.ndarray
    kind: np.ndarray                  # BUILDING / ROAD / GROUND
    ref_nmt: np.ndarray               # True: porownanie z NMT (grunt), False: z NMPT
    counts: dict = field(default_factory=dict)
    source: str = ""


def classify(x, y, dsm_minus_dtm, nmpt, nmt, masks: Optional[StableMasks], cfg) -> StablePoints:
    """x, y — polozenie punktow DSM (EPSG:2180) w georeferencji porownania; dsm_minus_dtm —
    z klasyfikacji ODM (nan = brak DTM); nmpt, nmt — wartosci rastrow GUGiK w (x, y)."""
    x = np.asarray(x, float)
    n = len(x)
    dd = np.asarray(dsm_minus_dtm, float) if dsm_minus_dtm is not None else np.full(n, np.nan)
    nmpt = np.asarray(nmpt, float) if nmpt is not None else np.full(n, np.nan)
    nmt = np.asarray(nmt, float) if nmt is not None else np.full(n, np.nan)
    if masks is not None:
        bld, road, water = masks.at(x, y)
    else:
        bld = road = water = np.zeros(n, bool)
    above = nmpt - nmt
    is_b = bld & (above > cfg.building_min_height_m) & np.isfinite(nmpt)
    is_r = road & ~is_b & (np.abs(above) <= cfg.open_max_m) & np.isfinite(nmpt)
    is_g = (~is_b & ~is_r & ~bld & (dd <= cfg.ground_max_m) & np.isfinite(nmt))
    keep = (is_b | is_r | is_g) & ~water
    kind = np.where(is_b, BUILDING, np.where(is_r, ROAD, GROUND))
    idx = np.flatnonzero(keep)
    counts = {k: int(np.sum(kind[idx] == k)) for k in (BUILDING, ROAD, GROUND)}
    counts["woda (pominięte)"] = int(np.sum(water))
    return StablePoints(idx, kind[idx], is_g[idx] & ~is_b[idx] & ~is_r[idx], counts,
                        masks.source if masks is not None else "")


def sample_raster_2180(path: Path, x, y) -> np.ndarray:
    """Wartosci rastra (dowolny CRS) w punktach EPSG:2180, najblizszy piksel; nan poza / nodata."""
    import rasterio
    from pyproj import Transformer
    x, y = np.asarray(x, float), np.asarray(y, float)
    with rasterio.open(path) as ds:
        z = ds.read(1).astype(float)
        if ds.nodata is not None:
            z[z == ds.nodata] = np.nan
        z[z < -1e4] = np.nan
        u, v = Transformer.from_crs("EPSG:2180", ds.crs, always_xy=True).transform(x, y)
        r, c = rasterio.transform.rowcol(ds.transform, u, v)
    r, c = np.asarray(r), np.asarray(c)
    ok = (r >= 0) & (r < z.shape[0]) & (c >= 0) & (c < z.shape[1])
    out = np.full(len(x), np.nan)
    out[ok] = z[r[ok], c[ok]]
    return out
