"""Punkt odniesienia (GT) czlowieka i startu: lot nad mostem (docs/weryfikacja_most.md).

GT surowe: punkt wskazany na ortofotomapie HR Geoportalu (srednia z 2 klikniec) oraz kontrolnie
srednia 6 pomiarow GPS telefonu. Punkt lezy na pomoscie (kladce) ok. 4 m nad NMT, a ortofotomapa
jest rektyfikowana na NMT, wiec pomost jest na niej przesuniety o v * H (geodetect/lean.py).

Wektor v (przesuniecie na 1 m wysokosci) z dwoch niezaleznych zrodel:
  budynki — obrysy EGiB w kadrze 500 x 500 m dopasowane do dachow na ortofotomapie (maska koloru
            dachowki, przeszukiwanie przesuniecia jak w scripts/pilka_reference.py), podzielone
            przez wysokosc krawedzi dachu (NMPT - NMT); mediana po budynkach;
  pomost  — kontrola: przesuniecie jasnej nawierzchni kladki na ortofotomapie wzgledem pasa
            podwyzszonego w NMPT (NMPT - NMT > 2 m nad rzeka), podzielone przez wysokosc kladki.
GT skorygowane: p_true = p_orto - v * H(p_true) (LeanModel.correct, H = NMPT - NMT).

Wynik: output/most/reference/{reference.json, lean_buildings.jpg, lean_deck.jpg}.

    python scripts/most_reference.py
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from geodetect.config import PipelineConfig  # noqa: E402
from geodetect.lean import LeanModel, edge_height  # noqa: E402
from geodetect.surface import load_mosaic, raster_files, sample_grid  # noqa: E402
from scripts.pilka_reference import (EGIB_WMS, NMPT_INDEX, NMPT_LAYERS, NMT_INDEX, NMT_LAYERS,  # noqa: E402
                                     ORTO_INDEX, ORTO_LAYERS, ORTO_WMS, estimate_lean, footprint_masks,
                                     get_map, index_metadata, roof_mask)

log = logging.getLogger("most_reference")
OUT = ROOT / "output" / "most" / "reference"
GEOPORTAL = (49.660481, 19.180328)        # ortofotomapa HR, srednia z 2 klikniec
PHONE = (49.660488, 19.180360)            # GPS telefonu, srednia z 6 pomiarow
PHONE_SD = (1.0, 2.0)                     # odchylenie standardowe pojedynczego pomiaru E, N [m]
HALF, RES = 250.0, 0.125                  # kadr 500 x 500 m, 0.125 m/px (4 kafle WMS po 2000 px)


@dataclass
class BuildingLean:
    idx: int
    area_m2: float
    dx: float
    dy: float
    iou_before: float
    iou_after: float
    h_edges: float
    vx: float
    vy: float
    used: bool
    reason: str = ""


@dataclass
class Reference:
    gt_raw: dict
    phone: dict
    orto_sheets: list = field(default_factory=list)
    nmpt_sheets: list = field(default_factory=list)
    nmt_sheets: list = field(default_factory=list)
    nmt_at_gt: Optional[float] = None
    nmpt_at_gt: Optional[float] = None
    deck_height_m: Optional[float] = None
    buildings: list = field(default_factory=list)
    v_buildings: Optional[dict] = None
    v_deck: Optional[dict] = None
    v_used: Optional[dict] = None
    gt_corrected: Optional[dict] = None
    uncertainty: list = field(default_factory=list)
    sigma_raw_m: Optional[float] = None
    sigma_corrected_m: Optional[float] = None
    sigma_phone_m: Optional[float] = None


def to_2180(lat: float, lon: float) -> tuple[float, float]:
    from pyproj import Transformer
    x, y = Transformer.from_crs("EPSG:4326", "EPSG:2180", always_xy=True).transform(lon, lat)
    return float(x), float(y)


def to_latlon(x: float, y: float) -> tuple[float, float]:
    from pyproj import Transformer
    lon, lat = Transformer.from_crs("EPSG:2180", "EPSG:4326", always_xy=True).transform(x, y)
    return float(lat), float(lon)


def tiled_map(service: str, layer: str, bbox: tuple, px: int, transparent: bool, fmt: str, n: int = 2,
              cache: Optional[Path] = None) -> np.ndarray:
    """GetMap w n x n kafelkach (serwery GUGiK odrzucaja duze obrazy)."""
    if cache is not None and cache.exists():
        return cv2.imread(str(cache), cv2.IMREAD_UNCHANGED)
    x0, y0, x1, y1 = bbox
    w, h = (x1 - x0) / n, (y1 - y0) / n
    rows = []
    for j in range(n):                     # od polnocy
        rows.append(np.hstack([get_map(service, layer, (x0 + i * w, y1 - (j + 1) * h, x0 + (i + 1) * w, y1 - j * h),
                                       px // n, transparent, fmt) for i in range(n)]))
    img = np.vstack(rows)
    if cache is not None:
        cv2.imwrite(str(cache), img)
    return img


def grids(cfg: PipelineConfig, bbox: tuple):
    files_t, files_s = raster_files(cfg.surface.nmt_dir), raster_files(cfg.surface.nmpt_dir)
    nmt = load_mosaic(files_t, cfg.surface.default_crs, bbox)
    nmpt = load_mosaic(files_s, cfg.surface.default_crs, bbox)

    def height(xs, ys):
        xs, ys = np.atleast_1d(np.asarray(xs, float)), np.atleast_1d(np.asarray(ys, float))
        return sample_grid(nmpt, xs, ys, "bilinear") - sample_grid(nmt, xs, ys, "bilinear")
    return nmt, nmpt, height


def building_leans(ortho, egib, x0, y1, height, min_iou: float) -> list[BuildingLean]:
    roof = roof_mask(ortho)
    out = []
    pad = int(6.0 / RES)
    for k, fp in enumerate(footprint_masks(egib)):
        area = float(fp.sum() * RES ** 2)
        ys, xs = np.nonzero(fp)                    # wycinek wokol budynku (szybko, wynik ten sam)
        r0, r1 = max(ys.min() - pad, 0), min(ys.max() + pad + 1, fp.shape[0])
        c0, c1 = max(xs.min() - pad, 0), min(xs.max() + pad + 1, fp.shape[1])
        fpc = fp[r0:r1, c0:c1]
        est = estimate_lean(roof[r0:r1, c0:c1], fpc, RES, max_m=3.0, step_m=0.125, scope=f"budynek {k}")
        h, n = edge_height(fpc, x0 + c0 * RES, y1 - r0 * RES, RES, height)
        b = BuildingLean(k, area, est.dx_m, est.dy_m, est.iou_before, est.iou_after, h,
                         est.dx_m / h if h > 0.5 else float("nan"), est.dy_m / h if h > 0.5 else float("nan"), False)
        if est.at_search_bound:
            b.reason = "optimum na granicy przeszukiwania"
        elif est.iou_after < min_iou:
            b.reason = f"slabe dopasowanie dachu (IoU {est.iou_after:.2f})"
        elif not (h > 2.0):
            b.reason = f"niska krawedz ({h:.1f} m)"
        else:
            b.used = True
        out.append(b)
    return out


def deck_lean(ortho, x0, y1, height, gt_xy) -> Optional[dict]:
    """Kontrola na kladce: przesuniecie jasnej nawierzchni (ortofotomapa) wzgledem pasa
    NMPT - NMT > 2 m (spojna skladowa zawierajaca GT, w promieniu 25 m). Kladka jest waska i dluga,
    wiec wyznaczalna jest tylko skladowa POPRZECZNA (wzdluz kladki dopasowanie jest nieokreslone):
    przeszukiwanie 1D wzdluz normalnej do osi kladki (os = glowny kierunek PCA pasa)."""
    r = int(25 / RES)
    cx, cy = int((gt_xy[0] - x0) / RES), int((y1 - gt_xy[1]) / RES)
    crop = ortho[cy - r:cy + r, cx - r:cx + r, :3]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    rows, cols = np.mgrid[0:2 * r, 0:2 * r]
    xs = x0 + (cx - r + cols + 0.5) * RES
    ys = y1 - (cy - r + rows + 0.5) * RES
    hh = height(xs.ravel(), ys.ravel()).reshape(xs.shape)
    elev = (np.isfinite(hh) & (hh > 2.0) & (hh < 8.0)).astype(np.uint8)
    n_lab, lab = cv2.connectedComponents(elev)
    k = lab[r, r]
    if k == 0:                                         # GT tuz przy krawedzi pasa: najblizsza skladowa
        d = cv2.distanceTransformWithLabels(1 - elev, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)[1]
        k = lab[elev.astype(bool)][0] if elev.any() else 0
        del d
    deck = (lab == k) & (k > 0)
    # tylko odcinek nad rzeka/zwirem: pas +-15 m od GT wzdluz osi (brzegi z drzewami odciete)
    py, px = np.nonzero(deck)
    if len(py) < 200:
        return None
    e = np.c_[px - r, -(py - r)].astype(float) * RES   # E, N wzgledem GT [m]
    w, V = np.linalg.eigh(np.cov(e.T))
    axis = V[:, 1]
    normal = np.array([-axis[1], axis[0]])
    along = e @ axis
    keep = np.abs(along) < 15.0
    deck = np.zeros_like(deck)
    deck[py[keep], px[keep]] = True
    bright = ((hsv[..., 2] > 140) & (hsv[..., 1] < 60)).astype(np.uint8)
    bright = cv2.morphologyEx(bright, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    corridor = np.abs(np.c_[cols.ravel() - r, -(rows.ravel() - r)].astype(float) * RES @ axis).reshape(cols.shape) < 15.0
    bright = bright.astype(bool) & corridor
    ys_, xs_ = np.nonzero(deck)
    best = (0.0, 0.0)
    for t in np.arange(-3.0, 3.0001, RES):
        sx, sy = t * normal                            # przesuniecie E, N [m]
        yy, xx = np.round(ys_ - sy / RES).astype(int), np.round(xs_ + sx / RES).astype(int)
        ok = (yy >= 0) & (yy < 2 * r) & (xx >= 0) & (xx < 2 * r)
        inter = bright[yy[ok], xx[ok]].sum()
        v = inter / (bright.sum() + len(ys_) - inter)
        if v > best[0]:
            best = (float(v), float(t))
    iou, t = best
    h_deck = float(np.median(hh[deck]))
    vis = crop.copy()
    for col, (sx, sy) in (((255, 255, 255), (0.0, 0.0)), ((0, 200, 255), tuple(t * normal))):
        c, _ = cv2.findContours(deck.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        off = np.array((int(round(sx / RES)), int(round(-sy / RES))))
        cv2.drawContours(vis, [cc + off.astype(cc.dtype) for cc in c], -1, col, 2)
    cv2.drawMarker(vis, (r, r), (0, 160, 0), cv2.MARKER_CROSS, 30, 3)
    cv2.imwrite(str(OUT / "lean_deck.jpg"), vis)
    return {"axis_azimuth_deg": float(np.degrees(np.arctan2(axis[0], axis[1])) % 180),
            "normal_e": float(normal[0]), "normal_n": float(normal[1]), "shift_across_m": t, "iou": iou,
            "h_deck": h_deck, "v_across": t / h_deck, "at_bound": abs(t) >= 3.0 - 1e-6}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=ROOT / "config_most.yaml")
    ap.add_argument("--min-iou", type=float, default=0.55)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    cfg = PipelineConfig.from_file(args.config)
    OUT.mkdir(parents=True, exist_ok=True)
    gx, gy = to_2180(*GEOPORTAL)
    px_, py_ = to_2180(*PHONE)
    ref = Reference({"lat": GEOPORTAL[0], "lon": GEOPORTAL[1], "x_2180": gx, "y_2180": gy},
                    {"lat": PHONE[0], "lon": PHONE[1], "x_2180": px_, "y_2180": py_,
                     "dist_to_gt_m": math.hypot(px_ - gx, py_ - gy), "sd_e_m": PHONE_SD[0], "sd_n_m": PHONE_SD[1],
                     "n": 6})
    ref.orto_sheets = index_metadata(ORTO_INDEX, ORTO_LAYERS, gx, gy)
    ref.nmpt_sheets = index_metadata(NMPT_INDEX, NMPT_LAYERS, gx, gy)
    ref.nmt_sheets = index_metadata(NMT_INDEX, NMT_LAYERS, gx, gy)
    bbox = (gx - HALF, gy - HALF, gx + HALF, gy + HALF)
    px = int(2 * HALF / RES)
    ortho = tiled_map(ORTO_WMS, "Raster", bbox, px, False, "image/jpeg", cache=OUT / "orto_500m.jpg")
    egib = tiled_map(EGIB_WMS, "budynki", bbox, px, True, "image/png", cache=OUT / "egib_500m.png")
    nmt, nmpt, height = grids(cfg, bbox)
    ref.nmt_at_gt = float(sample_grid(nmt, np.array([gx]), np.array([gy]), "bilinear")[0])
    ref.nmpt_at_gt = float(sample_grid(nmpt, np.array([gx]), np.array([gy]), "bilinear")[0])
    ref.deck_height_m = ref.nmpt_at_gt - ref.nmt_at_gt

    x0, y1 = bbox[0], bbox[3]
    bl = building_leans(ortho, egib, x0, y1, height, args.min_iou)
    ref.buildings = [asdict(b) for b in bl]
    used = [b for b in bl if b.used]
    if used:
        vx, vy = np.median([b.vx for b in used]), np.median([b.vy for b in used])
        mad = lambda a: 1.4826 * float(np.median(np.abs(np.asarray(a) - np.median(a))))  # noqa: E731
        ref.v_buildings = {"vx": float(vx), "vy": float(vy), "n": len(used),
                           "nmad_vx": mad([b.vx for b in used]), "nmad_vy": mad([b.vy for b in used])}
    ref.v_deck = deck_lean(ortho, x0, y1, height, (gx, gy))
    src = ref.v_buildings or ref.v_deck
    if src:
        ref.v_used = {"vx": src["vx"], "vy": src["vy"], "source": "budynki EGiB" if ref.v_buildings else "kladka"}
        lm = LeanModel(src["vx"], src["vy"], float("nan"), float("nan"), float("nan"))
        xt, yt, h = lm.correct(gx, gy, lambda x, y: float(height([x], [y])[0]))
        lat, lon = to_latlon(xt, yt)
        ref.gt_corrected = {"lat": lat, "lon": lon, "x_2180": xt, "y_2180": yt, "h_used_m": h,
                            "shift_m": math.hypot(xt - gx, yt - gy), "dx": xt - gx, "dy": yt - gy}

    # budzet niepewnosci (1 sigma, poziomo)
    sh = ref.gt_corrected["shift_m"] if ref.gt_corrected else 0.0
    v_b, v_d = ref.v_buildings, ref.v_deck
    # niepewnosc v: blad sredniej z budynkow (NMAD / sqrt(n)) razy wysokosc pomostu
    dv = (math.hypot(v_b["nmad_vx"], v_b["nmad_vy"]) / math.sqrt(v_b["n"]) * (ref.deck_height_m or 0)
          if v_b else sh)
    if v_b and v_d:                                    # kontrola na kladce (tylko skladowa poprzeczna)
        pred = (v_b["vx"] * v_d["normal_e"] + v_b["vy"] * v_d["normal_n"]) * v_d["h_deck"]
        v_d["predicted_across_from_buildings_m"] = pred
        v_d["diff_across_m"] = v_d["shift_across_m"] - pred
    comps = [
        ("precyzja wskazania na ortofotomapie (2 klikniecia, piksel 0.05-0.25 m)", "GT surowe, GT skorygowane", 0.25),
        ("blad polozenia ortofotomapy GUGiK (bladSredniPolozenia, wysokie obiekty wiecej)", "GT surowe, GT skorygowane", 0.30),
        ("polozenie stop wzgledem wskazanego miejsca (stal w miejscu startu, ok. 0.3 m)", "GT surowe, GT skorygowane", 0.30),
        ("nieskorygowane przesuniecie pomostu na ortofotomapie (v * H)", "GT surowe", sh),
        ("wyznaczenie v: rozrzut miedzy budynkami (NMAD/sqrt(n)) razy wysokosc pomostu", "GT skorygowane", dv),
        ("przenoszenie v z budynkow (150-250 m) na pomost: rozbieznosc kontroli na kladce (poprzecznie)",
         "GT skorygowane", abs(v_d.get("diff_across_m", 0.0)) if v_d else 0.0),
        ("wysokosc pomostu (NMPT 0.5 m, bladSredniWysokosci 0.06 m; krawedz kladki)", "GT skorygowane",
         0.3 * math.hypot(ref.v_used["vx"], ref.v_used["vy"]) if ref.v_used else 0.0),
        ("GPS telefonu: srednia z 6 pomiarow (sd 1.0 m E, 2.0 m N; bledy skorelowane w czasie: n_eff ~2)",
         "telefon", math.hypot(PHONE_SD[0], PHONE_SD[1]) / math.sqrt(2)),
    ]
    ref.uncertainty = [{"component": c, "applies_to": a, "sigma_m": round(s, 3)} for c, a, s in comps]
    comb = lambda key: math.sqrt(sum(s ** 2 for c, a, s in comps if key in a))  # noqa: E731
    ref.sigma_raw_m, ref.sigma_corrected_m, ref.sigma_phone_m = comb("GT surowe"), comb("GT skorygowane"), comb("telefon")

    vis = ortho.copy()
    vis[egib[..., 3] > 0] = (255, 255, 255)
    for b, fp in zip(bl, footprint_masks(egib)):
        c, _ = cv2.findContours(fp.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, [cc + np.array((int(round(b.dx / RES)), int(round(-b.dy / RES))), dtype=cc.dtype)
                               for cc in c], -1, (0, 200, 255) if b.used else (0, 0, 255), 3)
    cv2.drawMarker(vis, (int(px / 2), int(px / 2)), (0, 160, 0), cv2.MARKER_CROSS, 80, 8)
    cv2.imwrite(str(OUT / "lean_buildings.jpg"), cv2.resize(vis, (1500, 1500)))
    (OUT / "reference.json").write_text(json.dumps(asdict(ref), indent=2, ensure_ascii=False, default=float),
                                        encoding="utf-8")
    print(json.dumps({k: v for k, v in asdict(ref).items() if k not in ("buildings", "orto_sheets", "nmpt_sheets",
                                                                        "nmt_sheets")}, indent=1, default=float))
    for b in bl:
        print(f"  budynek {b.idx:2}: {b.area_m2:5.0f} m2 lean ({b.dx:+.2f},{b.dy:+.2f}) IoU {b.iou_before:.2f}->"
              f"{b.iou_after:.2f} H {b.h_edges:4.1f} v ({b.vx:+.3f},{b.vy:+.3f}) {'TAK' if b.used else b.reason}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
