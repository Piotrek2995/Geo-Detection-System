"""Mapa wynikow i rysunki do pracy: lot nad mostem (docs/weryfikacja_most.md).

    python scripts/most_figures.py [--no-map] [--no-figures]

Wyniki:
  output/most/mapa_wynikow.html   mapa interaktywna (podklady wbudowane: ortofotomapa GUGiK HR
                                  z data/most/orto, ortofotomapa ODM po 7p; podzialka metryczna,
                                  strzalka polnocy)
  docs/praca/rysunki/most_*.png   rysunki 300 dpi, ten sam kadr na 1-4:
     most_gugik.png            ortofotomapa GUGiK HR, punkty odniesienia (1 sigma), wynik i trafienia
     most_odm.png              to samo na ortofotomapie z lotu (ODM po wyrownaniu 7p)
     most_nmt_vs_nmpt.png      trafienia na NMT i NMPT (te same zdjecia polaczone odcinkami)
     most_gps_vs_7p.png        sam GPS drona vs wyrownanie 7p
     most_profil_promienia.png profil promienia: pomost, rzeka, NMT, NMPT, DSM ODM

Wymaga: config_most.yaml, output/most/reference/reference.json (scripts/most_reference.py),
data/most/orto/orto_hr_most_200m.jpg + .jgw (ortofotomapa GUGiK HR, EPSG:2180), detekcje
yolo26l (cache DetectionStore), data/bdot10k (wody do profilu; opcjonalnie).
"""
from __future__ import annotations

import argparse
import base64
import copy
import json
import logging
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from geodetect.config import PipelineConfig, QcConfig  # noqa: E402
from geodetect.expplots import (AQUA, BLUE, GREEN, INK, INK2, NEUTRAL, ORANGE, PURPLE, SURFACE,  # noqa: E402
                                YELLOW, _plt, _style)
from geodetect.mapfig import (add_north_arrow, add_scalebar, convergence_deg, raster_to_2180,  # noqa: E402
                              world_file_image)

log = logging.getLogger("most_figures")
ORTHO_GUGIK = ROOT / "data" / "most" / "orto" / "orto_hr_most_200m.jpg"
FIG_DIR = ROOT / "docs" / "praca" / "rysunki"
MAP_HTML = ROOT / "output" / "most" / "mapa_wynikow.html"
GT_COL, GTC_COL, PH_COL = GREEN, PURPLE, INK2
VARIANTS = [   # (klucz, nazwa, powierzchnia, georef, kolor, widoczny na mapie)
    ("best", "NMPT + wyrównanie 7p (najlepszy)", "nmpt_local", "similarity_nmpt", ORANGE, True),
    ("nmt", "NMT + 7p", "nmt_local", "similarity_nmpt", PURPLE, False),
    ("dsm", "DSM ODM + 7p", "odm_dsm", "similarity_nmpt", AQUA, False),
    ("gps", "NMPT + sam GPS drona (bez 7p)", "nmpt_local", "gps_only", BLUE, False),
]


# ───────────── obliczenia ─────────────

def run_variants(base: PipelineConfig) -> dict:
    from geodetect.batch import run_batch
    from geodetect.experiments import CachingDetector, DetectionStore
    from geodetect.pipeline import build_context
    store = DetectionStore()
    res = {}
    for key, name, surf, geo, *_ in VARIANTS:
        c = copy.deepcopy(base)
        c.surface.source, c.georef.mode = surf, geo
        ctx = build_context(c, detector=CachingDetector(store, c))
        b = run_batch(c, ctx)
        objs = [o for o in b.objects if o.cls_name == "person"]
        main = max(objs, key=lambda o: o.n_views)
        hits = [gd for gd in b.detections if gd.detection.cls_name == "person"]
        res[key] = {"ctx": ctx, "batch": b, "main": main, "objs": objs, "hits": hits, "name": name}
        log.info("%s: widoki %d, rozrzut %.2f m", name, main.n_views, main.rms_m)
    return res


def ortho_affine(ctx) -> np.ndarray:
    """Poziome przyblizenie 7p (afiniczne 2D, 3x3): 2180 georeferencji GPS -> 2180 po wyrownaniu."""
    from geodetect.align import dsm_points_local
    aln = ctx.alignment
    P = dsm_points_local(aln.dsm_path, aln.frame, 1.0)
    Q = aln.result.sim.apply(P)
    A = np.column_stack([P[:, 0], P[:, 1], np.ones(len(P))])
    coef, *_ = np.linalg.lstsq(A, Q[:, :2], rcond=None)
    rms = float(np.sqrt(((A @ coef - Q[:, :2]) ** 2).sum(1).mean()))
    log.info("afiniczne przyblizenie 7p w poziomie: RMS %.3f m", rms)
    return np.vstack([coef.T, [0, 0, 1]])


def references(ref: dict) -> list[tuple]:
    """(x, y, etykieta, kolor, sigma, glowny)"""
    return [(ref["gt_raw"]["x_2180"], ref["gt_raw"]["y_2180"], "Geoportal, surowy (główny)", GT_COL,
             ref["sigma_raw_m"], True),
            (ref["gt_corrected"]["x_2180"], ref["gt_corrected"]["y_2180"], "skorygowany o przesunięcie pomostu",
             GTC_COL, ref["sigma_corrected_m"], False),
            (ref["phone"]["x_2180"], ref["phone"]["y_2180"], "telefon, średnia z 6 pomiarów", PH_COL,
             ref["sigma_phone_m"], False)]


# ───────────── mapa interaktywna ─────────────

def _overlay_3857(img_rgb: np.ndarray, extent: tuple, res_m: float, fmt: str = ".jpg"):
    """Obraz w EPSG:2180 (extent krawedzi) -> siatka EPSG:3857 (dokladne polozenie w Leaflet):
    (data URI, bounds [[lat0, lon0], [lat1, lon1]])."""
    import cv2
    from pyproj import Transformer
    to3857 = Transformer.from_crs(2180, 3857, always_xy=True)
    back = Transformer.from_crs(3857, 2180, always_xy=True)
    x0, x1, y0, y1 = extent
    cx, cy = to3857.transform(np.array([x0, x1, x0, x1]), np.array([y0, y0, y1, y1]))
    X0, X1, Y0, Y1 = cx.min(), cx.max(), cy.min(), cy.max()
    nx, ny = int((X1 - X0) / res_m), int((Y1 - Y0) / res_m)
    GX, GY = np.meshgrid(X0 + (np.arange(nx) + 0.5) * res_m, Y1 - (np.arange(ny) + 0.5) * res_m)
    sx, sy = back.transform(GX.ravel(), GY.ravel())
    h, w = img_rgb.shape[:2]
    px = ((sx - x0) / (x1 - x0) * w - 0.5).reshape(ny, nx).astype(np.float32)
    py = ((y1 - sy) / (y1 - y0) * h - 0.5).reshape(ny, nx).astype(np.float32)
    out = cv2.remap(img_rgb, px, py, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(220, 220, 220))
    ok, buf = cv2.imencode(fmt, cv2.cvtColor(out, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])
    t = Transformer.from_crs(3857, 4326, always_xy=True)
    lo0, la0 = t.transform(X0, Y0)
    lo1, la1 = t.transform(X1, Y1)
    mime = "jpeg" if fmt == ".jpg" else "png"
    return f"data:image/{mime};base64," + base64.b64encode(buf.tobytes()).decode(), [[la0, lo0], [la1, lo1]]


def make_map(res: dict, ref: dict, M: np.ndarray, base: PipelineConfig, path: Path) -> Path:
    import folium
    from pyproj import Transformer
    to_ll = Transformer.from_crs(2180, 4326, always_xy=True)

    def ll(x, y):
        lo, la = to_ll.transform(x, y)
        return [la, lo]
    refs = references(ref)
    GT = refs[0][:2]
    og, oext = world_file_image(ORTHO_GUGIK)
    m = folium.Map(location=ll(*GT), zoom_start=22, max_zoom=24, tiles=None, control_scale=False)
    uri, b = _overlay_3857(og, oext, 0.05)
    folium.raster_layers.ImageOverlay(uri, bounds=b, overlay=False, show=True,
                                      name="Ortofotomapa GUGiK HR (zapisana lokalnie, 200 × 200 m)").add_to(m)
    ortho = base.odm_dir / "odm_orthophoto" / "odm_orthophoto.tif"
    if ortho.exists():
        ext = (oext[0] + 50, oext[1] - 50, oext[2] + 50, oext[3] - 50)
        uri, b = _overlay_3857(raster_to_2180(ortho, ext, 0.05, M), ext, 0.05)
        folium.raster_layers.ImageOverlay(uri, bounds=b, overlay=False, show=False,
                                          name="Ortofotomapa ODM z lotu (po wyrównaniu 7p)").add_to(m)
    folium.TileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
                     name="Esri World Imagery (online)", attr="Esri, Maxar", max_native_zoom=19, max_zoom=24,
                     overlay=False, show=False).add_to(m)

    def dist(x, y, p):
        return math.hypot(x - p[0], y - p[1])
    g = folium.FeatureGroup("Punkty odniesienia (1σ)", show=True)
    for x, y, lab, col, sig, main_ in refs:
        folium.Circle(ll(x, y), radius=sig, color=col, weight=2, fill=True, fill_opacity=0.08,
                      dash_array=None if main_ else "5,5", tooltip=f"{lab}: niepewność 1σ = {sig:.2f} m").add_to(g)
        folium.CircleMarker(ll(x, y), radius=6 if main_ else 5, color="white", weight=2, fill=True, fill_color=col,
                            fill_opacity=1, tooltip=f"<b>{lab}</b><br>σ = {sig:.2f} m"
                            + ("" if main_ else f"<br>od punktu głównego: {dist(x, y, GT):.2f} m")).add_to(g)
    g.add_to(m)
    for key, name, surf, geo, col, show in VARIANTS:
        r = res[key]
        main, b = r["main"], r["batch"]
        fg = folium.FeatureGroup(name, show=show)
        cams = {im.image_name: im.camera for im in b.images}
        mll = ll(main.x_2180, main.y_2180)
        for gd in r["hits"]:
            h = gd.hit
            p = ll(h.x_2180, h.y_2180)
            folium.PolyLine([p, mll], color=col, weight=1, opacity=0.5).add_to(fg)
            folium.CircleMarker(p, radius=3, color=col, weight=1, fill=True, fill_opacity=0.8,
                                tooltip=f"{gd.image_name}<br>od punktu odniesienia: {dist(h.x_2180, h.y_2180, GT):.2f} m"
                                        f"<br>od pozycji wynikowej: {dist(h.x_2180, h.y_2180, (main.x_2180, main.y_2180)):.2f} m"
                                        f"<br>kąt padania {gd.incidence_deg:.0f}°, kamera {cams[gd.image_name].h:.1f} m npm"
                                ).add_to(fg)
        folium.CircleMarker(mll, radius=7, color="white", weight=2, fill=True, fill_color=col, fill_opacity=1,
                            tooltip=f"<b>człowiek: {name}</b><br>widoki: {main.n_views} (obiektów: {len(r['objs'])})"
                                    f"<br>od Geoportalu (główny): <b>{dist(main.x_2180, main.y_2180, GT):.2f} m</b>"
                                    f"<br>od skorygowanego: {dist(main.x_2180, main.y_2180, refs[1][:2]):.2f} m"
                                    f"<br>od telefonu: {dist(main.x_2180, main.y_2180, refs[2][:2]):.2f} m"
                                    f"<br>rozrzut widoków (RMS): {main.rms_m:.2f} m").add_to(fg)
        fg.add_to(m)
        if key == "best":
            fc = folium.FeatureGroup("Kamery (po wyrównaniu 7p)", show=True)
            for im in b.images:
                folium.RegularPolygonMarker([im.camera.lat, im.camera.lon], number_of_sides=3, radius=5, color="#333",
                                            weight=1, fill=True, fill_color="#ffd400", fill_opacity=0.9,
                                            tooltip=f"{im.image_name}: {im.camera.h:.1f} m npm").add_to(fc)
            fc.add_to(m)
    name = lambda k: next(v[1] for v in VARIANTS if v[0] == k)  # noqa: E731
    legend = f"""
<div style="position:fixed;bottom:24px;left:12px;z-index:9999;background:rgba(255,255,255,.93);padding:10px 12px;
border-radius:6px;font:12px/1.5 sans-serif;box-shadow:0 1px 4px rgba(0,0,0,.3)">
<b>Lot nad mostem: człowiek na pomoście</b><br>
<span style="color:{GT_COL}">●</span> punkt odniesienia: Geoportal (główny), okrąg = 1σ<br>
<span style="color:{GTC_COL}">●</span> skorygowany o przesunięcie pomostu (przerywany 1σ)<br>
<span style="color:{PH_COL}">●</span> telefon, średnia z 6 pomiarów (przerywany 1σ)<br>
<span style="color:{ORANGE}">⬤</span> wynik: {name('best')}, stopy, yolo26l; małe punkty = pojedyncze widoki<br>
<span style="color:#ffd400">▲</span> kamery<br>
<span style="color:{PURPLE}">●</span> {name('nmt')} &nbsp;<span style="color:{AQUA}">●</span> {name('dsm')} &nbsp;
<span style="color:{BLUE}">●</span> sam GPS drona<br><i>(porównania: włącz w przełączniku warstw)</i>
</div>
<div style="position:fixed;top:12px;left:56px;z-index:9999;background:rgba(255,255,255,.9);border-radius:50%;
width:44px;height:44px;box-shadow:0 1px 4px rgba(0,0,0,.3);text-align:center" title="Północ">
<svg width="44" height="44" viewBox="0 0 44 44"><polygon points="22,6 15,30 22,25" fill="#0b0b0b"/>
<polygon points="22,6 29,30 22,25" fill="#fff" stroke="#0b0b0b" stroke-width="1"/>
<text x="22" y="41" font-size="10" font-family="sans-serif" font-weight="bold" text-anchor="middle">N</text></svg></div>"""
    m.get_root().html.add_child(folium.Element(legend))
    folium.LayerControl(collapsed=False).add_to(m)
    # podzialka tylko metryczna (folium control_scale dodaje tez stopy/mile)
    from branca.element import MacroElement
    from jinja2 import Template

    class MetricScale(MacroElement):
        _template = Template("{% macro script(this, kwargs) %}L.control.scale({imperial: false, metric: true, "
                             "maxWidth: 200, position: 'bottomright'}).addTo({{ this._parent.get_name() }});"
                             "{% endmacro %}")
    m.add_child(MetricScale())
    path.parent.mkdir(parents=True, exist_ok=True)
    m.save(str(path))
    log.info("mapa: %s (%.1f MB)", path, path.stat().st_size / 1e6)
    return path


# ───────────── rysunki ─────────────

def frame_extent(res: dict, refs: list, aspect: float = 4 / 3, margin: float = 2.0) -> tuple:
    """Wspolny kadr rysunkow 1-4: wszystkie trafienia i wyniki (best, nmt, gps) + punkty odniesienia z 1 sigma."""
    xs, ys = [], []
    for k in ("best", "nmt", "gps"):
        xs += [gd.hit.x_2180 for gd in res[k]["hits"]] + [res[k]["main"].x_2180]
        ys += [gd.hit.y_2180 for gd in res[k]["hits"]] + [res[k]["main"].y_2180]
    for x, y, _, _, s, _ in refs:
        xs += [x - s, x + s]
        ys += [y - s, y + s]
    x0, x1, y0, y1 = min(xs) - margin, max(xs) + margin, min(ys) - margin, max(ys) + margin
    cx, cy, w, h = (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0
    if w / h < aspect:
        w = h * aspect
    else:
        h = w / aspect
    return (cx - w / 2, cx + w / 2, cy - h / 2, cy + h / 2)


def _map_axes(plt, extent, bg, bg_ext, title, dim: float = 0.0):
    # staly uklad (bez przycinania): rysunki 1-4 maja identyczny rozmiar i polozenie mapy
    W, TOP, BOT = 6.3, 0.42, 0.78
    mh = 0.96 * W * (extent[3] - extent[2]) / (extent[1] - extent[0])
    H = mh + TOP + BOT
    fig = plt.figure(figsize=(W, H), facecolor=SURFACE)
    ax = fig.add_axes([0.02, BOT / H, 0.96, mh / H])
    ax.imshow(bg, extent=bg_ext, origin="upper", interpolation="bilinear", zorder=0)
    if dim > 0:
        ax.add_patch(plt.Rectangle((extent[0], extent[2]), extent[1] - extent[0], extent[3] - extent[2],
                                   facecolor="white", alpha=dim, edgecolor="none", zorder=1))
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color(INK2)
        s.set_linewidth(0.6)
    ax.set_title(title, loc="left", fontsize=10.5, color=INK, pad=6)
    add_scalebar(ax, extent)
    add_north_arrow(ax, extent)
    return fig, ax


def _refs(ax, refs, which=(0, 1, 2)):
    from matplotlib.patches import Circle
    hs = []
    for i in which:
        x, y, lab, col, sig, main_ = refs[i]
        ax.add_patch(Circle((x, y), sig, facecolor=col, alpha=0.10, edgecolor="none", zorder=3))
        ax.add_patch(Circle((x, y), sig, facecolor="none", edgecolor=col, linewidth=1.4 if main_ else 1.1,
                            linestyle="-" if main_ else (0, (4, 3)), zorder=4))
        hs.append(ax.scatter([x], [y], s=46 if main_ else 34, color=col, edgecolor="white", linewidth=1.2,
                             zorder=9, label=f"{lab} (1σ = {sig:.2f} m)"))
    return hs


def _hits(ax, r, col, label, lines=True, size=12):
    main = r["main"]
    xs = np.array([gd.hit.x_2180 for gd in r["hits"]])
    ys = np.array([gd.hit.y_2180 for gd in r["hits"]])
    if lines:
        for x, y in zip(xs, ys):
            ax.plot([x, main.x_2180], [y, main.y_2180], color=col, linewidth=0.5, alpha=0.45, zorder=5)
    ax.scatter(xs, ys, s=size, color=col, edgecolor="white", linewidth=0.4, alpha=0.9, zorder=6,
               label=f"{label}: pojedyncze widoki ({len(xs)})")
    ax.scatter([main.x_2180], [main.y_2180], s=110, color=col, edgecolor="white", linewidth=1.6, zorder=10,
               marker="o", label=f"{label}: wynik (rozrzut {main.rms_m:.2f} m)")


def _legend_save(fig, ax, plt, path: Path, ncol: int = 1) -> Path:
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.008), ncol=ncol, fontsize=7.2, frameon=False,
              handletextpad=0.4, columnspacing=1.2, labelcolor=INK, borderaxespad=0.2)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, facecolor=SURFACE)
    plt.close(fig)
    log.info("rysunek: %s", path)
    return path


def _err(r, p) -> float:
    return math.hypot(r["main"].x_2180 - p[0], r["main"].y_2180 - p[1])


def figures(res: dict, ref: dict, M: np.ndarray, base: PipelineConfig, out: Path) -> list[Path]:
    plt = _plt()
    refs = references(ref)
    GT = refs[0][:2]
    ext = frame_extent(res, refs)
    og, oext = world_file_image(ORTHO_GUGIK)
    files = []
    gamma = convergence_deg(*GT)
    log.info("kadr %.1f x %.1f m, zbieznosc poludnikow %.2f deg", ext[1] - ext[0], ext[3] - ext[2], gamma)
    best, nmt, gps = res["best"], res["nmt"], res["gps"]

    fig, ax = _map_axes(plt, ext, og, oext, f"Ortofotomapa GUGiK HR: wynik {best['name'].split(' (')[0]}, "
                        f"błąd {_err(best, GT):.2f} m")
    _refs(ax, refs)
    _hits(ax, best, ORANGE, "NMPT + 7p")
    files.append(_legend_save(fig, ax, plt, out / "most_gugik.png", ncol=2))

    ortho = base.odm_dir / "odm_orthophoto" / "odm_orthophoto.tif"
    bg = raster_to_2180(ortho, ext, 0.01, M)
    fig, ax = _map_axes(plt, ext, bg, ext, "Ortofotomapa z lotu (ODM po wyrównaniu 7p): ten sam wynik")
    _refs(ax, refs)
    _hits(ax, best, ORANGE, "NMPT + 7p")
    files.append(_legend_save(fig, ax, plt, out / "most_odm.png", ncol=2))

    fig, ax = _map_axes(plt, ext, og, oext, "Trafienia na NMT i NMPT (te same zdjęcia, wyrównanie 7p)", dim=0.35)
    _refs(ax, refs, (0,))
    pair = {gd.image_name: gd for gd in best["hits"]}
    for gd in nmt["hits"]:
        p = pair.get(gd.image_name)
        if p is not None:
            ax.annotate("", xy=(gd.hit.x_2180, gd.hit.y_2180), xytext=(p.hit.x_2180, p.hit.y_2180),
                        arrowprops=dict(arrowstyle="-|>", color=INK2, lw=0.5, alpha=0.6, mutation_scale=6), zorder=5)
    _hits(ax, best, ORANGE, "NMPT", lines=False)
    _hits(ax, nmt, PURPLE, "NMT", lines=False)
    ax.plot([], [], color=INK2, linewidth=0.8, label="przesunięcie NMPT → NMT (to samo zdjęcie)")
    files.append(_legend_save(fig, ax, plt, out / "most_nmt_vs_nmpt.png", ncol=2))

    fig, ax = _map_axes(plt, ext, og, oext, "Sam GPS drona a wyrównanie 7p (NMPT, stopy)", dim=0.35)
    _refs(ax, refs, (0,))
    _hits(ax, gps, BLUE, "sam GPS")
    _hits(ax, best, ORANGE, "7p")
    ax.annotate("", xy=(best["main"].x_2180, best["main"].y_2180), xytext=(gps["main"].x_2180, gps["main"].y_2180),
                arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.2, mutation_scale=10), zorder=11)
    ax.text(0.02, 0.98, f"błąd: sam GPS {_err(gps, GT):.2f} m → 7p {_err(best, GT):.2f} m",
            transform=ax.transAxes, ha="left", va="top", fontsize=8,
            bbox=dict(facecolor="white", alpha=0.85, edgecolor="none", pad=2.5), zorder=20)
    files.append(_legend_save(fig, ax, plt, out / "most_gps_vs_7p.png", ncol=2))

    files.append(profile_figure(res, ref, out / "most_profil_promienia.png"))
    return files


def profile_figure(res: dict, ref: dict, path: Path) -> Path:
    """Profil promienia zdjecia o najwiekszym rozjechaniu NMT-NMPT: NMT, NMPT, DSM ODM (7p), promien,
    trafienia, rzeka (BDOT10k), pomost (NMPT - NMT > 2 m)."""
    from geodetect.raycast import SurfaceProjector, pixel_to_ray
    from geodetect.stable import build_masks
    plt = _plt()
    best, nmt, dsm = res["best"], res["nmt"], res["dsm"]
    pair = {gd.image_name: gd for gd in nmt["hits"]}
    cand = [(math.hypot(gd.hit.x_2180 - pair[gd.image_name].hit.x_2180, gd.hit.y_2180 - pair[gd.image_name].hit.y_2180),
             gd) for gd in best["hits"] if gd.image_name in pair]
    cand.sort(key=lambda t: t[0])
    _, gd = cand[int(0.9 * (len(cand) - 1))]               # charakterystyczne: duze, ale nie skrajne rozjechanie
    im = next(r for r in best["batch"].images if r.image_name == gd.image_name)
    ctx = best["ctx"]
    o, d = pixel_to_ray(gd.uv, im.io, im.eo)
    S = {"NMT": nmt["ctx"].ray_surface, "NMPT": ctx.ray_surface, "DSM ODM (7p)": dsm["ctx"].ray_surface}
    proj = SurfaceProjector(ctx.frame, S["NMPT"])
    t_end = pair[gd.image_name].hit.range_m * 1.25
    ts = np.linspace(0, t_end, 900)
    _, _, _, x, y, H, _, _ = proj.project(o[None, :] + ts[:, None] * d[None, :])
    cx, cy = im.camera.x_2180, im.camera.y_2180
    dist = np.hypot(x - cx, y - cy)
    ser = {k: np.asarray(s.sample_many(x, y), float) for k, s in S.items()}
    # rzeka z BDOT10k (bez buforu)
    bounds = (float(x.min() - 10), float(y.min() - 10), float(x.max() + 10), float(y.max() + 10))
    q = QcConfig(bdot10k_dir=ROOT / "data" / "bdot10k", bdot10k_download=False, water_buffer_m=0.0)
    water = build_masks(q, bounds).at(x, y)[2]
    fig, ax = plt.subplots(figsize=(7.2, 3.3), facecolor=SURFACE)
    _style(ax)
    lo = np.nanmin(ser["NMT"]) - 1.5
    ax.fill_between(dist, ser["NMT"], lo, color=NEUTRAL, zorder=1)
    if water.any():
        wz = np.where(water, ser["NMT"], np.nan)
        ax.fill_between(dist, wz, lo, color="#9cc9ea", alpha=0.9, zorder=2, label="rzeka (BDOT10k)")
    deck = (ser["NMPT"] - ser["NMT"]) > 2.0
    if deck.any():
        dx = dist[deck]
        ax.annotate("pomost", xy=(float(np.median(dx)), float(np.nanmedian(ser["NMPT"][deck])) + 0.25),
                    xytext=(float(dx.min()) - 3, float(np.nanmax(ser["NMPT"])) + 1.6), fontsize=8, color=INK,
                    arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6), zorder=7)
    if water.any():
        wx = dist[water]
        ax.text(float(wx.max()) - 0.5, lo + 0.35, "rzeka", ha="right", fontsize=8, color="#1f5f8b", zorder=7)
    ax.plot(dist, ser["NMT"], color=INK2, linewidth=1.4, label="NMT", zorder=3)
    ax.plot(dist, ser["NMPT"], color=GREEN, linewidth=1.4, label="NMPT", zorder=3)
    ax.plot(dist, ser["DSM ODM (7p)"], color=YELLOW, linewidth=1.1, linestyle="--", label="DSM ODM (7p)", zorder=3)
    ax.plot(dist, H, color=BLUE, linewidth=1.4, label="promień (stopy)", zorder=4)
    for nm, r, col in (("NMPT", best, GREEN), ("NMT", nmt, PURPLE)):
        g = gd if nm == "NMPT" else pair[gd.image_name]
        dd = math.hypot(g.hit.x_2180 - cx, g.hit.y_2180 - cy)
        ax.scatter([dd], [g.hit.h], s=36, color=col, edgecolor=INK, linewidth=0.6, zorder=6,
                   label=f"trafienie na {nm}")
    gx, gy = ref["gt_raw"]["x_2180"], ref["gt_raw"]["y_2180"]
    gdist = math.hypot(gx - cx, gy - cy)
    ax.axvline(gdist, color=GT_COL, linewidth=1.0, linestyle=(0, (3, 2)), zorder=2,
               label="punkt odniesienia (odl. pozioma)")
    hi = max(np.nanmax(ser["NMPT"]), np.nanmax(ser["NMT"])) + 3
    ax.set_ylim(lo, hi)
    ax.set_xlim(max(0.0, gdist - 18), dist.max())
    ax.set_xlabel("odległość pozioma od kamery [m]")
    ax.set_ylabel("H [m n.p.m.]")
    az = (math.degrees(math.atan2(x[-1] - cx, y[-1] - cy)) + 360) % 360
    ax.set_title(f"Profil promienia: {gd.image_name}, kąt padania {gd.incidence_deg:.0f}°, kamera "
                 f"{im.camera.h - ser['NMT'][0]:.0f} m nad NMT, azymut profilu {az:.0f}°",
                 loc="left", fontsize=9.5, color=INK)
    ax.legend(frameon=False, fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    fig.tight_layout()
    fig.savefig(path, dpi=300, facecolor=SURFACE, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    log.info("profil: %s (%s)", path, gd.image_name)
    return path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-map", action="store_true")
    ap.add_argument("--no-figures", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    for n in ("geodetect", "ultralytics"):
        logging.getLogger(n).setLevel(logging.WARNING)
    ref = json.loads((ROOT / "output" / "most" / "reference" / "reference.json").read_text(encoding="utf-8"))
    base = PipelineConfig.from_file(ROOT / "config_most.yaml")
    res = run_variants(base)
    M = ortho_affine(res["best"]["ctx"])
    if not args.no_map:
        make_map(res, ref, M, base, MAP_HTML)
    if not args.no_figures:
        figures(res, ref, M, base, FIG_DIR)
    return 0


if __name__ == "__main__":
    sys.exit(main())
