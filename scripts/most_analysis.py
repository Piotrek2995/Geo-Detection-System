"""Analiza lotu nad mostem (docs/weryfikacja_most.md): warianty z experiments/most.yaml
(ExperimentRunner) + walidacja wzgledem punktu odniesienia z scripts/most_reference.py.

Metryki per wariant (czlowiek, jeden obiekt statyczny):
  - blad poziomy pozycji zagregowanej (DBSCAN, obiekt z najwieksza liczba widokow) i mediana
    bledu per zdjecie wzgledem GT surowego, GT skorygowanego o przesuniecie pomostu i telefonu;
  - rozrzut wielowidokowy (RMS odleglosci widokow od pozycji obiektu);
  - skladowe wzdluz / w poprzek kierunku kamera -> GT (+ wzdluz = dalej od kamery);
  - H1 (NMT): przesuniecie wzdluz = (H_pomostu + h_punktu) * tan(kat padania);
  - H2 (powierzchnie z pomostem): punkt "srodek" przesuniety wzdluz o ok. h_srodka * tan(kat)
    wzgledem punktu "stopy" (promien przez srodek sylwetki trafia w pomost za czlowiekiem);
  - profile promieni dla 3 zdjec, mapa.
Wynik: output/most/analysis/{summary.md, variants.csv, per_image.csv, *.png, map.html}.

    python scripts/most_analysis.py [--images SING0412.JPG ...]
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from geodetect.batch import multiview_spread  # noqa: E402
from geodetect.experiments import ExperimentRunner, load_experiment  # noqa: E402
from geodetect.validation import (PointSampler, along_across, fit_line, predicted_overshoot,  # noqa: E402
                                  ray_profiles)

log = logging.getLogger("most_analysis")
OUT = ROOT / "output" / "most" / "analysis"
REF = ROOT / "output" / "most" / "reference" / "reference.json"
H_CENTER = 0.9        # srodek sylwetki stojacego czlowieka nad stopami [m]
SURF = {"nmt_local": "NMT", "nmpt_local": "NMPT", "odm_dsm": "DSM ODM"}
GEO = {"auto": "auto", "gps_only": "GPS drona", "similarity_nmpt": "7p do NMPT"}


def _rms(v) -> float:
    v = np.asarray(list(v), float)
    return float(np.sqrt(np.mean(v ** 2))) if len(v) else float("nan")


def _f(v, fmt="{:.2f}") -> str:
    return "–" if v is None or (isinstance(v, float) and not math.isfinite(v)) else fmt.format(v)


def used_ctx(vr):
    """Kontekst faktycznie uzyty (auto: wariant wybrany porownaniem)."""
    c = vr.batch.georef_comparison
    alt = getattr(vr.ctx, "alternative", None)
    return alt if (c is not None and c.mode == "similarity_nmpt" and alt is not None) else vr.ctx


def georef_used(vr) -> str:
    cfg = getattr(vr.batch, "config", None) or vr.cfg
    return cfg.georef.mode


def point_of(vr) -> str:
    c = vr.cfg
    if c.detect.source == "manual":
        return "stopy" if c.detect.manual_point == "feet" else "środek"
    pc = c.point.per_class or {}
    m = next(iter(pc.values()), c.point.method)
    return "stopy" if m == "bbox_bottom_center" else "środek"


def pixel_of(vr) -> str:
    return "ręczny" if vr.cfg.detect.source == "manual" else Path(vr.cfg.model_path).stem


def analyse(runner, ref: dict) -> tuple[list, list]:
    gts = {"raw": (ref["gt_raw"]["x_2180"], ref["gt_raw"]["y_2180"]),
           "corr": (ref["gt_corrected"]["x_2180"], ref["gt_corrected"]["y_2180"]),
           "phone": (ref["phone"]["x_2180"], ref["phone"]["y_2180"])}
    gx, gy = gts["corr"]
    deck_h = ref["deck_height_m"]
    rows, variants = [], []
    for name, vr in runner.results.items():
        b = vr.batch
        hpt = H_CENTER if point_of(vr) == "środek" else 0.0
        cams = {r.image_name: r.camera for r in b.images}
        recs = []
        for gd in b.detections:
            if gd.detection.cls_name not in ("people", "person"):
                continue
            c, h = cams[gd.image_name], gd.hit
            al, ac = along_across((h.x_2180, h.y_2180), (gx, gy), (c.x_2180, c.y_2180))
            rec = {"variant": name, "surface": vr.cfg.surface.source, "point": point_of(vr),
                   "pixel": pixel_of(vr), "georef": georef_used(vr), "image": gd.image_name,
                   "u": round(gd.uv[0], 1), "v": round(gd.uv[1], 1), "conf": round(gd.detection.conf, 3),
                   "hit_x": h.x_2180, "hit_y": h.y_2180, "hit_h": h.h,
                   "err_raw": math.hypot(h.x_2180 - gts["raw"][0], h.y_2180 - gts["raw"][1]),
                   "err_corr": math.hypot(h.x_2180 - gx, h.y_2180 - gy),
                   "err_phone": math.hypot(h.x_2180 - gts["phone"][0], h.y_2180 - gts["phone"][1]),
                   "along": al, "across": ac, "incidence_deg": gd.incidence_deg,
                   "tan_inc": math.tan(math.radians(gd.incidence_deg)), "cam_h": c.h,
                   "agl_roof_nmpt": c.h - ref["nmpt_at_gt"],
                   "pred_h1": predicted_overshoot(deck_h + hpt, gd.incidence_deg),
                   "pred_h2": predicted_overshoot(hpt, gd.incidence_deg)}
            recs.append(rec)
        rows += recs
        objs = [o for o in b.objects if o.cls_name in ("people", "person")]
        main = max(objs, key=lambda o: o.n_views) if objs else None
        spread, _ = multiview_spread(objs, 2)
        comp = b.georef_comparison
        e = lambda k: float(np.median([r[k] for r in recs])) if recs else float("nan")  # noqa: E731
        oe = lambda k: (math.hypot(main.x_2180 - gts[k][0], main.y_2180 - gts[k][1])  # noqa: E731
                        if main else float("nan"))
        variants.append({
            "variant": name, "surface": vr.cfg.surface.source, "point": point_of(vr), "pixel": pixel_of(vr),
            "georef_cfg": vr.cfg.georef.mode, "georef": georef_used(vr),
            "georef_reason": (comp.reason if comp else (b.georef_decision or "")),
            "n_images": len(b.images), "n": len(recs), "n_objects": len(objs),
            "obj_views": main.n_views if main else 0,
            "obj_err_raw": oe("raw"), "obj_err_corr": oe("corr"), "obj_err_phone": oe("phone"),
            "obj_dx": main.x_2180 - gx if main else float("nan"),
            "obj_dy": main.y_2180 - gy if main else float("nan"),
            "med_err_raw": e("err_raw"), "med_err_corr": e("err_corr"), "med_err_phone": e("err_phone"),
            "rms_err_corr": _rms(r["err_corr"] for r in recs),
            "spread": spread, "along_mean": float(np.mean([r["along"] for r in recs])) if recs else float("nan"),
            "across_mean": float(np.mean([r["across"] for r in recs])) if recs else float("nan"),
            "along_rms": _rms(r["along"] for r in recs), "across_rms": _rms(r["across"] for r in recs),
            "z_offset": used_ctx(vr).z_calibration.offset})
    return rows, variants


def hypotheses(rows: list, variants: list) -> dict:
    out = {"h1": [], "h2": []}
    for v in variants:
        rr = [r for r in rows if r["variant"] == v["variant"]]
        if v["surface"] == "nmt_local" and len(rr) >= 5:
            f = fit_line([r["pred_h1"] for r in rr], [r["along"] for r in rr])
            if f:
                out["h1"].append({"variant": v["variant"], **f})
    # H2: srodek vs stopy na tym samym zdjeciu (ta sama powierzchnia i georeferencja, piksel reczny)
    for v in variants:
        if v["pixel"] != "ręczny" or v["point"] != "środek":
            continue
        twin = next((w for w in variants if w["pixel"] == "ręczny" and w["point"] == "stopy"
                     and w["surface"] == v["surface"] and w["georef_cfg"] == v["georef_cfg"]), None)
        if not twin:
            continue
        a = {r["image"]: r for r in rows if r["variant"] == v["variant"]}
        b = {r["image"]: r for r in rows if r["variant"] == twin["variant"]}
        common = sorted(set(a) & set(b))
        if len(common) < 5:
            continue
        d = [a[k]["along"] - b[k]["along"] for k in common]
        p = [a[k]["pred_h2"] for k in common]
        f = fit_line(p, d)
        if f:
            out["h2"].append({"variant": f"{v['surface']} | {v['georef_cfg']}", "mean_diff": float(np.mean(d)),
                              "mean_pred": float(np.mean(p)), **f})
    return out


def plots(rows: list, variants: list, out: Path) -> list[Path]:
    from geodetect.expplots import AQUA, BLUE, INK2, ORANGE, _fig, _plt, _save
    files = []
    col = {"nmt_local": ORANGE, "nmpt_local": BLUE, "odm_dsm": AQUA}
    plt = _plt()
    geos = ["gps_only", "similarity_nmpt"]
    fig, axes = _fig(plt, 1, 2, figsize=(10.5, 4.0), sharey=True)
    for ax, g in zip(np.atleast_1d(axes), geos):
        for s in ("nmt_local", "nmpt_local", "odm_dsm"):
            rr = [r for r in rows if r["surface"] == s and r["pixel"] == "ręczny" and r["point"] == "stopy"
                  and r["variant"].endswith(f"| {g}")]
            if rr:
                ax.scatter([r["tan_inc"] for r in rr], [r["err_corr"] for r in rr], s=20, color=col[s],
                           label=SURF[s], alpha=0.85)
        rr = sorted([r for r in rows if r["surface"] == "nmt_local" and r["pixel"] == "ręczny"
                     and r["point"] == "stopy" and r["variant"].endswith(f"| {g}")], key=lambda r: r["tan_inc"])
        if rr:
            ax.plot([r["tan_inc"] for r in rr], [r["pred_h1"] for r in rr], color=INK2, linestyle="--",
                    linewidth=1.2, label="H_pomostu · tan(kąt)")
        ax.set_title(f"georeferencja: {GEO[g]}", fontsize=10, color=INK2, loc="left")
        ax.set_xlabel("tan(kąt padania)")
        ax.set_ylabel("błąd poziomy vs GT skorygowany [m]")
        ax.set_ylim(bottom=0)
        ax.legend(frameon=False, fontsize=8)
    files.append(_save(fig, plt, out / "error_vs_incidence.png",
                       "Błąd poziomy pozycji człowieka a kąt padania (piksel ręczny, stopy)"))
    plt = _plt()
    fig, ax = _fig(plt, figsize=(5.6, 4.6))
    for s in ("nmt_local", "nmpt_local", "odm_dsm"):
        rr = [r for r in rows if r["surface"] == s and r["pixel"] == "ręczny" and r["point"] == "stopy"
              and r["variant"].endswith("| similarity_nmpt")]
        ax.scatter([r["pred_h1"] for r in rr], [r["along"] for r in rr], s=20, color=col[s], label=SURF[s])
    lim = max([r["pred_h1"] for r in rows] + [1.0])
    ax.plot([0, lim], [0, lim], color=INK2, linestyle="--", linewidth=1.0, label="y = x (H1)")
    ax.axhline(0, color=INK2, linewidth=0.6)
    ax.set_xlabel("przewidywane przesunięcie H1 = H_pomostu · tan(kąt) [m]")
    ax.set_ylabel("zmierzone przesunięcie wzdłuż promienia [m]")
    ax.legend(frameon=False, fontsize=8)
    files.append(_save(fig, plt, out / "h1_along_vs_pred.png", "H1: przesunięcie wzdłuż promienia (7p, stopy)"))
    return files


def make_map(runner, rows, ref, best: str, path: Path) -> Path:
    import folium
    from pyproj import Transformer
    from geodetect.basemaps import add_basemaps
    from geodetect.expplots import AQUA, BLUE, GREEN, INK2, ORANGE, PURPLE
    t = Transformer.from_crs(2180, 4326, always_xy=True)
    m = folium.Map(location=[ref["gt_raw"]["lat"], ref["gt_raw"]["lon"]], zoom_start=20, max_zoom=23, tiles=None)
    add_basemaps(m)
    g = folium.FeatureGroup("Punkt odniesienia", show=True)
    for key, lab, c in (("gt_raw", "GT: ortofotomapa (surowy)", GREEN), ("gt_corrected", "GT skorygowany", PURPLE),
                        ("phone", "telefon (średnia z 6)", INK2)):
        folium.CircleMarker([ref[key]["lat"], ref[key]["lon"]], radius=6, color=c, fill=True, fill_opacity=1,
                            tooltip=lab).add_to(g)
    g.add_to(m)
    vr = runner.results[best]
    cams = folium.FeatureGroup("Kamery", show=True)
    for r in vr.batch.images:
        folium.CircleMarker([r.camera.lat, r.camera.lon], radius=3, color=PURPLE, fill=True,
                            tooltip=f"{r.image_name}: {r.camera.h:.1f} m npm").add_to(cams)
    cams.add_to(m)
    colors = {"nmt_local": ORANGE, "nmpt_local": BLUE, "odm_dsm": AQUA}
    for name in runner.results:
        rr = [x for x in rows if x["variant"] == name]
        if not rr:
            continue
        fg = folium.FeatureGroup(f"trafienia: {name}", show=(name == best))
        for x in rr:
            lo, la = t.transform(x["hit_x"], x["hit_y"])
            folium.CircleMarker([la, lo], radius=3, color=colors.get(x["surface"], INK2), fill=True,
                                tooltip=f"{x['image']}: {x['err_corr']:.2f} m").add_to(fg)
        fg.add_to(m)
    folium.LayerControl(collapsed=False).add_to(m)
    m.save(str(path))
    return path


def profiles(runner, rows, ref, out: Path) -> list[Path]:
    """3 profile promieni (piksel reczny, stopy, NMT, 7p): ray_profiles z geodetect.validation."""
    name = next((n for n, vr in runner.results.items() if vr.cfg.surface.source == "nmt_local"
                 and vr.cfg.detect.source == "manual" and vr.cfg.detect.manual_point == "feet"
                 and vr.cfg.georef.mode == "similarity_nmpt"), None)
    if not name:
        return []
    vr = runner.results[name]
    vr_used = SimpleNamespace(cfg=vr.cfg, ctx=used_ctx(vr), batch=vr.batch)
    shim = SimpleNamespace(results={name: vr_used}, surface=runner.surface)
    rep = SimpleNamespace(rows=[r for r in rows if r["variant"] == name], spec={"object_height_m": 0.0},
                          gt_x=ref["gt_corrected"]["x_2180"], gt_y=ref["gt_corrected"]["y_2180"],
                          roof={"nmpt": ref["nmpt_at_gt"]})
    return ray_profiles(rep, shim, out, 3)


def summary(variants, hyp, ref, files, out_exp) -> list[str]:
    L = ["# Lot nad mostem: wyniki wariantów", "",
         f"GT surowy (ortofotomapa HR): X {ref['gt_raw']['x_2180']:.2f}, Y {ref['gt_raw']['y_2180']:.2f}; "
         f"GT skorygowany: X {ref['gt_corrected']['x_2180']:.2f}, Y {ref['gt_corrected']['y_2180']:.2f} "
         f"(przesunięcie {ref['gt_corrected']['shift_m']:.2f} m); telefon: {ref['phone']['dist_to_gt_m']:.2f} m od GT. "
         f"σ: {ref['sigma_raw_m']:.2f} / {ref['sigma_corrected_m']:.2f} / {ref['sigma_phone_m']:.2f} m. "
         f"Pomost {ref['deck_height_m']:.2f} m nad NMT.", "",
         "| wariant | georef użyta | n | widoki | błąd obiektu vs GT surowy / skoryg. / telefon [m] | "
         "(dx, dy) vs skoryg. [m] | mediana per zdjęcie vs skoryg. [m] | rozrzut [m] | wzdłuż / w poprzek śr. [m] |",
         "|---|---|---|---|---|---|---|---|---|"]
    for v in variants:
        L.append(f"| {v['variant'].replace(' | ', ' · ')} | {v['georef']} | {v['n']} | {v['obj_views']} | "
                 f"{_f(v['obj_err_raw'])} / {_f(v['obj_err_corr'])} / {_f(v['obj_err_phone'])} | "
                 f"({_f(v['obj_dx'], '{:+.2f}')}, {_f(v['obj_dy'], '{:+.2f}')}) | {_f(v['med_err_corr'])} | "
                 f"{_f(v['spread'])} | {_f(v['along_mean'], '{:+.2f}')} / {_f(v['across_mean'], '{:+.2f}')} |")
    L += ["", "## Decyzje trybu auto", ""]
    for v in variants:
        if v["georef_cfg"] == "auto":
            L.append(f"- {v['variant']}: {v['georef_reason'] or v['georef']}")
    L += ["", "## H1 (NMT): wzdłuż = (H_pomostu + h_punktu) · tan(kąt)", "",
          "| wariant | nachylenie | wyraz wolny [m] | r | n |", "|---|---|---|---|---|"]
    for f in hyp["h1"]:
        L.append(f"| {f['variant'].replace(' | ', ' · ')} | {f['slope']:.2f} | {f['intercept']:+.2f} | "
                 f"{f['r']:.2f} | {f['n']} |")
    L += ["", "## H2: środek − stopy wzdłuż = 0.9 m · tan(kąt)", "",
          "| powierzchnia · georef | śr. różnica [m] | śr. przewidywana [m] | nachylenie | r | n |",
          "|---|---|---|---|---|---|"]
    for f in hyp["h2"]:
        L.append(f"| {f['variant'].replace(' | ', ' · ')} | {f['mean_diff']:+.2f} | {f['mean_pred']:+.2f} | {f['slope']:.2f} | "
                 f"{f['r']:.2f} | {f['n']} |")
    L += ["", "Pliki: " + ", ".join(f"`{p.name}`" for p in files) + f"; eksperyment: `{out_exp}`", ""]
    return L


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--experiment", type=Path, default=ROOT / "experiments" / "most.yaml")
    ap.add_argument("--images", nargs="+", default=None)
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    ref = json.loads(REF.read_text(encoding="utf-8"))
    runner = ExperimentRunner(load_experiment(args.experiment), images=args.images)
    out_exp = runner.run()
    OUT.mkdir(parents=True, exist_ok=True)
    rows, variants = analyse(runner, ref)
    hyp = hypotheses(rows, variants)
    for fn, data in (("per_image.csv", rows), ("variants.csv", variants)):
        with open(OUT / fn, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in data for k in r)))
            w.writeheader()
            w.writerows(data)
    (OUT / "hypotheses.json").write_text(json.dumps(hyp, indent=2, ensure_ascii=False, default=float),
                                         encoding="utf-8")
    files = plots(rows, variants, OUT)
    best = runner.exp.reference_variant
    files.append(make_map(runner, rows, ref, best, OUT / "map.html"))
    files += profiles(runner, rows, ref, OUT)
    L = summary(variants, hyp, ref, files, out_exp.relative_to(ROOT))
    (OUT / "summary.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main())
