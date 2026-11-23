"""Etykiety czlowieka i porownanie detektorow: lot nad mostem (docs/weryfikacja_most.md).

Etapy:
  detect   — kandydaci "czlowiek" z trzech modeli (MODEL5, LudzieiNamioty: klasa people;
             yolo26l COCO: person) przy niskim progu (--conf, domyslnie 0.05), pelny obraz
             w imgsz modelu i (yolo26l) kafle; output/most/labels/candidates.csv.
  prefill  — wstepne etykiety data/most_pixels.csv: ramka czlowieka (operatora) na kazdym
             zdjeciu z najlepszego detektora (--prefill-model), wybor kandydata najblizej
             rzutu punktu GT na zdjecie (po ODM) albo najpewniejszego; kolumny
             image,visible,x1,y1,x2,y2,u,v (srodek ramki),u_feet,v_feet (stopy = srodek dolnej
             krawedzi ramki, do poprawy recznej),source,conf. Istniejacy plik nie jest
             nadpisywany (poprawki reczne) — chyba ze --force.
  previews — podglady do weryfikacji: output/most/labels/preview/<zdjecie>.jpg (wycinek
             z ramka, srodkiem i stopami + miniatura kadru ze wszystkimi kandydatami) i arkusz
             zbiorczy contact_sheet.jpg.
  eval     — P/R per model wzgledem zweryfikowanych etykiet (visible=1: ramka GT; trafienie =
             IoU >= --iou albo srodek detekcji w ramce GT); progi conf 0.05-0.9; najlepszy prog
             (F1). output/most/labels/{pr.csv, pr_summary.md}.

    python scripts/most_labels.py detect prefill previews
    python scripts/most_labels.py eval
"""
from __future__ import annotations

import argparse
import copy
import csv
import logging
import math
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from geodetect.config import PipelineConfig  # noqa: E402

log = logging.getLogger("most_labels")
OUT = ROOT / "output" / "most" / "labels"
LABELS = ROOT / "data" / "most_pixels.csv"
FIELDS = ["image", "visible", "x1", "y1", "x2", "y2", "u", "v", "u_feet", "v_feet", "source", "conf"]
MODELS = {   # nazwa -> (plik, klasa czlowieka, imgsz, kafle)
    "MODEL5": ("models/MODEL5.pt", "people", None, False),
    "LudzieiNamioty": ("models/LudzieiNamioty.pt", "people", None, False),
    "yolo26l": ("models/yolo26l.pt", "person", 1280, True),
}


@dataclass
class Cand:
    model: str
    image: str
    conf: float
    box: tuple[float, float, float, float]

    @property
    def center(self) -> tuple[float, float]:
        return (self.box[0] + self.box[2]) / 2, (self.box[1] + self.box[3]) / 2


def images_of(cfg: PipelineConfig) -> list[str]:
    ex = cfg.excluded_images()
    return sorted(p.name for p in cfg.photos_dir.iterdir()
                  if p.suffix.lower() in (".jpg", ".jpeg") and p.name not in ex)


# ───────────── detect ─────────────

def run_detect(cfg: PipelineConfig, conf: float) -> list[Cand]:
    from geodetect.detect import Detector
    out = []
    for name, (path, cls, imgsz, tiles) in MODELS.items():
        d = copy.deepcopy(cfg.detect)
        d.source, d.classes, d.conf, d.conf_per_class = "model", [cls], conf, {}
        d.imgsz, d.top_k_per_class = imgsz, None
        d.tiling.enabled, d.tiling.classes = tiles, [cls]
        det = Detector(ROOT / path, d)
        for img in images_of(cfg):
            for x in det.detect(cfg.photos_dir / img):
                out.append(Cand(name, img, float(x.conf), tuple(map(float, x.bbox))))
        log.info("%s: %d kandydatow", name, sum(c.model == name for c in out))
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "candidates.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["model", "image", "conf", "x1", "y1", "x2", "y2"])
        for c in out:
            w.writerow([c.model, c.image, f"{c.conf:.4f}", *(f"{v:.1f}" for v in c.box)])
    return out


def read_candidates() -> list[Cand]:
    with open(OUT / "candidates.csv", newline="", encoding="utf-8") as f:
        return [Cand(r["model"], r["image"], float(r["conf"]),
                     tuple(float(r[k]) for k in ("x1", "y1", "x2", "y2"))) for r in csv.DictReader(f)]


# ───────────── prefill ─────────────

def project_gt(cfg: PipelineConfig) -> dict[str, tuple[float, float]]:
    """Rzut punktu GT (start = miejsce czlowieka, H z NMPT + 1 m: srodek sylwetki) na zdjecia."""
    try:
        from scripts.pilka_detect import project_points
        from geodetect.surface import build_surface
        lat, lon = cfg.z_anchor.start.latlon
        from pyproj import Transformer
        x, y = Transformer.from_crs("EPSG:4326", "EPSG:2180", always_xy=True).transform(lon, lat)
        c2 = copy.deepcopy(cfg)
        c2.surface.source = "nmpt_local"
        h = build_surface(c2, (x - 30, y - 30, x + 30, y + 30)).sample(x, y)
        return project_points(cfg, (lat, lon, h + 0.9))
    except Exception as exc:                  # brak ODM: bez podpowiedzi
        log.warning("Rzut GT pominiety: %s", exc)
        return {}


def read_labels(path: Path = LABELS) -> dict[str, dict]:
    if not path.exists():
        return {}
    with open(path, newline="", encoding="utf-8") as f:
        return {r["image"]: r for r in csv.DictReader(f)}


def consensus(cs: list[Cand], g: Optional[tuple[float, float]], max_px: float, min_iou: float = 0.3):
    """Kandydat operatora: wynik = suma po modelach najwyzszego conf kandydatow zgodnych z nim
    (IoU >= min_iou); tylko kandydaci do max_px od rzutu GT (gdy jest).
    Remis: wieksza ramka (cala sylwetka zamiast fragmentu). Zwraca (kandydat, wynik, modele)."""
    if g is not None:
        cs = [c for c in cs if math.dist(c.center, g) <= max_px]
    best = None
    for c in cs:
        agree = {}
        for o in cs:
            # zgodnosc: IoU albo ramka o zawarta w c (fragmenty postaci i przedmiot w reku z modeli
            # trenowanych na malych sylwetkach potwierdzaja cala postac — nie odwrotnie)
            if iou(o.box, c.box) >= min_iou or contained(o.box, c.box) >= 0.8:
                agree[o.model] = max(agree.get(o.model, 0.0), o.conf)
        area = (c.box[2] - c.box[0]) * (c.box[3] - c.box[1])
        key = (round(sum(agree.values()), 3), area)
        if best is None or key > best[0]:
            best = (key, c, sorted(agree))
    return (None, 0.0, []) if best is None else (best[1], best[0][0], best[2])


def prefill(cfg: PipelineConfig, cands: list[Cand], model: str, force: bool, max_px: float) -> None:
    if LABELS.exists() and not force:
        log.info("%s istnieje (poprawki reczne) — pomijam prefill (--force nadpisuje)", LABELS)
        return
    gt = project_gt(cfg)
    rows = []
    for img in images_of(cfg):
        c, score, models = consensus([c for c in cands if c.image == img], gt.get(img), max_px)
        if c is None:
            rows.append({"image": img, "visible": "", "source": "brak detekcji: do sprawdzenia"})
            continue
        # ramka z modelu --prefill-model, jesli zgodny; inaczej z kandydata zgodnosci
        same = [o for o in cands if o.image == img and o.model == model and iou(o.box, c.box) >= 0.5]
        pick = max(same, key=lambda o: o.conf) if same else c
        x1, y1, x2, y2 = pick.box
        rows.append({"image": img, "visible": 1, "x1": f"{x1:.1f}", "y1": f"{y1:.1f}", "x2": f"{x2:.1f}",
                     "y2": f"{y2:.1f}", "u": f"{(x1 + x2) / 2:.1f}", "v": f"{(y1 + y2) / 2:.1f}",
                     "u_feet": f"{(x1 + x2) / 2:.1f}", "v_feet": f"{y2:.1f}",
                     "source": f"wstepnie {pick.model} (zgodne: {'+'.join(models)})", "conf": f"{pick.conf:.3f}"})
    LABELS.parent.mkdir(parents=True, exist_ok=True)
    if LABELS.exists():
        shutil.copy(LABELS, LABELS.with_suffix(".csv.bak"))
    with open(LABELS, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        w.writerows(rows)
    log.info("%s: %d zdjec, z ramka %d", LABELS, len(rows), sum(r.get("visible") == 1 for r in rows))


# ───────────── previews ─────────────

COLORS = {"MODEL5": (40, 120, 235), "LudzieiNamioty": (60, 200, 60), "yolo26l": (220, 60, 220)}


def previews(cfg: PipelineConfig, cands: list[Cand]) -> None:
    labels = read_labels()
    gt = project_gt(cfg)
    d = OUT / "preview"
    d.mkdir(parents=True, exist_ok=True)
    tiles = []
    for img_name in images_of(cfg):
        img = cv2.imread(str(cfg.photos_dir / img_name))
        r = labels.get(img_name, {})
        has = str(r.get("visible", "")).strip() == "1" and r.get("x1")
        if has:
            x1, y1, x2, y2 = (float(r[k]) for k in ("x1", "y1", "x2", "y2"))
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        elif img_name in gt:
            cx, cy = gt[img_name]
        else:
            cx, cy = img.shape[1] / 2, img.shape[0] / 2
        half = 110
        X0, Y0 = int(max(0, cx - half)), int(max(0, cy - half))
        crop = img[Y0:Y0 + 2 * half, X0:X0 + 2 * half].copy()
        z = 3
        crop = cv2.resize(crop, None, fx=z, fy=z, interpolation=cv2.INTER_CUBIC)
        for c in cands:
            if c.image == img_name:
                a = [int((c.box[0] - X0) * z), int((c.box[1] - Y0) * z), int((c.box[2] - X0) * z),
                     int((c.box[3] - Y0) * z)]
                cv2.rectangle(crop, a[:2], a[2:], COLORS[c.model], 1)
                cv2.putText(crop, f"{c.model[:6]} {c.conf:.2f}", (a[0], max(12, a[1] - 3)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, COLORS[c.model], 1)
        if has:
            cv2.rectangle(crop, (int((x1 - X0) * z), int((y1 - Y0) * z)), (int((x2 - X0) * z), int((y2 - Y0) * z)),
                          (0, 255, 255), 2)
            for key, col in ((("u", "v"), (0, 255, 255)), (("u_feet", "v_feet"), (0, 0, 255))):
                if r.get(key[0]):
                    p = (int((float(r[key[0]]) - X0) * z), int((float(r[key[1]]) - Y0) * z))
                    cv2.drawMarker(crop, p, col, cv2.MARKER_CROSS, 18, 2)
        if img_name in gt:
            g = (int((gt[img_name][0] - X0) * z), int((gt[img_name][1] - Y0) * z))
            cv2.circle(crop, g, 14, (255, 255, 255), 1)
        title = f"{img_name}  {'GT ramka' if has else 'BRAK ramki'}  {r.get('source', '')}"
        cv2.putText(crop, title, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
        cv2.putText(crop, title, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        thumb = cv2.resize(img, (crop.shape[1], int(img.shape[0] * crop.shape[1] / img.shape[1])))
        s = crop.shape[1] / img.shape[1]
        cv2.rectangle(thumb, (int(X0 * s), int(Y0 * s)), (int((X0 + 2 * half) * s), int((Y0 + 2 * half) * s)),
                      (0, 255, 255), 2)
        sheet = np.vstack([crop, thumb])
        cv2.imwrite(str(d / img_name), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
        tiles.append(cv2.resize(crop, (220, 220)))
    cols = 8
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    grid = np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])
    cv2.imwrite(str(OUT / "contact_sheet.jpg"), grid, [cv2.IMWRITE_JPEG_QUALITY, 85])
    log.info("Podglady: %s, arkusz %s", d, OUT / "contact_sheet.jpg")


# ───────────── eval ─────────────

def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def contained(a, b) -> float:
    """Czesc pola ramki a lezaca w ramce b."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    area = (a[2] - a[0]) * (a[3] - a[1])
    return ix * iy / area if area > 0 else 0.0


def is_hit(c: Cand, gt_box, min_iou: float) -> bool:
    cx, cy = c.center
    inside = gt_box[0] <= cx <= gt_box[2] and gt_box[1] <= cy <= gt_box[3]
    return inside or iou(c.box, gt_box) >= min_iou


def pr_table(cands: list[Cand], labels: dict[str, dict], images: list[str], thresholds, min_iou: float):
    """Wiersze (model, prog, TP, FP, FN, P, R, F1). Jeden GT na zdjecie (operator); kazdy
    kandydat poza ramka GT to FP; wiele trafien w ten sam GT -> 1 TP + reszta FP."""
    rows = []
    gt = {i: tuple(float(labels[i][k]) for k in ("x1", "y1", "x2", "y2")) for i in images
          if i in labels and str(labels[i].get("visible", "")).strip() == "1" and labels[i].get("x1")}
    for model in MODELS:
        for t in thresholds:
            tp = fp = fn = 0
            for img in images:
                cs = [c for c in cands if c.model == model and c.image == img and c.conf >= t]
                g = gt.get(img)
                hits = [c for c in cs if g is not None and is_hit(c, g, min_iou)]
                if g is not None:
                    tp += 1 if hits else 0
                    fn += 0 if hits else 1
                    fp += len(cs) - min(len(hits), 1)
                else:
                    fp += len(cs)
            p = tp / (tp + fp) if tp + fp else float("nan")
            r = tp / (tp + fn) if tp + fn else float("nan")
            f1 = 2 * p * r / (p + r) if p + r and not math.isnan(p) and not math.isnan(r) else 0.0
            rows.append((model, t, tp, fp, fn, p, r, f1))
    return rows, len(gt)


def evaluate(cfg: PipelineConfig, cands: list[Cand], min_iou: float) -> None:
    labels = read_labels()
    imgs = images_of(cfg)
    unverified = [i for i in imgs if not str(labels.get(i, {}).get("source", "")).startswith("recznie")]
    thresholds = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    rows, n_gt = pr_table(cands, labels, imgs, thresholds, min_iou)
    with open(OUT / "pr.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["model", "conf", "TP", "FP", "FN", "P", "R", "F1"])
        for r in rows:
            w.writerow([r[0], r[1], *r[2:5], *(f"{v:.3f}" for v in r[5:])])
    lines = [f"# P/R detektorow czlowieka: lot nad mostem ({len(imgs)} zdjec, GT widoczny na {n_gt})", ""]
    if unverified:
        lines += [f"**Etykiety niezweryfikowane recznie: {len(unverified)} z {len(imgs)} zdjec** "
                  "(kolumna source bez 'recznie') — wynik wstepny.", ""]
    lines += ["| model | prog | TP | FP | FN | P | R | F1 |", "|---|---|---|---|---|---|---|---|"]
    for m in MODELS:
        mr = [r for r in rows if r[0] == m]
        best = max(mr, key=lambda r: r[7])
        at25 = next(r for r in mr if r[1] == 0.25)
        for r in (at25, best) if best is not at25 else (at25,):
            lines.append(f"| {m} | {r[1]:.2f}{' (max F1)' if r is best else ''} | {r[2]} | {r[3]} | {r[4]} | "
                         f"{r[5]:.2f} | {r[6]:.2f} | {r[7]:.2f} |")
    (OUT / "pr_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("steps", nargs="+", choices=["detect", "prefill", "previews", "eval"])
    ap.add_argument("--config", type=Path, default=ROOT / "config_most.yaml")
    ap.add_argument("--conf", type=float, default=0.05)
    ap.add_argument("--prefill-model", default="MODEL5", choices=sorted(MODELS))
    ap.add_argument("--max-px", type=float, default=600.0, help="kandydat dalej od rzutu GT = nie operator")
    ap.add_argument("--iou", type=float, default=0.3)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    cfg = PipelineConfig.from_file(args.config)
    cands = run_detect(cfg, args.conf) if "detect" in args.steps else read_candidates()
    if "prefill" in args.steps:
        prefill(cfg, cands, args.prefill_model, args.force, args.max_px)
    if "previews" in args.steps:
        previews(cfg, cands)
    if "eval" in args.steps:
        evaluate(cfg, cands, args.iou)
    return 0


if __name__ == "__main__":
    sys.exit(main())
