"""Reczna weryfikacja ramek czlowieka -> data/most_pixels.csv (lot nad mostem).

    python scripts/most_click.py [--start SING0430.JPG] [--only-unchecked]

Okno pokazuje powiekszony fragment zdjecia wokol ramki (lewy gorny rog: miniatura calego
zdjecia z prostokatem powiekszenia). Ramka: pomaranczowa, srodek: kolko, stopy: krzyzyk.

Mysz:
  LPM przeciagniecie (na powiekszeniu)  narysuj nowa ramke (srodek i stopy = z ramki)
  PPM                                   stopy dokladnie tutaj (gdy dol ramki nie trafia w stopy)
  LPM na miniaturze                     przesun powiekszenie (gdy czlowiek jest gdzie indziej)

Klawisze:
  Enter / spacja / c   ramka dobra -> zatwierdz i nastepne zdjecie
  n / b                nastepne / poprzednie (bez zatwierdzania)
  x                    czlowieka NIE MA na zdjeciu (lub calkowicie zasloniety)
  + / -                powieksz / pomniejsz
  q / Esc              zapisz i wyjdz
Zapis po kazdej zmianie; kopia poprzedniego pliku: data/most_pixels.csv.bak. Zatwierdzone
zdjecia maja w kolumnie source "recznie ..." (scripts/most_labels.py eval traktuje je jako GT).
"""
from __future__ import annotations

import argparse
import csv
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "data" / "most_pixels.csv"
PHOTOS = ROOT / "zdjecia_most"
FIELDS = ["image", "visible", "x1", "y1", "x2", "y2", "u", "v", "u_feet", "v_feet", "source", "conf"]
WIN = "most - weryfikacja ramek (Enter = dobrze, x = brak, q = koniec)"
VIEW = 900                    # bok okna powiekszenia [px ekranu]
THUMB = 260                   # szerokosc miniatury


def load() -> list[dict]:
    with open(CSV, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def save(rows: list[dict]) -> None:
    with open(CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in FIELDS})


def fnum(r: dict, k: str):
    try:
        return float(r[k])
    except (KeyError, TypeError, ValueError):
        return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", default=None, help="zacznij od tego zdjecia")
    ap.add_argument("--only-unchecked", action="store_true", help="pokazuj tylko niezatwierdzone")
    args = ap.parse_args()
    rows = load()
    shutil.copy(CSV, CSV.with_suffix(".csv.bak"))
    order = [i for i, r in enumerate(rows)
             if not (args.only_unchecked and r.get("source", "").startswith("recznie"))]
    if not order:
        print("Wszystkie zdjecia sa juz zatwierdzone.")
        return 0
    pos = next((k for k, i in enumerate(order) if rows[i]["image"] == args.start), 0)
    st = {"img": None, "name": None, "c": (0.0, 0.0), "half": 150.0, "drag": None, "mouse": None}

    def cur() -> dict:
        return rows[order[pos]]

    def open_image():
        r = cur()
        st["img"] = cv2.imread(str(PHOTOS / r["image"]))
        st["name"] = r["image"]
        x1, y1, x2, y2 = (fnum(r, k) for k in ("x1", "y1", "x2", "y2"))
        h, w = st["img"].shape[:2]
        if None not in (x1, y1, x2, y2):
            st["c"] = ((x1 + x2) / 2, (y1 + y2) / 2)
            st["half"] = max(80.0, 1.6 * max(x2 - x1, y2 - y1))
        else:
            st["c"], st["half"] = (w / 2, h / 2), max(w, h) / 2

    def crop_geom():
        h, w = st["img"].shape[:2]
        half = min(st["half"], max(w, h) / 2)
        cx = min(max(st["c"][0], half), w - half) if w > 2 * half else w / 2
        cy = min(max(st["c"][1], half), h - half) if h > 2 * half else h / 2
        return cx - half, cy - half, VIEW / (2 * half)     # x0, y0, skala ekran/px

    def to_img(px, py):
        x0, y0, s = crop_geom()
        return x0 + px / s, y0 + py / s

    def to_view(x, y):
        x0, y0, s = crop_geom()
        return int(round((x - x0) * s)), int(round((y - y0) * s))

    def draw():
        r = cur()
        img = st["img"]
        h, w = img.shape[:2]
        x0, y0, s = crop_geom()
        M = np.float32([[s, 0, -x0 * s], [0, s, -y0 * s]])
        view = cv2.warpAffine(img, M, (VIEW, VIEW), flags=cv2.INTER_LINEAR if s < 3 else cv2.INTER_NEAREST,
                              borderValue=(40, 40, 40))
        ok = r.get("visible", "1") != "0"
        box = [fnum(r, k) for k in ("x1", "y1", "x2", "y2")]
        if ok and None not in box:
            p1, p2 = to_view(box[0], box[1]), to_view(box[2], box[3])
            cv2.rectangle(view, p1, p2, (0, 140, 255), 2)
            u, v, uf, vf = (fnum(r, k) for k in ("u", "v", "u_feet", "v_feet"))
            if u is not None:
                cv2.circle(view, to_view(u, v), 6, (0, 255, 255), 2)
            if uf is not None:
                cv2.drawMarker(view, to_view(uf, vf), (0, 255, 0), cv2.MARKER_CROSS, 22, 2)
        if st["drag"] is not None and st["mouse"] is not None:
            cv2.rectangle(view, st["drag"], st["mouse"], (255, 255, 0), 1)
        th = int(THUMB * h / w)
        thumb = cv2.resize(img, (THUMB, th), interpolation=cv2.INTER_AREA)
        k = THUMB / w
        cv2.rectangle(thumb, (int(x0 * k), int(y0 * k)), (int((x0 + VIEW / s) * k), int((y0 + VIEW / s) * k)),
                      (0, 255, 255), 1)
        if ok and None not in box:
            cv2.rectangle(thumb, (int(box[0] * k), int(box[1] * k)), (int(box[2] * k), int(box[3] * k)),
                          (0, 140, 255), 2)
        view[:th, :THUMB] = thumb
        cv2.rectangle(view, (0, 0), (THUMB, th), (255, 255, 255), 1)
        n_ok = sum(rr.get("source", "").startswith("recznie") for rr in rows)
        src = r.get("source", "")
        status = ("BRAK CZLOWIEKA" if not ok else
                  ("ZATWIERDZONE" if src.startswith("recznie") else "do sprawdzenia"))
        col = (0, 200, 0) if src.startswith("recznie") else (0, 200, 255)
        bar = np.full((70, VIEW, 3), 30, np.uint8)
        cv2.putText(bar, f"{pos + 1}/{len(order)}  {r['image']}  [{status}]", (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, col, 2, cv2.LINE_AA)
        cv2.putText(bar, f"zatwierdzone: {n_ok}/{len(rows)}   Enter=dobrze  x=brak  LPM=nowa ramka  "
                         f"PPM=stopy  n/b  +/-  q", (10, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1,
                    cv2.LINE_AA)
        cv2.imshow(WIN, np.vstack([bar, view]))

    def set_box(x1, y1, x2, y2):
        r = cur()
        x1, x2 = sorted((x1, x2))
        y1, y2 = sorted((y1, y2))
        r.update({"visible": "1", "x1": f"{x1:.1f}", "y1": f"{y1:.1f}", "x2": f"{x2:.1f}", "y2": f"{y2:.1f}",
                  "u": f"{(x1 + x2) / 2:.1f}", "v": f"{(y1 + y2) / 2:.1f}",
                  "u_feet": f"{(x1 + x2) / 2:.1f}", "v_feet": f"{y2:.1f}", "source": "recznie (poprawione)",
                  "conf": ""})
        save(rows)

    def on_mouse(ev, px, py, *_):
        py -= 70                                       # pasek u gory
        h, w = st["img"].shape[:2]
        th = int(THUMB * h / w)
        if ev == cv2.EVENT_LBUTTONDOWN and 0 <= px < THUMB and 0 <= py < th:
            st["c"] = (px * w / THUMB, py * w / THUMB)
            draw()
            return
        if py < 0:
            return
        if ev == cv2.EVENT_LBUTTONDOWN:
            st["drag"], st["mouse"] = (px, py), (px, py)
        elif ev == cv2.EVENT_MOUSEMOVE and st["drag"] is not None:
            st["mouse"] = (px, py)
            draw()
        elif ev == cv2.EVENT_LBUTTONUP and st["drag"] is not None:
            (ax, ay), st["drag"] = st["drag"], None
            if abs(px - ax) > 4 and abs(py - ay) > 4:
                set_box(*to_img(ax, ay), *to_img(px, py))
            draw()
        elif ev == cv2.EVENT_RBUTTONDOWN:
            r = cur()
            u, v = to_img(px, py)
            r.update({"u_feet": f"{u:.1f}", "v_feet": f"{v:.1f}", "visible": "1",
                      "source": "recznie (poprawione)"})
            save(rows)
            draw()

    cv2.namedWindow(WIN, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(WIN, on_mouse)
    open_image()
    draw()
    while True:
        k = cv2.waitKey(50) & 0xFF
        if cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
            break
        if k == 255:
            continue
        r = cur()
        if k in (ord("q"), 27):
            break
        if k in (13, 32, ord("c")):
            if r.get("visible", "1") != "0" and not r.get("source", "").startswith("recznie"):
                r["source"] = "recznie (zatwierdzone)"
                save(rows)
            k = ord("n")
        if k == ord("x"):
            r.update({"visible": "0", "x1": "", "y1": "", "x2": "", "y2": "", "u": "", "v": "",
                      "u_feet": "", "v_feet": "", "source": "recznie (brak)", "conf": ""})
            save(rows)
            k = ord("n")
        if k == ord("n"):
            if pos + 1 >= len(order):
                draw()
                print("Ostatnie zdjecie. q = zakoncz.")
                continue
            pos += 1
            open_image()
        elif k == ord("b") and pos > 0:
            pos -= 1
            open_image()
        elif k in (ord("+"), ord("=")):
            st["half"] = max(30.0, st["half"] / 1.4)
        elif k == ord("-"):
            st["half"] *= 1.4
        draw()
    cv2.destroyAllWindows()
    save(rows)
    n_ok = sum(r.get("source", "").startswith("recznie") for r in rows)
    print(f"Zapisano {CSV} — zatwierdzone {n_ok}/{len(rows)}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
