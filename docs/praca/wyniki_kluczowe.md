# Wyniki kluczowe: materiały do pracy

Zestawienie liczb, tabel i rysunków, które wchodzą do pracy. Opisy eksperymentów są w
[weryfikacja_most.md](../weryfikacja_most.md), [eksperyment_pilka.md](../eksperyment_pilka.md)
i [experiments.md](../experiments.md).

## 1. Projekt systemu

### Moduły

- **Wejście:**
  - zdjęcia z drona: EXIF zawiera tylko GPS i wysokość barometryczną (`photos.py`, `exif.py`);
  - rekonstrukcja OpenDroneMap: orientacja (EO), kalibracja kamery (IO), DSM, DTM i ortofotomapa (`odm.py`, `odmrun.py`).
- **Detekcja:** YOLO z wyborem klas i progów, opcjonalnie na kaflach (`detect.py`, `tiling.py`).
- **Punkt reprezentatywny:** środek ramki, dół ramki (stopy) albo maska SAM (`points.py`, `segment.py`).
- **Georeferencja rekonstrukcji:**
  - kalibracja wysokości: dopasowanie do NMT albo punkt startu (`zcal.py`);
  - wyrównanie 7p do NMPT (`align.py`);
  - kontrola jakości i tryb automatyczny (`qc.py`, `stable.py`).
- **Ray casting:** promień z kamery przez piksel, pierwsze przecięcie z powierzchnią NMT, NMPT albo DSM ODM (`raycast.py`, `surface.py`, `geo.py`: ENU → WGS84 → PL-1992).
- **Agregacja:** łączenie trafień z wielu zdjęć (DBSCAN), pozycja ważona, rozrzut wielowidokowy, rozmiar obiektu (`aggregate.py`, `size.py`).
- **Wyniki:** GeoJSON, CSV, GeoPackage, KML, mapa i raport HTML (`export.py`, `gpkg.py`, `runs.py`).
- **Interfejsy:**
  - CLI (`main.py`) i GUI Streamlit (`app/`), korzystające z tego samego API (`run.py`);
  - eksperymenty z plików YAML (`experiments.py`).

### Przepływ danych

```mermaid
flowchart LR
    Z[Zdjęcia UAV<br/>GPS + wys. baro] --> ODM[OpenDroneMap<br/>EO, IO, DSM, DTM]
    Z --> DET[Detekcja YOLO<br/>klasy, progi, kafle]
    ODM --> ZC[Kalibracja wysokości<br/>NMT / punkt startu]
    GUGIK[(GUGiK<br/>NMT, NMPT, BDOT10k)] --> ZC
    ZC --> QC{QC rekonstrukcji<br/>tryb auto}
    GUGIK --> QC
    QC -- deformacja / mniejszy rozrzut --> A7[Wyrównanie 7p<br/>do NMPT]
    QC -- model poprawny --> GPS[Georeferencja<br/>z GPS drona]
    DET --> PT[Punkt w ramce<br/>środek / stopy]
    A7 --> RC[Ray casting<br/>NMT / NMPT / DSM]
    GPS --> RC
    PT --> RC
    GUGIK --> RC
    RC --> AG[Agregacja wielowidokowa<br/>DBSCAN, rozrzut]
    AG --> OUT[GeoJSON, GPKG, KML,<br/>mapa, raport]
```

## 2. Najważniejsze liczby

### 2.1 Kalibracja wysokości (lot „namiot”, 26 zdjęć, główny namiot)

| tryb `z_anchor` | z_offset [m] | rozrzut RMS [m] | max [m] |
|---|---|---|---|
| założenie AGL z EXIF | 133,68 | **5,59** | 10,03 |
| dopasowanie do NMT (`dem_alignment`) | 126,38 | **0,38** | 0,84 |
| dopasowanie do NMT + pochylenie | 126,22 | 1,03 | 1,76 |
| odniesienie: z_offset minimalizujący rozrzut | 125,93 | 0,15 | 0,31 |

Dopasowanie rekonstrukcji do NMT zmniejsza rozrzut wielowidokowy prawie 15-krotnie.

### 2.2 Wpływ powierzchni ray castingu

| lot | NMT | NMPT | DSM ODM |
|---|---|---|---|
| namiot (teren płaski), rozrzut [m] | 0,39 | 0,38 | 0,47 |
| most (pomost 4,3 m nad NMT, 7p), rozrzut [m] | 4,11 | **0,34** | 0,44 |
| most, błąd vs GT [m] | 1,29¹ | 1,39 | 1,35 |
| most, przesunięcie wzdłuż promienia, śr. [m] | +3,70 | −0,52 | −0,65 |

¹ Wynik przypadkowo bliski GT: przesunięcia z widoków z różnych stron się znoszą (rys. 3).

Na terenie płaskim powierzchnia nie ma znaczenia. Dla obiektu na konstrukcji wyniesionej
NMT przesuwa trafienia o H · tan(kąt padania) od kamery.

### 2.3 Wpływ wyrównania 7p (most, piksel ręczny, stopy)

| powierzchnia | błąd: GPS drona [m] | błąd: 7p [m] | rozrzut: GPS drona [m] | rozrzut: 7p [m] |
|---|---|---|---|---|
| NMT | 4,21 | 1,29 | 5,16 | 4,11 |
| NMPT | 4,99 | **1,39** | 3,89 | **0,34** |
| DSM ODM | 4,35 | 1,35 | 0,42 | 0,44 |

Model z samego GPS drona był pochylony o 8,6° (baza kamer 63 m, σ GPS ok. 3 m). Wyrównanie 7p
zmniejsza błąd 3–4-krotnie.

### 2.4 Punkt lokalizacji dla ludzi (most, NMPT, 7p)

| piksel | punkt | błąd vs GT [m] | rozrzut [m] |
|---|---|---|---|
| ręczny | stopy | 1,39 | **0,34** |
| ręczny | środek sylwetki | 1,32 | 0,78 |
| yolo26l (próg 0,25) | dół ramki | 1,40 | 0,57 |
| MODEL5 (próg 0,25) | dół ramki | 1,43 | 1,47 |

Środek sylwetki (ok. 0,9 m nad stopami) przesuwa trafienie za człowieka: różnica wzdłuż
promienia +1,50 m wobec przewidywanych +0,95 m. Dla obiektów stojących właściwy jest dół ramki.
Dla obiektów płaskich (namiot) lepszy jest środek ramki: rozrzut 0,39 m wobec 1,40 m dla dołu
ramki.

### 2.5 Wynik na niezależnym locie (most)

| wielkość | wartość |
|---|---|
| zdjęcia / widoki obiektu | 47 / 47 |
| błąd położenia vs GT z ortofotomapy HR (NMPT, 7p, stopy, yolo26l) | **1,40 m** |
| rozrzut wielowidokowy (RMS) | **0,32 m** |
| niepewność GT 1σ: surowy / skorygowany o przesunięcie pomostu / telefon | 1,02 / 1,09 / 1,58 m |
| błąd vs GT skorygowany / telefon | 2,29 / 2,36 m |
| błąd przy samym GPS drona (NMPT) | 5,00 m |

Błąd jest porównywalny z niepewnością samego odniesienia. Punktu nie mierzono GNSS RTK.

### 2.6 Detekcja na zbiorze niezależnym (most, 47 zdjęć, ramki zweryfikowane ręcznie, próg 0,5)

| model (klasa) | P | R | F1 |
|---|---|---|---|
| yolo26l COCO (person) | 1,00 | 1,00 | 1,00 |
| MODEL5 (people) | 0,73 | 0,74 | 0,74 |
| LudzieiNamioty (people) | 0,80 | 0,70 | 0,75 |

Ramki GT pochodzą w większości z yolo26l, więc jego wynik jest zawyżony z założenia.

### 2.7 Kontrola jakości: kształt na powierzchniach stabilnych

| lot, georeferencja | NMAD kształtu: wszystkie punkty [m] | NMAD kształtu: powierzchnie stabilne [m] |
|---|---|---|
| most, GPS drona | 5,37 (ZŁY) | 0,89 (OSTRZEŻENIE) |
| most, 7p | 3,98 (ZŁY) | 0,60 (OK) |
| namiot, GPS drona + NMT | 0,32 (OK) | 0,20 (OK) |
| namiot, 7p | 0,29 (OK) | 0,21 (OK) |

Powierzchnie stabilne to budynki EGiB i drogi z BDOT10k oraz grunt z klasyfikacji ODM, bez wód.
Roślinność (NMPT z innej pory roku) i lustro wody zawyżały ocenę deformacji.

## 3. Ograniczenia i zalecenia

- **Fotopunkty / RTK.**
  - Bez punktów kontrolnych orientacja zależy od GPS drona (±3 m) i krótkiej bazy lotu, co daje błąd 4–5 m.
  - Wyrównanie 7p do NMPT obniża błąd do ok. 1,4 m, ale nie zastąpi pomiaru.
  - Zalecenie: 3–4 fotopunkty albo dron z RTK; punkt odniesienia mierzony GNSS RTK.
- **Projekt lotu.**
  - Baza kamer co najmniej kilkukrotnie większa niż σ GPS / dopuszczalny błąd kątowy.
  - Kilka wysokości i widoki z różnych stron obiektu.
  - Pierwsze zdjęcie z ziemi w punkcie startu (kalibracja wysokości).
- **Stabilizacja obrazu i kalibracja kamery.**
  - Samokalibracja przy słabej geometrii deformuje model: lot „piłka”, skala pionowa 0,68.
  - Zalecenie: stała kalibracja z lotu o dobrej geometrii (`--use-fixed-camera-params`).
  - EXIF Potensic Atom nie uwzględnia kadrowania (f35 → f/W 0,345 zamiast 0,528).
- **Sezonowość NMPT.**
  - NMPT pochodzi z innej pory roku niż lot (liście, uprawy), a nad wodą nie ma danych.
  - QC ocenia więc kształt tylko na powierzchniach stabilnych.
  - Pochylenie modelu w regule trybu auto nadal liczone jest na wszystkich punktach. Na moście na samych powierzchniach stabilnych wynosi 1,9° zamiast 8,6°.
- **Powierzchnia i punkt.**
  - Dla obiektów na konstrukcjach wyniesionych potrzebny jest NMPT albo DSM. NMT przesuwa je o H · tan(kąt).
  - Dla ludzi należy używać dołu ramki.
- **Zakres walidacji.**
  - Jeden obiekt na niezależnym locie.
  - Wynik bezwzględny ograniczony niepewnością GT (ok. 1 m).

## 4. Spis rysunków

| nr | ścieżka | opis |
|---|---|---|
| 1 | `docs/praca/rysunki/most_gugik.png` | Ortofotomapa GUGiK HR: punkty odniesienia z 1σ, wynik (NMPT + 7p, stopy) i 47 trafień. |
| 2 | `docs/praca/rysunki/most_odm.png` | Ten sam kadr na ortofotomapie z lotu: wynik zgodny z miejscem osoby w obrazie z lotu. |
| 3 | `docs/praca/rysunki/most_nmt_vs_nmpt.png` | Trafienia na NMT rozchodzą się od kamer o H · tan(kąt). Na NMPT trafienia są skupione. |
| 4 | `docs/praca/rysunki/most_gps_vs_7p.png` | Sam GPS drona (błąd 5,0 m, rozrzut 3,9 m) a wyrównanie 7p (1,4 m, 0,32 m). |
| 5 | `docs/praca/rysunki/most_profil_promienia.png` | Profil promienia: pomost, rzeka, NMT, NMPT i DSM ODM; trafienie na pomoście i na dnie doliny. |
| 6 | `docs/weryfikacja_most/error_vs_incidence.png` | Błąd pojedynczego widoku w funkcji kąta padania dla wariantów powierzchni. |
| 7 | `docs/weryfikacja_most/h1_along_vs_pred.png` | Przesunięcie wzdłuż promienia na NMT względem przewidywanego (H + h) · tan(kąt). |
| 8 | `docs/weryfikacja_most/ray_profile_1_SING0450.png` | Profil promienia (wersja z analizy wariantów). |
| 9 | `docs/weryfikacja_most/lean_buildings.jpg` | Przesunięcie dachów budynków EGiB na ortofotomapie (wyznaczenie wektora v). |
| 10 | `docs/weryfikacja_most/lean_deck.jpg` | Kontrola przesunięcia na samym pomoście. |
| 11–15 | `docs/gui/01_projekt.png` … `05_wyniki.png` | Strony GUI: Projekt, Detekcja, Georeferencja (z QC), Uruchom, Wyniki. |

Rysunki 1–4 mają identyczny kadr (25 × 19 m, PL-1992, północ siatki; zbieżność południków
−0,14°) i rozmiar, więc można je zestawić obok siebie. Generuje je `python scripts/most_figures.py`
razem z interaktywną mapą `output/most/mapa_wynikow.html`.

## 5. Spis tabel

| tabela | źródło | opis |
|---|---|---|
| 2.1 | `output/experiments/zcal/*/summary.md` | Tryby kalibracji wysokości, rozrzut głównego namiotu. |
| 2.2 | `experiments/surface.yaml`, `docs/weryfikacja_most.md` | Powierzchnia ray castingu: teren płaski i pomost. |
| 2.3 | `docs/weryfikacja_most.md`, „Wyniki” | GPS drona a 7p dla trzech powierzchni. |
| 2.4 | `docs/weryfikacja_most.md`, `experiments/point.yaml` | Punkt w ramce: stopy, środek, detektory. |
| 2.5 | `docs/weryfikacja_most.md`, „Punkt odniesienia” | Wynik końcowy i budżet niepewności GT. |
| 2.6 | `docs/weryfikacja_most.md`, „Detekcja” | P/R/F1 detektorów na niezależnym locie. |
| 2.7 | `README.md`, „Kontrola jakości” | QC: kształt na wszystkich punktach a na powierzchniach stabilnych. |
| – | `docs/weryfikacja_most.md`, „Dane” | Kontrola jakości dwóch rekonstrukcji (samokalibracja / kalibracja ustalona). |
