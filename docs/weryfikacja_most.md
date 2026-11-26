# Weryfikacja: lot nad mostem

## Cel

Sprawdzenie dokładności bezwzględnej wyznaczenia położenia obiektu na zbiorze, który nie był
użyty do trenowania żadnego modelu ani do strojenia parametrów. Obiektem jest człowiek stojący
nieruchomo na pomoście mostu nad Sołą (Żywiec) przez cały lot. Pomost leży ok. 4,3 m nad
terenem (NMT) i nad korytem rzeki, co pozwala oddzielić wpływ powierzchni ray castingu (NMT /
NMPT / DSM ODM) od błędu georeferencji rekonstrukcji. Poprzednie loty (namiot, piłka na
dachu) służyły do rozwijania metody; ten jest pierwszym niezależnym testem.

## Dane

| element | wartość |
|---|---|
| lot | 21.11.2026, 48 zdjęć (Potensic Atom, EXIF: tylko GPS i wysokość barometryczna) |
| zdjęcie startowe | SING0411: ok. 1 m nad punktem startu na pomoście, wyłączone z rekonstrukcji i detekcji |
| zdjęcia do przetwarzania | 47; wysokość nad startem 7,7–36 m (0–10 m: 1, 10–20 m: 17, 20–30 m: 19, 30–40 m: 10) |
| NMT / NMPT | arkusz M-34-87-A-b-1-2: NMT 1 m (2025-07), NMPT 0,5 m (2024-04, błąd śr. wys. 0,06 m) |
| ortofotomapa | Geoportal HR (najnowsza 2025-07, piksel 0,25 m) |
| kalibracja wysokości | punkt startu, wysokość startu z NMPT (`z_anchor.start.surface: nmpt`), bo barometr zerowano na pomoście |
| klasa | człowiek, obiekt statyczny (`georef.auto_classes`) |

Rekonstrukcję ODM (`--dtm --dsm --pc-classify`) wykonano w dwóch wariantach: z samokalibracją
kamery oraz z kalibracją ustaloną z lotu o dobrej geometrii (`scripts/most_odm.py`). W obu
zarejestrowano 47/47 zdjęć.

| kontrola jakości (`scripts/most_qc.py`) | samokalibracja | kalibracja ustalona |
|---|---|---|
| skala pionowa k (h_ODM vs barometr) | 0,912 | **0,935** |
| pochylenie modelu względem NMPT | 9,8° | **8,6°** |
| NMAD DSM ODM − NMPT, wszystkie punkty, przed / po 7p [m] | 6,08 / 3,87 | 5,37 / 3,98 |
| NMAD na powierzchniach stabilnych, przed / po 7p [m] | 0,75 / 0,72 | 0,89 / **0,60** |
| punkty do wyrównania 7p (inliers) | 17 108 | **24 443** |

Wybrano kalibrację ustaloną: model jest mniej pochylony i mniej spłaszczony w pionie, a zgodność
z NMPT przed wyrównaniem jest lepsza. Wybór oparto wyłącznie na QC, bez użycia punktu
odniesienia. Kontrola a posteriori go potwierdza: przy NMPT i 7p rozrzut wielowidokowy wynosi
0,34 m zamiast 0,67 m.

## Punkt odniesienia (GT)

Miejsce, w którym stał człowiek, wskazano na ortofotomapie HR (średnia z dwóch wskazań):
49,660481° N, 19,180328° E, czyli X 513010,45, Y 199247,22 w PL-1992. Kontrolnie zmierzono je
GPS telefonu (średnia z 6 pomiarów). Wynik telefonu leży 2,44 m od wskazania na ortofotomapie.

Ortofotomapa jest rektyfikowana na NMT, więc obiekty wyniesione, takie jak pomost, są na niej
przesunięte o v · H, gdzie H to wysokość nad NMT. Wektor v (przesunięcie na 1 m wysokości)
oszacowano z budynków EGiB w kadrze 500 × 500 m wokół GT (`scripts/most_reference.py`):
- obrys każdego budynku dopasowano do dachu na ortofotomapie i podzielono przez wysokość
  krawędzi dachu z różnicy NMPT − NMT;
- warunek dopasowania spełniły 4 budynki z 22, pozostałe miały optimum na granicy
  przeszukiwania lub słabe dopasowanie dachu;
- mediana: v = (+0,107; −0,178) m/m.

Przy wysokości pomostu 4,31 m daje to korektę 0,89 m.

Niezależną kontrolą był sam pomost: dopasowano pas NMPT − NMT > 2 m do jasnej nawierzchni na
ortofotomapie. Kładka jest wąska, więc wyznaczalna jest tylko składowa poprzeczna. Wyniosła
−0,25 m wobec +0,65 m przewidywanych z budynków. Rozbieżność 0,9 m włączono do budżetu.

| składnik niepewności (1σ, poziomo) | GT surowy | GT skorygowany | telefon |
|---|---|---|---|
| wskazanie na ortofotomapie | 0,25 | 0,25 | – |
| położenie ortofotomapy | 0,30 | 0,30 | – |
| położenie stóp względem wskazanego miejsca | 0,30 | 0,30 | – |
| nieskorygowane przesunięcie pomostu | 0,89 | – | – |
| wyznaczenie v (rozrzut budynków) | – | 0,36 | – |
| przeniesienie v z budynków na pomost (kontrola kładki) | – | 0,90 | – |
| GPS telefonu (średnia z 6, pomiary skorelowane) | – | – | 1,58 |
| **łącznie** | **1,02** | **1,09** | **1,58** |

Korekta nie zmniejsza niepewności: kontrola na pomoście jej nie potwierdziła. Dlatego głównym
odniesieniem pozostaje GT surowy, a skorygowany i telefon podano jako warianty.

## Detekcja

Piksele GT (ramka, środek sylwetki i stopy na każdym z 47 zdjęć) uzupełniono wstępnie z
konsensusu trzech detektorów (`scripts/most_labels.py`), a następnie każde zdjęcie sprawdzono
ręcznie w narzędziu `scripts/most_click.py`. Wszystkie 47 ramek zatwierdzono bez poprawek;
człowiek jest widoczny na każdym zdjęciu.

| model (klasa) | próg | P | R | F1 |
|---|---|---|---|---|
| yolo26l COCO (person) | 0,50 | 1,00 | 1,00 | 1,00 |
| MODEL5 (people) | 0,50 | 0,73 | 0,74 | 0,74 |
| LudzieiNamioty (people) | 0,50 | 0,80 | 0,70 | 0,75 |

Ramki GT pochodzą w większości z yolo26l, więc jego dopasowanie IoU jest z założenia dobre.
Detekcję uznawano jednak za trafioną także wtedy, gdy jej środek leży w ramce GT, dlatego wpływ
kształtu ramek na P/R pozostałych modeli jest niewielki. Modele z klasą people mylą z
człowiekiem białą torbę na pomoście i fragmenty barierki na niskich zdjęciach.

## Wyniki

Warianty: powierzchnia × punkt piksela × georeferencja (`experiments/most.yaml`,
`scripts/most_analysis.py`). W tabeli „błąd” to odległość pozycji zagregowanej (wszystkie 47
widoków) od GT. Rozrzut to RMS odległości widoków od tej pozycji.

| powierzchnia | georeferencja | błąd vs GT surowy [m] | vs GT skoryg. [m] | vs telefon [m] | rozrzut [m] | wzdłuż promienia, śr. [m] |
|---|---|---|---|---|---|---|
| NMT | GPS drona | 4,21 | 5,10 | 4,32 | 5,16 | +3,68 |
| NMPT | GPS drona | 4,99 | 5,87 | 5,35 | 3,89 | +2,18 |
| DSM ODM | GPS drona | 4,35 | 5,24 | 4,73 | 0,42 | −1,46 |
| NMT | 7p do NMPT | 1,29 | 2,08 | 1,71 | 4,11 | +3,70 |
| **NMPT** | **7p do NMPT** | **1,39** | 2,27 | 2,38 | **0,34** | −0,52 |
| DSM ODM | 7p do NMPT | 1,35 | 2,24 | 2,36 | 0,44 | −0,65 |

Piksel ręczny, punkt „stopy”. Tryb auto dał we wszystkich wariantach to samo co 7p.

| piksel (NMPT, auto = 7p) | punkt | błąd vs GT surowy [m] | rozrzut [m] |
|---|---|---|---|
| ręczny | stopy | 1,39 | 0,34 |
| ręczny | środek sylwetki | 1,32 | 0,78 |
| yolo26l | stopy (dół ramki) | 1,40 | 0,57 |
| MODEL5 | stopy (dół ramki) | 1,43 | 1,47 |
| yolo26l, przebieg z GUI (próg 0,5) | stopy | 1,41 | 0,32 |

![Błąd a kąt padania](weryfikacja_most/error_vs_incidence.png)

**H1: NMT przenosi pomost na dno doliny.** Promień przez stopy człowieka przechodzi przez
pomost i trafia w NMT dalej od kamery, o (H_pomostu + h_punktu) · tan(kąt padania).
- Średnie przesunięcie wzdłuż promienia na NMT wynosi +3,7 m, na NMPT −0,5 m.
- Regresja przesunięcia wzdłuż względem przewidywanego (7p, stopy, n = 47): nachylenie 0,78,
  r = 0,53. Mniej niż 1, prawdopodobnie dlatego, że na części zdjęć promień trafia w skarpę
  brzegu lub żwir, wyższe niż dno koryta.
- Rozrzut na NMT (4,1 m) jest o rząd większy niż na NMPT (0,34 m).
- Mediana błędu per zdjęcie: 4,5 m (NMT) wobec 2,3 m (NMPT).
- Pozycja zagregowana z NMT jest przypadkowo bliska GT (1,29 m), bo przesunięcia z widoków z
  różnych stron się znoszą. Przy locie z jednej strony tak nie będzie.

![H1](weryfikacja_most/h1_along_vs_pred.png)
![Profil promienia](weryfikacja_most/ray_profile_1_SING0450.png)

**H2: punkt środka sylwetki na powierzchni z pomostem przesuwa się o h · tan(kąt).** Promień
przez środek (ok. 0,9 m nad stopami) trafia w pomost za człowiekiem.
- NMPT, 7p: różnica środek − stopy wzdłuż promienia wynosi średnio +1,50 m wobec
  przewidywanych +0,95 m (r = 0,35). Rozrzut rośnie z 0,34 do 0,78 m.
- DSM ODM: różnica tylko +0,32 m (r ≈ 0). Człowiek stał nieruchomo, więc najpewniej jest
  zrekonstruowany w DSM i promień przez środek sylwetki trafia w niego samego.
- Dla obiektów stojących właściwym punktem jest dół ramki.

**Georeferencja.** Przejście z GPS drona na 7p zmniejsza błąd z 4,2–5,0 m do 1,3–1,4 m i
usuwa pochylenie modelu (8,6°). Po 7p pozostaje błąd wspólny dla wszystkich powierzchni i
pikseli: (+0,84; −1,10) m względem GT surowego. Ma on charakter systematyczny (rozrzut
0,3–0,4 m) i mieści się w 1,4σ niepewności GT. Nie da się go jednoznacznie przypisać ani
georeferencji rekonstrukcji, ani punktowi odniesienia.

## Czy tryb automatyczny wybrał najlepszy wariant?

Tak.
- QC wykazało pochylenie 8,6° (> 8°, deformacja), więc tryb auto wybrał wyrównanie 7p bez
  porównywania wariantów. Daje to 3–4-krotnie mniejszy błąd niż georeferencja GPS drona.
- Domyślna powierzchnia (NMPT, wybierana automatycznie, gdy są arkusze) ma najmniejszy
  rozrzut obok DSM ODM.
- Między powierzchniami NMPT, DSM ODM i NMT przy 7p różnice błędu wobec GT (≤ 0,1 m) są
  znacznie mniejsze niż niepewność GT (1 m), więc rozstrzyga rozrzut, a ten wskazuje NMPT
  lub DSM ODM.
- Kryterium porównawcze trybu auto (rozrzut obiektów statycznych) też wybrałoby 7p:
  0,34 m wobec 3,89 m.
- Przebieg z GUI (ustawienia domyślne, detektor yolo26l): 1 obiekt z 47 widoków, 1,41 m od
  GT, rozrzut 0,32 m.

## Wnioski

1. Z pikselem stóp, powierzchnią NMPT i wyrównaniem 7p położenie człowieka wyznaczono z
   błędem 1,4 m względem ortofotomapy GUGiK i rozrzutem 0,34 m między 47 widokami. Błąd jest
   porównywalny z niepewnością samego odniesienia (1,0 m).
2. Najważniejszym czynnikiem jest georeferencja rekonstrukcji. Przy samym GPS drona
   (krótka baza 63 m, σ GPS ok. 3 m) błąd wynosi 4–5 m niezależnie od powierzchni.
3. Druga w kolejności jest powierzchnia ray castingu. NMT dla obiektu na konstrukcji
   wyniesionej daje przesunięcie zgodne z H · tan(kąt padania), a NMPT i DSM ODM je usuwają.
4. Wybór punktu w ramce (dół zamiast środka) ma znaczenie na powierzchniach z konstrukcjami
   (H2).
5. Wyrównanie 7p, kalibracja wysokości od punktu startu na obiekcie (NMPT) i reguła trybu
   automatycznego działają na danych niezależnych od tych, na których je rozwijano.

## Ograniczenia

- Jeden obiekt i jedno miejsce. Wynik bezwzględny jest ograniczony niepewnością GT
  (ortofotomapa i przesunięcie pomostu); punktu nie mierzono GNSS RTK.
- Korekta przesunięcia pomostu z budynków nie została potwierdzona na samym pomoście, więc
  podano obie wersje GT.
- Na wszystkich punktach NMAD DSM ODM − NMPT po 7p wynosi 3,98 m. Dominuje w tym roślinność
  (NMPT z kwietnia, lot w listopadzie bez liści, zalesiona dolina) i lustro wody, którego nie
  odtwarza ani DSM, ani NMPT. Dlatego kształt ocenia się teraz tylko na powierzchniach
  stabilnych: drogach BDOT10k, budynkach EGiB i gruncie z klasyfikacji ODM, bez wód
  (`geodetect/stable.py`). Wtedy NMAD wynosi 0,60 m po 7p, a ocena kształtu zmienia się
  z „zły” na „OK”.
- Pochylenie modelu (8,6°), od którego zależy reguła trybu auto, nadal liczone jest na
  wszystkich punktach. Na samych powierzchniach stabilnych wynosi ok. 1,9°, więc część
  pochylenia może wynikać z roślinności i wody. Tryb auto i tak wybrałby 7p, bo kryterium
  rozrzutu daje 0,34 m wobec 3,89 m.

Pliki wynikowe (lokalne, poza repozytorium): `output/most/{qc,reference,labels,analysis}/`.
Rysunki referencyjne: `docs/weryfikacja_most/`; rysunki do pracy: `docs/praca/rysunki/`
(`scripts/most_figures.py`).
