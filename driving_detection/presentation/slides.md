---
theme: default
title: Detekcja znaków drogowych i sygnalizatorów
author: Filip Pawlowicz
colorSchema: light
aspectRatio: 16/9
canvasWidth: 980
transition: fade
mdc: true
fonts:
  provider: none
layout: full
class: cover
---

<div class="kicker">Rozpoznawanie wzorców · Laboratorium 2A i 2B</div>

# Detekcja znaków drogowych i sygnalizatorów

<p class="subtitle">Od metod klasycznych do YOLO: lokalizacja obiektów i kolor światła na zdjęciach z BDD100K</p>

<img src="/img/cover.jpg">

<p class="author">Filip Pawlowicz</p>

---

<div class="kicker">Dane</div>

# Zbiór BDD100K

<div class="body">
<div class="cols" style="grid-template-columns: 1.75fr 1fr">
<div class="grid2">
<figure><img src="/img/cond_day.jpg"><figcaption>Dzień</figcaption></figure>
<figure><img src="/img/cond_night.jpg"><figcaption>Noc</figcaption></figure>
<figure><img src="/img/cond_rain.jpg"><figcaption>Deszcz</figcaption></figure>
<figure><img src="/img/cond_snow.jpg"><figcaption>Śnieg</figcaption></figure>
</div>
<div class="stack">
<div class="card">

- zdjęcia z kamery samochodu, 1280×720
- 70 000 obrazów train i 10 000 val z adnotacjami (kopia z Kaggle)
- adnotacje JSON: ramki, kolor światła, pogoda, scena, pora dnia

</div>
<div class="card">
<h3>Zadanie: wykryć 5 klas</h3>
<div class="classes">
<span><i style="background:#0050ff"></i>traffic_sign</span>
<span><i style="background:#ff0000"></i>traffic_light_red</span>
<span><i style="background:#ffc800"></i>traffic_light_yellow</span>
<span><i style="background:#00c800"></i>traffic_light_green</span>
<span><i style="background:#969696"></i>traffic_light_unknown</span>
</div>
</div>
</div>
</div>
</div>

---

<div class="kicker">Dane</div>

# Przykładowe obiekty

<div class="body">
<div class="crops">
<div class="classes"><span><i style="background:#ff0000"></i>czerwone</span></div><img src="/img/crops_traffic_light_red.jpg">
<div class="classes"><span><i style="background:#ffc800"></i>żółte</span></div><img src="/img/crops_traffic_light_yellow.jpg">
<div class="classes"><span><i style="background:#00c800"></i>zielone</span></div><img src="/img/crops_traffic_light_green.jpg">
<div class="classes"><span><i style="background:#969696"></i>unknown</span></div><img src="/img/crops_traffic_light_unknown.jpg">
<div class="classes"><span><i style="background:#0050ff"></i>znaki</span></div><img src="/img/crops_traffic_sign.jpg">
</div>
<p class="legend">Losowe wycinki ramek z adnotacji. Ramka sygnalizatora obejmuje całą obudowę, a znaki nie mają wspólnego kształtu ani koloru.</p>
</div>

---

<div class="kicker">Dane</div>

# Problemy w zbiorze

<div class="body">
<div class="grid4 equal">
<figure><div class="frame"><img src="/img/tiny_pixels.png" class="pixelated"></div><figcaption><b>Małe obiekty.</b> Około połowa ramek ma poniżej 20 px wysokości (tu światło 11×20).</figcaption></figure>
<figure><div class="frame"><img src="/img/art_unknown.jpg"></div><figcaption><b>Brak koloru.</b> Obudowy widziane z boku: unknown to 50% świateł w dzień i 11% w nocy.</figcaption></figure>
<figure><div class="frame"><img src="/img/art_rain.jpg"></div><figcaption><b>Trudne warunki.</b> Noc, odblaski i krople na szybie.</figcaption></figure>
<figure><div class="frame"><img src="/img/art_duplicate.jpg"></div><figcaption><b>Błędy adnotacji.</b> Ta sama tablica oznaczona dwa razy. Zdarzają się też ramki o boku ≤ 1 px.</figcaption></figure>
</div>
<div class="grid2">
<div class="stat"><div class="value">~2%</div><div class="label">świateł jest żółtych, to bardzo rzadka klasa</div></div>
<div class="stat"><div class="value">11,5%</div><div class="label">obrazów nie zawiera ani znaku, ani sygnalizatora</div></div>
</div>
<p class="legend">Statystyki z części train (62 818 obrazów).</p>
</div>

---

<div class="kicker">Dane</div>

# Transformacja i podział danych

<div class="body">
<div class="cols raw" style="grid-template-columns: 1fr 1fr 0.9fr">
<div>
<h3>① Surowa adnotacja</h3>

```json
{ "name": "0000f77c-6257be58.jpg",
  "labels": [
    { "category": "traffic light",
      "attributes": {
        "trafficLightColor": "green" },
      "box2d": { "x1": 1125.90, ... } },
    { "category": "car", ... },
    { "category": "lane", ... } ] }
```

</div>
<div>
<h3>② Próbka po przetworzeniu</h3>

```python
"0000f77c-6257be58.jpg": {
  "path": .../train/images/...,
  # xyxy, float32, (N, 4)
  "boxes": [[1125.9, 133.2,
             1157.0, 210.9], ...],
  "labels": [3, 3, 0, 0, 0],
  "attributes": {...} }
```

</div>
<figure><h3>③ Ta sama klatka</h3><img src="/img/json_frame.jpg"></figure>
</div>
<div class="card">

- zostają tylko znaki i sygnalizatory; kolor `red / yellow / green` daje klasy 1–3, `none` klasę **unknown** (4), a znak klasę 0
- plik train (1,45 GB) czytany jest strumieniowo, wynik trafia do cache; obrazy nie są skalowane

</div>
<div class="flow">
<div class="box sign"><b>train: 1000 obrazów</b>losowane z 90% grup nazw ze zbioru train</div>
<div class="box sign"><b>dev: 500 obrazów</b>z pozostałych 10% grup (wspólny prefiks nazwy), dobór parametrów</div>
<div class="box light"><b>test: 1000 obrazów</b>z oficjalnego val, bo test BDD100K nie ma etykiet</div>
</div>
</div>

---

<div class="kicker">Metody klasyczne · pipeline</div>

# Propozycje ramek → cechy → SVM

<div class="body">
<div class="flow">
<div class="box"><b>klatka</b>bez dolnych 15% (deska rozdzielcza)</div>
<div class="arrow">→</div>
<div class="branches">
<div class="box sign"><b>Znaki</b>krawędzie Canny → kontury</div>
<div class="box light"><b>Światła</b>plamy HSV → kotwice k-means</div>
</div>
<div class="arrow">→</div>
<div class="box"><b>cechy</b>HOG + histogram HSV + geometria</div>
<div class="arrow">→</div>
<div class="box"><b>liniowy SVM</b>ocena każdej ramki</div>
<div class="arrow">→</div>
<div class="box"><b>NMS + próg</b>bez duplikatów</div>
<div class="arrow">→</div>
<div class="box"><b>wynik</b>ramki i kolor światła</div>
</div>
<table>
<thead><tr><th>krok</th><th>detektor znaków</th><th>detektor sygnalizatorów</th></tr></thead>
<tbody>
<tr><td><b>1. propozycje ramek</b></td><td>Canny, dylatacja, prostokąt każdego konturu, filtry rozmiaru</td><td>progi HSV, domknięcie, spójne składowe, 8 kotwic na plamę</td></tr>
<tr><td><b>2. cechy ramki</b></td><td>HOG 32×32, histogram HSV, geometria: <b>375</b></td><td>HOG 16×32, histogram HSV, geometria, kolor i kotwica: <b>818</b></td></tr>
<tr><td><b>3. klasyfikacja</b></td><td>LinearSVC: znak / nie znak</td><td>osobny LinearSVC: światło / nie światło</td></tr>
<tr><td><b>4. wynik</b></td><td>NMS, próg 0,25</td><td>NMS, próg 0,50; kolor = kolor plamy</td></tr>
</tbody>
</table>
<div class="note">Dwa sposoby na propozycje, bo znaki nie mają wspólnego koloru (zostaje kształt), a lampy świecą (zostaje kolor i jasność). Bez sieci neuronowych: OpenCV, numpy i scikit-learn.</div>
</div>

---

<div class="kicker">Metody klasyczne · znaki · propozycje</div>

# Krawędzie Canny i kontury

<div class="body">
<div class="cols" style="grid-template-columns: 540px 1fr">
<div class="grid2">
<figure><img src="/img/sign_1_input.jpg"><figcaption><b>1.</b> Wycinek klatki</figcaption></figure>
<figure><img src="/img/sign_3_canny.png"><figcaption><b>2.</b> Krawędzie Canny (60 / 150), potem dylatacja 2×2</figcaption></figure>
<figure><img src="/img/sign_5_contours.jpg"><figcaption><b>3.</b> Prostokąt każdego konturu (2 208 w klatce)</figcaption></figure>
<figure><img src="/img/sign_6_filtered.jpg"><figcaption><b>4.</b> Po filtrach: 742 kandydatów; zielone pasują do adnotacji (niebieskie)</figcaption></figure>
</div>
<div class="card">
<h3>Filtry prostokątów</h3>

- szerokość ≥ 6 px, wysokość 6–200 px
- proporcje w/h od 0,3 do 6
- środek w górnych 70% kadru
- każda ramka dodana też w wersji powiększonej ×1,15, bo kontur często obejmuje tylko wnętrze znaku
- na dev średnio **811 kandydatów** na obraz, trafiają **36,9%** znaków

</div>
</div>
</div>

---

<div class="kicker">Metody klasyczne · sygnalizatory · propozycje</div>

# Plamy świecących lamp w HSV

<div class="body">
<div class="grid4">
<figure><img src="/img/light_1_input.png"><figcaption><b>1.</b> Wycinek klatki, obraz zamieniany na HSV</figcaption></figure>
<figure><img src="/img/light_5_lit.png"><figcaption><b>2.</b> Piksele nasycone i jasne: S ≥ 90, V ≥ 140</figcaption></figure>
<figure><img src="/img/c_light_mask.png"><figcaption><b>3.</b> Maska każdego koloru po domknięciu 5×5</figcaption></figure>
<figure><img src="/img/c_light_blobs.jpg"><figcaption><b>4.</b> Spójne składowe, czyli plamy</figcaption></figure>
</div>
<div class="grid2">
<table>
<thead><tr><th>kolor</th><th>zakres H (OpenCV, 0–179)</th></tr></thead>
<tbody>
<tr><td>czerwony</td><td>0–10 oraz 165–179</td></tr>
<tr><td>żółty</td><td>11–32</td></tr>
<tr><td>zielony</td><td>40–100</td></tr>
</tbody>
</table>
<div class="card">

- plama zostaje, gdy ma pole 4–2500 px i proporcje w/h od 0,4 do 2,5
- kolor maski, z której pochodzi plama, jest **przewidywanym kolorem światła**
- zgaszone i odwrócone sygnalizatory nie dają plamy, więc nie ma dla nich kandydata

</div>
</div>
</div>

---

<div class="kicker">Metody klasyczne · sygnalizatory · propozycje</div>

# Kotwice k-means: od lampy do obudowy

<div class="body">
<img src="/img/c_anchors.svg" style="width: 80%; margin: 0 auto">
<p class="legend"><span><i style="background:#d100d1"></i>plama (lampa)</span><span><i style="background:#2a78d6"></i>ramka kotwicy</span>pod spodem: szerokość × wysokość ramki w rozmiarach plamy</p>
<div class="cols" style="grid-template-columns: 1fr 100px 100px">
<div class="card">

- adnotacja obejmuje całą obudowę, a plama tylko lampę (tu IoU samej plamy = 0,12)
- **uczenie:** dla każdego światła z train bierzemy największą plamę w jego ramce i liczymy 4 liczby: przesunięcie środka (dx, dy) w rozmiarach plamy oraz log stosunku szerokości i wysokości
- **k-means, k = 8** na tych czwórkach: środki klastrów to kotwice
- **predykcja:** każda plama × 8 kotwic; na dev 265 kandydatów na obraz, trafiają **44,1%** świateł

</div>
<figure><img src="/img/anchor_all.jpg"><figcaption>8 kandydatów</figcaption></figure>
<figure><img src="/img/anchor_best.jpg"><figcaption>najlepszy: IoU 0,78</figcaption></figure>
</div>
</div>

---

<div class="kicker">Metody klasyczne · ekstrakcja cech</div>

# HOG: kształt z kierunków krawędzi

<div class="body">
<div class="features">
<figure><img src="/img/feat_1_crop.png" class="pixelated"><figcaption><b>1.</b> ramka</figcaption></figure>
<figure><img src="/img/c_hog_gray.png" class="pixelated"><figcaption><b>2.</b> szarość 16×32</figcaption></figure>
<figure><img src="/img/c_hog_grad.png" class="pixelated"><figcaption><b>3.</b> siła gradientu</figcaption></figure>
<figure><img src="/img/c_hog_cells.png" class="pixelated"><figcaption><b>4.</b> komórki i blok</figcaption></figure>
<figure><img src="/img/c_hog_bins.svg"><figcaption><b>5.</b> histogram różowej komórki</figcaption></figure>
<figure><img src="/img/feat_4_hog.svg"><figcaption><b>6.</b> wszystkie komórki</figcaption></figure>
</div>
<div class="grid4" style="align-items: stretch">
<div class="card"><h3>Skalowanie</h3>Każda ramka w skali szarości do stałego rozmiaru: znaki 32×32, światła 16×32.</div>
<div class="card"><h3>Gradienty</h3>Różnice sąsiednich pikseli g<sub>x</sub>, g<sub>y</sub>. Z nich siła i kierunek od 0° do 180°.</div>
<div class="card"><h3>Komórki</h3>8×8 px (znaki) lub 4×4 px (światła). W każdej histogram 9 kierunków ważony siłą.</div>
<div class="card"><h3>Bloki</h3>2×2 komórki (żółty), krok 1 komórka, normalizacja L2, więc cecha mało zależy od oświetlenia.</div>
</div>
<table style="width: 70%; margin: 0 auto">
<thead><tr><th>detektor</th><th>siatka komórek</th><th>bloki</th><th class="num">liczba cech HOG (bloki × 4 komórki × 9)</th></tr></thead>
<tbody>
<tr><td>znaki</td><td>4×4</td><td>3×3 = 9</td><td class="num"><b>324</b></td></tr>
<tr><td>światła</td><td>4×8</td><td>3×7 = 21</td><td class="num"><b>756</b></td></tr>
</tbody>
</table>
</div>

---

<div class="kicker">Metody klasyczne · ekstrakcja cech</div>

# Kolor, geometria i gotowy wektor

<div class="body">
<div class="cols" style="grid-template-columns: 340px 1fr">
<figure><img src="/img/feat_5_hist.svg"><figcaption>Histogram odcienia tej samej ramki (suma po S i V)</figcaption></figure>
<div class="stack">
<div class="card"><h3>Histogram HSV: 48 cech</h3>Łatka w HSV, wspólny histogram 12 (H) × 2 (S) × 2 (V), podzielony przez sumę. Opisuje kolor i jasność, których HOG nie widzi.</div>
<div class="card"><h3>Geometria: 3 cechy</h3>log szerokości, log wysokości i wysokość środka ramki w kadrze (y / 720). Znaki i światła rzadko leżą nisko.</div>
<div class="card"><h3>Tylko światła: 11 cech</h3>Kolor plamy (one-hot, 3) i numer kotwicy (one-hot, 8).</div>
</div>
</div>
<div class="vectors">
<b>znaki: 375</b>
<div class="vector"><span class="v-hog" style="flex: 5">HOG 324</span><span class="v-hsv" style="flex: 2">HSV 48</span><span class="v-geo" style="flex: 1.2">geom. 3</span><span class="v-none" style="flex: 2.4"></span></div>
<b>światła: 818</b>
<div class="vector"><span class="v-hog" style="flex: 5">HOG 756</span><span class="v-hsv" style="flex: 2">HSV 48</span><span class="v-geo" style="flex: 1.2">geom. 3</span><span class="v-extra" style="flex: 1.2">kolor 3</span><span class="v-extra" style="flex: 1.2">kotwica 8</span></div>
</div>
<p class="legend">Przed SVM każda cecha jest standaryzowana (średnia 0, odchylenie 1) według danych treningowych.</p>
</div>

---

<div class="kicker">Metody klasyczne · klasyfikacja</div>

# Liniowy SVM: uczenie i predykcja

<div class="body">
<h3 class="flow-title">Uczenie (1000 obrazów train, osobno dla znaków i świateł)</h3>
<div class="flow">
<div class="box"><b>kandydaci</b>etap 1 na każdym obrazie</div>
<div class="arrow">→</div>
<div class="box"><b>etykiety z IoU</b>≥ 0,5 pozytyw, &lt; 0,3 negatyw, reszta pomijana</div>
<div class="arrow">→</div>
<div class="box"><b>runda 0</b>wszystkie pozytywy i 40 losowych negatywów z obrazu</div>
<div class="arrow">→</div>
<div class="box"><b>hard negative mining ×2</b>+30 najwyżej ocenionych negatywów z obrazu, uczenie od nowa</div>
<div class="arrow">→</div>
<div class="box sign"><b>model</b>StandardScaler + LinearSVC, C = 0,001, zbalansowane wagi</div>
</div>
<h3 class="flow-title">Predykcja</h3>
<div class="flow">
<div class="box"><b>kandydaci</b>wektor cech</div>
<div class="arrow">→</div>
<div class="box"><b>wynik SVM</b>odległość od hiperpłaszczyzny, odrzucane &lt; −1</div>
<div class="arrow">→</div>
<div class="box"><b>NMS</b>z nakładających się ramek (IoU &gt; 0,3) zostaje najlepsza</div>
<div class="arrow">→</div>
<div class="box sign"><b>próg</b>najlepsze F1 na dev (od −1 do 2 co 0,25)</div>
</div>
<table style="width: 82%; margin: 0 auto">
<thead><tr><th>detektor (dev)</th><th class="num">kandydatów na obraz</th><th class="num">recall propozycji</th><th class="num">próg</th><th class="num">F1</th></tr></thead>
<tbody>
<tr><td>znaki</td><td class="num">811</td><td class="num">36,9%</td><td class="num">0,25</td><td class="num">10,2%</td></tr>
<tr><td>światła</td><td class="num">265</td><td class="num">44,1%</td><td class="num">0,50</td><td class="num">18,0%</td></tr>
</tbody>
</table>
<p class="legend">Recall propozycji to górna granica recall całego detektora: SVM nie znajdzie ramki, której nie dostał.</p>
</div>

---

<div class="kicker">Metody klasyczne · wyniki</div>

# Zbiór testowy: 1000 obrazów, IoU ≥ 0,5

<div class="body">
<div class="grid2" style="width: 94%; margin: 0 auto">
<figure><img src="/img/result_night.jpg"><figcaption>Noc: TP 4 · FP 11 · FN 4</figcaption></figure>
<figure><img src="/img/result_day.jpg"><figcaption>Dzień: TP 0 · FP 17 · FN 9</figcaption></figure>
</div>
<p class="legend"><span><i style="background:#00dc00"></i>trafienie (TP)</span><span><i style="background:#ff1e1e"></i>fałszywy alarm (FP)</span><span><i style="background:#ffffff"></i>pominięty obiekt (FN)</span></p>
<div class="cols" style="grid-template-columns: 1fr 1fr">
<div>
<table>
<thead><tr><th>klasa</th><th class="num">precision</th><th class="num">recall</th><th class="num">F1</th></tr></thead>
<tbody>
<tr><td>traffic_sign</td><td class="num">8,4%</td><td class="num">11,9%</td><td class="num"><b>9,9%</b></td></tr>
<tr><td>traffic_light</td><td class="num">18,2%</td><td class="num">17,1%</td><td class="num"><b>17,6%</b></td></tr>
</tbody>
</table>
<p><b>Kolor: 95,0%</b> na 441 trafionych światłach (83% z nich to zielone). Detektor świateł: 22,4 fps na CPU.</p>
</div>
<div class="note">

- etap 1 daje kandydata tylko dla 37% znaków i 44% świateł (dev)
- fałszywe alarmy znaków: tylne lampy, okna, odblaski, krople na szybie
- fałszywe alarmy świateł: prawdziwe lampy ze złą ramką, latarnie, tylne światła
- kolor unknown nie występuje, bo plamy mają tylko 3 kolory

</div>
</div>
</div>

---

<div class="kicker">Gotowy YOLO</div>

# YOLO26n wytrenowany na COCO

<div class="body">
<div class="grid2" style="width: 92%; margin: 0 auto">
<figure><img src="/img/y_coco_stop.jpg"><figcaption>Wykryty znak STOP i światła. Pozostałe znaki pominięte.</figcaption></figure>
<figure><img src="/img/y_coco_wrong.jpg"><figcaption>„Stop sign” na tablicy o robotach drogowych, czyli błąd.</figcaption></figure>
</div>
<p class="legend"><span><i style="background:#0050ff"></i>znaki z adnotacji</span><span><i style="background:#00ffff"></i>YOLO: stop sign</span><span><i style="background:#ff00ff"></i>YOLO: traffic light</span></p>
<div class="note">

- **dlaczego nie wszystkie znaki:** COCO ma 80 klas, a jedynym znakiem drogowym jest `stop sign`; dla ograniczeń prędkości, ostrzeżeń czy tablic model nie ma wyjścia
- `traffic light` to jedna klasa bez koloru, więc kolor trzeba rozpoznać osobno
- wejście 1280 px zamiast domyślnych 640, żeby nie zmniejszać małych świateł

</div>
</div>

---

<div class="kicker">Hybryda</div>

# YOLO znajduje światło, klasyczna metoda kolor

<div class="body">
<div class="flow">
<div class="box"><b>klatka</b>1280×720</div>
<div class="arrow">→</div>
<div class="box light"><b>YOLO26n (COCO)</b>tylko traffic light, wejście 1280 px</div>
<div class="arrow">→</div>
<div class="box"><b>próg 0,10</b>najlepsze F1 na dev (35,7%)</div>
<div class="arrow">→</div>
<div class="box"><b>wycinek</b>obszar wykrytej ramki</div>
<div class="arrow">→</div>
<div class="box light"><b>kolor</b>red / yellow / green / unknown</div>
</div>
<div class="cols" style="grid-template-columns: 1.2fr 1fr">
<table>
<thead><tr><th>kolor</th><th class="num">train (z adnotacji)</th><th class="num">dev (od YOLO)</th><th class="num">test (od YOLO)</th></tr></thead>
<tbody>
<tr><td>red</td><td class="num">565</td><td class="num">137</td><td class="num">204</td></tr>
<tr><td>yellow</td><td class="num">55</td><td class="num">14</td><td class="num">25</td></tr>
<tr><td>green</td><td class="num">1097</td><td class="num">162</td><td class="num">404</td></tr>
<tr><td>unknown</td><td class="num">741</td><td class="num">133</td><td class="num">264</td></tr>
<tr class="best"><td>razem</td><td class="num">2458</td><td class="num">446</td><td class="num">897</td></tr>
</tbody>
</table>
<div class="card">

- detektor nie jest douczany, uczy się tylko klasyfikator koloru
- klasyfikator uczony na światłach wyciętych z adnotacji train
- dev i test to światła, które YOLO faktycznie znalazł (IoU ≥ 0,5), więc ocena odpowiada działaniu hybrydy
- znaków hybryda nie wykrywa

</div>
</div>
</div>

---

<div class="kicker">Hybryda · kolor</div>

# Cechy koloru i dwa klasyfikatory

<div class="body">
<div class="grid2">
<div class="card stack">
<h3>Reguła HSV (bez uczenia)</h3>
<div class="pair">
<figure><img src="/img/y_color_crop.png"><figcaption>wycinek</figcaption></figure>
<figure><img src="/img/y_color_mask.png"><figcaption>świecące piksele</figcaption></figure>
</div>

- cechy: **3 liczby**, udział świecących pikseli (S ≥ 90, V ≥ 140) o odcieniu czerwonym, żółtym, zielonym
- wygrywa największy udział; poniżej **3%** (próg z dev) wynik to unknown

</div>
<div class="card stack">
<h3>Random Forest na histogramie</h3>
<img src="/img/y_color_hist.svg" style="width: 80%; margin: 0 auto">

- cechy: wycinek do 16×32, histogram HSV **12×3×3 = 108**, suma równa 1
- 300 drzew, min. 10 próbek w liściu, zbalansowane wagi klas (żółtych jest mało)

</div>
</div>
<table style="width: 80%; margin: 0 auto">
<thead><tr><th>metoda</th><th class="num">dev: trafność</th><th class="num">dev: macro-F1</th><th class="num">test: trafność</th><th class="num">test: macro-F1</th></tr></thead>
<tbody>
<tr><td>reguła HSV</td><td class="num">69,5%</td><td class="num">60,2%</td><td class="num">68,1%</td><td class="num">58,8%</td></tr>
<tr class="best"><td>Random Forest (wybrany na dev)</td><td class="num">83,2%</td><td class="num">69,8%</td><td class="num">85,2%</td><td class="num">71,5%</td></tr>
</tbody>
</table>
</div>

---

<div class="kicker">Fine-tuning</div>

# YOLO26n douczony na 5 klasach

<div class="body">
<div class="cols" style="grid-template-columns: 1fr 1.15fr; align-items: start">
<div class="stack">
<div>
<h3>Adnotacja w formacie YOLO</h3>

```text
# klasa  cx cy w h (ułamki rozmiaru obrazu)
3 0.891758 0.238958 0.024297 0.107917
```

</div>
<table class="compact">
<thead><tr><th>ramki</th><th class="num">train</th><th class="num">dev</th><th class="num">test</th></tr></thead>
<tbody>
<tr><td>sign</td><td class="num">3436</td><td class="num">1715</td><td class="num">3515</td></tr>
<tr><td>light red</td><td class="num">565</td><td class="num">340</td><td class="num">569</td></tr>
<tr><td>light yellow</td><td class="num"><b>55</b></td><td class="num"><b>20</b></td><td class="num"><b>57</b></td></tr>
<tr><td>light green</td><td class="num">1097</td><td class="num">509</td><td class="num">1139</td></tr>
<tr><td>light unknown</td><td class="num">741</td><td class="num">410</td><td class="num">813</td></tr>
</tbody>
</table>
<div class="card">Te same 1000 / 500 / 1000 obrazów co w 2A. Ramki poniżej 2 px są pomijane, a obrazy bez obiektów zostają jako tło.</div>
</div>
<div>
<h3>Konfiguracja (start: wagi COCO, nowa głowica)</h3>
<table class="compact">
<thead><tr><th>ustawienie</th><th>wartość</th><th>dlaczego</th></tr></thead>
<tbody>
<tr><td>imgsz</td><td>1280</td><td>połowa ramek ma poniżej 20 px</td></tr>
<tr><td>epochs / patience</td><td>60 / 15</td><td>wczesne zatrzymanie na dev</td></tr>
<tr><td>batch</td><td>16</td><td></td></tr>
<tr><td>cls_pw</td><td>0,5</td><td>wagi klas, bo żółtych jest mało</td></tr>
<tr><td>hsv_h</td><td>0</td><td>odcień światła to etykieta</td></tr>
<tr><td>scale</td><td>0,3</td><td>mniejsze pomniejszanie obiektów</td></tr>
<tr><td>flipud / fliplr</td><td>0 / 0,5</td><td>odbicie w pionie zamienia lampy</td></tr>
<tr><td>close_mosaic</td><td>10</td><td>ostatnie epoki na całych obrazach</td></tr>
</tbody>
</table>
</div>
</div>
</div>

---

<div class="kicker">Fine-tuning</div>

# Przebieg treningu i walidacja

<div class="body">
<img src="/img/y_chart_training.svg" style="width: 88%; margin: 0 auto">
<div class="cols" style="grid-template-columns: 1.1fr 1fr">
<table class="compact">
<thead><tr><th>klasa (dev)</th><th class="num">precision</th><th class="num">recall</th><th class="num">mAP50</th><th class="num">mAP50-95</th></tr></thead>
<tbody>
<tr><td>sign</td><td class="num">0,692</td><td class="num">0,523</td><td class="num">0,578</td><td class="num">0,281</td></tr>
<tr><td>light red</td><td class="num">0,500</td><td class="num">0,471</td><td class="num">0,428</td><td class="num">0,136</td></tr>
<tr><td>light yellow</td><td class="num">1,000</td><td class="num">0,000</td><td class="num">0,082</td><td class="num">0,029</td></tr>
<tr><td>light green</td><td class="num">0,590</td><td class="num">0,586</td><td class="num">0,553</td><td class="num">0,184</td></tr>
<tr><td>light unknown</td><td class="num">0,466</td><td class="num">0,424</td><td class="num">0,437</td><td class="num">0,184</td></tr>
<tr class="best"><td>wszystkie</td><td class="num">0,650</td><td class="num">0,401</td><td class="num">0,415</td><td class="num">0,163</td></tr>
</tbody>
</table>
<div class="card">

- 42 z 60 epok (wczesne zatrzymanie), najlepsza **27.**, około 9 min na GPU
- strata na train spada, a strata ramek na dev lekko rośnie: model przeucza się na 1000 obrazów
- progi z dev po F1: 0,25 dla znaków i świateł; nakładające się światła różnych kolorów (IoU > 0,6) łączone

</div>
</div>
</div>

---

<div class="kicker">Porównanie</div>

# Trzy podejścia na tym samym teście

<div class="body">
<table>
<thead><tr><th>metoda</th><th class="num">światła P</th><th class="num">R</th><th class="num">F1</th><th class="num">znaki P</th><th class="num">R</th><th class="num">F1</th><th class="num">fps</th><th>sprzęt</th></tr></thead>
<tbody>
<tr><td>Lab 2A</td><td class="num">18,2%</td><td class="num">17,1%</td><td class="num">17,6%</td><td class="num">8,4%</td><td class="num">11,9%</td><td class="num">9,9%</td><td class="num">22,4</td><td>CPU, tylko światła</td></tr>
<tr><td>Hybryda</td><td class="num">38,4%</td><td class="num">34,7%</td><td class="num">36,5%</td><td class="num">—</td><td class="num">—</td><td class="num">—</td><td class="num">37,1</td><td>GPU + CPU</td></tr>
<tr class="best"><td>Fine-tuned YOLO</td><td class="num">63,4%</td><td class="num">51,6%</td><td class="num">56,9%</td><td class="num">65,8%</td><td class="num">49,5%</td><td class="num">56,5%</td><td class="num">69,6</td><td>GPU (CPU: 16,0)</td></tr>
</tbody>
</table>
<div class="cols" style="grid-template-columns: 430px 1fr">
<img src="/img/y_chart_f1.svg" style="width: 100%">
<div class="note">

- wspólny test (1000 obrazów), IoU ≥ 0,5, progi tylko z dev
- fine-tuning względem 2A: F1 świateł **3,2×** wyższe, znaków **5,7×**
- hybryda podwaja F1 świateł bez uczenia detektora, ale nie wykrywa znaków
- fps: odczyt pliku i przetwarzanie, mierzone na 100 obrazach testowych

</div>
</div>
</div>

---

<div class="kicker">Porównanie</div>

# Kolor poprawnie zlokalizowanych świateł

<div class="body">
<img src="/img/y_chart_confusion.svg" style="width: 92%; margin: 0 auto">
<table style="width: 70%; margin: 0 auto">
<thead><tr><th>metoda</th><th class="num">zlokalizowane</th><th class="num">trafność</th><th class="num">macro-F1</th></tr></thead>
<tbody>
<tr><td>Lab 2A (kolor plamy)</td><td class="num">441</td><td class="num">95,0%</td><td class="num">55,6%</td></tr>
<tr><td>Hybryda (Random Forest)</td><td class="num">896</td><td class="num">85,2%</td><td class="num">71,5%</td></tr>
<tr><td>Fine-tuned YOLO</td><td class="num">1332</td><td class="num">92,3%</td><td class="num">71,2%</td></tr>
</tbody>
</table>
<div class="note" style="width: 82%; margin: 0 auto">Trafności liczone są na różnych zbiorach świateł. Wysoka trafność 2A wynika z tego, że znajduje głównie jasne, zielone lampy. Fine-tuned prawie nie rozpoznaje żółtego (<b>1 z 21</b>) i często oznacza czerwone lub zielone jako unknown.</div>
</div>

---

<div class="kicker">Porównanie</div>

# Przykłady i błędy fine-tuned YOLO

<div class="body">
<div class="cols" style="grid-template-columns: 340px 1fr">
<div class="stack" style="gap: 0.5rem">
<figure><img src="/img/y_result_night.jpg"><figcaption>TP 4 · FP 1 · FN 4 (2A: 4 · 11 · 4)</figcaption></figure>
<figure><img src="/img/y_result_day.jpg"><figcaption>TP 7 · FP 4 · FN 2 (2A: 0 · 17 · 9)</figcaption></figure>
<p class="legend"><span><i style="background:#00dc00"></i>TP</span><span><i style="background:#ff1e1e"></i>FP</span><span><i style="background:#ffffff"></i>FN</span></p>
</div>
<div class="stack">
<div>
<h3>Błędny kolor: 102 z 1332 (prawda → predykcja)</h3>
<div class="errors">
<figure><img src="/img/y_color_0.png"><figcaption>unkn. → czerw.</figcaption></figure>
<figure><img src="/img/y_color_1.png"><figcaption>żółte → czerw.</figcaption></figure>
<figure><img src="/img/y_color_2.png"><figcaption>żółte → czerw.</figcaption></figure>
<figure><img src="/img/y_color_3.png"><figcaption>ziel. → unkn.</figcaption></figure>
<figure><img src="/img/y_color_4.png"><figcaption>żółte → czerw.</figcaption></figure>
<figure><img src="/img/y_color_5.png"><figcaption>żółte → czerw.</figcaption></figure>
</div>
</div>
<div>
<h3>Fałszywe alarmy: 1674, np. świecące punkty nocą</h3>
<div class="errors">
<figure><img src="/img/y_fp_0.png"></figure>
<figure><img src="/img/y_fp_1.png"></figure>
<figure><img src="/img/y_fp_2.png"></figure>
<figure><img src="/img/y_fp_3.png"></figure>
<figure><img src="/img/y_fp_4.png"></figure>
<figure><img src="/img/y_fp_5.png"></figure>
</div>
</div>
<div>
<h3>Pominięte obiekty: 3023, głównie małe</h3>
<div class="errors">
<figure><img src="/img/y_fn_0.png"></figure>
<figure><img src="/img/y_fn_1.png"></figure>
<figure><img src="/img/y_fn_2.png"></figure>
<figure><img src="/img/y_fn_3.png"></figure>
<figure><img src="/img/y_fn_4.png"></figure>
<figure><img src="/img/y_fn_5.png"></figure>
</div>
</div>
</div>
</div>
</div>

---

<div class="kicker">Podsumowanie</div>

# Wnioski

<div class="body">
<div class="grid2 conclusions">
<div class="card"><h3>Detekcja</h3>

- F1 świateł: 17,6% → 36,5% → <b>56,9%</b> (2A, hybryda, fine-tuning)
- F1 znaków: 9,9% → <b>56,5%</b>; model COCO zna tylko znak STOP
- w 2A ogranicza etap propozycji: trafia 37% znaków i 44% świateł

</div>
<div class="card"><h3>Kolor</h3>

- sama trafność myli, bo dominuje zielone; lepiej patrzeć na macro-F1
- Random Forest (71,5%) jest lepszy od reguły HSV (58,8%)
- żółte pozostaje najsłabsze: tylko 55 przykładów w train

</div>
<div class="card"><h3>Szybkość</h3>

- fine-tuned YOLO: 70 fps na GPU, hybryda 37 fps
- na CPU: fine-tuned 16 fps, detektor świateł 2A 22 fps

</div>
<div class="card"><h3>Co dalej</h3>

- więcej obrazów train, bo model przeucza się na 1000
- więcej żółtych świateł
- lepsze wykrywanie małych obiektów, nadal pomijana jest około połowa

</div>
</div>
</div>
