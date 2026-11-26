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

<div class="kicker">Rozpoznawanie wzorców · Laboratorium 2A</div>

# Detekcja znaków drogowych i sygnalizatorów

<p class="subtitle">Metody klasyczne: lokalizacja obiektów i rozpoznanie koloru światła na zdjęciach z BDD100K</p>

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
<div class="cols" style="grid-template-columns: 1fr 1fr 0.9fr">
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

<div class="kicker">Metoda</div>

# Dwa detektory, każdy w dwóch etapach

<div class="body">
<div class="flow">
<div class="box"><b>klatka</b>bez dolnych 15% (deska rozdzielcza)</div>
<div class="arrow">→</div>
<div class="branches">
<div class="box sign"><b>Znaki: propozycje</b>krawędzie Canny → kontury</div>
<div class="box light"><b>Światła: propozycje</b>plamy HSV → kotwice</div>
</div>
<div class="arrow">→</div>
<div class="box"><b>cechy</b>HOG + histogram HSV + geometria</div>
<div class="arrow">→</div>
<div class="box"><b>liniowy SVM</b>ocena każdej ramki</div>
<div class="arrow">→</div>
<div class="box"><b>próg + NMS</b>usunięcie duplikatów</div>
<div class="arrow">→</div>
<div class="box"><b>wynik</b>ramki i kolor światła</div>
</div>
<div>
<h3>Użyte modele</h3>
<table>
<thead><tr><th>model</th><th>zadanie</th><th>ustawienia</th></tr></thead>
<tbody>
<tr><td><b>LinearSVC</b> (osobny dla znaków i świateł)</td><td>czy kandydat jest obiektem</td><td>standaryzacja cech, C = 0,001, zbalansowane wagi klas</td></tr>
<tr><td><b>k-means</b></td><td>kotwice: obudowa względem lampy</td><td>k = 8, ramki ze zbioru train</td></tr>
</tbody>
</table>
</div>
<div class="note">Bez sieci neuronowych. Etap 1 to ręczne reguły (OpenCV), a etap 2 to wspólny kod dla obu detektorów.</div>
</div>

---

<div class="kicker">Metoda · etap 1</div>

# Znaki: propozycje z krawędzi i konturów

<div class="body">
<div class="cols" style="grid-template-columns: 540px 1fr">
<div class="grid2">
<figure><img src="/img/sign_1_input.jpg"><figcaption><b>1.</b> Wycinek klatki</figcaption></figure>
<figure><img src="/img/sign_3_canny.png"><figcaption><b>2.</b> Krawędzie Canny (60 / 150), potem dylatacja 2×2</figcaption></figure>
<figure><img src="/img/sign_5_contours.jpg"><figcaption><b>3.</b> Prostokąt każdego konturu (2 208 w klatce)</figcaption></figure>
<figure><img src="/img/sign_6_filtered.jpg"><figcaption><b>4.</b> Po filtrach: 742 kandydatów; zielone pasują do adnotacji (niebieskie)</figcaption></figure>
</div>
</div>
<div class="card">
<h3>Filtry prostokątów</h3>

- szerokość ≥ 6 px, wysokość 6–200 px
- proporcje w/h od 0,3 do 6
- środek w górnych 70% kadru
- każda ramka dodana też w wersji powiększonej ×1,15, bo kontur często obejmuje tylko wnętrze znaku

</div>
</div>
</div>

---

<div class="kicker">Metoda · etap 1</div>

# Sygnalizatory: od świecącej lampy do obudowy

<div class="body">
<div class="grid4" style="grid-template-columns: 1.333fr 1.333fr 0.733fr 0.733fr">
<figure><img src="/img/light_1_input.png"><figcaption><b>1.</b> Obraz zamieniany na HSV</figcaption></figure>
<figure><img src="/img/light_5_lit.png"><figcaption><b>2.</b> Piksele jasne i nasycone</figcaption></figure>
<figure><img src="/img/anchor_all.jpg"><figcaption><b>3.</b> 8 kotwic na plamę</figcaption></figure>
<figure><img src="/img/anchor_best.jpg"><figcaption><b>4.</b> Najlepsza: IoU 0,78</figcaption></figure>
</div>
<div class="grid2">
<div class="card">
<h3>Plamy koloru</h3>

- S ≥ 90 i V ≥ 140, osobna maska dla każdego koloru
- H: czerwony 0–10 i 165–179, żółty 11–32, zielony 40–100
- domknięcie 5×5, spójne składowe o polu 4–2500 px
- **kolor plamy to przewidywany kolor światła**

</div>
<div class="card">
<h3>Kotwice</h3>

- plama to tylko lampa, a adnotacja obejmuje całą obudowę (sama plama ma tu IoU 0,12)
- k-means na przesunięciu i stosunku rozmiarów ramki do plamy
- każda plama daje 8 kandydatów: 11 plam → 86 w tej klatce

</div>
</div>
</div>

---

<div class="kicker">Metoda · etap 2</div>

# Cechy i klasyfikator SVM

<div class="body">
<div class="features">
<figure><img src="/img/feat_1_crop.png" class="pixelated"><figcaption>wycinek</figcaption></figure>
<figure><img src="/img/feat_2_patch.png" class="pixelated"><figcaption>łatka 16×32</figcaption></figure>
<figure><img src="/img/feat_4_hog.svg"><figcaption>HOG: kształt</figcaption></figure>
<figure><img src="/img/feat_5_hist.svg"><figcaption>histogram HSV 12×2×2: kolor i jasność</figcaption></figure>
</div>
<table>
<thead><tr><th>detektor</th><th>łatka</th><th class="num">HOG</th><th class="num">HSV</th><th class="num">geometria</th><th class="num">kolor i kotwica</th><th class="num">liczba cech</th></tr></thead>
<tbody>
<tr><td>znaki</td><td>32×32</td><td class="num">324</td><td class="num">48</td><td class="num">3</td><td class="num">—</td><td class="num"><b>375</b></td></tr>
<tr><td>światła</td><td>16×32</td><td class="num">756</td><td class="num">48</td><td class="num">3</td><td class="num">11</td><td class="num"><b>818</b></td></tr>
</tbody>
</table>
<div class="grid3">
<div class="card"><h3>Etykiety</h3>IoU ≥ 0,5 to pozytyw, IoU &lt; 0,3 to negatyw (40 losowych na obraz), reszta jest pomijana.</div>
<div class="card"><h3>Hard negative mining</h3>2 rundy: dodajemy 30 najwyżej ocenionych negatywów z obrazu i uczymy SVM od nowa.</div>
<div class="card"><h3>Predykcja</h3>Próg wybrany na dev po F1 (znaki 0,25, światła 0,50), potem NMS z IoU 0,3.</div>
</div>
</div>

---

<div class="kicker">Wyniki</div>

# Zbiór testowy: 1000 obrazów, IoU ≥ 0,5

<div class="body">
<div class="grid2" style="width: 82%; margin: 0 auto">
<figure><img src="/img/result_lights.jpg"><figcaption>Noc: TP 6 · FP 7 · FN 5</figcaption></figure>
<figure><img src="/img/result_car.jpg"><figcaption>Dzień: TP 5 · FP 11 · FN 9</figcaption></figure>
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
<p><b>Kolor: 95,0%</b> na 441 trafionych światłach (83% z nich to zielone). Detektor świateł: 20,4 fps na CPU.</p>
</div>
<div class="note">

- etap 1 daje kandydata tylko dla 37% znaków i 44% świateł (dev)
- częsty błąd: ramka samej lampy zamiast obudowy
- kolor unknown nie jest przewidywany, bo plamy mają tylko 3 kolory

</div>
</div>
</div>
