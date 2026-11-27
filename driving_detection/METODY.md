# Jak działają nasze metody

## Wspólne dla wszystkich

- **Zadanie:** znaleźć znaki drogowe i sygnalizatory (ramki), a dla świateł rozpoznać kolor: red, yellow, green, unknown.
- **Dane (BDD100K):** train 1000 obrazów (nauka), dev 500 (dobór parametrów i progów), test 1000 (oficjalny val, tylko do oceny końcowej).
- **Trudność:** obrazy mają 1280×720, a połowa ramek ma poniżej 20 px wysokości.
- **IoU** = część wspólna dwóch ramek / ich suma. Detekcja jest trafna (TP) przy IoU ≥ 0,5. Fałszywa ramka to FP, a przegapiony obiekt to FN.
- **Metryki:** precision (ile ramek modelu jest trafnych), recall (ile obiektów znaleziono), F1 (ich średnia harmoniczna). Kolor liczymy osobno, tylko dla poprawnie znalezionych świateł.

| metoda | detekcja | kolor | znaki | co trenujemy |
|---|---|---|---|---|
| 2A klasyczna | reguły + HOG/SVM | kolor plamy HSV | tak | k-means, 2× SVM |
| hybryda | YOLO26n z COCO | Random Forest | nie | Random Forest |
| fine-tuning | YOLO26n dotrenowany | ten sam model | tak | YOLO |

---

## 1. Metoda klasyczna (`model.ipynb`)

Dwa detektory (znaków i świateł) o tym samym schemacie:

```
obraz → odcięcie dolnych 15% → propozycje ramek → cechy → SVM → próg → NMS
```

### 1.1 Propozycje ramek dla znaków

1. Obraz szary → **Canny** (progi 60 i 150), czyli wykrycie krawędzi.
2. **Dylatacja** pogrubia krawędzie i zamyka przerwy.
3. **Kontury** i prostokąt opisany na każdym z nich.
4. Filtry: min. 6×6 px, wysokość do 200 px, w/h od 0,3 do 6, środek w górnych 70% obrazu.
5. Każda ramka dodatkowo w wersji powiększonej 1,15 razy.

Ok. 811 propozycji na obraz.

### 1.2 Propozycje ramek dla świateł

1. Obraz w **HSV**. Piksel „świeci”, gdy S ≥ 90 i V ≥ 140.
2. Maski odcieni: czerwony 0–10 i 165–179, żółty 11–32, zielony 40–100.
3. **Domknięcie** 5×5 wypełnia biały środek lampy.
4. **Plamy** (spójne obszary) o polu 4–2500 px i w/h od 0,4 do 2,5.
5. Plama to sama lampa, a potrzebna jest cała obudowa, więc do każdej plamy przykładamy **8 kotwic**.

**Kotwice (k-means).** Dla świateł z train zapisujemy 4 liczby: przesunięcie środka ramki względem plamy (`dx`, `dy`, w rozmiarach plamy) oraz logarytm stosunku szerokości i wysokości ramki do plamy. K-means grupuje te czwórki w 8 skupień, a ich środki to kotwice. Dzięki temu powstają m.in. ramki rozciągnięte w dół (lampa u góry) i w górę (lampa na dole).

Ok. 265 propozycji na obraz.

### 1.3 Cechy

Każda ramka jest skalowana do stałego rozmiaru i zamieniana na wektor:

| część | opis | znaki | światła |
|---|---|---|---|
| HOG | kształt: kierunki krawędzi | 324 | 756 |
| histogram HSV 12×2×2 | kolor i jasność | 48 | 48 |
| geometria | log w, log h, pozycja y | 3 | 3 |
| kolor plamy | one-hot, 3 kolory | brak | 3 |
| numer kotwicy | one-hot, 8 kotwic | brak | 8 |
| **razem** | | **375** | **818** |

**HOG:** gradient w każdym pikselu → w komórkach histogram 9 kierunków (0–180°) ważony siłą → bloki 2×2 komórki z krokiem 1, normalizowane → sklejenie.

- znaki: wycinek 32×32, komórki 8×8, bloki 3×3 → 9 × 36 = 324,
- światła: wycinek 16×32, komórki 4×4, bloki 3×7 → 21 × 36 = 756.

### 1.4 Klasyfikator: liniowy SVM

- Odpowiada na pytanie „obiekt czy nie”. Wynik to ważona suma standaryzowanych cech (`C=0.001`, wagi klas „balanced”).
- Trening: IoU ≥ 0,5 to **pozytyw**, IoU < 0,3 to **negatyw** (40 losowych na obraz), przypadki pomiędzy pomijamy.
- **Hard negative mining**, 2 rundy: dodajemy po 30 najbardziej mylących negatywów z obrazu i uczymy od nowa.
- Próg wyniku wybrany na dev po F1: znaki 0,25, światła 0,5.
- **NMS** (IoU 0,3): z nakładających się ramek zostaje ta z najwyższym wynikiem.

Kolor światła to kolor plamy, z której powstała ramka. Metoda **nigdy nie zwraca unknown**.

### 1.5 Ograniczenia

- Propozycje pokrywają tylko 36,9% znaków i 44,1% świateł (dev). To górny limit recallu.
- Znaki: okna, auta i odblaski też mają prostokątne kontury.
- Światła: ciemne i obrócone bokiem nie tworzą plam; tylne światła aut i latarnie tworzą.
- Częsty błąd: ramka obejmuje samą lampę zamiast obudowy.

---

## 2. Hybryda (`yolo.ipynb`, `color.py`)

```
obraz → YOLO26n (COCO) → ramki świateł → wycinki → Random Forest → kolor
```

### 2.1 Detekcja: gotowy YOLO

- `yolo26n.pt`, mała sieć (ok. 2,4 mln parametrów) wytrenowana na zbiorze COCO. **Nie trenujemy jej.**
- Jedna sieć od razu przewiduje ramki, klasy i pewności.
- `imgsz=1280`, żeby małe światła nie znikały.
- Klasa `traffic light`, próg pewności 0,1 wybrany na dev.
- **Brak znaków:** w COCO jest tylko `stop sign`, więc hybryda wykrywa same sygnalizatory.

### 2.2 Kolor: dwie metody, wybór na dev

| metoda | jak działa | accuracy (test) | macro-F1 (test) |
|---|---|---|---|
| reguła HSV | wygrywa kolor z największym udziałem świecących pikseli; poniżej 3% pikseli → unknown | 68,1% | 58,8% |
| **Random Forest** | 300 drzew głosuje na podstawie histogramu HSV | 85,2% | 71,5% |

Random Forest:
- cechy: wycinek 16×32 → histogram HSV 12×3×3 = **108 liczb**,
- `min_samples_leaf=10`, wagi klas „balanced” (żółtych jest mało),
- trenowany na wycinkach świateł z adnotacji train.

### 2.3 Ograniczenia

- YOLO z COCO przegapia dużo małych świateł.
- Kolor zależy od jakości ramki, a żółty pozostaje najsłabszy.
- Random Forest zajmuje ok. 12 ms na obraz, tyle co YOLO.

---

## 3. Fine-tuning YOLO (`finetune.ipynb`, `finetune.py`)

```
obraz → YOLO26n (5 klas) → ramki z klasą (znak lub światło w danym kolorze)
```

### 3.1 Pomysł

Startujemy od wag z COCO. Sieć zachowuje to, czego nauczyła się o obrazach, a **głowica** (końcowa część) dostaje 5 klas zamiast 80 i uczy się na BDD100K. Klasy: `traffic_sign`, `traffic_light_red`, `_yellow`, `_green`, `_unknown`.

### 3.2 Dane i trening

- Etykiety w formacie YOLO: `klasa cx cy w h`, względem rozmiaru obrazu.
- `imgsz=1280`, `batch=16`, GPU RTX 5080.

| ustawienie | wartość | dlaczego |
|---|---|---|
| `epochs` / `patience` | 60 / 15 | stop, gdy dev nie poprawia się przez 15 epok |
| `cls_pw` | 0,5 | większa waga rzadkich klas |
| `hsv_h` | 0 | zmiana odcienia zmieniłaby kolor światła |
| `scale` | 0,3 | słabsze pomniejszanie małych obiektów |
| `fliplr` / `flipud` | 0,5 / 0 | odbicie w pionie zamieniłoby czerwone z zielonym |

Trening zatrzymał się po 42 epokach, najlepsza była 27.

### 3.3 Predykcja

- Progi pewności wybrane na dev: znaki 0,25, światła 0,25.
- Dwie nakładające się ramki świateł o różnych kolorach (IoU > 0,6) scalamy w pewniejszą.

### 3.4 Ograniczenia

- Prawie nie rozpoznaje żółtego (w treningu tylko 55 przykładów).
- Ok. połowy obiektów nadal pomija, głównie małe.
- Przeucza się na 1000 obrazach: strata na train spada, a na dev lekko rośnie.

---

## Wyniki na teście

| metoda | znaki P / R / F1 | światła P / R / F1 | kolor accuracy / macro-F1 | znalezione światła | fps |
|---|---|---|---|---|---|
| 2A | 8,4 / 11,9 / 9,9% | 18,2 / 17,1 / 17,6% | 95,0 / 55,6% | 441 | 22,4 (CPU, tylko światła) |
| hybryda | brak | 38,4 / 34,7 / 36,5% | 85,2 / 71,5% | 896 | 37,1 |
| fine-tuning | 65,8 / 49,5 / 56,5% | 63,4 / 51,7 / 56,9% | 92,3 / 71,2% | 1332 | 69,6 (GPU), 16,0 (CPU) |

- Fine-tuning daje najlepszą detekcję.
- Accuracy koloru nie da się porównać wprost, bo każda metoda ocenia go na **innym zbiorze** znalezionych świateł. Wysokie 95% w 2A wynika z tego, że znajduje głównie łatwe, jasne lampy.
- fps zależy od sprzętu: 2A działa na CPU i mierzy tylko detektor świateł.
