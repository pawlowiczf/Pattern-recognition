# Fine-tuning YOLO na pięciu klasach (Lab 2B, zadanie 3)

Opis tego, jak zbudowany jest fine-tuning i jak go uruchomić. Kod nie był jeszcze uruchamiany.

## Pliki

| plik | rola |
|---|---|
| `finetune.py` | eksport danych do formatu YOLO, konfiguracja i trening, walidacja Ultralytics, zamiana wyjścia modelu na format metryk z labu. Działa też samodzielnie z linii poleceń. |
| `finetune.ipynb` | notatnik do oddania: dane, trening (pomijany, gdy wagi już są), krzywe uczenia, progi na dev, test, szybkość, porównanie z 2A i hybrydą, przykłady błędów. |
| `yolo_tools.py` | wspólne dla `yolo.ipynb` i `finetune.ipynb`: `yolo_predict`, pomiar czasu `end_to_end_ms`, `nms`. |
| `evaluation.py` | doszły `save_predictions` / `load_predictions` (jeden format JSON dla 2A, hybrydy i fine-tuningu) oraz `found_light_colors`. |
| `visualization.py` | doszły `plot_threshold_sweep`, `plot_training_curves`, `context_crop`. |

## Jak uruchomić na innej maszynie z GPU

```bash
# Wersja bez Jupytera: eksport danych, trening, walidacja na dev.
python finetune.py                    # domyślnie 1000 obrazów train, 60 epok, batch 16
python finetune.py --batch 8          # gdy brakuje pamięci GPU
python finetune.py --n-train 5000     # dodatkowy wariant: więcej obrazów train (dev i test bez zmian)
```

Albo cały `finetune.ipynb` od góry do dołu na maszynie z GPU.

Wynik ląduje w `models/yolo26n_bdd5/`: `best.pt`, `args.yaml` (pełna konfiguracja Ultralytics), `results.csv` (straty i metryki dev z każdej epoki), `train_info.json` (użyte dane) i `ultralytics_val.csv`. Po skopiowaniu tego folderu z powrotem `finetune.ipynb` pomija trening (`RETRAIN = False`) i liczy resztę.

Przed częścią porównawczą trzeba raz uruchomić `yolo.ipynb`. Zapisuje on teraz `predictions/lab2b_test_predictions.json` i `predictions/lab2b_summary.json`, czyli najlepszą metodę koloru, próg i czasy. Plik `predictions/lab2a_*` z `model.ipynb` już istnieje.

## Jak to działa

### 1. Dane

- Te same obrazy co w 2A i w hybrydzie: `load_splits()` z `bdd_data.py`, czyli train 1000, dev 500 i test 1000 (oficjalny val BDD100K).
- `export_dataset()` tworzy `data/yolo_bdd5/{train,dev,test}/{images,labels}`:
  - obrazy to hard linki, więc nie zajmują dodatkowego miejsca,
  - etykiety są w formacie YOLO: `klasa cx cy w h`, względem rozmiaru obrazu 1280x720,
  - pudełka są przycinane do kadru, a te poniżej 2 px pomijane (błędy adnotacji),
  - obraz bez obiektów dostaje pusty plik etykiet i służy jako tło,
  - folder splitu jest za każdym razem tworzony od nowa, żeby nie zostały w nim obrazy ze starego eksportu.
- `bdd5.yaml` wskazuje `val: dev/images`. To, co Ultralytics nazywa „val” (używane do wyboru `best.pt` i early stopping), to nasz dev. Test nie jest używany przy treningu.
- W notatniku jest kontrola konwersji: pudełka odczytane z plików YOLO rysuję obok oryginalnej adnotacji.

### 2. Model i konfiguracja

Punkt startowy to `yolo26n.pt` (COCO), czyli mały model, zgodnie z treścią zadania. Backbone i neck zostają, a głowica dostaje 5 klas zamiast 80. Ultralytics robi to sam, gdy liczba klas w YAML-u różni się od tej w wagach.

Ustawienia ważne dla tego zadania (`TRAIN_ARGS` w `finetune.py`). `flipud`, `fliplr`, `close_mosaic`, `seed` i `deterministic` są równe domyślnym, wypisałem je tylko po to, żeby wybór był widoczny:

| ustawienie | wartość | dlaczego |
|---|---|---|
| `imgsz` | 1280 | Połowa pudełek ma poniżej 20 px wysokości. Przy 640 małe światła by znikały. To samo `imgsz` co w hybrydzie. |
| `epochs` / `patience` | 60 / 15 | Krótki fine-tuning z early stoppingiem po mAP50-95 na dev. |
| `cls_pw` | 0.5 | Wagi klas w stracie klasyfikacji `(1/liczność)^0.5`. Żółtych świateł jest ok. 2%, bez wag model prawie nigdy by ich nie przewidywał. |
| `hsv_h` | 0.0 | Domyślne przesunięcie odcienia zmienia kolor, a kolor to etykieta światła. |
| `scale` | 0.3 | Domyślne 0.5 pomniejsza obraz nawet 2x, co jeszcze bardziej zmniejsza małe obiekty. |
| `flipud` / `fliplr` | 0 / 0.5 | Odbicie w pionie zamieniłoby położenie lampy czerwonej i zielonej. Odbicie w poziomie jest bezpieczne. |
| `close_mosaic` | 10 | Ostatnie 10 epok bez mozaiki, czyli na zwykłych, całych obrazach. |
| `seed` / `deterministic` | 0 / True | Powtarzalność. |

Konfigurację i wyniki walidacji zapisuje się, tak jak wymaga zadanie: `args.yaml`, `results.csv`, `train_info.json`, `ultralytics_val.csv`, `ultralytics_test.csv`.

### 3. Ocena tymi samymi metrykami co 2A

- Model raz liczy predykcje z niskim progiem (0.05) na dev i na teście.
- `to_eval_format()` zamienia 5 klas na format z `evaluation.py`: znak to klasa detekcji 0, każde światło to klasa 1, a jego kolor to `klasa - 1`.
- Dwa nachodzące na siebie pudełka świateł o różnych kolorach (IoU > 0.6, wartość ustawiona ręcznie, niestrojona) są scalane do pewniejszego. Inaczej drugie liczyłoby się jako FP, bo w detekcji kolory są jedną klasą.
- Progi pewności (osobno dla znaków i świateł) wybieram na dev, po F1 przy IoU ≥ 0.5. Na teście stosuję je raz.
- Kolor liczony jest tylko na poprawnie zlokalizowanych światłach, zgodnie z zadaniem 5. Do tego dochodzi macro-F1.
- mAP z Ultralytics (dev i test) jest tylko dodatkiem. Porównanie z 2A i hybrydą idzie przez metryki z labu.

### 4. Porównanie (zadanie 4)

- Tabela i wykresy precision/recall/F1 dla świateł (2A, hybryda, fine-tuning) i znaków (2A, fine-tuning). Hybryda nie wykrywa znaków.
- Kolor na **tych samych** światłach, czyli tych zlokalizowanych przez wszystkie trzy metody, z macierzami pomyłek.
- Dzień/noc, wykres jakość vs fps.
- fps: odczyt pliku plus model, na 100 obrazach testowych. Pretrenowany `yolo26n` mierzę ponownie na tej samej maszynie co model po fine-tuningu, bo GPU jest inne niż w `yolo.ipynb`. Czas kroku koloru hybrydy (CPU) pochodzi z `lab2b_summary.json`. 2A działa tylko na CPU i jego fps obejmuje tylko detektor świateł. Dlatego model po fine-tuningu jest mierzony również na CPU, co daje uczciwsze porównanie z 2A. Liczby pochodzą z różnych maszyn, więc należy je czytać jako rzędy wielkości.
- Przed treningiem notatnik sprawdza, czy jest GPU. Bez tego Ultralytics po cichu trenowałby na CPU.
- Przykłady: GT obok predykcji (także w nocy), galeria pomyłek koloru, FP i FN z kontekstem.
- Sekcja wniosków to szablon do uzupełnienia po uruchomieniu.

## Inne poprawki przy okazji

- `yolo.ipynb`: wszystkie importy są w pierwszej komórce (wcześniej część była w połowie notatnika), `yolo_predict` i `context_crop` pochodzą z modułów, odczyt i zapis predykcji przez `evaluation.py`, wykres progów przez wspólną funkcję. Na końcu zapisuje też `lab2b_summary.json`.
- `model.ipynb`: świeże wyniki z ponownego uruchomienia. Liczby są identyczne z poprzednimi (F1 znaków 9.9%, F1 świateł 17.6%, kolor 95.0%), a nowa komórka fps daje 20.4 fps. Kod 2A bez zmian.
- `bdd_data.py`: `_link_or_copy` zmienione na publiczne `link_or_copy` (używa go teraz `finetune.py`).
- `color.py`: brakujący docstring `_histogram`.
- `data.ipynb`: literówka w tytule.
- `.gitignore`: `driving_detection/runs` (foldery treningowe Ultralytics).

## Co warto wiedzieć przed uruchomieniem

- `batch=16` przy `imgsz=1280` może nie zmieścić się na małym GPU. Wtedy `--batch 8` albo `-1` (AutoBatch).
- 1000 obrazów to mało na naukę rzadkiego żółtego. Zadanie wymaga jednak „dokładnie tych samych zdjęć” co w labie A, więc główny wynik powinien być na 1000 obrazach. `--n-train 5000` warto pokazać najwyżej jako dodatkowy wariant obok niego. Test i dev zostają wtedy te same.
- Na teście jest tylko 57 żółtych świateł (na dev ok. 20), więc wyniki dla żółtego są niepewne.
