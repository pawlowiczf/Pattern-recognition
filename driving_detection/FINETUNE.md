# Lab 2B: hybryda i fine-tuning YOLO

## Kolejność uruchamiania

1. `data.ipynb`: pobranie BDD100K.
2. `model.ipynb`: Lab 2A, metoda klasyczna. Zapisuje `predictions/lab2a_*`.
3. `yolo.ipynb`: YOLO z COCO i hybryda (YOLO znajduje światła, kolor rozpoznaje reguła HSV albo Random Forest). Zapisuje `predictions/lab2b_*`.
4. `finetune.ipynb`: fine-tuning YOLO na pięciu klasach i porównanie wszystkich trzech metod. Wymaga GPU tylko do treningu; gdy `models/yolo26n_bdd5/best.pt` istnieje, trening jest pomijany.

Trening bez Jupytera: `python finetune.py` (opcje `--batch`, `--epochs`, `--n-train`).

## Pliki

| plik | rola |
|---|---|
| `bdd_data.py` | wczytanie danych i podział train / dev / test, wspólny dla wszystkich notatników |
| `evaluation.py` | dopasowanie ramek (IoU ≥ 0,5), precision / recall / F1, metryki koloru, zapis i odczyt predykcji |
| `color.py` | kolor światła w hybrydzie: reguła HSV i cechy dla Random Forest |
| `finetune.py` | eksport do formatu YOLO, trening, walidacja Ultralytics, zamiana wyjścia modelu na format metryk |
| `yolo_tools.py` | uruchomienie YOLO na zbiorze i pomiar czasu |
| `visualization.py` | rysowanie ramek i wykresów |

## Dane

Wszystkie metody używają tych samych obrazów: train 1000, dev 500 (parametry i progi), test 1000 (oficjalny val BDD100K, używany raz na końcu).
