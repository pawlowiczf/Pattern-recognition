# Prezentacja: Lab 2A i 2B

22 slajdy w [Slidev](https://sli.dev): dane (1–5), metody klasyczne (6–13), gotowy YOLO
i hybryda (14–16), fine-tuning (17–18), porównanie i wnioski (19–22).

```bash
npm install
npm run dev        # pokaz w przeglądarce
npm run export     # prezentacja.pdf (wymaga: npx playwright install chromium)
npm run figures    # ponowne wygenerowanie rysunków do public/img
```

| plik | rola |
|---|---|
| `slides.md` | treść slajdów |
| `style.css` | wygląd |
| `global-bottom.vue` | numer slajdu |
| `make_figures.py` | rysunki z danych BDD100K i wyników 2A |
| `make_yolo_figures.py` | rysunki i wykresy 2B z zapisanych wyników |
| `nb_pipeline.py` | import funkcji z `../model.ipynb`, żeby rysunki powstawały tym samym kodem co wyniki |

`npm run figures` wymaga środowiska `../../.venv`, danych w `../data`, wag `../yolo26n.pt`,
folderu `../models/yolo26n_bdd5` i predykcji w `../predictions` (tworzą je `../model.ipynb`,
`../yolo.ipynb` i `../finetune.ipynb`).

Liczby na slajdach są wpisane ręcznie w `slides.md`.
