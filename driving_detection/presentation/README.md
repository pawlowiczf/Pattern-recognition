# Prezentacja: Lab 2A (metody klasyczne)

10 slajdów w [Slidev](https://sli.dev): dane i ich problemy, transformacja, metoda, wyniki.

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
| `make_figures.py` | rysunki z danych BDD100K |
| `nb_pipeline.py` | import funkcji z `../model.ipynb`, żeby rysunki powstawały tym samym kodem co wyniki |

`npm run figures` wymaga środowiska `../../.venv`, danych w `../data` i predykcji
w `../predictions` (tworzy je `../model.ipynb`).

Liczby na slajdach są wpisane ręcznie w `slides.md`.
