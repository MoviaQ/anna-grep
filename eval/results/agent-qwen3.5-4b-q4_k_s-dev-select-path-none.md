# agent-qwen3.5-4b-q4_k_s-dev-select-path-none.predictions.jsonl

Podział `dev-select`, 99 zadań. Średnia [95% CI, bootstrap po repozytoriach].
Limit 5 plików we wszystkich kolumnach (D-029).

| metryka | ≤100 linii | ≤200 linii | ≤300 linii | bez progu |
|---|---|---|---|---|
| F1 plików | 0.741 [0.705, 0.801] | 0.741 [0.705, 0.801] | 0.741 [0.705, 0.801] | 0.741 [0.705, 0.801] |
| precyzja plików | 0.760 [0.725, 0.821] | 0.760 [0.725, 0.821] | 0.760 [0.725, 0.821] | 0.760 [0.725, 0.821] |
| kompletność plików | 0.742 [0.701, 0.818] | 0.742 [0.701, 0.818] | 0.742 [0.701, 0.818] | 0.742 [0.701, 0.818] |
| F1 linii | 0.457 [0.308, 0.530] | 0.457 [0.308, 0.530] | 0.457 [0.308, 0.530] | 0.457 [0.308, 0.530] |
| precyzja linii | 0.544 [0.456, 0.614] | 0.544 [0.456, 0.614] | 0.544 [0.456, 0.614] | 0.544 [0.456, 0.614] |
| kompletność linii | 0.481 [0.305, 0.559] | 0.481 [0.305, 0.559] | 0.481 [0.305, 0.559] | 0.481 [0.305, 0.559] |
| ciasność | 0.771 [0.725, 0.875] | 0.766 [0.719, 0.871] | 0.764 [0.717, 0.871] | 0.762 [0.714, 0.871] |

## Miary pomocnicze (D-014)

- awarie (liczone jako 0): 5 z 99
  - astropy__astropy-14539: odpowiedź bez poprawnych pozycji
  - django__django-11740: odpowiedź bez poprawnych pozycji
  - django__django-15127: odpowiedź bez poprawnych pozycji
  - django__django-17029: odpowiedź bez poprawnych pozycji
  - matplotlib__matplotlib-20676: odpowiedź bez poprawnych pozycji
- odrzucone pozycje odpowiedzi: 4
- powtórzone linie (bez progu, D-031): 1
- czas na zadanie: mediana 16.88 s, maks. 28.50 s

## Przebieg agenta (D-014, D-015, D-020)

- tury z narzędziami na zadanie: mediana 4; 1: 1, 2: 6, 3: 8, 4: 84
- wywołania na turę: mediana 1; 1: 367, 2: 5, 3: 1
- wywołania na zadanie: mediana 4, łącznie 380
- naruszenia budżetu: 0 (zadań z naruszeniem: 0 z 99)
- wywołania zakończone błędem narzędzia: 8
- powtórzone identyczne wywołania (niewykonane, D-035): 3; nieczytelne odpowiedzi modelu: 0
- wyniki narzędzi ucięte limitem (D-032): 80 z 380 wywołań
- tura, w której wynik narzędzia pierwszy raz pokazał plik wzorca: 1: 64, 2: 11, 3: 3, 4: 4, nigdy: 17
- linie odpowiedzi widziane wcześniej w wynikach narzędzi: 2433 z 4092 (59.5%)
- czas modelu na zadanie: mediana 16.51 s; czas narzędzi: mediana 0.21 s
- tokeny promptu na turę: mediana 2582.5, maks. 10281
- prefill na zadanie: mediana 9.1 s; dekodowanie: mediana 6.2 s (czasy z maszyny z `.meta.json`, nie z M2 Pro)
- tokeny promptu wzięte z cache prefiksu: 1074218 z 1441809 (74.5%)

## Per repozytorium (bez progu linii, D-026)

| repozytorium | zadań | F1 plików | F1 linii |
|---|---|---|---|
| astropy/astropy | 4 | 0.750 | 0.750 |
| django/django | 46 | 0.710 | 0.527 |
| matplotlib/matplotlib | 6 | 0.667 | 0.160 |
| mwaskom/seaborn | 1 | 0.667 | 0.667 |
| psf/requests | 1 | 0.000 | 0.000 |
| pydata/xarray | 5 | 0.800 | 0.629 |
| pylint-dev/pylint | 2 | 0.833 | 0.091 |
| pytest-dev/pytest | 4 | 0.750 | 0.449 |
| scikit-learn/scikit-learn | 7 | 0.857 | 0.562 |
| sphinx-doc/sphinx | 9 | 0.852 | 0.204 |
| sympy/sympy | 14 | 0.762 | 0.394 |
