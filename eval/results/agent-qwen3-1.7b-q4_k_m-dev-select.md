# agent-qwen3-1.7b-q4_k_m-dev-select.predictions.jsonl

Podział `dev-select`, 99 zadań. Średnia [95% CI, bootstrap po repozytoriach].
Limit 5 plików we wszystkich kolumnach (D-029).

| metryka | ≤100 linii | ≤200 linii | ≤300 linii | bez progu |
|---|---|---|---|---|
| F1 plików | 0.294 [0.217, 0.414] | 0.294 [0.217, 0.414] | 0.290 [0.216, 0.414] | 0.287 [0.214, 0.414] |
| precyzja plików | 0.279 [0.203, 0.417] | 0.279 [0.203, 0.417] | 0.274 [0.200, 0.417] | 0.271 [0.198, 0.417] |
| kompletność plików | 0.342 [0.262, 0.439] | 0.342 [0.262, 0.439] | 0.342 [0.262, 0.439] | 0.342 [0.262, 0.439] |
| F1 linii | 0.061 [0.035, 0.113] | 0.067 [0.035, 0.140] | 0.067 [0.035, 0.140] | 0.067 [0.035, 0.140] |
| precyzja linii | 0.126 [0.071, 0.231] | 0.124 [0.067, 0.233] | 0.123 [0.067, 0.233] | 0.123 [0.066, 0.233] |
| kompletność linii | 0.090 [0.058, 0.146] | 0.100 [0.061, 0.177] | 0.100 [0.061, 0.177] | 0.100 [0.061, 0.177] |
| ciasność | 0.622 [0.542, 0.788] | 0.588 [0.504, 0.755] | 0.576 [0.491, 0.741] | 0.563 [0.480, 0.723] |

## Miary pomocnicze (D-014)

- awarie (liczone jako 0): 16 z 99
  - astropy__astropy-7336: odpowiedź bez poprawnych pozycji
  - django__django-11138: odpowiedź bez poprawnych pozycji
  - django__django-13112: odpowiedź bez poprawnych pozycji
  - django__django-13807: odpowiedź bez poprawnych pozycji
  - django__django-14373: odpowiedź bez poprawnych pozycji
  - django__django-15098: odpowiedź bez poprawnych pozycji
  - django__django-16139: odpowiedź bez poprawnych pozycji
  - django__django-16315: odpowiedź bez poprawnych pozycji
  - django__django-16901: odpowiedź bez poprawnych pozycji
  - matplotlib__matplotlib-20676: odpowiedź bez poprawnych pozycji
  - matplotlib__matplotlib-26342: odpowiedź bez poprawnych pozycji
  - pylint-dev__pylint-6528: odpowiedź bez poprawnych pozycji
  - sphinx-doc__sphinx-10466: odpowiedź bez poprawnych pozycji
  - sphinx-doc__sphinx-11445: odpowiedź bez poprawnych pozycji
  - sphinx-doc__sphinx-7440: odpowiedź bez poprawnych pozycji
  - sympy__sympy-19783: odpowiedź bez poprawnych pozycji
- odrzucone pozycje odpowiedzi: 28
- powtórzone linie (bez progu, D-031): 65
- czas na zadanie: mediana 58.93 s, maks. 600.60 s

## Przebieg agenta (D-014, D-015, D-020)

- tury z narzędziami na zadanie: mediana 4; 1: 1, 3: 1, 4: 97
- wywołania na turę: mediana 1.0; 0: 3, 1: 285, 2: 31, 3: 45, 4: 12, 5: 3, 8: 1, 10: 1, 11: 1, 16: 1, 28: 2, 30: 1, 32: 2, 38: 1, 41: 2, 43: 1
- wywołania na zadanie: mediana 6, łącznie 903
- naruszenia budżetu: 254 (zadań z naruszeniem: 12 z 99)
- wywołania zakończone błędem narzędzia: 81
- powtórzone identyczne wywołania (niewykonane, D-035): 206; nieczytelne odpowiedzi modelu: 0
- wyniki narzędzi ucięte limitem (D-032): 89 z 903 wywołań
- tura, w której wynik narzędzia pierwszy raz pokazał plik wzorca: 1: 35, 2: 9, 3: 4, 4: 1, nigdy: 50
- linie odpowiedzi widziane wcześniej w wynikach narzędzi: 779 z 11260 (6.9%)
- czas modelu na zadanie: mediana 58.74 s; czas narzędzi: mediana 0.06 s
- tokeny promptu na turę: mediana 2194, maks. 14924
- prefill na zadanie: mediana 16.4 s; dekodowanie: mediana 41.2 s (czasy z maszyny z `.meta.json`, nie z M2 Pro)
- tokeny promptu wzięte z cache prefiksu: 1121904 z 1397779 (80.3%)

## Per repozytorium (bez progu linii, D-026)

| repozytorium | zadań | F1 plików | F1 linii |
|---|---|---|---|
| astropy/astropy | 4 | 0.417 | 0.000 |
| django/django | 46 | 0.252 | 0.030 |
| matplotlib/matplotlib | 6 | 0.222 | 0.133 |
| mwaskom/seaborn | 1 | 0.667 | 0.000 |
| psf/requests | 1 | 0.000 | 0.000 |
| pydata/xarray | 5 | 0.333 | 0.206 |
| pylint-dev/pylint | 2 | 0.000 | 0.000 |
| pytest-dev/pytest | 4 | 0.000 | 0.000 |
| scikit-learn/scikit-learn | 7 | 0.714 | 0.242 |
| sphinx-doc/sphinx | 9 | 0.167 | 0.053 |
| sympy/sympy | 14 | 0.357 | 0.092 |
