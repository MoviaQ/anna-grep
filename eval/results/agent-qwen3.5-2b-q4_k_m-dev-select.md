# agent-qwen3.5-2b-q4_k_m-dev-select.predictions.jsonl

Podział `dev-select`, 99 zadań. Średnia [95% CI, bootstrap po repozytoriach].
Limit 5 plików we wszystkich kolumnach (D-029).

| metryka | ≤100 linii | ≤200 linii | ≤300 linii | bez progu |
|---|---|---|---|---|
| F1 plików | 0.535 [0.448, 0.787] | 0.535 [0.448, 0.787] | 0.535 [0.448, 0.787] | 0.535 [0.448, 0.787] |
| precyzja plików | 0.545 [0.451, 0.814] | 0.545 [0.451, 0.814] | 0.545 [0.451, 0.814] | 0.545 [0.451, 0.814] |
| kompletność plików | 0.535 [0.452, 0.780] | 0.535 [0.452, 0.780] | 0.535 [0.452, 0.780] | 0.535 [0.452, 0.780] |
| F1 linii | 0.266 [0.179, 0.368] | 0.266 [0.179, 0.368] | 0.266 [0.179, 0.368] | 0.266 [0.179, 0.368] |
| precyzja linii | 0.366 [0.256, 0.543] | 0.366 [0.256, 0.543] | 0.366 [0.256, 0.543] | 0.366 [0.256, 0.543] |
| kompletność linii | 0.264 [0.183, 0.359] | 0.264 [0.183, 0.359] | 0.264 [0.183, 0.359] | 0.264 [0.183, 0.359] |
| ciasność | 0.670 [0.589, 0.851] | 0.670 [0.589, 0.851] | 0.670 [0.589, 0.851] | 0.670 [0.589, 0.851] |

## Miary pomocnicze (D-014)

- awarie (liczone jako 0): 21 z 99
  - django__django-11099: odpowiedź bez poprawnych pozycji
  - django__django-11603: odpowiedź bez poprawnych pozycji
  - django__django-11740: odpowiedź bez poprawnych pozycji
  - django__django-12273: odpowiedź bez poprawnych pozycji
  - django__django-12308: odpowiedź bez poprawnych pozycji
  - django__django-12325: odpowiedź bez poprawnych pozycji
  - django__django-13012: odpowiedź bez poprawnych pozycji
  - django__django-13112: odpowiedź bez poprawnych pozycji
  - django__django-14017: odpowiedź bez poprawnych pozycji
  - django__django-14999: odpowiedź bez poprawnych pozycji
  - django__django-15127: odpowiedź bez poprawnych pozycji
  - django__django-15741: odpowiedź bez poprawnych pozycji
  - django__django-16642: odpowiedź bez poprawnych pozycji
  - django__django-17087: odpowiedź bez poprawnych pozycji
  - matplotlib__matplotlib-20676: odpowiedź bez poprawnych pozycji
  - matplotlib__matplotlib-24970: odpowiedź bez poprawnych pozycji
  - scikit-learn__scikit-learn-25102: odpowiedź bez poprawnych pozycji
  - sphinx-doc__sphinx-7440: odpowiedź bez poprawnych pozycji
  - sphinx-doc__sphinx-8035: odpowiedź bez poprawnych pozycji
  - sphinx-doc__sphinx-9602: odpowiedź bez poprawnych pozycji
  - sympy__sympy-13615: odpowiedź bez poprawnych pozycji
- odrzucone pozycje odpowiedzi: 24
- powtórzone linie (bez progu, D-031): 0
- czas na zadanie: mediana 47.58 s, maks. 443.41 s

## Przebieg agenta (D-014, D-015, D-020)

- tury z narzędziami na zadanie: mediana 4; 2: 3, 3: 4, 4: 92
- wywołania na turę: mediana 1.0; 0: 3, 1: 313, 2: 24, 3: 16, 4: 8, 5: 3, 6: 3, 7: 1, 8: 4, 10: 1, 11: 1, 16: 3, 33: 4, 34: 1, 38: 1
- wywołania na zadanie: mediana 4, łącznie 786
- naruszenia budżetu: 185 (zadań z naruszeniem: 5 z 99)
- wywołania zakończone błędem narzędzia: 15
- powtórzone identyczne wywołania (niewykonane, D-035): 163; nieczytelne odpowiedzi modelu: 0
- wyniki narzędzi ucięte limitem (D-032): 43 z 786 wywołań
- tura, w której wynik narzędzia pierwszy raz pokazał plik wzorca: 1: 46, 2: 4, 3: 5, nigdy: 44
- linie odpowiedzi widziane wcześniej w wynikach narzędzi: 1177 z 1906 (61.8%)
- czas modelu na zadanie: mediana 47.56 s; czas narzędzi: mediana 0.02 s
- tokeny promptu na turę: mediana 2020, maks. 16573
- prefill na zadanie: mediana 16.6 s; dekodowanie: mediana 30.0 s (czasy z maszyny z `.meta.json`, nie z M2 Pro)
- tokeny promptu wzięte z cache prefiksu: 1004494 z 1309390 (76.7%)

## Per repozytorium (bez progu linii, D-026)

| repozytorium | zadań | F1 plików | F1 linii |
|---|---|---|---|
| astropy/astropy | 4 | 1.000 | 0.655 |
| django/django | 46 | 0.406 | 0.276 |
| matplotlib/matplotlib | 6 | 0.500 | 0.461 |
| mwaskom/seaborn | 1 | 0.667 | 0.667 |
| psf/requests | 1 | 1.000 | 0.667 |
| pydata/xarray | 5 | 0.733 | 0.167 |
| pylint-dev/pylint | 2 | 0.667 | 0.252 |
| pytest-dev/pytest | 4 | 1.000 | 0.350 |
| scikit-learn/scikit-learn | 7 | 0.857 | 0.286 |
| sphinx-doc/sphinx | 9 | 0.444 | 0.002 |
| sympy/sympy | 14 | 0.476 | 0.156 |
