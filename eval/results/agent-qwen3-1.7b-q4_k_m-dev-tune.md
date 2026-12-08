# agent-qwen3-1.7b-q4_k_m-dev-tune.predictions.jsonl

Podział `dev-tune`, 50 zadań. Średnia [95% CI, bootstrap po repozytoriach].
Limit 5 plików we wszystkich kolumnach (D-029).

| metryka | ≤100 linii | ≤200 linii | ≤300 linii | bez progu |
|---|---|---|---|---|
| F1 plików | 0.260 [0.142, 0.536] | 0.260 [0.142, 0.536] | 0.260 [0.142, 0.536] | 0.260 [0.142, 0.536] |
| precyzja plików | 0.270 [0.152, 0.558] | 0.270 [0.152, 0.558] | 0.270 [0.152, 0.558] | 0.270 [0.152, 0.558] |
| kompletność plików | 0.260 [0.138, 0.543] | 0.260 [0.138, 0.543] | 0.260 [0.138, 0.543] | 0.260 [0.138, 0.543] |
| F1 linii | 0.026 [0.000, 0.079] | 0.019 [0.000, 0.061] | 0.027 [0.000, 0.056] | 0.024 [0.000, 0.055] |
| precyzja linii | 0.071 [0.031, 0.167] | 0.069 [0.029, 0.164] | 0.073 [0.028, 0.164] | 0.069 [0.027, 0.164] |
| kompletność linii | 0.060 [0.000, 0.182] | 0.060 [0.000, 0.182] | 0.070 [0.000, 0.184] | 0.080 [0.000, 0.217] |
| ciasność | 0.337 [0.237, 0.631] | 0.319 [0.217, 0.621] | 0.313 [0.210, 0.618] | 0.307 [0.202, 0.615] |

## Miary pomocnicze (D-014)

- awarie (liczone jako 0): 27 z 50
  - django__django-11734: odpowiedź bez poprawnych pozycji
  - django__django-12754: brak finish w kroku tylko-odpowiedź
  - django__django-12858: odpowiedź bez poprawnych pozycji
  - django__django-13794: odpowiedź bez poprawnych pozycji
  - django__django-13821: odpowiedź bez poprawnych pozycji
  - django__django-13925: odpowiedź bez poprawnych pozycji
  - django__django-14434: odpowiedź bez poprawnych pozycji
  - django__django-14534: odpowiedź bez poprawnych pozycji
  - django__django-14580: odpowiedź bez poprawnych pozycji
  - django__django-14608: odpowiedź bez poprawnych pozycji
  - django__django-15563: odpowiedź bez poprawnych pozycji
  - django__django-16256: brak finish w kroku tylko-odpowiedź
  - django__django-16263: odpowiedź bez poprawnych pozycji
  - django__django-16333: odpowiedź bez poprawnych pozycji
  - django__django-16801: brak finish w kroku tylko-odpowiedź
  - matplotlib__matplotlib-14623: odpowiedź bez poprawnych pozycji
  - matplotlib__matplotlib-20488: brak finish w kroku tylko-odpowiedź
  - matplotlib__matplotlib-20826: brak finish w kroku tylko-odpowiedź
  - pydata__xarray-7229: odpowiedź bez poprawnych pozycji
  - scikit-learn__scikit-learn-12682: brak finish w kroku tylko-odpowiedź
  - sphinx-doc__sphinx-10323: brak finish w kroku tylko-odpowiedź
  - sphinx-doc__sphinx-10614: odpowiedź bez poprawnych pozycji
  - sphinx-doc__sphinx-8265: odpowiedź bez poprawnych pozycji
  - sphinx-doc__sphinx-9711: brak finish w kroku tylko-odpowiedź
  - sympy__sympy-15017: brak finish w kroku tylko-odpowiedź
  - sympy__sympy-16886: brak finish w kroku tylko-odpowiedź
  - sympy__sympy-17630: brak finish w kroku tylko-odpowiedź
- odrzucone pozycje odpowiedzi: 25
- powtórzone linie (bez progu, D-031): 19
- czas na zadanie: mediana 47.25 s, maks. 374.41 s

## Przebieg agenta (D-014, D-015, D-020)

- tury z narzędziami na zadanie: mediana 4.0; 3: 1, 4: 49
- wywołania na turę: mediana 1; 0: 1, 1: 175, 2: 5, 3: 10, 4: 2, 5: 2, 6: 1, 22: 1, 38: 1, 42: 1
- wywołania na zadanie: mediana 4.0, łącznie 341
- naruszenia budżetu: 78 (zadań z naruszeniem: 3 z 50)
- wywołania zakończone błędem narzędzia: 106
- powtórzone identyczne wywołania (niewykonane, D-035): 56; nieczytelne odpowiedzi modelu: 0
- wyniki narzędzi ucięte limitem (D-032): 16 z 341 wywołań
- tura, w której wynik narzędzia pierwszy raz pokazał plik wzorca: 1: 7, 2: 6, 3: 2, nigdy: 35
- linie odpowiedzi widziane wcześniej w wynikach narzędzi: 162 z 4910 (3.3%)
- czas modelu na zadanie: mediana 47.23 s; czas narzędzi: mediana 0.02 s
- tokeny promptu na turę: mediana 1590, maks. 6682
- prefill na zadanie: mediana 12.2 s; dekodowanie: mediana 30.1 s (czasy z maszyny z `.meta.json`, nie z M2 Pro)
- tokeny promptu wzięte z cache prefiksu: 399836 z 480094 (83.3%)

## Per repozytorium (bez progu linii, D-026)

| repozytorium | zadań | F1 plików | F1 linii |
|---|---|---|---|
| astropy/astropy | 3 | 0.667 | 0.000 |
| django/django | 23 | 0.116 | 0.014 |
| matplotlib/matplotlib | 4 | 0.000 | 0.000 |
| psf/requests | 1 | 0.000 | 0.000 |
| pydata/xarray | 2 | 0.500 | 0.000 |
| pylint-dev/pylint | 1 | 1.000 | 0.000 |
| pytest-dev/pytest | 2 | 0.833 | 0.000 |
| scikit-learn/scikit-learn | 3 | 0.556 | 0.152 |
| sphinx-doc/sphinx | 4 | 0.000 | 0.000 |
| sympy/sympy | 7 | 0.429 | 0.058 |
