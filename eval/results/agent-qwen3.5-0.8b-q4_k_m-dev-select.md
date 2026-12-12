# agent-qwen3.5-0.8b-q4_k_m-dev-select.predictions.jsonl

Podział `dev-select`, 99 zadań. Średnia [95% CI, bootstrap po repozytoriach].
Limit 5 plików we wszystkich kolumnach (D-029).

| metryka | ≤100 linii | ≤200 linii | ≤300 linii | bez progu |
|---|---|---|---|---|
| F1 plików | 0.310 [0.201, 0.449] | 0.308 [0.201, 0.442] | 0.308 [0.201, 0.442] | 0.308 [0.201, 0.442] |
| precyzja plików | 0.308 [0.203, 0.463] | 0.303 [0.203, 0.444] | 0.303 [0.203, 0.444] | 0.303 [0.203, 0.444] |
| kompletność plików | 0.323 [0.196, 0.457] | 0.323 [0.196, 0.457] | 0.323 [0.196, 0.457] | 0.323 [0.196, 0.457] |
| F1 linii | 0.148 [0.080, 0.218] | 0.148 [0.080, 0.218] | 0.148 [0.080, 0.218] | 0.148 [0.080, 0.218] |
| precyzja linii | 0.180 [0.085, 0.253] | 0.180 [0.085, 0.253] | 0.180 [0.085, 0.253] | 0.180 [0.085, 0.253] |
| kompletność linii | 0.180 [0.090, 0.240] | 0.180 [0.090, 0.240] | 0.180 [0.090, 0.240] | 0.180 [0.090, 0.240] |
| ciasność | 0.429 [0.329, 0.671] | 0.409 [0.319, 0.638] | 0.406 [0.317, 0.635] | 0.403 [0.315, 0.630] |

## Miary pomocnicze (D-014)

- awarie (liczone jako 0): 33 z 99
  - astropy__astropy-14539: odpowiedź bez poprawnych pozycji
  - django__django-11099: odpowiedź bez poprawnych pozycji
  - django__django-11138: odpowiedź bez poprawnych pozycji
  - django__django-11490: odpowiedź bez poprawnych pozycji
  - django__django-12050: odpowiedź bez poprawnych pozycji
  - django__django-12325: odpowiedź bez poprawnych pozycji
  - django__django-13012: odpowiedź bez poprawnych pozycji
  - django__django-13112: odpowiedź bez poprawnych pozycji
  - django__django-13344: odpowiedź bez poprawnych pozycji
  - django__django-13569: odpowiedź bez poprawnych pozycji
  - django__django-13810: odpowiedź bez poprawnych pozycji
  - django__django-14351: odpowiedź bez poprawnych pozycji
  - django__django-14373: odpowiedź bez poprawnych pozycji
  - django__django-14999: odpowiedź bez poprawnych pozycji
  - django__django-15098: odpowiedź bez poprawnych pozycji
  - django__django-15382: odpowiedź bez poprawnych pozycji
  - django__django-16116: odpowiedź bez poprawnych pozycji
  - django__django-16139: odpowiedź bez poprawnych pozycji
  - django__django-16315: odpowiedź bez poprawnych pozycji
  - django__django-16485: odpowiedź bez poprawnych pozycji
  - django__django-16642: odpowiedź bez poprawnych pozycji
  - django__django-16901: odpowiedź bez poprawnych pozycji
  - django__django-17029: odpowiedź bez poprawnych pozycji
  - matplotlib__matplotlib-23299: odpowiedź bez poprawnych pozycji
  - matplotlib__matplotlib-24970: odpowiedź bez poprawnych pozycji
  - matplotlib__matplotlib-26342: odpowiedź bez poprawnych pozycji
  - pylint-dev__pylint-6528: odpowiedź bez poprawnych pozycji
  - pytest-dev__pytest-7236: odpowiedź bez poprawnych pozycji
  - sphinx-doc__sphinx-11445: odpowiedź bez poprawnych pozycji
  - sphinx-doc__sphinx-7440: odpowiedź bez poprawnych pozycji
  - sphinx-doc__sphinx-9602: odpowiedź bez poprawnych pozycji
  - sympy__sympy-19495: odpowiedź bez poprawnych pozycji
  - sympy__sympy-20590: odpowiedź bez poprawnych pozycji
- odrzucone pozycje odpowiedzi: 176
- powtórzone linie (bez progu, D-031): 2369
- czas na zadanie: mediana 20.92 s, maks. 54.17 s

## Przebieg agenta (D-014, D-015, D-020)

- tury z narzędziami na zadanie: mediana 4; 2: 5, 3: 2, 4: 92
- wywołania na turę: mediana 1.0; 1: 365, 2: 4, 3: 12, 4: 1, 5: 1, 10: 1
- wywołania na zadanie: mediana 4, łącznie 428
- naruszenia budżetu: 2 (zadań z naruszeniem: 1 z 99)
- wywołania zakończone błędem narzędzia: 73
- powtórzone identyczne wywołania (niewykonane, D-035): 131; nieczytelne odpowiedzi modelu: 0
- wyniki narzędzi ucięte limitem (D-032): 41 z 428 wywołań
- tura, w której wynik narzędzia pierwszy raz pokazał plik wzorca: 1: 21, 2: 11, 3: 3, nigdy: 64
- linie odpowiedzi widziane wcześniej w wynikach narzędzi: 2216 z 8214 (27.0%)
- czas modelu na zadanie: mediana 20.90 s; czas narzędzi: mediana 0.00 s
- tokeny promptu na turę: mediana 1662, maks. 8517
- prefill na zadanie: mediana 5.1 s; dekodowanie: mediana 14.4 s (czasy z maszyny z `.meta.json`, nie z M2 Pro)
- tokeny promptu wzięte z cache prefiksu: 879434 z 1090227 (80.7%)

## Per repozytorium (bez progu linii, D-026)

| repozytorium | zadań | F1 plików | F1 linii |
|---|---|---|---|
| astropy/astropy | 4 | 0.500 | 0.207 |
| django/django | 46 | 0.297 | 0.148 |
| matplotlib/matplotlib | 6 | 0.000 | 0.000 |
| mwaskom/seaborn | 1 | 0.667 | 0.667 |
| psf/requests | 1 | 0.000 | 0.000 |
| pydata/xarray | 5 | 0.600 | 0.267 |
| pylint-dev/pylint | 2 | 0.000 | 0.000 |
| pytest-dev/pytest | 4 | 0.250 | 0.037 |
| scikit-learn/scikit-learn | 7 | 0.738 | 0.377 |
| sphinx-doc/sphinx | 9 | 0.111 | 0.000 |
| sympy/sympy | 14 | 0.286 | 0.157 |
