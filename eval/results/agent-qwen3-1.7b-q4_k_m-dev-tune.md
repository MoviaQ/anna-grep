# agent-qwen3-1.7b-q4_k_m-dev-tune.predictions.jsonl

Podział `dev-tune`, 50 zadań. Średnia [95% CI, bootstrap po repozytoriach].
Limit 5 plików we wszystkich kolumnach (D-029).

| metryka | ≤100 linii | ≤200 linii | ≤300 linii | bez progu |
|---|---|---|---|---|
| F1 plików | 0.241 [0.162, 0.427] | 0.241 [0.162, 0.427] | 0.241 [0.162, 0.427] | 0.233 [0.153, 0.421] |
| precyzja plików | 0.251 [0.165, 0.440] | 0.251 [0.165, 0.440] | 0.251 [0.165, 0.440] | 0.231 [0.153, 0.419] |
| kompletność plików | 0.257 [0.167, 0.455] | 0.257 [0.167, 0.455] | 0.257 [0.167, 0.455] | 0.257 [0.167, 0.455] |
| F1 linii | 0.033 [0.000, 0.126] | 0.045 [0.009, 0.136] | 0.042 [0.007, 0.136] | 0.038 [0.001, 0.136] |
| precyzja linii | 0.077 [0.028, 0.170] | 0.085 [0.034, 0.177] | 0.078 [0.031, 0.168] | 0.072 [0.025, 0.164] |
| kompletność linii | 0.030 [0.000, 0.125] | 0.050 [0.017, 0.132] | 0.050 [0.017, 0.132] | 0.050 [0.017, 0.132] |
| ciasność | 0.524 [0.446, 0.704] | 0.512 [0.432, 0.697] | 0.504 [0.422, 0.693] | 0.488 [0.404, 0.681] |

## Miary pomocnicze (D-014)

- awarie (liczone jako 0): 12 z 50
  - django__django-12754: odpowiedź bez poprawnych pozycji
  - django__django-12858: odpowiedź bez poprawnych pozycji
  - django__django-13925: odpowiedź bez poprawnych pozycji
  - django__django-14434: odpowiedź bez poprawnych pozycji
  - django__django-14534: odpowiedź bez poprawnych pozycji
  - django__django-14608: odpowiedź bez poprawnych pozycji
  - django__django-15563: odpowiedź bez poprawnych pozycji
  - matplotlib__matplotlib-25122: odpowiedź bez poprawnych pozycji
  - scikit-learn__scikit-learn-14983: odpowiedź bez poprawnych pozycji
  - sphinx-doc__sphinx-10614: odpowiedź bez poprawnych pozycji
  - sphinx-doc__sphinx-8265: odpowiedź bez poprawnych pozycji
  - sympy__sympy-16886: odpowiedź bez poprawnych pozycji
- odrzucone pozycje odpowiedzi: 25
- powtórzone linie (bez progu, D-031): 63
- czas na zadanie: mediana 63.33 s, maks. 705.49 s

## Przebieg agenta (D-014, D-015, D-020)

- tury z narzędziami na zadanie: mediana 4.0; 0: 1, 4: 49
- wywołania na turę: mediana 1.0; 1: 140, 2: 15, 3: 26, 4: 3, 5: 2, 10: 1, 11: 1, 13: 1, 30: 1, 31: 1, 32: 1, 33: 1, 38: 1, 41: 2
- wywołania na zadanie: mediana 6.0, łącznie 550
- naruszenia budżetu: 200 (zadań z naruszeniem: 10 z 50)
- wywołania zakończone błędem narzędzia: 52
- powtórzone identyczne wywołania (niewykonane, D-035): 133; nieczytelne odpowiedzi modelu: 0
- wyniki narzędzi ucięte limitem (D-032): 44 z 550 wywołań
- tura, w której wynik narzędzia pierwszy raz pokazał plik wzorca: 1: 18, 2: 2, 3: 1, nigdy: 29
- linie odpowiedzi widziane wcześniej w wynikach narzędzi: 380 z 6825 (5.6%)
- czas modelu na zadanie: mediana 63.23 s; czas narzędzi: mediana 0.08 s
- tokeny promptu na turę: mediana 2455.0, maks. 19430
- prefill na zadanie: mediana 22.0 s; dekodowanie: mediana 39.3 s (czasy z maszyny z `.meta.json`, nie z M2 Pro)
- tokeny promptu wzięte z cache prefiksu: 595181 z 738733 (80.6%)

## Per repozytorium (bez progu linii, D-026)

| repozytorium | zadań | F1 plików | F1 linii |
|---|---|---|---|
| astropy/astropy | 3 | 0.333 | 0.000 |
| django/django | 23 | 0.152 | 0.002 |
| matplotlib/matplotlib | 4 | 0.350 | 0.052 |
| psf/requests | 1 | 1.000 | 0.000 |
| pydata/xarray | 2 | 0.000 | 0.000 |
| pylint-dev/pylint | 1 | 1.000 | 1.000 |
| pytest-dev/pytest | 2 | 0.700 | 0.000 |
| scikit-learn/scikit-learn | 3 | 0.000 | 0.000 |
| sphinx-doc/sphinx | 4 | 0.000 | 0.000 |
| sympy/sympy | 7 | 0.333 | 0.095 |
