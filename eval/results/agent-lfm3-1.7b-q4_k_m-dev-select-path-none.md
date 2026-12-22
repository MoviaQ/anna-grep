# agent-lfm3-1.7b-q4_k_m-dev-select-path-none.predictions.jsonl

Podział `dev-select`, 99 zadań. Średnia [95% CI, bootstrap po repozytoriach].
Limit 5 plików we wszystkich kolumnach (D-029).

| metryka | ≤100 linii | ≤200 linii | ≤300 linii | bez progu |
|---|---|---|---|---|
| F1 plików | 0.663 [0.512, 0.712] | 0.663 [0.512, 0.712] | 0.663 [0.512, 0.712] | 0.663 [0.512, 0.712] |
| precyzja plików | 0.682 [0.524, 0.735] | 0.682 [0.524, 0.735] | 0.682 [0.524, 0.735] | 0.682 [0.524, 0.735] |
| kompletność plików | 0.662 [0.520, 0.711] | 0.662 [0.520, 0.711] | 0.662 [0.520, 0.711] | 0.662 [0.520, 0.711] |
| F1 linii | 0.391 [0.240, 0.458] | 0.402 [0.243, 0.473] | 0.402 [0.243, 0.473] | 0.402 [0.243, 0.473] |
| precyzja linii | 0.462 [0.299, 0.533] | 0.458 [0.296, 0.531] | 0.458 [0.296, 0.531] | 0.458 [0.296, 0.531] |
| kompletność linii | 0.416 [0.272, 0.485] | 0.429 [0.279, 0.500] | 0.429 [0.279, 0.500] | 0.429 [0.279, 0.500] |
| ciasność | 0.649 [0.494, 0.711] | 0.643 [0.491, 0.706] | 0.643 [0.491, 0.706] | 0.643 [0.491, 0.706] |

## Miary pomocnicze (D-014)

- awarie (liczone jako 0): 15 z 99
  - astropy__astropy-14096: odpowiedź bez poprawnych pozycji
  - astropy__astropy-14508: odpowiedź bez poprawnych pozycji
  - astropy__astropy-14539: odpowiedź bez poprawnych pozycji
  - django__django-11490: odpowiedź bez poprawnych pozycji
  - django__django-13112: odpowiedź bez poprawnych pozycji
  - matplotlib__matplotlib-22871: odpowiedź bez poprawnych pozycji
  - matplotlib__matplotlib-23299: odpowiedź bez poprawnych pozycji
  - pydata__xarray-4356: odpowiedź bez poprawnych pozycji
  - pytest-dev__pytest-10051: odpowiedź bez poprawnych pozycji
  - pytest-dev__pytest-7236: odpowiedź bez poprawnych pozycji
  - scikit-learn__scikit-learn-13135: odpowiedź bez poprawnych pozycji
  - sphinx-doc__sphinx-7440: odpowiedź bez poprawnych pozycji
  - sphinx-doc__sphinx-8475: odpowiedź bez poprawnych pozycji
  - sympy__sympy-13798: odpowiedź bez poprawnych pozycji
  - sympy__sympy-22080: odpowiedź bez poprawnych pozycji
- odrzucone pozycje odpowiedzi: 9
- powtórzone linie (bez progu, D-031): 0
- czas na zadanie: mediana 5.65 s, maks. 16.55 s

## Przebieg agenta (D-014, D-015, D-020)

- tury z narzędziami na zadanie: mediana 4; 4: 99
- wywołania na turę: mediana 1.0; 0: 2, 1: 314, 2: 80
- wywołania na zadanie: mediana 4, łącznie 474
- naruszenia budżetu: 0 (zadań z naruszeniem: 0 z 99)
- wywołania zakończone błędem narzędzia: 123
- powtórzone identyczne wywołania (niewykonane, D-035): 5; nieczytelne odpowiedzi modelu: 0
- wyniki narzędzi ucięte limitem (D-032): 82 z 474 wywołań
- tura, w której wynik narzędzia pierwszy raz pokazał plik wzorca: 1: 54, 2: 15, 3: 5, 4: 5, nigdy: 20
- linie odpowiedzi widziane wcześniej w wynikach narzędzi: 1933 z 3332 (58.0%)
- czas modelu na zadanie: mediana 4.75 s; czas narzędzi: mediana 0.44 s
- tokeny promptu na turę: mediana 2377, maks. 8606
- prefill na zadanie: mediana 2.6 s; dekodowanie: mediana 2.1 s (czasy z maszyny z `.meta.json`, nie z M2 Pro)
- tokeny promptu wzięte z cache prefiksu: 1019817 z 1324826 (77.0%)

## Per repozytorium (bez progu linii, D-026)

| repozytorium | zadań | F1 plików | F1 linii |
|---|---|---|---|
| astropy/astropy | 4 | 0.250 | 0.250 |
| django/django | 46 | 0.713 | 0.511 |
| matplotlib/matplotlib | 6 | 0.333 | 0.133 |
| mwaskom/seaborn | 1 | 0.667 | 0.492 |
| psf/requests | 1 | 1.000 | 0.667 |
| pydata/xarray | 5 | 0.667 | 0.317 |
| pylint-dev/pylint | 2 | 0.583 | 0.031 |
| pytest-dev/pytest | 4 | 0.500 | 0.379 |
| scikit-learn/scikit-learn | 7 | 0.714 | 0.400 |
| sphinx-doc/sphinx | 9 | 0.667 | 0.208 |
| sympy/sympy | 14 | 0.762 | 0.392 |
