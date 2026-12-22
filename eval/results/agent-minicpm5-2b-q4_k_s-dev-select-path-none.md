# agent-minicpm5-2b-q4_k_s-dev-select-path-none.predictions.jsonl

Podział `dev-select`, 99 zadań. Średnia [95% CI, bootstrap po repozytoriach].
Limit 5 plików we wszystkich kolumnach (D-029).

| metryka | ≤100 linii | ≤200 linii | ≤300 linii | bez progu |
|---|---|---|---|---|
| F1 plików | 0.760 [0.705, 0.873] | 0.757 [0.699, 0.873] | 0.753 [0.693, 0.873] | 0.753 [0.693, 0.873] |
| precyzja plików | 0.746 [0.686, 0.870] | 0.741 [0.678, 0.870] | 0.736 [0.669, 0.870] | 0.736 [0.669, 0.870] |
| kompletność plików | 0.808 [0.760, 0.908] | 0.808 [0.760, 0.908] | 0.808 [0.760, 0.908] | 0.808 [0.760, 0.908] |
| F1 linii | 0.498 [0.407, 0.608] | 0.496 [0.410, 0.609] | 0.495 [0.410, 0.609] | 0.495 [0.410, 0.609] |
| precyzja linii | 0.540 [0.482, 0.673] | 0.538 [0.480, 0.673] | 0.537 [0.480, 0.673] | 0.537 [0.480, 0.673] |
| kompletność linii | 0.548 [0.425, 0.634] | 0.558 [0.461, 0.637] | 0.558 [0.461, 0.637] | 0.558 [0.461, 0.637] |
| ciasność | 0.796 [0.741, 0.908] | 0.780 [0.725, 0.903] | 0.778 [0.723, 0.903] | 0.778 [0.722, 0.903] |

## Miary pomocnicze (D-014)

- awarie (liczone jako 0): 0 z 99
- odrzucone pozycje odpowiedzi: 0
- powtórzone linie (bez progu, D-031): 4
- czas na zadanie: mediana 8.97 s, maks. 41.49 s

## Przebieg agenta (D-014, D-015, D-020)

- tury z narzędziami na zadanie: mediana 4; 1: 1, 2: 3, 3: 16, 4: 79
- wywołania na turę: mediana 1; 0: 2, 1: 216, 2: 117, 3: 32, 4: 3, 6: 1
- wywołania na zadanie: mediana 4, łącznie 564
- naruszenia budżetu: 0 (zadań z naruszeniem: 0 z 99)
- wywołania zakończone błędem narzędzia: 25
- powtórzone identyczne wywołania (niewykonane, D-035): 13; nieczytelne odpowiedzi modelu: 0
- wyniki narzędzi ucięte limitem (D-032): 114 z 564 wywołań
- tura, w której wynik narzędzia pierwszy raz pokazał plik wzorca: 1: 72, 2: 11, 3: 3, 4: 1, nigdy: 12
- linie odpowiedzi widziane wcześniej w wynikach narzędzi: 3938 z 4764 (82.7%)
- czas modelu na zadanie: mediana 8.35 s; czas narzędzi: mediana 0.28 s
- tokeny promptu na turę: mediana 3278.0, maks. 19161
- prefill na zadanie: mediana 5.7 s; dekodowanie: mediana 2.5 s (czasy z maszyny z `.meta.json`, nie z M2 Pro)
- tokeny promptu wzięte z cache prefiksu: 1363630 z 1859650 (73.3%)

## Per repozytorium (bez progu linii, D-026)

| repozytorium | zadań | F1 plików | F1 linii |
|---|---|---|---|
| astropy/astropy | 4 | 1.000 | 0.750 |
| django/django | 46 | 0.668 | 0.477 |
| matplotlib/matplotlib | 6 | 0.944 | 0.194 |
| mwaskom/seaborn | 1 | 0.667 | 0.667 |
| psf/requests | 1 | 0.667 | 0.468 |
| pydata/xarray | 5 | 0.833 | 0.690 |
| pylint-dev/pylint | 2 | 0.583 | 0.024 |
| pytest-dev/pytest | 4 | 0.750 | 0.481 |
| scikit-learn/scikit-learn | 7 | 0.929 | 0.801 |
| sphinx-doc/sphinx | 9 | 0.704 | 0.413 |
| sympy/sympy | 14 | 0.833 | 0.505 |
