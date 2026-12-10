# agent-minicpm5-2b-q4_k_s-dev-select.predictions.jsonl

Podział `dev-select`, 99 zadań. Średnia [95% CI, bootstrap po repozytoriach].
Limit 5 plików we wszystkich kolumnach (D-029).

| metryka | ≤100 linii | ≤200 linii | ≤300 linii | bez progu |
|---|---|---|---|---|
| F1 plików | 0.777 [0.738, 0.855] | 0.777 [0.738, 0.855] | 0.777 [0.738, 0.855] | 0.777 [0.738, 0.855] |
| precyzja plików | 0.770 [0.730, 0.852] | 0.770 [0.730, 0.852] | 0.770 [0.730, 0.852] | 0.770 [0.730, 0.852] |
| kompletność plików | 0.818 [0.778, 0.905] | 0.818 [0.778, 0.905] | 0.818 [0.778, 0.905] | 0.818 [0.778, 0.905] |
| F1 linii | 0.489 [0.372, 0.552] | 0.488 [0.372, 0.548] | 0.487 [0.370, 0.547] | 0.487 [0.370, 0.547] |
| precyzja linii | 0.536 [0.455, 0.606] | 0.536 [0.456, 0.603] | 0.536 [0.456, 0.603] | 0.536 [0.456, 0.603] |
| kompletność linii | 0.538 [0.397, 0.610] | 0.548 [0.432, 0.611] | 0.548 [0.432, 0.611] | 0.548 [0.432, 0.611] |
| ciasność | 0.818 [0.771, 0.913] | 0.809 [0.764, 0.906] | 0.809 [0.764, 0.906] | 0.809 [0.764, 0.906] |

## Miary pomocnicze (D-014)

- awarie (liczone jako 0): 0 z 99
- odrzucone pozycje odpowiedzi: 0
- powtórzone linie (bez progu, D-031): 15
- czas na zadanie: mediana 73.91 s, maks. 481.20 s

## Przebieg agenta (D-014, D-015, D-020)

- tury z narzędziami na zadanie: mediana 4; 1: 1, 2: 5, 3: 15, 4: 78
- wywołania na turę: mediana 1.0; 0: 1, 1: 231, 2: 110, 3: 24, 4: 2
- wywołania na zadanie: mediana 4, łącznie 531
- naruszenia budżetu: 0 (zadań z naruszeniem: 0 z 99)
- wywołania zakończone błędem narzędzia: 22
- powtórzone identyczne wywołania (niewykonane, D-035): 12; nieczytelne odpowiedzi modelu: 0
- wyniki narzędzi ucięte limitem (D-032): 101 z 531 wywołań
- tura, w której wynik narzędzia pierwszy raz pokazał plik wzorca: 1: 70, 2: 11, 3: 4, 4: 2, nigdy: 12
- linie odpowiedzi widziane wcześniej w wynikach narzędzi: 3221 z 3729 (86.4%)
- czas modelu na zadanie: mediana 73.78 s; czas narzędzi: mediana 0.04 s
- tokeny promptu na turę: mediana 3211, maks. 17111
- prefill na zadanie: mediana 53.9 s; dekodowanie: mediana 24.0 s (czasy z maszyny z `.meta.json`, nie z M2 Pro)
- tokeny promptu wzięte z cache prefiksu: 1313579 z 1787071 (73.5%)

## Per repozytorium (bez progu linii, D-026)

| repozytorium | zadań | F1 plików | F1 linii |
|---|---|---|---|
| astropy/astropy | 4 | 1.000 | 0.750 |
| django/django | 46 | 0.722 | 0.524 |
| matplotlib/matplotlib | 6 | 0.833 | 0.143 |
| mwaskom/seaborn | 1 | 0.667 | 0.667 |
| psf/requests | 1 | 0.667 | 0.190 |
| pydata/xarray | 5 | 0.813 | 0.649 |
| pylint-dev/pylint | 2 | 0.583 | 0.233 |
| pytest-dev/pytest | 4 | 0.833 | 0.392 |
| scikit-learn/scikit-learn | 7 | 0.881 | 0.578 |
| sphinx-doc/sphinx | 9 | 0.778 | 0.356 |
| sympy/sympy | 14 | 0.833 | 0.493 |
