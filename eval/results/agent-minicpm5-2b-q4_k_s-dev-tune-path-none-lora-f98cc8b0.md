# agent-minicpm5-2b-q4_k_s-dev-tune-path-none-lora-f98cc8b0.predictions.jsonl

Podział `dev-tune`, 50 zadań. Średnia [95% CI, bootstrap po repozytoriach].
Limit 5 plików we wszystkich kolumnach (D-029).

| metryka | ≤100 linii | ≤200 linii | ≤300 linii | bez progu |
|---|---|---|---|---|
| F1 plików | 0.643 [0.560, 0.833] | 0.643 [0.560, 0.833] | 0.636 [0.549, 0.833] | 0.639 [0.555, 0.833] |
| precyzja plików | 0.633 [0.552, 0.822] | 0.633 [0.552, 0.822] | 0.623 [0.536, 0.822] | 0.624 [0.538, 0.822] |
| kompletność plików | 0.712 [0.638, 0.900] | 0.712 [0.638, 0.900] | 0.712 [0.638, 0.900] | 0.732 [0.671, 0.900] |
| F1 linii | 0.422 [0.356, 0.562] | 0.416 [0.349, 0.555] | 0.412 [0.345, 0.555] | 0.413 [0.347, 0.555] |
| precyzja linii | 0.467 [0.403, 0.586] | 0.446 [0.379, 0.581] | 0.441 [0.372, 0.581] | 0.431 [0.359, 0.581] |
| kompletność linii | 0.531 [0.453, 0.704] | 0.537 [0.460, 0.704] | 0.537 [0.460, 0.704] | 0.573 [0.494, 0.704] |
| ciasność | 0.736 [0.663, 0.847] | 0.711 [0.638, 0.845] | 0.704 [0.630, 0.845] | 0.682 [0.597, 0.845] |

## Miary pomocnicze (D-014)

- awarie (liczone jako 0): 3 z 50
  - django__django-13794: odpowiedź bez poprawnych pozycji
  - django__django-13821: odpowiedź bez poprawnych pozycji
  - sphinx-doc__sphinx-8265: odpowiedź bez poprawnych pozycji
- odrzucone pozycje odpowiedzi: 5
- powtórzone linie (bez progu, D-031): 3650
- czas na zadanie: mediana 16.83 s, maks. 80.20 s

## Przebieg agenta (D-014, D-015, D-020)

- tury z narzędziami na zadanie: mediana 4.0; 3: 6, 4: 44
- wywołania na turę: mediana 1.5; 0: 8, 1: 89, 2: 51, 3: 43, 4: 3
- wywołania na zadanie: mediana 6.0, łącznie 332
- naruszenia budżetu: 0 (zadań z naruszeniem: 0 z 50)
- wywołania zakończone błędem narzędzia: 3
- powtórzone identyczne wywołania (niewykonane, D-035): 54; nieczytelne odpowiedzi modelu: 0
- wyniki narzędzi ucięte limitem (D-032): 65 z 332 wywołań
- tura, w której wynik narzędzia pierwszy raz pokazał plik wzorca: 1: 34, 2: 7, nigdy: 9
- linie odpowiedzi widziane wcześniej w wynikach narzędzi: 4676 z 8831 (52.9%)
- czas modelu na zadanie: mediana 14.90 s; czas narzędzi: mediana 0.47 s
- tokeny promptu na turę: mediana 3411.5, maks. 18586
- prefill na zadanie: mediana 9.1 s; dekodowanie: mediana 6.2 s (czasy z maszyny z `.meta.json`, nie z M2 Pro)
- tokeny promptu wzięte z cache prefiksu: 730336 z 997001 (73.3%)

## Per repozytorium (bez progu linii, D-026)

| repozytorium | zadań | F1 plików | F1 linii |
|---|---|---|---|
| astropy/astropy | 3 | 0.889 | 0.642 |
| django/django | 23 | 0.510 | 0.345 |
| matplotlib/matplotlib | 4 | 0.475 | 0.352 |
| psf/requests | 1 | 0.667 | 0.571 |
| pydata/xarray | 2 | 1.000 | 0.944 |
| pylint-dev/pylint | 1 | 1.000 | 0.438 |
| pytest-dev/pytest | 2 | 0.833 | 0.152 |
| scikit-learn/scikit-learn | 3 | 0.889 | 0.256 |
| sphinx-doc/sphinx | 4 | 0.667 | 0.440 |
| sympy/sympy | 7 | 0.714 | 0.524 |
