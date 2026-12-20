# agent-minicpm5-2b-q4_k_s-dev-tune-path-none-lora-43fedb2b.predictions.jsonl

Podział `dev-tune`, 50 zadań. Średnia [95% CI, bootstrap po repozytoriach].
Limit 5 plików we wszystkich kolumnach (D-029).

| metryka | ≤100 linii | ≤200 linii | ≤300 linii | bez progu |
|---|---|---|---|---|
| F1 plików | 0.657 [0.565, 0.880] | 0.657 [0.565, 0.880] | 0.657 [0.565, 0.880] | 0.657 [0.565, 0.880] |
| precyzja plików | 0.663 [0.574, 0.886] | 0.663 [0.574, 0.886] | 0.663 [0.574, 0.886] | 0.663 [0.574, 0.886] |
| kompletność plików | 0.685 [0.596, 0.893] | 0.685 [0.596, 0.893] | 0.685 [0.596, 0.893] | 0.685 [0.596, 0.893] |
| F1 linii | 0.395 [0.297, 0.595] | 0.395 [0.297, 0.595] | 0.395 [0.297, 0.595] | 0.395 [0.297, 0.595] |
| precyzja linii | 0.494 [0.411, 0.668] | 0.486 [0.399, 0.668] | 0.486 [0.397, 0.668] | 0.486 [0.397, 0.668] |
| kompletność linii | 0.445 [0.343, 0.659] | 0.445 [0.343, 0.659] | 0.445 [0.343, 0.659] | 0.445 [0.343, 0.659] |
| ciasność | 0.719 [0.650, 0.809] | 0.713 [0.647, 0.809] | 0.713 [0.647, 0.809] | 0.713 [0.647, 0.809] |

## Miary pomocnicze (D-014)

- awarie (liczone jako 0): 5 z 50
  - django__django-13794: odpowiedź bez poprawnych pozycji
  - matplotlib__matplotlib-14623: odpowiedź bez poprawnych pozycji
  - sphinx-doc__sphinx-10323: odpowiedź bez poprawnych pozycji
  - sphinx-doc__sphinx-8265: odpowiedź bez poprawnych pozycji
  - sympy__sympy-15017: odpowiedź bez poprawnych pozycji
- odrzucone pozycje odpowiedzi: 5
- powtórzone linie (bez progu, D-031): 6
- czas na zadanie: mediana 15.02 s, maks. 45.99 s

## Przebieg agenta (D-014, D-015, D-020)

- tury z narzędziami na zadanie: mediana 4.0; 3: 4, 4: 46
- wywołania na turę: mediana 1.0; 0: 5, 1: 96, 2: 79, 3: 16
- wywołania na zadanie: mediana 6.0, łącznie 302
- naruszenia budżetu: 0 (zadań z naruszeniem: 0 z 50)
- wywołania zakończone błędem narzędzia: 6
- powtórzone identyczne wywołania (niewykonane, D-035): 38; nieczytelne odpowiedzi modelu: 0
- wyniki narzędzi ucięte limitem (D-032): 48 z 302 wywołań
- tura, w której wynik narzędzia pierwszy raz pokazał plik wzorca: 1: 34, 2: 3, 3: 1, nigdy: 12
- linie odpowiedzi widziane wcześniej w wynikach narzędzi: 1439 z 1771 (81.3%)
- czas modelu na zadanie: mediana 14.29 s; czas narzędzi: mediana 0.27 s
- tokeny promptu na turę: mediana 3413.0, maks. 10012
- prefill na zadanie: mediana 8.9 s; dekodowanie: mediana 5.0 s (czasy z maszyny z `.meta.json`, nie z M2 Pro)
- tokeny promptu wzięte z cache prefiksu: 687459 z 903911 (76.1%)

## Per repozytorium (bez progu linii, D-026)

| repozytorium | zadań | F1 plików | F1 linii |
|---|---|---|---|
| astropy/astropy | 3 | 1.000 | 0.809 |
| django/django | 23 | 0.516 | 0.263 |
| matplotlib/matplotlib | 4 | 0.667 | 0.613 |
| psf/requests | 1 | 1.000 | 0.000 |
| pydata/xarray | 2 | 1.000 | 0.721 |
| pylint-dev/pylint | 1 | 1.000 | 0.757 |
| pytest-dev/pytest | 2 | 0.833 | 0.167 |
| scikit-learn/scikit-learn | 3 | 0.889 | 0.266 |
| sphinx-doc/sphinx | 4 | 0.500 | 0.417 |
| sympy/sympy | 7 | 0.714 | 0.542 |
