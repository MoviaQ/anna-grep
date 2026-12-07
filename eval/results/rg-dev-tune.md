# rg-dev-tune.predictions.jsonl

Podział `dev-tune`, 50 zadań. Średnia [95% CI, bootstrap po repozytoriach].
Limit 5 plików we wszystkich kolumnach (D-029).

| metryka | ≤100 linii | ≤200 linii | ≤300 linii | bez progu |
|---|---|---|---|---|
| F1 plików | 0.350 [0.252, 0.440] | 0.319 [0.239, 0.383] | 0.287 [0.201, 0.353] | 0.280 [0.189, 0.334] |
| precyzja plików | 0.297 [0.193, 0.383] | 0.252 [0.168, 0.307] | 0.206 [0.130, 0.253] | 0.197 [0.116, 0.241] |
| kompletność plików | 0.538 [0.405, 0.647] | 0.573 [0.457, 0.692] | 0.583 [0.459, 0.727] | 0.630 [0.536, 0.742] |
| F1 linii | 0.105 [0.061, 0.174] | 0.114 [0.074, 0.170] | 0.122 [0.058, 0.204] | 0.094 [0.026, 0.131] |
| precyzja linii | 0.165 [0.096, 0.302] | 0.140 [0.075, 0.236] | 0.112 [0.050, 0.181] | 0.069 [0.017, 0.097] |
| kompletność linii | 0.189 [0.110, 0.301] | 0.267 [0.195, 0.414] | 0.293 [0.212, 0.467] | 0.331 [0.226, 0.486] |
| ciasność | 0.475 [0.327, 0.606] | 0.337 [0.187, 0.463] | 0.282 [0.135, 0.400] | 0.184 [0.046, 0.267] |

## Miary pomocnicze (D-014)

- awarie (liczone jako 0): 2 z 50
  - django__django-16662: pusta odpowiedź (brak trafień)
  - sympy__sympy-16886: pusta odpowiedź (brak trafień)
- odrzucone pozycje odpowiedzi: 0
- powtórzone linie (bez progu, D-031): 243
- czas na zadanie: mediana 0.66 s, maks. 2.02 s

## Per repozytorium (bez progu linii, D-026)

| repozytorium | zadań | F1 plików | F1 linii |
|---|---|---|---|
| astropy/astropy | 3 | 0.222 | 0.063 |
| django/django | 23 | 0.328 | 0.145 |
| matplotlib/matplotlib | 4 | 0.229 | 0.154 |
| psf/requests | 1 | 0.333 | 0.215 |
| pydata/xarray | 2 | 0.167 | 0.015 |
| pylint-dev/pylint | 1 | 0.333 | 0.054 |
| pytest-dev/pytest | 2 | 0.310 | 0.000 |
| scikit-learn/scikit-learn | 3 | 0.524 | 0.050 |
| sphinx-doc/sphinx | 4 | 0.167 | 0.020 |
| sympy/sympy | 7 | 0.143 | 0.006 |
