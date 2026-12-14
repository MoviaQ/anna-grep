# D-042: przykład ścieżki w prompcie

Podział `dev-tune`, 49 zadań wspólnych dla wszystkich przebiegów. F1 plików bez progu linii, [95% CI, bootstrap po repozytoriach].
Pominięte (wariant `repo` bez pliku `.py` w katalogu głównym): sphinx-doc__sphinx-10614.
Ścieżki: spoza repozytorium / wszystkie. Kopie: łącznie (w tym należące do wzorca).

| model | wariant | F1 plików | awarie | `finish`: spoza repo | `read`/`grep`: spoza repo | kopie `src/app.py` (`finish`, narzędzia) | kopie przykładu z repo (`finish`, narzędzia) |
|---|---|---|---|---|---|---|---|
| agent-minicpm5-2b-q4_k_s | none | 0.695 [0.641, 0.845] | 1 | 1 / 75 | 8 / 248 | 0 (0), 0 (0) | 0 (0), 0 (0) |
| agent-minicpm5-2b-q4_k_s | fixed | 0.695 [0.626, 0.841] | 3 | 3 / 73 | 6 / 218 | 0 (0), 0 (0) | 0 (0), 1 (0) |
| agent-minicpm5-2b-q4_k_s | repo | 0.690 [0.630, 0.855] | 1 | 1 / 74 | 3 / 233 | 0 (0), 0 (0) | 0 (0), 0 (0) |
| agent-minicpm5-1b-q4_k_m | none | 0.027 [0.000, 0.063] | 38 | 28 / 125 | 67 / 365 | 0 (0), 0 (0) | 0 (0), 0 (0) |
| agent-minicpm5-1b-q4_k_m | fixed | 0.014 [0.000, 0.023] | 41 | 45 / 119 | 55 / 247 | 11 (0), 0 (0) | 2 (0), 2 (0) |
| agent-minicpm5-1b-q4_k_m | repo | 0.020 [0.000, 0.035] | 42 | 13 / 80 | 50 / 197 | 0 (0), 0 (0) | 7 (0), 3 (0) |

## Różnica F1 plików parami (wariant − `none`)

| model | wariant | różnica [95% CI] |
|---|---|---|
| agent-minicpm5-2b-q4_k_s | fixed | +0.000 [-0.093, +0.048] |
| agent-minicpm5-2b-q4_k_s | repo | -0.005 [-0.028, +0.058] |
| agent-minicpm5-1b-q4_k_m | fixed | -0.014 [-0.062, +0.000] |
| agent-minicpm5-1b-q4_k_m | repo | -0.007 [-0.062, +0.011] |
