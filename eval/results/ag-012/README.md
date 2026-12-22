# AG-012: podpowiedź przy nieistniejącej ścieżce

MiniCPM5-2B `Q4_K_S` bez treningu, `dev-tune` (50) i 120 zadań odłożonych SWE-Gym, bez i z `--path-hints`. Liczby odtwarza `compare.py`.

| Zbiór | F1 plików bez / z | F1 linii bez / z | Zadania z podpowiedzią | Awarie bez / z |
|---|---|---|---|---|
| dev-tune | 0,701 / 0,701 | 0,397 / 0,397 | 3 | 1 / 1 |
| odłożone | 0,544 / 0,544 | 0,344 / 0,343 | 7 | 4 / 4 |

Razem (170): Δ F1 plików +0,000 [+0,000; +0,000], Δ F1 linii -0,001 [-0,004; +0,000].

**Wniosek:** wariant nie przechodzi reguły z KANBAN (żadne F1 nie rośnie), więc nie wchodzi do AG-015.

Wszystkie cztery przebiegi używały kodu z `ce0811a` (wczytanego na starcie procesu). `anna_grep_commit` w `.meta.json` pokazuje stan katalogu w chwili startu danego przebiegu, bo w trakcie pomiaru gałąź się zmieniała.
