# Pomiary SWE-bench Verified (SWE-bench/SWE-bench_Verified@78f471bf)

## Patche (do porównania z pomiarem regexami z 2026-12-04)

- zadań: 500
- zadania z 1 plikiem: 429; z ≤2: 478; z ≤5: 498; max plików: 21
- zmienione linie (+/−) na zadanie: mediana 7, p90 33, p95 52, max 232
- hunki: 1220, w tym tylko z dopisaniami: 391
- zadania bez żadnej usuniętej/zmienionej starej linii: 100
- nowe pliki: 1, usunięte: 0, pliki inne niż .py: 1

## Gold

- rekordów: 500, eligible: 498; niekwalifikowane: {'too_many_files': 2}
- podział: {'dev-select': 100, 'dev-tune': 50, 'test': 350}
- pominięte pliki wg powodu: {'added_file': 1, 'non_python': 1}
- pliki, których `ast` nie przeczytał: 0
- pliki wzorca na zadanie (eligible): mediana 1, p90 2, p95 2, max 5

### Jednostki wzorca wg rodzaju (D-025, D-028)

| rodzaj | jednostek | % jednostek | zadań z ≥1 taką jednostką |
|---|---|---|---|
| function | 2225 | 84.9% | 455 |
| class | 88 | 3.4% | 45 |
| module | 206 | 7.9% | 93 |
| boundary | 101 | 3.9% | 67 |

Zadania, w których wszystkie jednostki leżą w funkcjach: 329 z 498.

### Wielkość regionów wg rodzaju (D-028), w liniach

- anchor: mediana 1, p90 1, p95 1, max 1
- function: mediana 25, p90 102, p95 145, max 535
- line: mediana 1, p90 1, p95 1, max 1
- statement: mediana 1, p90 25, p95 95, max 296

### Suma linii regionów na zadanie (podstawa progów D-029)

- wszystkie regiony: mediana 35, p90 161, p95 232, max 1293; mieści się w 80%/94%/97% (progi 100/200/300 linii) zadań
- same regiony-funkcje: mediana 34, p90 147, p95 223, max 966; mieści się w 81%/94%/97% (progi 100/200/300 linii) zadań
