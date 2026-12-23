# AG-015: `--grep-scope` i `--grep-rank` razem

MiniCPM5-2B `Q4_K_S` bez treningu, M2 Pro, `temperature=0`, commit `db130cc` (kod w `src/` taki sam jak w bazie z `c774a2f`). `grep-rank` osobno: przebieg z AG-013, starszy commit. Δ parami, 95% CI z bootstrapu warstwowanego po projekcie.

```text
## baza -> razem
dev-tune 50
  pliki: 0.701 -> 0.710  Δ +0.009 [-0.013; +0.029]  lepiej 3 gorzej 1
  linie: 0.393 -> 0.421  Δ +0.029 [-0.029; +0.080]  lepiej 11 gorzej 3
  baza: awarie 1, tokeny promptu/zad 18685, czas 11.9 s
  razem: awarie 1, tokeny promptu/zad 20719, czas 14.0 s
heldout 120
  pliki: 0.543 -> 0.595  Δ +0.052 [+0.008; +0.095]  lepiej 19 gorzej 10
  linie: 0.348 -> 0.374  Δ +0.026 [-0.020; +0.074]  lepiej 27 gorzej 16
  baza: awarie 4, tokeny promptu/zad 23535, czas 14.8 s
  razem: awarie 1, tokeny promptu/zad 25564, czas 16.5 s
oba zbiory
  pliki: 0.589 -> 0.629  Δ +0.040 [+0.008; +0.071]  lepiej 22 gorzej 11
  linie: 0.361 -> 0.388  Δ +0.027 [-0.010; +0.063]  lepiej 38 gorzej 19
## grep-scope -> razem
dev-tune 50
  pliki: 0.725 -> 0.710  Δ -0.015 [-0.036; +0.000]  lepiej 0 gorzej 2
  linie: 0.413 -> 0.421  Δ +0.008 [-0.044; +0.047]  lepiej 5 gorzej 1
  grep-scope: awarie 1, tokeny promptu/zad 19436, czas 13.8 s
  razem: awarie 1, tokeny promptu/zad 20719, czas 14.0 s
heldout 120
  pliki: 0.582 -> 0.595  Δ +0.013 [-0.015; +0.042]  lepiej 11 gorzej 7
  linie: 0.357 -> 0.374  Δ +0.017 [-0.016; +0.050]  lepiej 13 gorzej 9
  grep-scope: awarie 1, tokeny promptu/zad 24805, czas 15.7 s
  razem: awarie 1, tokeny promptu/zad 25564, czas 16.5 s
oba zbiory
  pliki: 0.624 -> 0.629  Δ +0.005 [-0.015; +0.026]  lepiej 11 gorzej 9
  linie: 0.373 -> 0.388  Δ +0.014 [-0.013; +0.041]  lepiej 18 gorzej 10
## grep-rank -> razem
dev-tune 50
  pliki: 0.707 -> 0.710  Δ +0.003 [-0.020; +0.027]  lepiej 2 gorzej 2
  linie: 0.399 -> 0.421  Δ +0.022 [-0.039; +0.079]  lepiej 10 gorzej 4
  grep-rank: awarie 2, tokeny promptu/zad 19284, czas 12.5 s
  razem: awarie 1, tokeny promptu/zad 20719, czas 14.0 s
heldout 120
  pliki: 0.579 -> 0.595  Δ +0.016 [-0.019; +0.049]  lepiej 13 gorzej 10
  linie: 0.369 -> 0.374  Δ +0.005 [-0.035; +0.045]  lepiej 23 gorzej 19
  grep-rank: awarie 1, tokeny promptu/zad 23616, czas 14.8 s
  razem: awarie 1, tokeny promptu/zad 25564, czas 16.5 s
oba zbiory
  pliki: 0.617 -> 0.629  Δ +0.012 [-0.013; +0.037]  lepiej 15 gorzej 12
  linie: 0.378 -> 0.388  Δ +0.010 [-0.023; +0.042]  lepiej 33 gorzej 23
```

**Werdykt: razem nie są gorsze niż osobno.** Na 170 zadaniach zestaw ma najwyższe średnie F1 plików i linii. Przewaga nad bazą jest pewna dla plików, a dla linii CI obejmuje 0. Przewaga nad każdym wariantem osobno mieści się w szumie. Koszt wobec bazy: około 9% więcej tokenów promptu i 2 s na zadanie.

Zapisane przed pomiarem na `fresh`: mierzymy zestaw raz, porównujemy z przebiegiem z D-058 (ten sam model i Mac, stare narzędzia). Zestaw zamrażamy, jeśli średnie F1 plików i linii nie spadną; spadek którejkolwiek zgłaszamy Maciejowi bez dalszego strojenia na `fresh`.

## Egzamin `fresh` (jeden pomiar, 206 zadań)

Commit `e2e2473`, ten sam model i Mac co w D-058. Δ parami do przebiegu z D-058 (stare narzędzia), 95% CI z losowania całych projektów. Tabela z podziałem na grupy: `uv run python eval/results/fresh-exam/compare.py`. Z przebiegu usunięto teksty modelu (`content`), bo cytowały cudze zgłoszenia.

| | stare narzędzia | nowe narzędzia | Δ [CI] | lepiej / gorzej |
|---|---|---|---|---|
| F1 plików | 0,673 | 0,687 | +0,015 [−0,008; +0,041] | 16 / 12 |
| F1 linii | 0,484 | 0,499 | +0,015 [−0,005; +0,036] | 37 / 22 |
| awarie | 5 | 6 | | |
| tokeny promptu / zadanie | 25 566 | 27 183 | | |

**Werdykt: zestaw zamrożony** według reguły zapisanej przed pomiarem (obie średnie nie spadły). Zysk na `fresh` jest mniejszy niż na 170 zadaniach do strojenia i oba CI obejmują 0, więc poprawa nie jest potwierdzona. Porównanie obejmuje też AG-014 i inne zmiany w kodzie od D-058, nie tylko dwa przełączniki.
