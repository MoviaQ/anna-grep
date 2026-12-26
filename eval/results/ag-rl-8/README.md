# AG-RL-8 i AG-RL-9: kroki 300 i 800 na zadaniach walidacyjnych

150 zadań `rebench_val`, MiniCPM5-2B `Q4_K_S`, Mac, `temperature=0`, `--grep-scope --grep-rank`, 2026-12-25. Tabela: `uv run python eval/results/ag-rl-8/compare.py`. Teksty modelu (`content`) usunięte, bo cytowały cudze zgłoszenia.

| | krok 300 | krok 800 | Δ [CI] |
|---|---|---|---|
| F1 plików | 0,739 | 0,767 | +0,028 [−0,011; +0,067] |
| F1 linii | 0,458 | 0,507 | +0,049 [+0,011; +0,087] |
| mediana czasu zadania | 24,7 s | 22,3 s | |
| tokeny / zadanie | 678 | 613 | |
| wywołania / zadanie | 12,4 | 8,2 | |

## Czemu walidacja rosła, a egzamin nie

Temperatura i kwantyzacja tego nie tłumaczą: przy ustawieniach egzaminu krok 800 dalej wygrywa na tych zadaniach w liniach. Zostają dwa wyjaśnienia, których ten pomiar nie rozdziela: kroki 300 → 800 poprawiły model głównie na zadaniach podobnych do treningowych (walidacja i większość treningu pochodzą ze SWE-rebench) albo krok 800, wybrany na tych 150 zadaniach, miał na nich trochę szczęścia.

## Co się wydłuża (AG-RL-8)

Po treningu część tur z narzędziami dochodzi do limitu 1024 tokenów i zostaje ucięta. W obejrzanych czterech takich turach kroku 800 model miał już pliki, ale zamiast odpowiedzieć zaczynał prozą rozwiązywać zgłoszenie.

| przebieg | zadania z uciętą turą | udział w tokenach |
|---|---|---|
| egzamin, bez treningu | 2% | 6% |
| egzamin, krok 300 | 13% | 27% |
| egzamin, krok 800 | 13% | 25% |
| walidacja, krok 300 | 13% | 25% |
| walidacja, krok 800 | 15% | 26% |

Pozostałe tury są krótkie: 99% ma mniej niż 490 tokenów. Propozycja do pomiaru: limit 512 tokenów na turę z narzędziami. To nie wyjaśnia całego spowolnienia: na egzaminie zadania bez uciętej tury też zajmują 30 s zamiast 17 s.

## Dwie poprawki na kroku 800 (2026-12-26)

Każda osobno wobec kroku 800 bez poprawki, te same 150 zadań.

| | bez poprawki | dopisek w prompcie (`--finish-now`) | limit 512 (`--tool-turn-tokens 512`) |
|---|---|---|---|
| F1 plików | 0,767 | 0,755, Δ −0,012 [−0,040; +0,015] | 0,761, Δ −0,007 [−0,023; +0,005] |
| F1 linii | 0,507 | 0,495, Δ −0,012 [−0,050; +0,026] | 0,496, Δ −0,011 [−0,028; +0,003] |
| tokeny / zadanie | 613 | 567, Δ −46 [−113; +23] | 536, Δ −77 [−107; −48] |
| zadania z uciętą turą | 22 | 22 | 27 |

Dopisek nie pomaga: ucięć jest tyle samo, a oszczędność tokenów niepewna. Limit pewnie zmniejsza liczbę tokenów (o ok. 13%), a straty trafności nie widać, choć małej nie da się wykluczyć. Dalej idzie limit.

Dwie z trzech awarii przy limicie zrobił sam limit: uciął `finish` w połowie i zadanie przepadało. Poprawka w `agent/loop.py`: takie ucięcie kosztuje turę, a model dostaje krok na samą odpowiedź. Liczby w tabeli są sprzed poprawki (pliki `-przed-poprawka`). Poprawka działa też bez limitu 512; we wcześniejszych wynikach dotyczyłaby jednego zadania egzaminu modelu bez treningu.

Czasów nie porównujemy, bo Mac był różnie obciążony.

## Na czym się myli (AG-RL-9), krok 800

| wynik zadania | liczba |
|---|---|
| wszystkie pliki trafione dokładnie | 78 |
| pliki trafione częściowo | 47 |
| dobry plik, złe linie | 11 |
| żadnego dobrego pliku, choć był w wynikach narzędzi | 10 |
| żadnego dobrego pliku i nie pojawił się w wynikach | 4 |

Z 225 dobrych plików model pominął 77, z czego 40 było w wynikach jego narzędzi, a 37 nie. Połowa strat to więc wybór, a połowa wyszukiwanie.

## Nie sprawdzone

- Krok 1300 na Macu.
- Limit 512 po poprawce i na pozostałych krokach (pomiar trwa).
- Czy limit skraca czas zadania.
- Jakie wzorce `grep` gubią 37 niewidzianych plików.
